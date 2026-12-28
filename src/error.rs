//! Error type for the rustytree Rust core.
//!
//! `RustytreeError` aggregates the failure modes the (in-progress) hierarchy
//! walk and chunk-read code paths can hit, and converts cleanly to a `PyErr`
//! at the FFI boundary so Python sees a meaningful exception type.
//!
//! The `From<RustytreeError> for PyErr` impl maps:
//!   - I/O failures   -> `OSError`
//!   - missing keys, and groups missing from consolidated metadata -> `KeyError`
//!   - bad input, a `group=` that names an array, and a chunk grid refused
//!     before zarrs builds it -> `ValueError`
//!   - icechunk session bytes that do not decode -> `ValueError` naming the
//!     icechunk versions, with icechunk's own error as its `__cause__`
//!   - Zarr v2 metadata found in the store -> `NotImplementedError`
//!   - everything else (catch-all upstream errors) -> `RuntimeError`
//!
//! Every message goes through [`redact_message`] on the way: of the answer
//! of a server only the allowed fields are kept, and a URL loses its userinfo
//! and its query string, which can be credentials (#314).
//!
//! Concrete `From<UpstreamError>` impls (zarrs, icechunk, `object_store`) land
//! alongside the modules that introduce those dependencies.

use std::borrow::Cow;

use pyo3::exceptions::{
    PyKeyError, PyNotImplementedError, PyOSError, PyRuntimeError, PyValueError,
};
use pyo3::prelude::*;
use thiserror::Error;

/// Result alias used throughout the Rust crate.
pub(crate) type Result<T> = std::result::Result<T, RustytreeError>;

/// Top-level error type for rustytree's Rust core.
#[derive(Debug, Error)]
pub(crate) enum RustytreeError {
    /// Underlying I/O failure (filesystem, socket, etc.).
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// A key (e.g. group path or chunk coordinate) was not found in the store.
    #[error("not found: {0}")]
    NotFound(String),

    /// The group (its absolute path) an open starts at is not in the
    /// consolidated metadata of the store's root group, which the open
    /// trusts (#199): the store may hold it, the map is older. Its own
    /// variant, so that no caller can take it for a group missing from the
    /// store (`store::name_s3_not_found` names the store's key for those).
    #[error(
        "group {0} is not in the consolidated metadata of /; pass consolidated=False to read \
         the store"
    )]
    NotInConsolidated(String),

    /// The node (its absolute path) to open as a group is an array (#191):
    /// what `group=` names, or the store's root. A `ValueError`, as
    /// zarr-python's `ContainsArrayError` is.
    #[error("group '{0}' is an array, not a group")]
    GroupIsArray(String),

    /// Caller-supplied input was rejected (malformed URL, invalid kwargs, etc.).
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// An array whose chunk grid is refused before zarrs builds it (#219):
    /// zarrs would list more chunks than it may, for the array or with the
    /// others of its open (#226), or chunk offsets past `u64::MAX`
    /// ([`crate::walk::GridRefusal`]). `path` is the array's absolute path in
    /// the store.
    #[error("array {path}: {refusal}")]
    ChunkGrid {
        path: String,
        refusal: crate::walk::GridRefusal,
    },

    /// The bytes of an icechunk `Session` do not decode
    /// (`Session::from_bytes`): typically because the Python icechunk that
    /// wrote them and the crate linked here are of different versions and the
    /// format changed between them, or the bytes were damaged in transit.
    ///
    /// Holds the text of icechunk's error, not the error, which can quote a
    /// credential: only [`RustytreeError::undecodable_session`] builds it, and
    /// it redacts the text. Python sees the message of [`unreadable_session`].
    #[error("icechunk session: {0}")]
    IcechunkSession(String),

    /// The walk opened a group or array whose metadata is Zarr v2
    /// (`.zgroup` / `.zarray`). rustytree supports Zarr v3 only; the
    /// wording matches the Python keyword guard `_check_zarr_v3_only`.
    #[error(
        "rustytree currently supports Zarr v3 only; found Zarr v2 {kind} metadata at \
         {path}. Use `engine='zarr'` for Zarr v2 stores."
    )]
    ZarrV2 {
        /// `"group"` or `"array"`.
        kind: &'static str,
        /// Absolute path of the offending node in the store.
        path: String,
    },

    /// Transitional catch-all for upstream errors that don't yet have a typed
    /// variant. Replace each call site with a typed variant (`Zarrs`,
    /// `Icechunk`, `ObjectStore`, ...) as the corresponding crates are added,
    /// then remove this variant.
    #[error("{0}")]
    Other(String),
}

impl RustytreeError {
    /// The error for session bytes that `Session::from_bytes` refused with
    /// `err`. Keeps the text of `err` with the value it quotes redacted
    /// ([`redact_rejected_value`]), and without its span trace, so no
    /// unredacted copy outlives this call: not in `Display`, `Debug` or the
    /// Python exception and its `__cause__`.
    pub(crate) fn undecodable_session(err: &icechunk::session::SessionError) -> Self {
        Self::IcechunkSession(redact_rejected_value(&err.kind.to_string()))
    }
}

impl From<RustytreeError> for PyErr {
    fn from(err: RustytreeError) -> Self {
        let msg = redact_message(&err.to_string());
        match err {
            RustytreeError::Io(_) => PyOSError::new_err(msg),
            RustytreeError::NotFound(_) | RustytreeError::NotInConsolidated(_) => {
                PyKeyError::new_err(msg)
            }
            RustytreeError::IcechunkSession(_) => unreadable_session(msg),
            // `InvalidInput` (caller-supplied kwargs),
            // `GroupIsArray` (a `group=` that names an array, #191) and
            // `ChunkGrid` (a refused chunk grid in the store's metadata,
            // #219) all surface as `ValueError` — identical body intentional;
            // grouped to silence clippy::match_same_arms while keeping
            // the variants explicit at the call site.
            RustytreeError::InvalidInput(_)
            | RustytreeError::GroupIsArray(_)
            | RustytreeError::ChunkGrid { .. } => PyValueError::new_err(msg),
            RustytreeError::ZarrV2 { .. } => PyNotImplementedError::new_err(msg),
            RustytreeError::Other(_) => PyRuntimeError::new_err(msg),
        }
    }
}

/// The `ValueError` for session bytes that do not decode (#259), with
/// `original`, the message of icechunk's error, as its `__cause__`.
///
/// Built here, not in Python, because unpickling an array handle (on a Dask
/// worker, say) calls the extension directly, with no rustytree Python code
/// around it to explain the error.
fn unreadable_session(original: String) -> PyErr {
    Python::attach(|py| {
        let message = unreadable_session_message(&versions_here(py), &original);
        let err = PyValueError::new_err(message);
        err.set_cause(py, Some(PyValueError::new_err(original)));
        err
    })
}

/// The versions that decide which session bytes can be read here, for an
/// error message. Python icechunk is `not found` where it is not installed.
pub(crate) fn versions_here(py: Python<'_>) -> String {
    format!(
        "rustytree {}, its icechunk crate {}, Python icechunk {}",
        env!("CARGO_PKG_VERSION"),
        crate::ICECHUNK_VERSION,
        installed_icechunk(py).as_deref().unwrap_or("not found"),
    )
}

/// The version of the Python icechunk installed in this environment, from its
/// package metadata, so icechunk is not imported. `None` when there is none:
/// it is optional, on a worker too. Any other failure to read it is `None` as
/// well, since it must not replace the error being explained.
fn installed_icechunk(py: Python<'_>) -> Option<String> {
    py.import("importlib.metadata")
        .and_then(|metadata| metadata.call_method1("version", ("icechunk",)))
        .and_then(|version| version.extract())
        .ok()
}

/// The text of [`unreadable_session`]: one text for an open and for a pickled
/// array reopened elsewhere, so each sentence has to be true of both. On a
/// reopen the Python icechunk here did not write the bytes, and the rustytree
/// that pickled the array could read them. It ends with `original`, because
/// an exception that Dask sends from a worker can lose its `__cause__`.
fn unreadable_session_message(versions: &str, original: &str) -> String {
    format!(
        "rustytree could not read this icechunk session. The likely cause is a version mismatch. \
         Versions here: {versions}. To open a session, create it with a Python icechunk of the \
         same minor version as the crate. To use a pickled array (on a Dask worker, say), have \
         the same rustytree version where it is pickled and where it is reopened. If the two \
         icechunk versions here match, the session was written by another icechunk version \
         elsewhere, or the bytes are damaged or are not an icechunk session. Original error: \
         {original}"
    )
}

/// The message for the pickle state of an array handle that does not decode
/// (`_reopen_array_handle`), from the text of rmp-serde's error.
///
/// serde quotes the value it rejects. No state that rustytree writes holds a
/// secret there, but a state of another tool, or of a later `ReopenSpec`
/// with a string in it, could (#274): so the text goes through the redaction
/// of the session error ([`redact_rejected_value`]), which shows a quoted
/// value only when it is one of [`KNOWN_TAGS`].
pub(crate) fn corrupt_pickle_state(decode_error: &str) -> String {
    format!(
        "rustytree: corrupt ZarrsArrayHandle pickle state. It was not written by this rustytree \
         version, or the bytes are damaged: have the same rustytree version where the array is \
         pickled and where it is reopened. Original error: {}",
        redact_rejected_value(decode_error)
    )
}

/// The values a decode error may quote from session bytes, or from the pickle
/// state of an array handle ([`corrupt_pickle_state`]): the serde tags
/// of the credentials and of the storage of an icechunk session, and no other
/// string ([`redact_rejected_value`]). A tag names a type, so none of these
/// can tell a reader a secret, and a secret is shown only if it is, to the
/// letter, one of these names from icechunk's public source.
///
/// Exact names only, never a pattern: a rule on the shape of a value lets a
/// password of that shape through (#262). Extend it by hand when the icechunk
/// crate is bumped (`docs/contributing.md`): a test fails for a tag that a
/// type it probes expects and that is not here, or that is here and that no
/// type expects any more. Sorted, for the reader.
const KNOWN_TAGS: &[&str] = &[
    // Typetag names: the `Storage` impls (tag `type`), and icechunk-python's
    // credentials fetcher, which `src/py_credentials.rs` registers and
    // `_is_python_credentials_fetcher_error` (backend.py) looks for.
    "LatencyStorage",
    "MeteringStorage",
    "ObjectStorage",
    "PythonCredentialsFetcher",
    "RedirectStorage",
    "S3Storage",
    // `AzureStaticCredentials` and `AzureRefreshableCredential`,
    // `GcsStaticCredentials`, `S3Credentials` (as `GcsCredentials` and
    // `AzureCredentials`), `Credentials`, and the `ObjectStoreBackend` impls
    // (tag `object_store_provider_type`), of icechunk 2.5.0, but for the two
    // names marked.
    "access_key",
    "anonymous",
    "application_credentials",
    "azure",
    "azure_object_store_provider",
    "bearer_token",
    "from_env",
    "gcs",
    "gcs_object_store_provider",
    "gcs_requester_pays", // `Credentials` of icechunk 2.6.0 (#258)
    "http_access",
    "http_object_store_provider",
    "in_memory_object_store_provider",
    "local_file_system_access",
    "local_file_system_object_store_provider",
    "refreshable",
    "s3",
    "s3_object_store_provider",
    "s3_requester_pays", // `Credentials` of icechunk 2.6.0 (#258)
    "s_a_s_token",
    "service_account",
    "service_account_key",
    "static",
];

/// How the messages that serde itself builds lead to the value they quote
/// from the input, and the quote around it: the default methods of
/// `serde::de::Error` (`unknown_variant`, `unknown_field`, `invalid_type`,
/// `invalid_value`) with the `Display` of `serde::de::Unexpected`
/// (`serde_core` 1.0, `src/de/mod.rs`). rmp-serde (`decode::Error::Syntax`) and
/// typetag (`de.rs`, `unknown_variant`) pass them on as they are, and
/// erased-serde, under typetag, builds them again with the same methods. After the
/// value these messages always go on with `, expected ...` or
/// `, there are no ...`, text of the code.
const SERDE_VALUE_LEADS: &[(&str, &str)] = &[
    ("unknown variant ", "`"),
    ("unknown field ", "`"),
    ("invalid type: boolean ", "`"),
    ("invalid type: integer ", "`"),
    ("invalid type: floating point ", "`"),
    ("invalid type: character ", "`"),
    ("invalid type: string ", "\""),
    ("invalid value: boolean ", "`"),
    ("invalid value: integer ", "`"),
    ("invalid value: floating point ", "`"),
    ("invalid value: character ", "`"),
    ("invalid value: string ", "\""),
];

/// `text`, a decode error, without what it quotes from the session bytes, or
/// from the pickle state of an array handle ([`corrupt_pickle_state`], #274).
///
/// Session bytes hold credentials by position, so when the layout differs
/// between versions a quoted value can be a secret (#259). Whatever follows
/// the first quote is taken for the value and replaced by `<redacted>`, to
/// the end of the text: an error of another crate can end with the value
/// (url: `relative URL without a base: "X"`; typetag: `non-unique tag of T:
/// "X"`), and the value can hold any text, serde's own words too (#262).
///
/// Only a message that serde itself builds ([`SERDE_VALUE_LEADS`]) keeps
/// what follows the value, which is text of the code (``unknown variant `X`,
/// expected one of `a`, `b` ``). The value can hold quotes, commas and that
/// very text, so quotes are not paired: it runs from the first quote to the
/// last one before the final `, expected` or `, there are no`. And only
/// there is the value shown, when all of it is one of [`KNOWN_TAGS`].
fn redact_rejected_value(text: &str) -> String {
    let Some(open) = text.find(['`', '"']) else {
        return text.to_owned();
    };
    let (before, quoted) = text.split_at(open);
    let (quote, rest) = quoted.split_at(1);
    let to_the_end = || format!("{before}{quote}{REDACTED}{quote}");

    let built_by_serde = SERDE_VALUE_LEADS
        .iter()
        .any(|(lead, its_quote)| before.ends_with(lead) && quote == *its_quote);
    let value_end = [", expected ", ", there are no "]
        .into_iter()
        .filter_map(|marker| rest.rfind(marker))
        .max();
    let (Some(value_end), true) = (value_end, built_by_serde) else {
        return to_the_end();
    };
    let (head, tail) = rest.split_at(value_end);
    // serde closes the quote right before the marker, but for a 128-bit
    // integer (``integer `1` as i128``).
    let Some((value, after)) = head.rsplit_once(quote) else {
        return to_the_end();
    };
    if !matches!(after, "" | " as i128" | " as u128") {
        return to_the_end();
    }
    if KNOWN_TAGS.contains(&value) {
        return text.to_owned();
    }
    format!("{before}{quote}{REDACTED}{quote}{after}{tail}")
}

/// What a removed part of a message is replaced by.
const REDACTED: &str = "<redacted>";

/// `text` with every occurrence of each non-empty string of `secrets`
/// replaced by `<redacted>`: the keys of one open, in the text of an error
/// of its store (an icechunk repository opened by URL, a plain `s3://`
/// store, #314).
///
/// The longest first: when one is part of another (`minio` and `minio123`),
/// replacing the short one first would leave the rest of the long one.
pub(crate) fn redact_secrets(text: &str, secrets: &[String]) -> String {
    let mut secrets: Vec<&str> = secrets
        .iter()
        .map(String::as_str)
        .filter(|secret| !secret.is_empty())
        .collect();
    secrets.sort_by_key(|secret| std::cmp::Reverse(secret.len()));
    secrets.into_iter().fold(text.to_string(), |text, secret| {
        text.replace(secret, REDACTED)
    })
}

/// `text`, the message of an error, as Python may see it (#314): of the
/// answer of a server only the allowed fields ([`ALLOWED_FIELDS`]), and no
/// userinfo or query string in a URL ([`redact_urls`]), in what stands before
/// the answer and in each field shown.
///
/// A second pass changes nothing: the store of a plain `s3://` open with keys
/// runs it before it takes its keys out ([`redact_secrets`], which could
/// break the text the answer is found by), and every error runs it again
/// where it becomes a Python exception.
pub(crate) fn redact_message(text: &str) -> String {
    let Some((head, answer)) = split_answer(text) else {
        return redact_urls(text).into_owned();
    };
    let shown = allowed_fields(answer);
    let shown = shown.as_deref().unwrap_or(ANSWER_NOT_SHOWN);
    format!("{}{shown}", redact_urls(head))
}

/// How `object_store` 0.14 leads to the body of the answer of a server, in
/// the `Display` of its `client::retry::RequestError`, and whether the
/// status and `": "` stand between the two (`403 Forbidden: `). The body is
/// the rest of `object_store`'s text.
const ANSWER_LEADS: [(&str, bool); 2] = [
    ("Server returned non-2xx status code: ", true),
    ("Server returned error response: ", false),
];

/// What icechunk puts after the text of an error (`ICError`'s `Display`): a
/// session on a store that icechunk reads with `object_store` ends the
/// answer of the server with it.
const ICECHUNK_CONTEXT: &str = "\n\ncontext:\n";

/// The elements of an S3 error document that are shown: what the error is,
/// and what the support of the service asks for. Exact names only, as
/// [`KNOWN_TAGS`]: every other element is left out, known or not
/// (`AWSAccessKeyId`, `Token-0`, `StringToSign`, `CanonicalRequest` and their
/// `...Bytes` forms, which hold the keys of the request, also in hex).
/// `Message` is free text: S3 writes no key there, and what another server
/// writes there is shown, but for the known keys and the URLs.
const ALLOWED_FIELDS: [&str; 6] = [
    "Code",
    "Message",
    "RequestId",
    "HostId",
    "Endpoint",
    "Region",
];

/// What stands for an answer that is not an S3 error document.
const ANSWER_NOT_SHOWN: &str = "<answer not shown: not an S3 error document>";

/// How [`allowed_fields`] ends when it left elements out, after their number.
const MORE_NOT_SHOWN: &str = " more not shown)";

/// `text` cut where the answer of a server starts in it: what stands before
/// it, the status included, and the answer, without icechunk's context
/// after it. `None` when `text` holds no answer, or an empty one.
///
/// A server can repeat the request it refuses, with keys rustytree does not
/// know (those of an instance profile) or in a form it cannot search for
/// (hex), so the answer is not shown as it comes ([`allowed_fields`]).
fn split_answer(text: &str) -> Option<(&str, &str)> {
    let (at, lead, has_status) = ANSWER_LEADS
        .iter()
        .filter_map(|(lead, has_status)| Some((text.find(lead)?, lead, has_status)))
        .min_by_key(|(at, ..)| *at)?;
    let mut start = at + lead.len();
    if *has_status {
        // `403 Forbidden`, which holds no `: `. Without one the text is not
        // `object_store`'s: all of it after the lead is taken for the answer.
        start += text[start..]
            .find(": ")
            .map_or(0, |status| status + ": ".len());
    }
    let (head, answer) = text.split_at(start);
    let answer = answer
        .rfind(ICECHUNK_CONTEXT)
        .map_or(answer, |context| &answer[..context]);
    (!answer.trim().is_empty()).then_some((head, answer))
}

/// `answer`, an S3 error document, with only its [`ALLOWED_FIELDS`], their
/// URLs redacted ([`redact_urls`]), and the number of the elements left out.
/// `None` when it is not one: an optional XML declaration, then one `Error`
/// element without attributes that holds only elements, each with text and
/// no element of its own, and nothing after it but the count this function
/// itself writes. Nothing is repaired or guessed: a document of another
/// shape (HTML, JSON, nested, with CDATA or a comment, cut short) is not one.
fn allowed_fields(answer: &str) -> Option<String> {
    let mut rest = answer.trim();
    let mut left_out = 0_usize;
    // The output of an earlier pass: `</Error> (3 more not shown)`. A server
    // can write the same after its document, and its number is then taken:
    // it is a number, and tells nothing.
    if let Some((document, count)) = rest
        .strip_suffix(MORE_NOT_SHOWN)
        .and_then(|counted| counted.rsplit_once(" ("))
    {
        left_out = count.parse().ok()?;
        rest = document;
    }
    if let Some(declared) = rest.strip_prefix("<?xml") {
        rest = declared.split_once("?>")?.1.trim_start();
    }
    let mut rest = rest.strip_prefix("<Error>")?.strip_suffix("</Error>")?;
    let mut shown = String::from("<Error>");
    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            break;
        }
        let (name, after) = rest.strip_prefix('<')?.split_once('>')?;
        let (name, value) = if let Some(name) = name.strip_suffix('/') {
            // An element without content: `<Name/>`.
            rest = after;
            (name, "")
        } else {
            let (value, closing) = after.split_at(text_end(after)?);
            rest = closing
                .strip_prefix("</")?
                .strip_prefix(name)?
                .strip_prefix('>')?;
            (name, value)
        };
        // A name and no more: no attribute, comment, CDATA or instruction.
        let is_name = |byte: u8| byte.is_ascii_alphanumeric() || b"-_.".contains(&byte);
        if name.is_empty() || !name.bytes().all(is_name) {
            return None;
        }
        if ALLOWED_FIELDS.contains(&name) {
            let value = redact_urls(value);
            shown.extend(["<", name, ">", &value, "</", name, ">"]);
        } else {
            left_out = left_out.saturating_add(1);
        }
    }
    shown.push_str("</Error>");
    if left_out > 0 {
        shown.extend([" (", &left_out.to_string(), MORE_NOT_SHOWN]);
    }
    Some(shown)
}

/// Where the text of an element ends in `content`: at its first `<`, but
/// for those of the `<redacted>` an earlier pass wrote into it.
fn text_end(content: &str) -> Option<usize> {
    let mut searched = 0;
    loop {
        let end = searched + content[searched..].find('<')?;
        if !content[end..].starts_with(REDACTED) {
            return Some(end);
        }
        searched = end + REDACTED.len();
    }
}

/// `text` without the userinfo and the query string of each URL in it
/// (#314): `https://user:pass@host/key?X-Amz-Signature=...` becomes
/// `https://<redacted>@host/key?<redacted>`. Scheme, host, port and path
/// stay. Borrowed when no URL has either.
///
/// Both can be credentials: the userinfo of an endpoint (`object_store`
/// prints the URL of a failed request), the query string of a presigned or
/// SAS URL (icechunk prints the location of a virtual chunk it cannot read,
/// and rustytree the URL it was asked to open).
///
/// The text is not known to be a URL, so nothing is parsed, and the rules
/// err on the side of redacting:
/// - A URL is a run of characters without whitespace that holds `://`. A
///   real one holds no whitespace, it is percent-encoded.
/// - The query string is everything from the first `?` after a `://` to the
///   end of the run, a fragment or another URL in it included, whatever it
///   holds: a name with a `?` in it (`s3://bucket/a?b`) loses its tail too. A
///   fragment with no `?` before it stays.
/// - An authority starts after each `://` and ends at the next `/`, `?` or
///   `#`. Its userinfo is what it holds up to its last `@`.
/// - A password can hold a `/` or a `#` that was not encoded (an AWS secret
///   key often holds a `/`): the URL does not parse, and is printed by the
///   error that says so. So when the authority has a `:` and no `@`, and an
///   `@` stands later in the run, before the query string, all of it up to
///   the last such `@` is taken for the userinfo. This also takes the host
///   and part of the path of `http://host:9000/a@b`; `s3://bucket/a@b`,
///   without a `:`, is left alone.
/// - An authority without an `@`, before or after it, whose port is not a
///   number (`s3://KEY:SECRET`, what is left of such a URL when it is cut at
///   the `/` of its password) is redacted whole.
pub(crate) fn redact_urls(text: &str) -> Cow<'_, str> {
    const AUTHORITY_START: &str = "://";
    let mut redacted = String::new();
    // `text[..copied]` is in `redacted`, with its URLs redacted.
    let mut copied = 0;
    let mut run_start = 0;
    for piece in text.split_inclusive(char::is_whitespace) {
        let run = piece.strip_suffix(char::is_whitespace).unwrap_or(piece);
        if let Some(first) = run.find(AUTHORITY_START) {
            let query = run[first..].find('?').map(|at| first + at);
            let before_query = &run[..query.unwrap_or(run.len())];
            // Where the last `@` before the query string is, looked for
            // once, and only if an authority asks: with that, each scan goes
            // over the run once, and the cost is linear in the text, however
            // many `://` it holds.
            let mut last_at = None;
            for (at, _) in before_query.match_indices(AUTHORITY_START) {
                let start = at + AUTHORITY_START.len();
                if run_start + start < copied {
                    continue; // inside a userinfo already redacted
                }
                let authority = before_query[start..]
                    .split(['/', '#'])
                    .next()
                    .unwrap_or_default();
                // What is redacted of `before_query[start..]`: up to where.
                let secret_end = if let Some(userinfo_end) = authority.rfind('@') {
                    Some(userinfo_end)
                } else if let Some(port) = port_of(authority) {
                    let later = *last_at.get_or_insert_with(|| before_query.rfind('@'));
                    match later.filter(|later| *later > start) {
                        Some(later) => Some(later - start),
                        None if is_port(port) => None,
                        None => Some(authority.len()),
                    }
                } else {
                    None
                };
                if let Some(secret_end) = secret_end {
                    redacted.push_str(&text[copied..run_start + start]);
                    redacted.push_str(REDACTED);
                    copied = run_start + start + secret_end;
                }
            }
            if let Some(query) = query {
                redacted.push_str(&text[copied..=run_start + query]);
                redacted.push_str(REDACTED);
                copied = run_start + run.len();
            }
        }
        run_start += piece.len();
    }
    if copied == 0 {
        return Cow::Borrowed(text);
    }
    redacted.push_str(&text[copied..]);
    Cow::Owned(redacted)
}

/// What follows the last `:` of `authority` (which holds no `@`), where a
/// port stands: after the `]` of an IPv6 host, whose own `:` do not count.
/// `None` without such a `:`.
fn port_of(authority: &str) -> Option<&str> {
    let after_host = match authority.strip_prefix('[') {
        Some(ipv6) => ipv6.split_once(']')?.1,
        None => authority,
    };
    after_host.rsplit_once(':').map(|(_, port)| port)
}

/// Whether `port` can be the port of a URL: up to five digits, or nothing
/// (`http://host:/`).
fn is_port(port: &str) -> bool {
    port.len() <= 5 && port.bytes().all(|byte| byte.is_ascii_digit())
}

// Cross-FFI behaviour (the `From<RustytreeError> for PyErr` impl mapping each
// variant to the right Python exception type) is verified by pytest in
// `tests/`. Standalone Rust unit tests would need libpython linked at runtime,
// which conflicts with the cdylib's `extension-module` feature.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_io_error() {
        let err = RustytreeError::Io(std::io::Error::other("boom"));
        assert_eq!(err.to_string(), "I/O error: boom");
    }

    #[test]
    fn display_not_found() {
        let err = RustytreeError::NotFound("/data/missing".into());
        assert_eq!(err.to_string(), "not found: /data/missing");
    }

    #[test]
    fn display_group_is_array() {
        let err = RustytreeError::GroupIsArray("/a/v".into());
        assert_eq!(err.to_string(), "group '/a/v' is an array, not a group");
    }

    #[test]
    fn display_invalid_input() {
        let err = RustytreeError::InvalidInput("bad url".into());
        assert_eq!(err.to_string(), "invalid input: bad url");
    }

    #[test]
    fn display_zarr_v2() {
        let err = RustytreeError::ZarrV2 {
            kind: "group",
            path: "/sub".into(),
        };
        assert_eq!(
            err.to_string(),
            "rustytree currently supports Zarr v3 only; found Zarr v2 group metadata at /sub. \
             Use `engine='zarr'` for Zarr v2 stores."
        );
    }

    #[test]
    fn display_other() {
        let err = RustytreeError::Other("upstream failure".into());
        assert_eq!(err.to_string(), "upstream failure");
    }

    #[test]
    fn display_icechunk_session_wraps_underlying() {
        let err = RustytreeError::undecodable_session(
            &icechunk::session::Session::from_bytes(b"garbage")
                .expect_err("from_bytes(\"garbage\") should fail"),
        );
        let msg = err.to_string();
        assert!(
            msg.starts_with("icechunk session: "),
            "expected typed prefix, got: {msg}"
        );
    }

    #[test]
    fn unreadable_session_message_holds_the_versions_and_ends_with_the_original() {
        let msg = unreadable_session_message("a 1, b 2", "bad marker");
        assert!(msg.contains("Versions here: a 1, b 2."), "{msg}");
        assert!(msg.ends_with("Original error: bad marker"), "{msg}");
    }

    #[test]
    fn redact_keeps_known_tags_and_text_without_a_value() {
        for text in [
            "unknown variant `PythonCredentialsFetcher`, there are no variants",
            "invalid type: string \"S3Storage\", expected a sequence",
            "invalid type: unit value, expected a string",
            "wrong msgpack marker FixArray(2)",
        ] {
            assert_eq!(redact_rejected_value(text), text);
        }
        for tag in KNOWN_TAGS {
            let text = format!("unknown variant `{tag}`, expected `a` or `b`");
            assert_eq!(redact_rejected_value(&text), text);
        }
    }

    #[test]
    fn redact_drops_every_value_that_is_not_a_known_tag() {
        let long = "a".repeat(33);
        for value in [
            "AKIAFAKEACCESSKEY000",
            "ABCDEFGHIJKLMNOPQRST",
            "Secret1",
            "secret/key",
            "Secret/key",
            "",
            &long,
            // Secrets with the shape of a tag (#262).
            "minioadmin",
            "a3f1c29e8b7d4e6f9012ab34cd56ef78",
            "Hunter",
            "correcthorsebatterystaple",
            "tid_abc",
            "a",
            // A known tag is known to the letter.
            "Static",
            "static ",
            " static",
            "static\n",
            "static_",
            "stati",
            "s3_requester_pays2",
            "pythoncredentialsfetcher",
            "PythonCredentialsFetcherX",
            // Values that hold what surrounds a value.
            "ab`cd/EF",
            "ok`, expected `SECRET",
            "ok`, there are no SECRET",
            "static`, expected `SECRET",
            "SECRET`, expected `static",
            "static` or `SECRET",
            "a\"b",
            "line\nSECRET",
        ] {
            assert_eq!(
                redact_rejected_value(&format!("unknown variant `{value}`, expected `a` or `b`")),
                "unknown variant `<redacted>`, expected `a` or `b`",
                "{value:?}"
            );
            assert_eq!(
                redact_rejected_value(&format!("unknown field `{value}`, there are no fields")),
                "unknown field `<redacted>`, there are no fields",
                "{value:?}"
            );
            assert_eq!(
                redact_rejected_value(&format!("invalid value: string {value:?}, expected x")),
                "invalid value: string \"<redacted>\", expected x",
                "{value:?}"
            );
        }
    }

    #[test]
    fn known_tags_are_fixed_identifiers() {
        for tag in KNOWN_TAGS {
            assert!(
                !tag.is_empty()
                    && tag.len() <= 40
                    && tag.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'),
                "{tag:?} is not a plain identifier"
            );
        }
    }

    /// The tags that `T`, read from msgpack `bytes` holding a tag it does not
    /// know, says it expects.
    fn expected_tags<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Vec<String> {
        let text = match rmp_serde::from_slice::<T>(bytes) {
            Ok(_) => panic!("the tag should be unknown"),
            Err(err) => err.to_string(),
        };
        let (rejected, expected) = text
            .split_once(", expected ")
            .unwrap_or_else(|| panic!("no expected tags in: {text}"));
        assert_eq!(rejected, "unknown variant `no_such_tag`");
        expected
            .split('`')
            .skip(1)
            .step_by(2)
            .map(str::to_owned)
            .collect()
    }

    /// A positional enum (rmp-serde writes the tag first), with `no_such_tag`.
    fn expected_variants<T: serde::de::DeserializeOwned>() -> Vec<String> {
        expected_tags::<T>(&rmp_serde::to_vec(&("no_such_tag", 0)).expect("msgpack"))
    }

    /// A typetag trait object, a map whose `tag` key holds `no_such_tag`.
    fn expected_impls<T: serde::de::DeserializeOwned>(tag: &str) -> Vec<String> {
        let map = std::collections::BTreeMap::from([(tag, "no_such_tag")]);
        expected_tags::<T>(&rmp_serde::to_vec(&map).expect("msgpack"))
    }

    /// Fails when a bump of the icechunk crate brings a tag that
    /// [`KNOWN_TAGS`] lacks, or drops one it holds: the list is the tags of
    /// the linked crate and the newer ones named below, and no others. It
    /// sees the types probed here only: probe a new tagged type of the
    /// credentials or the storage here too.
    #[test]
    fn known_tags_are_those_the_linked_icechunk_expects_and_the_newer_ones() {
        use icechunk::config::{
            AzureCredentials, AzureStaticCredentials, Credentials, GcsCredentials,
            GcsStaticCredentials, S3Credentials,
        };
        use icechunk::storage::{
            AzureCredentialsFetcher, AzureRefreshableCredential, GcsCredentialsFetcher,
            ObjectStoreBackend, S3CredentialsFetcher, Storage,
        };

        let mut expected = [
            expected_variants::<Credentials>(),
            expected_variants::<S3Credentials>(),
            expected_variants::<GcsCredentials>(),
            expected_variants::<AzureCredentials>(),
            expected_variants::<GcsStaticCredentials>(),
            expected_variants::<AzureStaticCredentials>(),
            expected_variants::<AzureRefreshableCredential>(),
            expected_impls::<Box<dyn Storage>>("type"),
            expected_impls::<Box<dyn ObjectStoreBackend>>("object_store_provider_type"),
            expected_impls::<Box<dyn S3CredentialsFetcher>>("s3_credentials_fetcher_type"),
            expected_impls::<Box<dyn GcsCredentialsFetcher>>("gcs_credentials_fetcher_type"),
            expected_impls::<Box<dyn AzureCredentialsFetcher>>("az_credentials_fetcher_type"),
        ]
        .concat();
        // Of icechunk 2.6.0. Once the crate linked here knows them, this
        // fails: take them out of here, and the note off the list.
        let newer = ["s3_requester_pays", "gcs_requester_pays"];
        for tag in newer {
            assert!(!expected.iter().any(|known| known == tag), "{tag}");
        }
        expected.extend(newer.map(str::to_owned));
        // Equal to the list as it is written: in order, and no name twice.
        expected.sort();
        expected.dedup();
        assert_eq!(expected, KNOWN_TAGS);
    }

    /// Messages that serde does not build: nothing after the first quote is
    /// text of the code for sure, so nothing after it is kept.
    #[test]
    fn redact_to_the_end_of_a_message_that_serde_did_not_build() {
        for value in [
            "SECRET1",
            "static",
            "SECRET1, expected SECRET2",
            "SECRET1, there are no SECRET2",
            "static, expected SECRET2",
            "static\", expected SECRET2",
            "static`, expected `SECRET2",
            "unknown variant `static`, expected SECRET2",
        ] {
            // The url crate, for the `url` of a `RedirectStorage`.
            assert_eq!(
                redact_rejected_value(&format!("relative URL without a base: {value:?}")),
                "relative URL without a base: \"<redacted>\"",
                "{value:?}"
            );
            // typetag, for a tag that two types share.
            assert_eq!(
                redact_rejected_value(&format!("non-unique tag of dyn Storage: {value:?}")),
                "non-unique tag of dyn Storage: \"<redacted>\"",
                "{value:?}"
            );
            assert_eq!(
                redact_rejected_value(&format!("bad `{value}`, expected `a` or `b`")),
                "bad `<redacted>`",
                "{value:?}"
            );
            // serde's lead with the quote of another lead.
            assert_eq!(
                redact_rejected_value(&format!("unknown variant \"{value}\", expected x")),
                "unknown variant \"<redacted>\"",
                "{value:?}"
            );
        }
        // serde's lead with nothing of serde's after the value.
        assert_eq!(
            redact_rejected_value("unknown variant `static`"),
            "unknown variant `<redacted>`"
        );
        assert_eq!(redact_rejected_value("bad `SECRET1"), "bad `<redacted>`");
        // serde's lead, but not right before the quote.
        assert_eq!(
            redact_rejected_value("unknown variant of dyn T: `static`, expected SECRET2"),
            "unknown variant of dyn T: `<redacted>`"
        );
        // Text of the code is not kept either, where it is not serde's.
        assert_eq!(
            redact_rejected_value("missing field `snapshot_id`"),
            "missing field `<redacted>`"
        );
        assert_eq!(
            redact_rejected_value(r#"path must be cannonic, cannot include "." or "..""#),
            "path must be cannonic, cannot include \"<redacted>\""
        );
        assert_eq!(
            redact_rejected_value("invalid length 0, expected one of `a`, `b`"),
            "invalid length 0, expected one of `<redacted>`"
        );
    }

    #[test]
    fn redact_keeps_what_serde_says_after_a_value_that_is_not_a_tag() {
        for (text, redacted) in [
            (
                "invalid type: boolean `true`, expected a string",
                "invalid type: boolean `<redacted>`, expected a string",
            ),
            (
                "invalid value: integer `99`, expected variant index 0 <= i < 4",
                "invalid value: integer `<redacted>`, expected variant index 0 <= i < 4",
            ),
            (
                "invalid type: integer `1` as i128, expected u8",
                "invalid type: integer `<redacted>` as i128, expected u8",
            ),
            (
                "invalid type: integer `1` as u128, expected u8",
                "invalid type: integer `<redacted>` as u128, expected u8",
            ),
            (
                "invalid type: character ```, expected u8",
                "invalid type: character `<redacted>`, expected u8",
            ),
            (
                "unknown variant `st\u{e1}tic\u{2713}`, expected `a` or `b`",
                "unknown variant `<redacted>`, expected `a` or `b`",
            ),
            (
                "invalid type: floating point `1.5`, expected u8",
                "invalid type: floating point `<redacted>`, expected u8",
            ),
            (
                "invalid type: character `x`, expected u8",
                "invalid type: character `<redacted>`, expected u8",
            ),
            // Anything else between the value and serde's text: to the end.
            (
                "unknown variant `static` SECRET, expected `a`",
                "unknown variant `<redacted>`",
            ),
        ] {
            assert_eq!(redact_rejected_value(text), redacted);
        }
    }

    /// The text rmp-serde gives for `state` read as the pickle state of an
    /// array handle, which must not decode.
    fn pickle_state_error(state: &impl serde::Serialize) -> String {
        undecodable(&rmp_serde::to_vec(state).expect("encode the state"))
    }

    /// The same for the msgpack `bytes`.
    fn undecodable(bytes: &[u8]) -> String {
        rmp_serde::from_slice::<(crate::store::ReopenSpec, String)>(bytes)
            .err()
            .expect("the state should not decode")
            .to_string()
    }

    /// #274: a string where the state rustytree writes has none, in the place
    /// of the variant name and of the session bytes. The first assertion of
    /// each case pins that serde does quote the value, so the case cannot pass
    /// for want of a leak.
    #[test]
    fn corrupt_pickle_state_shows_no_value_that_serde_quotes() {
        use std::collections::BTreeMap;

        const LEAD: &str = "rustytree: corrupt ZarrsArrayHandle pickle state. ";
        for secret in [
            "AKIAFAKEFAKEFAKE1234",
            "s3://bucket/key?X-Amz-Signature=deadbeef",
            "Zq9XkP2m`, expected `Lw8RtY5v",
            "static, expected Zq9XkP2m",
        ] {
            let as_variant = (BTreeMap::from([(secret, (Vec::<u8>::new(),))]), "/temp");
            let as_bytes = (BTreeMap::from([("IcechunkSession", (secret,))]), "/temp");
            for (raw, ending) in [
                (
                    pickle_state_error(&as_variant),
                    "Original error: unknown variant `<redacted>`, expected `IcechunkSession`",
                ),
                (
                    pickle_state_error(&as_bytes),
                    "Original error: invalid type: string \"<redacted>\", expected a sequence",
                ),
            ] {
                assert!(raw.contains(secret), "{raw}");
                let message = corrupt_pickle_state(&raw);
                assert!(message.starts_with(LEAD), "{message}");
                assert!(message.ends_with(ending), "{message}");
                for part in [secret, "Zq9XkP2m", "Lw8RtY5v", "deadbeef"] {
                    assert!(!message.contains(part), "{message}");
                }
            }
        }
    }

    #[test]
    fn corrupt_pickle_state_keeps_an_error_that_quotes_no_value() {
        // A state cut after the head of its map.
        let raw = undecodable(&[0x92, 0x81]);
        assert!(!raw.contains(['`', '"']), "{raw}");
        assert!(corrupt_pickle_state(&raw).ends_with(&format!("Original error: {raw}")));
    }

    #[test]
    fn redact_urls_drops_userinfo_and_query_and_keeps_the_rest() {
        for (text, want) in [
            // The texts of #314, as the libraries print them.
            (
                "Error performing GET http://user:pass@127.0.0.1:9000/bucket/p/zarr.json in 1.4ms \
                 - Server returned non-2xx status code: 403 Forbidden: <Error/>",
                "Error performing GET http://<redacted>@127.0.0.1:9000/bucket/p/zarr.json in 1.4ms \
                 - Server returned non-2xx status code: 403 Forbidden: <Error/>",
            ),
            (
                "no virtual chunk container can handle the chunk location \
                 (https://host/o.bin?X-Amz-Signature=deadbeef&X-Amz-Credential=AKIAFAKE), edit",
                "no virtual chunk container can handle the chunk location \
                 (https://host/o.bin?<redacted> edit",
            ),
            (
                "unsupported URL scheme `https://` in https://u:p@h/s.zarr?sig=deadbeef; rustytree",
                "unsupported URL scheme `https://` in https://<redacted>@h/s.zarr?<redacted> rustytree",
            ),
            // Each part alone, and at the end of the text.
            ("s3://key:secret@bucket", "s3://<redacted>@bucket"),
            ("s3://key:secret@bucket/a/b", "s3://<redacted>@bucket/a/b"),
            (
                "https://h/p?sv=2024&sig=dead%2Fbeef",
                "https://h/p?<redacted>",
            ),
            ("https://h?sig=deadbeef", "https://h?<redacted>"),
            // Redacted though it is no secret: the container of an `abfs` URL.
            (
                "abfs://container@account.dfs.core.windows.net/p",
                "abfs://<redacted>@account.dfs.core.windows.net/p",
            ),
            // Several `?`, a `#` and a URL inside the query string.
            (
                "https://h/p?a=1?b=2#f?c=3 after",
                "https://h/p?<redacted> after",
            ),
            (
                "https://h/p?next=https://u:p@h2/q?sig=1 after",
                "https://h/p?<redacted> after",
            ),
            (
                "https://h/p#frag?sig=deadbeef",
                "https://h/p#frag?<redacted>",
            ),
            // An IPv6 host, with and without a userinfo.
            (
                "http://user:pass@[::1]:9000/b/k",
                "http://<redacted>@[::1]:9000/b/k",
            ),
            (
                "http://[2001:db8::1]:9000/b/k?sig=1",
                "http://[2001:db8::1]:9000/b/k?<redacted>",
            ),
            // Several `@` in the authority: the host is what follows the last.
            ("http://a@b:c@host/p", "http://<redacted>@host/p"),
            // Percent-encoding stays as it is, in the userinfo too.
            (
                "http://us%40er:pa%3Ass@h/a%20b?x=%3F",
                "http://<redacted>@h/a%20b?<redacted>",
            ),
            // Several URLs, on several lines.
            (
                "first http://u:p@a/x?s=1\nsecond <Resource>http://b/y?s=2</Resource>\n\tthird s3://c/z",
                "first http://<redacted>@a/x?<redacted>\nsecond <Resource>http://b/y?<redacted>\n\tthird s3://c/z",
            ),
            // A `?` before the URL is not its query string.
            (
                "x?u=https://user:pass@host/k?sig=abc after",
                "x?u=https://<redacted>@host/k?<redacted> after",
            ),
            ("a?b://u:p@c", "a?b://<redacted>@c"),
            // No scheme before `://`, and one after the other.
            ("://u:p@h/p", "://<redacted>@h/p"),
            ("a://b://u:p@h", "a://<redacted>@h"),
            // Already redacted text does not change.
            (
                "http://<redacted>@h/p?<redacted>",
                "http://<redacted>@h/p?<redacted>",
            ),
        ] {
            assert_eq!(redact_urls(text), want, "{text}");
            assert_eq!(redact_urls(want), want, "a second pass of {text}");
        }
    }

    #[test]
    fn redact_urls_leaves_text_without_userinfo_or_query_as_it_is() {
        for text in [
            "",
            "://",
            "upstream failure",
            "not found: group /g not found in store s3://bucket/a/b: no object s3://bucket/a/b/zarr.json",
            // An `@` in the path, or after the URL, is not a userinfo.
            "s3://bucket/a@b/c",
            "http://host/#frag@x",
            "s3://bucket/key failed for user@example.com",
            // Not URLs: a `@`, a `?` or a `//` alone.
            "mail user@example.com about pass:word@host?",
            "is it a?b=c or //user:pass@host/p?q",
            "a?b://c",
            "file:/abs/path?x and C:\\dir\\file?x",
            // A fragment with no query string before it.
            "see https://icechunk.io/en/stable/virtual/#containers, edit",
            "Error performing GET http://127.0.0.1:9000/bucket/p/zarr.json in 1.4ms",
        ] {
            assert!(
                matches!(redact_urls(text), Cow::Borrowed(same) if same == text),
                "{text}"
            );
        }
    }

    /// A password with a `/` or a `#` in it that was not encoded: the URL
    /// does not parse, and the error that says so prints it (#314). All of it
    /// up to the last `@` before the query string goes, whatever the part
    /// before the `/` looks like, a port included.
    #[test]
    fn redact_urls_takes_a_password_with_a_slash_for_a_userinfo() {
        for (text, want) in [
            (
                "s3://AKIAFAKE:sec/ret+key@bucket/p/zarr.json",
                "s3://<redacted>@bucket/p/zarr.json",
            ),
            (
                "GET http://admin:123/pw@127.0.0.1:9/bucket/p in 1s",
                "GET http://<redacted>@127.0.0.1:9/bucket/p in 1s",
            ),
            ("http://u:a/b#c/d@e@host/p", "http://<redacted>@host/p"),
            ("http://u:p#q@h/p?x=1", "http://<redacted>@h/p?<redacted>"),
            ("http://u:p/q?r@h/p", "http://<redacted>/q?<redacted>"),
            ("http://[::1]:pw/x@h/p", "http://<redacted>@h/p"),
            // A URL inside the userinfo is not looked at again.
            ("a://u:p/http://x:y@z/q@h", "a://<redacted>@h"),
            // The cost: a path with an `@` after a host with a port.
            ("http://host:9000/bucket/a@b/c", "http://<redacted>@b/c"),
            // What is left when the URL is cut at the `/`: no `@`, and a
            // port that is not one.
            (
                "Unable parse source url. Url: s3://KEY:sec, Error: invalid port number",
                "Unable parse source url. Url: s3://<redacted> Error: invalid port number",
            ),
            ("s3://KEY:SEC", "s3://<redacted>"),
            ("s3://KEY:SEC/p", "s3://<redacted>/p"),
            ("http://h:123456/p", "http://<redacted>/p"),
            ("http://[::1]:x/p", "http://<redacted>/p"),
        ] {
            assert_eq!(redact_urls(text), want, "{text}");
            assert_eq!(redact_urls(want), want, "a second pass of {text}");
        }
        // A port, an empty one, an IPv6 host, and no `:` at all: left alone.
        for text in [
            "http://host:9000/bucket/a/c",
            "in store s3://bucket: no object s3://bucket/zarr.json",
            "http://host:/p",
            "http://[2001:db8::1]/p",
            "http://[2001:db8::1]:65535/p",
            "http://[::bad",
            "s3://bucket/a@b/c",
            "s3://bucket/a:b@c",
        ] {
            assert!(matches!(redact_urls(text), Cow::Borrowed(_)), "{text}");
        }
    }

    #[test]
    fn redact_secrets_replaces_every_occurrence_and_skips_empty_strings() {
        assert_eq!(
            redact_secrets(
                "key AKIA1 and AKIA1, token T0K",
                &["AKIA1".to_string(), String::new(), "T0K".to_string()]
            ),
            "key <redacted> and <redacted>, token <redacted>"
        );
        assert_eq!(
            redact_secrets("nothing here", &["AKIA1".to_string()]),
            "nothing here"
        );
    }

    /// One secret inside another, in any order of the list: nothing of the
    /// long one is left.
    #[test]
    fn redact_secrets_replaces_the_longest_first() {
        let text = "id minio secret minio123 token xminio123x";
        for secrets in [
            ["minio", "minio123", "xminio123x"],
            ["xminio123x", "minio123", "minio"],
            ["minio123", "xminio123x", "minio"],
        ] {
            let secrets = secrets.map(str::to_string);
            assert_eq!(
                redact_secrets(text, &secrets),
                "id <redacted> secret <redacted> token <redacted>"
            );
        }
    }

    /// A userinfo and a query string hold any character but whitespace:
    /// nothing of either is left, whatever it is.
    #[test]
    fn redact_urls_leaves_nothing_of_a_hostile_secret() {
        const MARK: &str = "Zq9XkP2m";
        let long = MARK.repeat(100_000);
        for filler in [
            "",
            ":",
            "@",
            "@@",
            "?",
            "#",
            "&",
            "=",
            "%40",
            "://",
            "`",
            "\"",
            "'",
            "<",
            ">",
            ")",
            ",",
            ";",
            "\\",
            "\u{e9}",
            "\u{65e5}",
            "\0",
            "<redacted>",
            "?<redacted>",
            &long,
        ] {
            let secret = format!("{MARK}{filler}{MARK}");
            let text = format!("GET https://host/path?sig={secret} failed");
            let query = redact_urls(&text);
            assert_eq!(
                query, "GET https://host/path?<redacted> failed",
                "{filler:?}"
            );
            // A `/`, `?` or `#` ends the authority, so a userinfo holds none.
            if !filler.contains(['/', '?', '#']) {
                let text = format!("GET https://{secret}@host/path failed");
                let userinfo = redact_urls(&text);
                assert_eq!(
                    userinfo, "GET https://<redacted>@host/path failed",
                    "{filler:?}"
                );
            }
        }
    }

    /// The limits the function documents, pinned: a URL ends at whitespace,
    /// and a userinfo that holds no `:` at the first `/` or `#`.
    #[test]
    fn redact_urls_takes_a_url_to_end_at_whitespace() {
        assert_eq!(
            redact_urls("https://h/p?sig=a b"),
            "https://h/p?<redacted> b"
        );
        // What follows the space is not part of the URL: it is shown.
        assert_eq!(redact_urls("https://u:p q@h/p"), "https://<redacted> q@h/p");
        // A userinfo without a `:` ends at the first `/` or `#`.
        assert_eq!(redact_urls("https://tok/en@h/p"), "https://tok/en@h/p");
        // Every whitespace character ends it, not only the ASCII space.
        for space in ['\t', '\n', '\r', '\u{a0}', '\u{2028}', '\u{3000}'] {
            let text = format!("https://h/p?sig=dead{space}https://u:p@h2/q?sig=beef{space}end");
            let want = format!(
                "https://h/p?<redacted>{space}https://<redacted>@h2/q?<redacted>{space}end"
            );
            assert_eq!(redact_urls(&text), want, "{space:?}");
        }
    }

    /// One pass over the text: a long one with many separators and no
    /// whitespace is not rescanned for each.
    #[test]
    fn redact_urls_is_linear_in_a_long_text() {
        let text = "://a@b?c".repeat(1_000_000);
        let started = std::time::Instant::now();
        assert_eq!(redact_urls(&text), "://<redacted>@b?<redacted>");
        // Many authorities and no query string: with a userinfo, with a
        // port, and with a password cut at its `/`.
        assert_eq!(
            redact_urls(&"://a@b".repeat(200_000)),
            "://<redacted>@b".repeat(200_000)
        );
        let ports = "://a:1/".repeat(200_000);
        assert!(matches!(redact_urls(&ports), Cow::Borrowed(_)));
        let cut = format!("{}@h", "://a:b/".repeat(200_000));
        assert_eq!(redact_urls(&cut), "://<redacted>@h");
        let many = "http://u:p@h/k?s=1 ".repeat(200_000);
        assert_eq!(
            redact_urls(&many),
            "http://<redacted>@h/k?<redacted> ".repeat(200_000)
        );
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "{:?}",
            started.elapsed()
        );
    }

    const ANSWER_LEAD: &str = "Generic S3 error: Error performing GET http://h/b/k in 1ms - \
                        Server returned non-2xx status code: 403 Forbidden: ";

    #[test]
    fn redact_message_keeps_the_six_fields_of_an_answer_and_counts_the_rest() {
        let answer = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<Error>\
             <Code>SignatureDoesNotMatch</Code><Message>The request signature we calculated \
             does not match.</Message><AWSAccessKeyId>AKIAFAKE</AWSAccessKeyId>\
             <StringToSign>AWS4-HMAC-SHA256\n20261227T000000Z</StringToSign>\
             <SignatureProvided>deadbeef</SignatureProvided>\
             <StringToSignBytes>41 57 53</StringToSignBytes>\
             <CanonicalRequest>GET\n/b/k\n\nx-amz-security-token:Zq9XkP2m\n</CanonicalRequest>\
             <CanonicalRequestBytes>5a 71 39</CanonicalRequestBytes><Token-0>Zq9XkP2m</Token-0>\
             <Unknown/><RequestId>0123ABC</RequestId><HostId>aG9zdA==</HostId>\
             <Endpoint>b.s3.eu-west-1.amazonaws.com</Endpoint><Region>eu-west-1</Region>\
             </Error>\n";
        assert_eq!(
            redact_message(&format!("{ANSWER_LEAD}{answer}")),
            format!(
                "{ANSWER_LEAD}<Error><Code>SignatureDoesNotMatch</Code><Message>The request signature \
                 we calculated does not match.</Message><RequestId>0123ABC</RequestId>\
                 <HostId>aG9zdA==</HostId><Endpoint>b.s3.eu-west-1.amazonaws.com</Endpoint>\
                 <Region>eu-west-1</Region></Error> (8 more not shown)"
            )
        );
        // Nothing left out, an element without content, the other lead.
        assert_eq!(
            redact_message(
                "Server returned error response: <Error><Code>SlowDown</Code><Message/></Error>"
            ),
            "Server returned error response: <Error><Code>SlowDown</Code><Message></Message></Error>"
        );
    }

    /// Whatever is not, to the letter, a flat `Error` document is not shown
    /// at all: nothing is repaired or searched.
    #[test]
    fn redact_message_drops_an_answer_of_any_other_shape() {
        for answer in [
            // Not XML.
            "Zq9XkP2m",
            "<html><body><h1>403</h1>key Zq9XkP2m</body></html>",
            "{\"error\": \"denied\", \"key\": \"Zq9XkP2m\"}",
            "Access denied for Zq9XkP2m\n<Error><Code>AccessDenied</Code></Error>",
            // Cut short, or with something after it.
            "<Error><Code>AccessDenied</Code><Message>Zq9XkP2m",
            "<Error><Code>AccessDenied</Code><Message>Zq9XkP2m</Message>",
            "<Error><Code>AccessDenied</Code></Error>Zq9XkP2m",
            "<Error><Code>AccessDenied</Code>Zq9XkP2m</Error>",
            "<?xml version=\"1.0\"<Error><Code>Zq9XkP2m</Code></Error>",
            // Another root, attributes, a known name in another case.
            "<ErrorResponse><Error><Code>Zq9XkP2m</Code></Error></ErrorResponse>",
            "<Error xmlns=\"Zq9XkP2m\"><Code>AccessDenied</Code></Error>",
            "<Error><Code a=\"Zq9XkP2m\">AccessDenied</Code></Error>",
            "<error><Code>Zq9XkP2m</Code></error>",
            // Nested, CDATA, a comment, an instruction, a wrong closing tag.
            "<Error><Message><b>Zq9XkP2m</b></Message></Error>",
            "<Error><Other><Message>Zq9XkP2m</Message></Other></Error>",
            "<Error><Message><![CDATA[Zq9XkP2m]]></Message></Error>",
            "<Error><!-- Zq9XkP2m --><Code>AccessDenied</Code></Error>",
            "<Error><?pi Zq9XkP2m?><Code>AccessDenied</Code></Error>",
            "<Error><Message>Zq9XkP2m</Code></Error>",
            "<Error><Message>Zq9XkP2m</Message ></Error>",
            "<Error><>Zq9XkP2m</></Error>",
            "<Error><Code>AccessDenied</Code></Error></Error>",
        ] {
            assert_eq!(
                redact_message(&format!("{ANSWER_LEAD}{answer}")),
                format!("{ANSWER_LEAD}{ANSWER_NOT_SHOWN}"),
                "{answer}"
            );
        }
        // In a document of the right shape, a value shows only in a known
        // field: not in another element, a name, or a name in another case.
        for answer in [
            "<Error><Code>AccessDenied</Code><Zq9XkP2m>x</Zq9XkP2m></Error>",
            "<Error><Code>AccessDenied</Code><message>Zq9XkP2m</message></Error>",
            "<Error><Code>AccessDenied</Code><Message2>Zq9XkP2m</Message2></Error>",
            "<Error><Code>AccessDenied</Code><Zq9XkP2m/></Error>",
        ] {
            assert_eq!(
                redact_message(&format!("{ANSWER_LEAD}{answer}")),
                format!("{ANSWER_LEAD}<Error><Code>AccessDenied</Code></Error> (1 more not shown)"),
                "{answer}"
            );
        }
        // The first lead decides: a second one is part of the answer.
        let twice = format!("{ANSWER_LEAD}<Error><Message>{ANSWER_LEAD}shown</Message></Error>");
        assert_eq!(redact_message(&twice), twice);
        let nested = format!("{ANSWER_LEAD}x Server returned error response: Zq9XkP2m");
        assert_eq!(
            redact_message(&nested),
            format!("{ANSWER_LEAD}{ANSWER_NOT_SHOWN}")
        );
        // A lead without the status that follows it in `object_store`'s text.
        assert_eq!(
            redact_message("Server returned non-2xx status code: Zq9XkP2m"),
            format!("Server returned non-2xx status code: {ANSWER_NOT_SHOWN}")
        );
    }

    #[test]
    fn redact_message_leaves_a_text_without_an_answer_as_it_is() {
        for text in [
            "",
            "upstream failure",
            "<Error><Code>AccessDenied</Code><Secret>x</Secret></Error>",
            "Generic S3 error: Error performing GET http://h/b/k in 1ms - HTTP error: timeout",
            "Server returned non-2xx status code: 304 Not Modified: ",
            "Server returned non-2xx status code: 500 Internal Server Error: \n",
            "Server returned error response: ",
        ] {
            assert_eq!(redact_message(text), text);
        }
    }

    /// The two steps of a message: the answer is cut down first, then the
    /// URLs of what is left are redacted, those in a `Message` too.
    #[test]
    fn redact_message_cuts_the_answer_then_redacts_the_urls() {
        let text = "Error performing GET http://user:pass@h/b/k in 1ms - Server returned non-2xx \
                    status code: 403 Forbidden: <Error><Message>no access to \
                    https://h/b/k?X-Amz-Signature=deadbeef</Message><Resource>https://u:p@h/k\
                    </Resource></Error>";
        assert_eq!(
            redact_message(text),
            "Error performing GET http://<redacted>@h/b/k in 1ms - Server returned non-2xx \
             status code: 403 Forbidden: <Error><Message>no access to https://h/b/k?<redacted>\
             </Message></Error> (1 more not shown)"
        );
    }

    /// The store runs it, and the error runs it again where it becomes a
    /// Python exception: the second pass must find the first one's output
    /// in order, the count of what was left out included.
    #[test]
    fn redact_message_changes_nothing_on_a_second_pass() {
        for answer in [
            "<Error><Code>AccessDenied</Code></Error>",
            "<Error><Code>AccessDenied</Code><Secret>x</Secret><Other/></Error>",
            "<Error><Message>see https://u:p@h/k?sig=1 now</Message><Token-0>x</Token-0></Error>",
            "<html>403</html>",
            "<Error><Code>AccessDenied</Code></Error> (x more not shown)",
        ] {
            let once = redact_message(&format!("{ANSWER_LEAD}{answer}"));
            assert_eq!(redact_message(&once), once, "{answer}");
        }
        // After the store took its keys out of the fields, too.
        let keyless = format!(
            "{ANSWER_LEAD}<Error><Code><redacted></Code><Message><redacted>, <redacted> \
             and <redacted></Message></Error>"
        );
        assert_eq!(redact_message(&keyless), keyless);
        // `<redacted>` is the only `<` a text may hold.
        assert_eq!(
            redact_message(&format!(
                "{ANSWER_LEAD}<Error><Message><redacted <b>Zq9XkP2m</b></Message></Error>"
            )),
            format!("{ANSWER_LEAD}{ANSWER_NOT_SHOWN}")
        );
        // A count is carried, and only a number is one.
        assert_eq!(
            redact_message(&format!(
                "{ANSWER_LEAD}<Error><Code>A</Code><B>x</B></Error> (2 more not shown)"
            )),
            format!("{ANSWER_LEAD}<Error><Code>A</Code></Error> (3 more not shown)")
        );
        // The largest count a server can write does not overflow.
        assert_eq!(
            redact_message(&format!(
                "{ANSWER_LEAD}<Error><Code>A</Code><B>x</B></Error> ({} more not shown)",
                usize::MAX
            )),
            format!(
                "{ANSWER_LEAD}<Error><Code>A</Code></Error> ({} more not shown)",
                usize::MAX
            )
        );
        assert_eq!(
            redact_message(&format!(
                "{ANSWER_LEAD}<Error><Code>A</Code></Error> (Zq9XkP2m more not shown)"
            )),
            format!("{ANSWER_LEAD}{ANSWER_NOT_SHOWN}")
        );
    }

    /// A session on a store icechunk reads with `object_store`: icechunk's
    /// context follows the answer, and goes with it.
    #[test]
    fn redact_message_reads_an_answer_that_icechunk_context_follows() {
        let context =
            "\n\ncontext:\n   0: icechunk::storage::get_object\n           with key=\"k\"\n";
        assert_eq!(
            redact_message(&format!(
                "object store error {ANSWER_LEAD}<Error><Code>AccessDenied</Code>\
                 <Details>Zq9XkP2m</Details></Error>{context}"
            )),
            format!(
                "object store error {ANSWER_LEAD}<Error><Code>AccessDenied</Code></Error> \
                 (1 more not shown)"
            )
        );
        // Context inside the answer cuts it short: it is not shown.
        assert_eq!(
            redact_message(&format!(
                "{ANSWER_LEAD}<Error><Code>AccessDenied</Code>{context}<Message>Zq9XkP2m</Message>\
                 </Error>"
            )),
            format!("{ANSWER_LEAD}{ANSWER_NOT_SHOWN}")
        );
        // Without an answer, icechunk's context stays as it was.
        let plain = format!("object store error service error{context}");
        assert_eq!(redact_message(&plain), plain);
    }
}
