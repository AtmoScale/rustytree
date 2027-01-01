//! Parser for the `path` argument to `open_datatree`.
//!
//! Maps a string into a `StoreSpec` describing where to read from:
//! local-filesystem paths (`file://...` or bare), S3 URLs (`s3://...`),
//! Google Cloud Storage URLs (`gs://...`, `gcs://...`) and web URLs
//! (`https://...`, `http://...`). Azure is not supported yet.

use std::path::PathBuf;

use crate::error::{Result, RustytreeError};

/// Where to read a Zarr v3 store from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum StoreSpec {
    /// Local filesystem (icechunk vs vanilla auto-detected at the path).
    Local(PathBuf),
    /// S3 bucket + prefix: a vanilla Zarr v3 store, or an icechunk
    /// repository when a version of one is asked for.
    S3 {
        /// S3 bucket name.
        bucket: String,
        /// Object-key prefix (no leading slash, no trailing slash).
        prefix: String,
    },
    /// Google Cloud Storage bucket + prefix (vanilla Zarr v3 only).
    Gcs {
        /// Bucket name.
        bucket: String,
        /// Object-key prefix (no leading slash, no trailing slash).
        prefix: String,
    },
    /// A store served by a web server (vanilla Zarr v3 only).
    Http {
        /// The URL of the store's root, without its query string and
        /// without a trailing slash.
        url: String,
        /// The query string, without its `?`. It is sent with every request,
        /// so a signature in it (an Azure SAS) applies to each.
        query: Option<String>,
    },
}

impl StoreSpec {
    /// The URL of a remote store as the user would write it, without a query
    /// string, for messages. `None` for a local path.
    pub(crate) fn remote_url(&self) -> Option<String> {
        let (scheme, bucket, prefix) = match self {
            StoreSpec::Local(_) => return None,
            StoreSpec::Http { url, .. } => return Some(url.clone()),
            StoreSpec::S3 { bucket, prefix } => ("s3", bucket, prefix),
            StoreSpec::Gcs { bucket, prefix } => ("gs", bucket, prefix),
        };
        Some(bucket_url(scheme, bucket, prefix))
    }
}

/// `scheme://bucket/prefix`, or `scheme://bucket` for a store at the root of
/// its bucket.
pub(crate) fn bucket_url(scheme: &str, bucket: &str, prefix: &str) -> String {
    if prefix.is_empty() {
        format!("{scheme}://{bucket}")
    } else {
        format!("{scheme}://{bucket}/{prefix}")
    }
}

/// Parse the `path` argument into a `StoreSpec`.
///
/// Supported inputs:
/// - bare paths: `/abs/path`, `relative/path`
/// - `file://` URLs: `file:///abs/path`, and on Windows `file:///C:/path`
/// - `s3://` URLs: `s3://bucket`, `s3://bucket/prefix/store.zarr`
/// - `gs://` URLs, with `gcs://` as another spelling (fsspec has both)
/// - `https://` and `http://` URLs of the store's root
///
/// Other schemes are rejected with a clear error message.
pub(crate) fn parse_store_spec(input: &str) -> Result<StoreSpec> {
    let Some((scheme, rest)) = input.split_once("://") else {
        return Ok(StoreSpec::Local(PathBuf::from(input)));
    };
    match scheme {
        "file" => Ok(StoreSpec::Local(PathBuf::from(file_url_path(
            rest,
            cfg!(windows),
        )))),
        "s3" => {
            let (bucket, prefix) = bucket_and_prefix(scheme, rest, input)?;
            Ok(StoreSpec::S3 { bucket, prefix })
        }
        "gs" | "gcs" => {
            let (bucket, prefix) = bucket_and_prefix(scheme, rest, input)?;
            Ok(StoreSpec::Gcs { bucket, prefix })
        }
        "http" | "https" => parse_http(scheme, rest),
        _ => Err(RustytreeError::InvalidInput(format!(
            "unsupported URL scheme `{scheme}://` in {input}; rustytree supports `file://`, \
             `s3://`, `gs://`, `https://` and `http://`"
        ))),
    }
}

/// The path of a `file://` URL, from what follows the scheme. The slash before
/// a Windows drive (`/C:/path`) belongs to the URL, not to the path.
fn file_url_path(rest: &str, windows: bool) -> &str {
    match rest.strip_prefix('/') {
        Some(path)
            if windows
                && matches!(path.as_bytes(), [drive, b':', ..] if drive.is_ascii_alphabetic()) =>
        {
            path
        }
        _ => rest,
    }
}

/// The bucket and the prefix of `bucket/prefix`, what follows the scheme in
/// `input`.
fn bucket_and_prefix(scheme: &str, rest: &str, input: &str) -> Result<(String, String)> {
    let (bucket, prefix) = rest.split_once('/').unwrap_or((rest, ""));
    if bucket.is_empty() {
        return Err(RustytreeError::InvalidInput(format!(
            "{scheme} URL is missing a bucket name: {input}"
        )));
    }
    Ok((bucket.to_string(), prefix.trim_matches('/').to_string()))
}

/// The store at `scheme://rest`, on a web server.
///
/// A user name or password in the URL is refused, since the requests would go
/// out without it, and so is a fragment, which no server is ever sent: a `#`
/// in a name is written `%23`. Neither message repeats the URL.
fn parse_http(scheme: &str, rest: &str) -> Result<StoreSpec> {
    let invalid = |message: &str| {
        Err(RustytreeError::InvalidInput(format!(
            "cannot open this {scheme}:// URL: {message}"
        )))
    };
    if rest.contains('#') {
        return invalid("it has a fragment (`#`); write a `#` in a name as `%23`");
    }
    let (path, query) = match rest.split_once('?') {
        Some((path, query)) => (path, Some(query.to_string())),
        None => (rest, None),
    };
    let host = path.split('/').next().unwrap_or_default();
    if host.is_empty() {
        return invalid("it has no host");
    }
    if host.contains('@') {
        return invalid("a user name or password in the URL is not supported");
    }
    Ok(StoreSpec::Http {
        url: format!("{scheme}://{}", path.trim_end_matches('/')),
        query: query.filter(|query| !query.is_empty()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unwrap_local(spec: StoreSpec) -> PathBuf {
        match spec {
            StoreSpec::Local(p) => p,
            spec => panic!("expected Local, got {spec:?}"),
        }
    }

    fn unwrap_s3(spec: StoreSpec) -> (String, String) {
        match spec {
            StoreSpec::S3 { bucket, prefix } => (bucket, prefix),
            spec => panic!("expected S3, got {spec:?}"),
        }
    }

    #[test]
    fn bare_path_is_local() {
        let spec = parse_store_spec("/data/store.zarr").expect("parse ok");
        assert_eq!(unwrap_local(spec), PathBuf::from("/data/store.zarr"));
    }

    #[test]
    fn relative_path_is_local() {
        let spec = parse_store_spec("relative/store").expect("parse ok");
        assert_eq!(unwrap_local(spec), PathBuf::from("relative/store"));
    }

    #[test]
    fn file_url_is_local() {
        let spec = parse_store_spec("file:///data/store.zarr").expect("parse ok");
        assert_eq!(unwrap_local(spec), PathBuf::from("/data/store.zarr"));
    }

    #[test]
    fn file_url_of_a_windows_drive() {
        for (rest, path) in [("/C:/data/s.zarr", "C:/data/s.zarr"), ("/d:/", "d:/")] {
            assert_eq!(file_url_path(rest, true), path);
            assert_eq!(file_url_path(rest, false), rest);
        }
        for rest in ["/data/s.zarr", "C:/data/s.zarr", "/", "", "/é:/x"] {
            assert_eq!(file_url_path(rest, true), rest);
        }
    }

    #[test]
    fn s3_url_with_prefix() {
        let spec = parse_store_spec("s3://my-bucket/path/to/store.zarr").expect("parse ok");
        let (bucket, prefix) = unwrap_s3(spec);
        assert_eq!(bucket, "my-bucket");
        assert_eq!(prefix, "path/to/store.zarr");
    }

    #[test]
    fn s3_url_no_prefix() {
        let spec = parse_store_spec("s3://my-bucket").expect("parse ok");
        let (bucket, prefix) = unwrap_s3(spec);
        assert_eq!(bucket, "my-bucket");
        assert_eq!(prefix, "");
    }

    #[test]
    fn s3_url_trailing_slash_normalised() {
        let spec = parse_store_spec("s3://my-bucket/").expect("parse ok");
        let (bucket, prefix) = unwrap_s3(spec);
        assert_eq!(bucket, "my-bucket");
        assert_eq!(prefix, "");
    }

    #[test]
    fn s3_url_with_leading_and_trailing_slashes_in_prefix() {
        let spec = parse_store_spec("s3://b//p/").expect("parse ok");
        let (bucket, prefix) = unwrap_s3(spec);
        assert_eq!(bucket, "b");
        assert_eq!(prefix, "p");
    }

    #[test]
    fn s3_url_without_bucket_rejected() {
        let err = parse_store_spec("s3:///orphan-prefix").expect_err("missing bucket");
        assert!(
            matches!(err, RustytreeError::InvalidInput(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn gs_and_gcs_urls_are_google_cloud_storage() {
        for (input, prefix, url) in [
            (
                "gs://b/path/store.zarr/",
                "path/store.zarr",
                "gs://b/path/store.zarr",
            ),
            (
                "gcs://b/path/store.zarr",
                "path/store.zarr",
                "gs://b/path/store.zarr",
            ),
            ("gs://b", "", "gs://b"),
        ] {
            let spec = parse_store_spec(input).expect("parse ok");
            assert_eq!(spec.remote_url().as_deref(), Some(url));
            let expected = StoreSpec::Gcs {
                bucket: "b".to_string(),
                prefix: prefix.to_string(),
            };
            assert_eq!(spec, expected, "{input}");
        }
        assert!(parse_store_spec("gs:///orphan-prefix").is_err());
    }

    #[test]
    fn web_urls_keep_their_path_and_their_query_apart() {
        for (input, url, query) in [
            ("https://h/a/s.zarr", "https://h/a/s.zarr", None),
            ("https://h/a/s.zarr/", "https://h/a/s.zarr", None),
            ("http://h:8000", "http://h:8000", None),
            ("http://h:8000/", "http://h:8000", None),
            (
                "https://h/s.zarr/?sig=a/b",
                "https://h/s.zarr",
                Some("sig=a/b"),
            ),
            ("https://h/s.zarr?", "https://h/s.zarr", None),
            ("https://h/a@b", "https://h/a@b", None),
        ] {
            let spec = parse_store_spec(input).expect("parse ok");
            let expected = StoreSpec::Http {
                url: url.to_string(),
                query: query.map(str::to_string),
            };
            assert_eq!(spec, expected, "{input}");
        }
    }

    #[test]
    fn web_urls_with_a_userinfo_a_fragment_or_no_host_are_refused() {
        for input in [
            "https://user:hunter2@h/s.zarr",
            "https://h/s.zarr?sig=hunter2#x",
            "https:///s.zarr?sig=hunter2",
        ] {
            let message = parse_store_spec(input).expect_err("refused").to_string();
            assert!(!message.contains("hunter2"), "{message}");
        }
    }

    #[test]
    fn unsupported_scheme_rejected() {
        let err = parse_store_spec("az://container/store.zarr").expect_err("az not supported yet");
        let msg = err.to_string();
        assert!(msg.contains("`az://`"), "{msg}");
        assert!(msg.contains("supports"), "{msg}");
    }
}
