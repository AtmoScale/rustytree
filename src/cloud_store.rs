//! Plain Zarr v3 stores on Google Cloud Storage (`gs://`) and on web servers
//! (`https://`, `http://`).
//!
//! Both are the store `crate::store` builds for S3 ([`remote_store`]) over
//! another `object_store` client, so the walk and the reads send the same
//! requests. They differ in how they are signed, and a web server cannot list
//! its files: a store on one opens through consolidated metadata alone.

use std::collections::HashMap;
use std::sync::Arc;

use zarrs_object_store::object_store::{
    self, ClientConfigKey, ClientOptions, RetryConfig, StaticCredentialProvider,
    gcp::{GcpCredential, GoogleCloudStorageBuilder, GoogleConfigKey},
    http::HttpBuilder,
};
use zarrs_storage::AsyncReadableListableStorage;

use crate::error::{Result, RustytreeError, redact_secrets};
use crate::icechunk_store::bool_option;
use crate::redacted_store::redacting;
use crate::store::{remote_store, store_prefix};
use crate::url::{StoreSpec, bucket_url};

/// What the "not found" error of a `gs://` open adds when the group it
/// starts at is missing: an icechunk repository has no `zarr.json` objects.
pub(crate) const ICECHUNK_SESSION_HINT: &str =
    ". If this is an icechunk repository, open it with icechunk and pass `session.store`";

/// The refusal of `branch`, `tag` or `snapshot_id` with a URL that rustytree
/// reads only as a plain store.
pub(crate) fn version_refused(spec: &StoreSpec) -> RustytreeError {
    RustytreeError::InvalidInput(format!(
        "`branch`, `tag` and `snapshot_id` open an icechunk repository, which rustytree does not \
         do from a URL like {}: open the repository with icechunk and pass `session.store`",
        spec.remote_url().unwrap_or_default()
    ))
}

/// The configuration keys of `object_store` that hold or name credentials.
/// `SkipSignature` is one of them: with credentials in `storage_options`, the
/// environment must not turn signing off.
const GCS_CREDENTIALS: [GoogleConfigKey; 5] = [
    GoogleConfigKey::ServiceAccount,
    GoogleConfigKey::ServiceAccountKey,
    GoogleConfigKey::ApplicationCredentials,
    GoogleConfigKey::BearerToken,
    GoogleConfigKey::SkipSignature,
];

/// Build a vanilla Zarr v3 store rooted at a Google Cloud Storage bucket +
/// prefix. `prefix` is literal, as on S3 (`store::build_vanilla_s3`).
///
/// `options` takes the keys of [`gcs_option`]; unknown ones are refused.
/// The credentials are those of `options` when it has any, then those the
/// environment names (the `GOOGLE_*` variables `object_store` reads), then
/// the application default credentials: gcloud's file, or the metadata
/// server on a Google Cloud machine. `anon` uses none and looks for none.
pub(crate) fn build_gcs(
    bucket: &str,
    prefix: &str,
    options: &HashMap<String, String>,
) -> Result<AsyncReadableListableStorage> {
    let url = bucket_url("gs", bucket, prefix);
    let prefix = store_prefix(&url, prefix)?;
    let settings = options
        .iter()
        .map(|(key, value)| gcs_option(key, value))
        .collect::<Result<Vec<_>>>()?;
    let given: Vec<GoogleConfigKey> = settings
        .iter()
        .map(|(key, _)| *key)
        .filter(|key| GCS_CREDENTIALS.contains(key) && *key != GoogleConfigKey::SkipSignature)
        .collect();
    if given.len() > 1 {
        return Err(RustytreeError::InvalidInput(
            "give at most one of `service_account`, `service_account_key`, \
             `application_credentials` and `bearer_token` in `storage_options`"
                .to_string(),
        ));
    }

    let skips = |builder: &GoogleCloudStorageBuilder| {
        builder
            .get_config_value(&GoogleConfigKey::SkipSignature)
            .is_some_and(|value| bool_option("skip_signature", &value).unwrap_or(false))
    };
    let anonymous = settings
        .iter()
        .any(|(key, value)| *key == GoogleConfigKey::SkipSignature && value == "true");
    let mut builder = if anonymous || !given.is_empty() {
        gcs_environment_without_credentials()
    } else {
        GoogleCloudStorageBuilder::from_env()
    };
    // `object_store` allows a plain `http://` endpoint on Google Cloud by
    // default. Here it takes `allow_http`, as on S3, so that no token goes
    // out unencrypted unasked.
    if std::env::var_os("GOOGLE_ALLOW_HTTP").is_none() {
        builder = builder.with_config(GoogleConfigKey::Client(ClientConfigKey::AllowHttp), "false");
    }
    for (key, value) in settings {
        builder = builder.with_config(key, value);
    }
    for (key, option) in [
        (GoogleConfigKey::ServiceAccount, "service_account"),
        (
            GoogleConfigKey::ApplicationCredentials,
            "application_credentials",
        ),
    ] {
        // The error for a file that is not there names it: the key itself,
        // when its JSON was given for a path.
        let path = builder.get_config_value(&key).unwrap_or_default();
        if path.contains(['{', '\n']) {
            return Err(RustytreeError::InvalidInput(format!(
                "`{option}` (or its environment variable) takes the path of a file, not its \
                 text; `service_account_key` takes the text of a key"
            )));
        }
    }
    if skips(&builder) {
        // A credential that is never sent, so that `object_store` does not
        // look for gcloud's file, which it may not understand.
        builder =
            builder.with_credentials(Arc::new(StaticCredentialProvider::new(GcpCredential {
                bearer: String::new(),
            })));
    }
    let secrets = [
        GoogleConfigKey::ServiceAccountKey,
        GoogleConfigKey::BearerToken,
    ]
    .iter()
    .filter_map(|key| builder.get_config_value(key))
    .collect();
    builder = builder.with_bucket_name(bucket);
    if given.is_empty() && !skips(&builder) {
        // With no credentials anywhere `object_store` asks the metadata
        // server, which is there only on a Google Cloud machine, and with its
        // default retries that can take over a minute to fail elsewhere. So the
        // credentials come from a client that gives up sooner.
        let retry = RetryConfig {
            max_retries: 3,
            ..RetryConfig::default()
        };
        let store = builder.clone().with_retry(retry).build();
        let store = store.map_err(|err| gcs_build_error(&url, &err))?;
        builder = builder.with_credentials(Arc::clone(store.credentials()));
    }
    let store = builder.build().map_err(|err| gcs_build_error(&url, &err))?;
    let store = remote_store(Arc::new(store), prefix, "GCS", true);
    Ok(redacting(store, secrets))
}

/// `err`, of a `gs://` open, with a hint when no access token could be had:
/// most often a public bucket was opened without `anon`. The hint stands
/// first, since what follows a server's answer is not shown.
pub(crate) fn hint_at_anon(err: RustytreeError) -> RustytreeError {
    let message = err.to_string();
    if !message.contains("Error performing token request") {
        return err;
    }
    RustytreeError::Other(format!(
        "could not get a Google access token (for a public bucket, pass \
         `storage_options={{\"anon\": True}}`): {message}"
    ))
}

/// The `GOOGLE_*` settings of the environment, as
/// `GoogleCloudStorageBuilder::from_env` takes them, but for the credentials:
/// those of `storage_options` stand alone, where `object_store` would mix the
/// two (a token of the environment wins over a key file of the options).
fn gcs_environment_without_credentials() -> GoogleCloudStorageBuilder {
    std::env::vars_os()
        .filter_map(|(name, value)| {
            let (name, value) = (name.into_string().ok()?, value.into_string().ok()?);
            let key = name.starts_with("GOOGLE_").then_some(name)?;
            let key: GoogleConfigKey = key.to_ascii_lowercase().parse().ok()?;
            (!GCS_CREDENTIALS.contains(&key)).then_some((key, value))
        })
        .fold(GoogleCloudStorageBuilder::new(), |builder, (key, value)| {
            builder.with_config(key, value)
        })
}

/// One key of `storage_options` of a `gs://` URL, as `object_store` has it.
/// No message quotes a value.
fn gcs_option(key: &str, value: &str) -> Result<(GoogleConfigKey, String)> {
    let boolean = || bool_option(key, value).map(|value| value.to_string());
    let setting = match key {
        "endpoint" => (GoogleConfigKey::BaseUrl, value.to_string()),
        "service_account" => (GoogleConfigKey::ServiceAccount, value.to_string()),
        "service_account_key" => (GoogleConfigKey::ServiceAccountKey, value.to_string()),
        "application_credentials" => (GoogleConfigKey::ApplicationCredentials, value.to_string()),
        "bearer_token" => (GoogleConfigKey::BearerToken, value.to_string()),
        "allow_http" => (
            GoogleConfigKey::Client(ClientConfigKey::AllowHttp),
            boolean()?,
        ),
        "skip_signature" | "anon" => (GoogleConfigKey::SkipSignature, boolean()?),
        // gcsfs's spelling of an anonymous open, its most common option.
        "token" if value == "anon" => (GoogleConfigKey::SkipSignature, "true".to_string()),
        "token" => {
            return Err(RustytreeError::InvalidInput(
                "the gs storage option `token` takes only \"anon\"; for credentials use \
                 `service_account`, `service_account_key`, `application_credentials` or \
                 `bearer_token`"
                    .to_string(),
            ));
        }
        other => {
            return Err(RustytreeError::InvalidInput(format!(
                "unknown gs storage option: `{other}`"
            )));
        }
    };
    Ok(setting)
}

/// Why no client was built for the store at `url`. A key or a credentials
/// file that is not the JSON it must be is named by where it stops being so:
/// the JSON error itself can quote what it found there, a secret.
fn gcs_build_error(url: &str, err: &object_store::Error) -> RustytreeError {
    let first: &(dyn std::error::Error + 'static) = err;
    let json = std::iter::successors(Some(first), |err| err.source())
        .find_map(|err| err.downcast_ref::<serde_json::Error>());
    let reason = match json {
        Some(json) => format!(
            "the credentials are not the JSON of a service account key or of gcloud's \
             application default credentials (line {}, column {})",
            json.line(),
            json.column()
        ),
        None => err.to_string(),
    };
    RustytreeError::InvalidInput(format!("failed to build GCS store for {url}: {reason}"))
}

/// Build a vanilla Zarr v3 store whose root a web server serves at `url`.
/// `query` is sent with each request (`url::StoreSpec::Http`).
///
/// It takes no `storage_options`: the requests are plain `GET`s. A name in a
/// Zarr key is percent-encoded once, as on S3, below the path of `url`, which
/// is sent as it is given.
pub(crate) fn build_http(
    url: &str,
    query: Option<&str>,
    options: &HashMap<String, String>,
) -> Result<AsyncReadableListableStorage> {
    if let Some(key) = options.keys().min() {
        return Err(RustytreeError::InvalidInput(format!(
            "unknown storage option: `{key}`. An http:// or https:// URL takes none"
        )));
    }
    let secrets = query_secrets(query);
    let base = query.map_or_else(|| url.to_string(), |query| format!("{url}?{query}"));
    let store = HttpBuilder::new()
        .with_url(base)
        // The user wrote `http://` or `https://` in the URL.
        .with_client_options(ClientOptions::new().with_allow_http(url.starts_with("http://")))
        .build()
        .map_err(|err| {
            // The error holds the URL it could not parse, query included.
            let err = redact_secrets(&err.to_string(), &secrets);
            RustytreeError::InvalidInput(format!("failed to build HTTP store for {url}: {err}"))
        })?;
    let store = remote_store(Arc::new(store), None, "HTTP", false);
    Ok(redacting(store, secrets))
}

/// What of a query string may be a signature or a token, to take out of the
/// errors of the store: all of it, and each value but the shortest, which are
/// no secrets and would take ordinary digits and words out with them.
fn query_secrets(query: Option<&str>) -> Vec<String> {
    let Some(query) = query else {
        return Vec::new();
    };
    let values = query
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .map(|(_, value)| value)
        .filter(|value| value.len() >= 6);
    std::iter::once(query)
        .chain(values)
        .map(str::to_string)
        .collect()
}
