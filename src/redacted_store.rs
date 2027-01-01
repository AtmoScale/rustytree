//! A Zarr store whose errors do not hold the keys it signs its requests with
//! (#314).
//!
//! `object_store` puts the body of a refused request in its error. A server
//! can repeat there what the request carried: S3 names the access key id of
//! a request whose signature does not match, and its canonical request,
//! which holds the session token. A plain `s3://` store built with such keys,
//! a `gs://` one with a token or a key, or an `https://` one with a query string
//! is wrapped in [`redacting`], so every error it returns, on the open and
//! on each read after it, has them replaced by `<redacted>`, by the function
//! the open of an icechunk repository by URL uses
//! ([`crate::error::redact_secrets`]). The answer of the server is cut down
//! to its allowed fields first ([`crate::error::redact_message`]), before
//! the keys are taken out of what is left.
//!
//! The store holds the keys only to compare with: they are never serialized.
//! Every call to the store passes through here, and hands on what the store
//! returns; the keys are looked for only in an error.

use std::sync::Arc;

use futures::StreamExt;
use zarrs_storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs_storage::{
    AsyncListableStorageTraits, AsyncMaybeBytesIterator, AsyncReadableListableStorage,
    AsyncReadableStorageTraits, MaybeBytes, StorageError, StoreKey, StoreKeys, StoreKeysPrefixes,
    StorePrefix,
};

use crate::error::{redact_message, redact_secrets};

/// `store`, with every string of `secrets` replaced by `<redacted>` in the
/// errors it returns. `store` itself when there is none to replace.
pub(crate) fn redacting(
    store: AsyncReadableListableStorage,
    secrets: Vec<String>,
) -> AsyncReadableListableStorage {
    if secrets.iter().all(String::is_empty) {
        return store;
    }
    Arc::new(Redacting { store, secrets })
}

/// See [`redacting`]. Every method is the store's own, the provided ones
/// too, so that the requests are the ones the store sends unwrapped.
struct Redacting {
    store: AsyncReadableListableStorage,
    secrets: Vec<String>,
}

impl Redacting {
    /// `text`, of an error of the store, without the secrets. The answer of
    /// the server is cut down first ([`redact_message`]): a key that is part
    /// of the words that lead to it (`status`, `code`) would hide where it
    /// starts from the same step where the error becomes a Python exception.
    fn clean(&self, text: &str) -> String {
        redact_secrets(&redact_message(text), &self.secrets)
    }

    /// `err` without the secrets. Only the two kinds that carry the text of
    /// an `object_store` error can hold one (`store::storage_error`,
    /// `zarrs_object_store`); the others are built from keys and prefixes.
    /// An I/O error whose text does not change is handed on as it is, with
    /// its source.
    fn redact(&self, err: StorageError) -> StorageError {
        match err {
            StorageError::Other(text) => StorageError::Other(self.clean(&text)),
            StorageError::IOError(err) => {
                let text = err.to_string();
                let redacted = self.clean(&text);
                if redacted == text {
                    StorageError::IOError(err)
                } else {
                    StorageError::IOError(Arc::new(std::io::Error::new(err.kind(), redacted)))
                }
            }
            other => other,
        }
    }
}

#[async_trait::async_trait]
impl AsyncReadableStorageTraits for Redacting {
    async fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        let result = self.store.get(key).await;
        result.map_err(|err| self.redact(err))
    }

    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        let result = self.store.get_partial_many(key, byte_ranges).await;
        let parts = result.map_err(|err| self.redact(err))?;
        Ok(parts.map(|parts| {
            parts
                .map(|part| part.map_err(|err| self.redact(err)))
                .boxed()
        }))
    }

    async fn get_partial<'a>(
        &'a self,
        key: &StoreKey,
        byte_range: ByteRange,
    ) -> Result<MaybeBytes, StorageError> {
        let result = self.store.get_partial(key, byte_range).await;
        result.map_err(|err| self.redact(err))
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        let result = self.store.size_key(key).await;
        result.map_err(|err| self.redact(err))
    }

    fn supports_get_partial(&self) -> bool {
        self.store.supports_get_partial()
    }
}

#[async_trait::async_trait]
impl AsyncListableStorageTraits for Redacting {
    async fn list(&self) -> Result<StoreKeys, StorageError> {
        let result = self.store.list().await;
        result.map_err(|err| self.redact(err))
    }

    async fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
        let result = self.store.list_prefix(prefix).await;
        result.map_err(|err| self.redact(err))
    }

    async fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
        let result = self.store.list_dir(prefix).await;
        result.map_err(|err| self.redact(err))
    }

    async fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
        let result = self.store.size_prefix(prefix).await;
        result.map_err(|err| self.redact(err))
    }

    async fn size(&self) -> Result<u64, StorageError> {
        let result = self.store.size().await;
        result.map_err(|err| self.redact(err))
    }
}

#[cfg(test)]
mod tests {
    use zarrs_storage::Bytes;

    use super::*;

    const KEY_ID: &str = "AKIAFAKEFAKEFAKE1234";
    const SECRET: &str = "fakeSecretKey/abc+123";

    /// A store whose every method fails with `failure`, but for the parts of
    /// `get_partial_many`: its call succeeds, and each part fails.
    struct Failing(fn() -> StorageError);

    #[async_trait::async_trait]
    impl AsyncReadableStorageTraits for Failing {
        async fn get(&self, _: &StoreKey) -> Result<MaybeBytes, StorageError> {
            Err(self.0())
        }

        async fn get_partial_many<'a>(
            &'a self,
            _: &StoreKey,
            _: ByteRangeIterator<'a>,
        ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
            let parts = [Ok(Bytes::from_static(b"part")), Err(self.0())];
            Ok(Some(futures::stream::iter(parts).boxed()))
        }

        async fn get_partial<'a>(
            &'a self,
            _: &StoreKey,
            _: ByteRange,
        ) -> Result<MaybeBytes, StorageError> {
            Err(self.0())
        }

        async fn size_key(&self, _: &StoreKey) -> Result<Option<u64>, StorageError> {
            Err(self.0())
        }

        fn supports_get_partial(&self) -> bool {
            true
        }
    }

    #[async_trait::async_trait]
    impl AsyncListableStorageTraits for Failing {
        async fn list(&self) -> Result<StoreKeys, StorageError> {
            Err(self.0())
        }

        async fn list_prefix(&self, _: &StorePrefix) -> Result<StoreKeys, StorageError> {
            Err(self.0())
        }

        async fn list_dir(&self, _: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
            Err(self.0())
        }

        async fn size_prefix(&self, _: &StorePrefix) -> Result<u64, StorageError> {
            Err(self.0())
        }

        async fn size(&self) -> Result<u64, StorageError> {
            Err(self.0())
        }
    }

    fn secrets() -> Vec<String> {
        vec![KEY_ID.to_string(), String::new(), SECRET.to_string()]
    }

    fn echoed() -> StorageError {
        StorageError::Other(format!(
            "403: <AWSAccessKeyId>{KEY_ID}</AWSAccessKeyId> {SECRET}"
        ))
    }

    fn refused() -> StorageError {
        let text = format!("refused {KEY_ID}");
        std::io::Error::new(std::io::ErrorKind::PermissionDenied, text).into()
    }

    /// Every error the store can return, one for each method, for `failure`.
    async fn every_error(failure: fn() -> StorageError) -> Vec<StorageError> {
        let store = redacting(Arc::new(Failing(failure)), secrets());
        assert!(store.supports_get_partial());
        let key = StoreKey::new("k").expect("a key");
        let root = StorePrefix::root();
        let ranges = || Box::new([ByteRange::FromStart(0, None)].into_iter());
        let mut parts = store
            .get_partial_many(&key, ranges())
            .await
            .expect("the call succeeds")
            .expect("some parts");
        assert_eq!(parts.next().await.expect("a part").expect("bytes"), "part");
        vec![
            store.get(&key).await.expect_err("get"),
            parts
                .next()
                .await
                .expect("a second part")
                .expect_err("part"),
            store
                .get_partial(&key, ByteRange::FromStart(0, None))
                .await
                .expect_err("get_partial"),
            store.size_key(&key).await.expect_err("size_key"),
            store.list().await.expect_err("list"),
            store.list_prefix(&root).await.expect_err("list_prefix"),
            store.list_dir(&root).await.expect_err("list_dir"),
            store.size_prefix(&root).await.expect_err("size_prefix"),
            store.size().await.expect_err("size"),
        ]
    }

    #[test]
    fn every_method_redacts_the_text_of_its_error() {
        crate::runtime::handle().block_on(async {
            for err in every_error(echoed).await {
                assert!(
                    matches!(&err, StorageError::Other(text) if text
                        == "403: <AWSAccessKeyId><redacted></AWSAccessKeyId> <redacted>"),
                    "{err:?}"
                );
            }
        });
    }

    /// A refusal stays an I/O error of its kind, which the walk tells it by
    /// (`node_location::access_denied`).
    #[test]
    fn every_method_redacts_an_io_error_and_keeps_its_kind() {
        crate::runtime::handle().block_on(async {
            for err in every_error(refused).await {
                assert!(crate::node_location::access_denied(&err), "{err:?}");
                assert_eq!(err.to_string(), "refused <redacted>");
                assert!(!format!("{err:?}").contains(KEY_ID), "{err:?}");
            }
        });
    }

    /// A key that is part of the words `object_store` leads to the answer
    /// of a server with: the answer is cut down before the key is taken
    /// out, which would hide where it starts.
    #[test]
    fn the_answer_of_a_server_is_cut_down_before_the_keys_are_taken_out() {
        let store = Redacting {
            store: Arc::new(Failing(echoed)),
            secrets: vec!["status".to_string(), "Code".to_string()],
        };
        let text = "Error performing GET http://h/b/k in 1ms - Server returned non-2xx status \
                    code: 403 Forbidden: <Error><Code>Denied</Code><Token-0>Zq9XkP2m</Token-0>\
                    </Error>";
        let cleaned = store.clean(text);
        assert_eq!(
            cleaned,
            "Error performing GET http://h/b/k in 1ms - Server returned non-2xx <redacted> \
             code: 403 Forbidden: <Error><<redacted>>Denied</<redacted>></Error> (1 more not shown)"
        );
        // Where the error becomes a Python exception, nothing comes back.
        assert_eq!(redact_message(&cleaned), cleaned);
    }

    #[test]
    fn an_error_without_a_secret_is_handed_on_as_it_is() {
        let store = Redacting {
            store: Arc::new(Failing(echoed)),
            secrets: secrets(),
        };
        let io = Arc::new(std::io::Error::other(std::fmt::Error));
        let StorageError::IOError(same) = store.redact(StorageError::IOError(Arc::clone(&io)))
        else {
            panic!("an I/O error");
        };
        assert!(Arc::ptr_eq(&same, &io));
        let err = store.redact(StorageError::Other("HTTP 503".to_string()));
        assert!(
            matches!(&err, StorageError::Other(text) if text == "HTTP 503"),
            "{err:?}"
        );
        // Kinds that hold no text of the store are not looked at.
        let key = StoreKey::new(KEY_ID).expect("a key");
        let err = store.redact(StorageError::UnknownKeySize(key));
        assert_eq!(err.to_string(), KEY_ID);
    }

    #[test]
    fn a_store_without_keys_is_not_wrapped() {
        for none in [Vec::new(), vec![String::new()]] {
            let store: AsyncReadableListableStorage = Arc::new(Failing(echoed));
            let same = redacting(Arc::clone(&store), none);
            assert!(Arc::ptr_eq(&same, &store));
        }
        let store: AsyncReadableListableStorage = Arc::new(Failing(echoed));
        assert!(!Arc::ptr_eq(
            &redacting(Arc::clone(&store), secrets()),
            &store
        ));
    }
}
