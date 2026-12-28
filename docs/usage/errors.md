# Errors

Find the exception that was raised. Each entry gives the condition and the error.

## `KeyError`

A Zarr v2 array at a literal `group=` path is a `KeyError`: see
[An array where a group is expected](#an-array-where-a-group-is-expected).

### `group=` path not in the store

**Condition:** `group=` literal path not present in the store.

**Error:** `KeyError`.

### `group=` path not in the consolidated metadata

**Condition:** `group=` literal path not in the consolidated metadata of a store whose root has some (`consolidated` omitted).

**Error:** `KeyError: group /g is not in the consolidated metadata of /; pass consolidated=False to read the store`.

### No Zarr group at an `s3://` prefix

**Condition:** `s3://bucket/prefix` with no Zarr group at `prefix` (or at `group=` below it).

**Error:** `KeyError` naming the missing object, `s3://bucket/prefix/zarr.json`. An icechunk repository has no such object, and its URL is read as a plain store unless a version is named, so the message ends with the way to open one: pass `branch=`, `tag=` or `snapshot_id=`.

### No icechunk repository, branch, tag or snapshot

**Condition:** An `s3://` URL or a local path opened with `branch=`, `tag=` or `snapshot_id=`, where there is no repository (on a local path: the path does not exist), or the repository has no such branch, tag or snapshot (#289, #297).

**Error:** `KeyError: no icechunk repository at s3://bucket/prefix`, or `KeyError` naming the version, such as `branch "dev" not found in the icechunk repository at s3://bucket/prefix`. On a local path the message is the same, with the path in place of the URL. A local directory that exists but is not an icechunk repository is read as a plain Zarr store, where `tag=` and `snapshot_id=` are a `ValueError`; a local path that does not exist, opened without these keywords, is an `OSError`. A repository whose `repo` file is corrupt or cannot be read is a `RuntimeError`. A local directory that cannot be searched (permission on it or on a parent) is not recognised as a repository, and gives the errors of a plain store.

## `ValueError`

### An array where a group is expected

**Condition:** `group=` literal path that names a Zarr v3 array, or an open of the root (no `group=`, `"/"`, `group_filter=`) of a store whose root is one, from every entry point, on local, `s3://` and icechunk stores (#191).

**Error:** `ValueError: group '/a/v' is an array, not a group` (zarr-python's `ContainsArrayError` is a `ValueError` too). A Zarr v2 array there is a `KeyError`, as a missing group.

### Another group of a plain store that is an array

**Condition:** Another group that an open of a plain store reads and that is a Zarr v3 array: one that a group's own out-of-date consolidated metadata names as a group (`open_datatree` and `open_groups` of a group above that one), or an array with a group stored below it (`open_datatree(group="/v/x")` with the array `/v`, unless `include_ancestor_coords=False`) (#191).

**Error:** The same `ValueError`, naming the array's path; other opens succeed.

### `s3://` prefix that an object key cannot hold

**Condition:** `s3://` URL whose prefix an object key path cannot hold (`a//b`, a `.` or `..` segment, an ASCII control character).

**Error:** `ValueError`.

### `.` or `..` in `group=`

**Condition:** `group=` with a `.` or `..` segment in `open_dataset`, or a `..` segment in `open_datatree` (as with `engine="zarr"`).

**Error:** `ValueError`.

### Unknown `storage_options` key

**Condition:** `s3://` URL with malformed `storage_options` (unknown key).

**Error:** `ValueError`. It names the key and never quotes a value.

### More than one of `branch`, `tag` and `snapshot_id`

**Condition:** Two or three of them in one open, with any input; or `tag=` or `snapshot_id=` with an icechunk session (which already reads one version) or a plain local store; or a `snapshot_id` that is not an icechunk snapshot id (#289).

**Error:** `ValueError`, before any request.

### Static keys of an icechunk URL open, and half a pair of keys

**Condition:** An `s3://` URL opened as an icechunk repository with only one of `access_key_id` and `secret_access_key`, or a `session_token` without both; or an `http://` `endpoint` without `allow_http` (#289).

**Error:** `ValueError`, before any request.

### Pickling a lazy array opened with static keys

**Condition:** Pickling a lazy array, or a tree that holds one, of an icechunk repository opened from an `s3://` URL with `access_key_id` and `secret_access_key` in `storage_options` (#289).

**Error:** `ValueError` saying that rustytree does not write a secret into a pickle, and what to do: give the credentials through the environment, or open through an icechunk session. See [Credentials](dask.md#credentials--dont-ship-secrets-to-workers).

### Too many chunks in one array

**Condition:** An array whose `rectilinear` (or zarrs's `rectangular`) chunk grid declares more than 33,554,432 (2**25) chunks along its axes together, counting each chunk a run-length run declares, also past the array's shape; or chunks along an axis that end past 2**64 - 1 (#219).

**Error:** `ValueError` at open naming the array, the axis and the count (the array and the axis for chunks ending past 2**64 - 1), such as `array /g/v: its rectilinear chunk grid declares 1099511627776 chunks along axis 0, more than the 33554432 chunks rustytree lets zarrs list for one array ...`. zarrs lists every declared chunk when it opens an array, and such a grid made the process abort; `engine="zarr"` lists them too and raises `MemoryError` on the largest.

### Too many chunks across the arrays of one open

**Condition:** Arrays that each pass the bound above but whose `rectilinear` (or `rectangular`) chunk grids declare more than 33,554,432 (2**25) chunks together, over every array the open builds: those of the groups it opens; with `open_datatree(group=)`, of the ancestors it merges; those `drop_variables=` names; and those of groups that `group_filter=` drops only after the walk: any group, for a relative pattern or one with `?` or `[` (an absolute pattern whose only wildcard is `*` leaves out first only the groups whose path cannot lead to a match: with `/*/x`, a group `/h` that has no `x` is still built and counts). A dimension given by one chunk size, and every `regular` grid, counts nothing (#226).

**Error:** `ValueError` at open naming the array that crosses the total, such as `array /g/w: its chunk grid declares 20000000 chunks, 40000000 with the arrays opened before it, more than the 33554432 chunks rustytree lets zarrs list for all the arrays of one open ...`. `group=` helps only if the large arrays are in different groups; if one is in an ancestor of the group, `open_datatree` needs `include_ancestor_coords=False` too. Arrays of one group that are over the total together cannot be opened with rustytree. `engine="zarr"` has no such limit, and lists them all in memory.

### Icechunk session that cannot be decoded

**Condition:** An icechunk session whose bytes the icechunk crate in rustytree cannot decode, on an open or where a pickled array is reopened (a Dask worker): most likely the Python icechunk that made the session and the crate are of different versions, or the array was pickled by another rustytree version (#259).

**Error:** `ValueError` naming the versions of rustytree, its icechunk crate and the installed Python icechunk, with the text of icechunk's own error as its `__cause__`. What that error quotes from the session could be a credential, so the error is cut at its first quote and ends with `<redacted>` there. Only a message that serde itself builds (`unknown variant`, `unknown field`, `invalid type`, `invalid value`) keeps its text after the value, such as ``unknown variant `<redacted>`, expected one of `from_env`, `anonymous`, `static`, `refreshable` ``, and only there is the value shown, when all of it is exactly one of the type names icechunk uses for the credentials and the storage of a session (such as `s3_requester_pays`, `static` or `PythonCredentialsFetcher`; the list is `KNOWN_TAGS` in `src/error.rs`). So a type name of a later icechunk that the list lacks is `<redacted>` too, and so is a field name. The guarantee covers what an error puts in quotes: an error that held a value from the session outside quotes would show it, and none is known in icechunk 2.5.0 and the crates it decodes with. Versions that differ but whose sessions decode open with no warning.

### Pickled array whose state cannot be decoded

**Condition:** The bytes a pickled lazy array is reopened from (on a Dask worker, say) are not the state rustytree writes: the array was pickled by another rustytree version, or the bytes were damaged (#274).

**Error:** `ValueError` starting with `rustytree: corrupt ZarrsArrayHandle pickle state`, which says to have the same rustytree version where the array is pickled and where it is reopened, and ends with the decoder's own error. What that error quotes from the state is `<redacted>`, by the rule of the session error above. The state rustytree writes holds no secret outside the session bytes; a state from elsewhere could.

### Corrupt shard

**Condition:** A read that needs an inner chunk which the index of its shard puts outside the shard (a corrupt shard).

**Error:** `ValueError: zarrs read failed: ...`, naming the shard index or the byte range. A read of part of the shard that touches only other inner chunks succeeds, as with `engine="zarr"`, except in two layouts: with another codec before or after the sharding codec, every read needs the whole shard; in a shard of shards, a corrupt entry in an inner shard's index fails every read of that inner shard. For an uncompressed inner chunk whose length in the index runs past the end of the shard, rustytree raises where `engine="zarr"` may read to the end instead.

### Control character in a name: a dimension coordinate

**Condition:** Local or `s3://` plain Zarr store holding a group or array whose name has an ASCII control character (tab, newline, ...), with consolidated metadata at the root, and the node is or holds a dimension coordinate of its own (its 1-D self-named coordinate, read at open).

**Error:** `ValueError` at open, naming the key the store cannot address; with `lazy_indexes=True` the open succeeds and the `ValueError` comes at load.

### Control character in a name: other nodes

**Condition:** Local or `s3://` plain Zarr store holding a group or array whose name has an ASCII control character (tab, newline, ...), with consolidated metadata at the root, and no such coordinate.

**Error:** The open succeeds (the tree is `engine="zarr"`'s); reading the node's values raises `ValueError` naming the key.

## `NotImplementedError`

### `open_dataset(group_filter=...)`

**Condition:** `open_dataset(group_filter=...)` (a glob pattern).

**Error:** `NotImplementedError`.

### `zarr_format=2`

**Condition:** `zarr_format=2` (any value other than 3).

**Error:** `NotImplementedError` (rustytree reads Zarr v3 only).

### `consolidated=True`

**Condition:** `consolidated=True`.

**Error:** `NotImplementedError`: omit the keyword to use a store's consolidated metadata, or pass `consolidated=False` to read the store.

### Zarr v2 metadata

**Condition:** Zarr v2 metadata (`.zgroup` / `.zarray`) reached by the walk.

**Error:** `NotImplementedError` naming the path.

## `RuntimeError`

### Root `zarr.json` cannot be read

**Condition:** A root `zarr.json` the store fails to serve for another reason than a missing key or a refused permission, on an open of a group below the root (`consolidated` omitted).

**Error:** `RuntimeError: failed to read the consolidated metadata of /: ...`

### Empty, `.` or `..` name in consolidated metadata

**Condition:** A key of the root's consolidated metadata holding an empty, `.` or `..` name (`g/..`), on an open that takes the children of the group it names a child of (`open_dataset`, `open_groups` or `open_datatree`, with or without ancestors, of `/g`; a tree or groups open of a group above it; `consolidated` omitted).

**Error:** ``RuntimeError: failed to list arrays in /g: invalid node path invalid node name `..` in 'g/..'`` (`child groups` for a tree or groups open); other opens succeed.

### Control character in a name

**Condition:** Local or `s3://` plain Zarr store holding a group or array whose name has an ASCII control character (tab, newline, ...), without consolidated metadata at the root (or with `consolidated=False`).

**Error:** `RuntimeError` at open, naming the name (a `group=` name that does not exist is a `KeyError`, as above).

### Any other Rust-side failure

**Condition:** Other Rust-side failure (catch-all).

**Error:** `RuntimeError`.

## `OSError`

### I/O failure

**Condition:** Filesystem / network I/O failure.

**Error:** `OSError`.

## What an error message leaves out

No message holds a credential that rustytree knows of. Four rules apply to the errors of an open, of a read and of a pickled array reopened elsewhere (a Dask worker): to the text of the exception, its `repr`, its `args` and its pickled form (#262, #313, #314).

### URLs: no userinfo, no query string

**Condition:** A message that holds a URL: the URL of a request that failed on a plain `s3://` store (`object_store` prints it, with the `endpoint` of `storage_options`), the location of an icechunk virtual chunk that no container can read, the URL rustytree was asked to open, a URL in the body of a server's answer.

**Message:** Scheme, host, port and path stay. The userinfo becomes `<redacted>@` and the query string `?<redacted>`:

```text
https://user:pass@host:9000/bucket/key?X-Amz-Signature=...  ->  https://<redacted>@host:9000/bucket/key?<redacted>
```

So an endpoint written as `https://user:pass@host` and a presigned or SAS URL are never shown whole. The rule does not parse the text:

- A URL is a run of characters without whitespace that holds `://`. The text after a space is not part of it: a real URL has none, it is percent-encoded.
- The userinfo is what stands between `://` and the last `@` before the next `/`, `?` or `#`. An `@` in the path stays (`s3://bucket/a@b`).
- A password with a `/` or a `#` in it that was not percent-encoded (an AWS secret key often holds a `/`) makes a URL that does not parse, and the error that says so prints it. So when a `:` stands before the first `/` and an `@` after it, everything from `://` to the last `@` before the query string is taken for the userinfo: `s3://KEY:sec/ret@bucket/p` is shown as `s3://<redacted>@bucket/p`. The cost: `http://host:9000/bucket/a@b` is shown as `http://<redacted>@b`.
- Where no `@` follows and what stands after the `:` is not a port number, the host is redacted whole: `s3://KEY:sec`, what is left of such a URL cut at its `/`, is shown as `s3://<redacted>`.
- The query string is everything from the first `?` to the end of the run, a fragment included. A name with a `?` in it loses its tail too: a missing `s3://bucket/a?b/zarr.json` is shown as `s3://bucket/a?<redacted>`.
- A fragment (`#...`) with no `?` before it stays.

### The answer of a server: six fields

**Condition:** A request that `object_store` sends and the server answers with an error: every request of a plain `s3://` store, and those of an icechunk session on storage that icechunk reads with `object_store` (GCS, Azure, HTTP; not S3, which icechunk reads with the AWS SDK). `object_store` puts the whole answer at the end of its error, and a server can repeat the request there: S3 names the access key id of a request whose signature does not match, its canonical request (which holds the session token) and the same once more as the hex of its bytes; an `ExpiredToken` answer holds the token.

**Message:** The HTTP status stays. Of an S3 error document, only the elements `Code`, `Message`, `RequestId`, `HostId`, `Endpoint` and `Region` are shown, with the number of the others:

```text
... 403 Forbidden: <Error><Code>SignatureDoesNotMatch</Code><Message>The request signature we calculated does not match the signature you provided.</Message><RequestId>0123456789ABCDEF</RequestId></Error> (5 more not shown)
```

Every other element is left out, known (`AWSAccessKeyId`, `Token-0`, `StringToSign`, `CanonicalRequest`, `SignatureProvided`, the `...Bytes` forms) or not. An answer that is not, to the letter, such a document (HTML of a proxy, JSON, plain text, XML that is cut short, nested or has another root, as the `ErrorResponse` of STS) is replaced by `<answer not shown: not an S3 error document>`. This needs no key, so it holds for an anonymous store and for keys the store fetches while it runs (an instance profile, a web identity token).

What is lost for debugging: the string to sign and the canonical request of a signature that does not match, the `Resource`, `Key` and `BucketName` elements (the request URL in the same message names them), the text of an answer that is not XML, and, for an icechunk session, the `context:` lines icechunk writes after such an answer.

`Message` is free text and is shown: an `AccessDenied` message of AWS names the account id and the role or user ARN, which stay visible. The two rules around this one still apply to the six fields: the known keys and the URLs in them are redacted. A server that is not S3 and writes a key that rustytree does not know into its `Message` has it shown.

### Keys of a plain `s3://` store

**Condition:** A plain `s3://` store whose requests are signed with keys from `storage_options` (`access_key_id`, `secret_access_key`, `session_token`) or from the environment (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`), or that sends a customer encryption key (`AWS_SSE_CUSTOMER_KEY_BASE64`), and an error of that store that repeats one of them.

**Message:** Each of these values is replaced by `<redacted>` wherever it stands in an error of that store, on the open and on every read after it, the longest first: in the fields of the answer that are shown (a `Message` such as `refused: Credential=<redacted>/20261227/...`) and in the rest of the message. The values are compared as they were given: a key the server repeats in another encoding (hex, percent-encoded) in its `Message` is not found. A key that is also an ordinary word is replaced wherever that word stands: with the keys `test` and `test` of LocalStack, a key named `p/test/zarr.json` is shown as `p/<redacted>/zarr.json`.

An icechunk repository opened from its URL has the same rule for the keys of `storage_options` in the errors of the open (#289). The AWS SDK that icechunk reads S3 with prints neither the URL of a request nor the body of an answer (`object store error service error`).

### Values that a decode error quotes

See [Icechunk session that cannot be decoded](#icechunk-session-that-cannot-be-decoded) and [Pickled array whose state cannot be decoded](#pickled-array-whose-state-cannot-be-decoded).

### What is not covered

- A pickled array of a session made with static credentials holds them: the bytes are icechunk's own. See [Credentials](dask.md#credentials--dont-ship-secrets-to-workers).
- Log lines. The rules above are for exceptions: `RUSTYTREE_LOG` prints the lines of icechunk and rustytree (and of another crate only if the value names it) as they come. One text in them is rustytree's own and has its URLs redacted: the exception of a session's credentials callback, which icechunk logs as `Cannot load credentials`.
- A query string written after an `s3://` URL. `s3://bucket/store.zarr?X-Amz-Signature=...` is not a signed URL: the `?` and what follows are part of the key. A missing object is named without them (`s3://bucket/store.zarr?<redacted>`), but a request that is refused or cannot connect names the key as it is, and the request URL with it percent-encoded (`%3FX-Amz-Signature...`). A URL given as a `pathlib.Path` is a local path, printed as it is.
- A `storage_options` key that is not a known option is named in the `ValueError`: a value written in the place of a key is shown.

## A glob that matches nothing is not an error

Glob patterns that match no paths return a DataTree with just an
empty root node — empty match is valid for globs (mirrors xarray PR
#11302).
