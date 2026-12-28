# Consolidated metadata

Where a plain Zarr v3 store's root holds consolidated metadata, rustytree uses it as
`engine="zarr"` does. With `consolidated` omitted, an open of the root of such a store reads
the root's `zarr.json` and nothing else but the chunks it pre-fetches.

Metadata older than the store is trusted. So after writing to the store in place, pass
`consolidated=False` to read what the store holds. A group below the opened one with
consolidated metadata of its own still uses that metadata.

`consolidated=True` raises `NotImplementedError`, on an icechunk store too. icechunk stores
otherwise ignore `consolidated`.

```python
# After writing to a consolidated store in place (a new group, new
# attributes), read what the store holds, not the consolidated metadata.
tree = xr.open_datatree("store.zarr", engine="rustytree", consolidated=False)
```

## What an open reads

A plain Zarr v3 store can hold consolidated metadata: the root's `zarr.json` then carries
the metadata of every node below it. `DataTree.to_zarr(consolidated=True)` (xarray's
default) or `zarr.consolidate_metadata` writes that metadata. rustytree uses consolidated
metadata as `engine="zarr"` does. With `consolidated` omitted, the following applies:

- An open of the root reads the root's `zarr.json` and nothing else but
  the chunks it pre-fetches. Every group and array comes from that
  metadata, with no listing. An open of a group below the root
  (`group=`) reads the root's `zarr.json` first and takes the group and
  everything below it from there. A group the metadata does not hold
  raises `KeyError: group /g3 is not in the consolidated metadata of /;
  pass consolidated=False to read the store`.
- An `open_datatree(group=...)` that merges its ancestors' variables (the
  default, see [`group=` and `group_filter=`](groups.md#group-and-group_filter))
  walks the group's subtree and each ancestor in one call. The open reads
  the root's `zarr.json` once for all of them:
  - On a consolidated store, every one comes from that read. That is one
    metadata request at any depth.
  - On a store without consolidated metadata, the open reads each of the
    following `zarr.json` files once:
    - the root's;
    - each child's of each ancestor. A sibling's is read too, as only its
      metadata tells a group from an array, but nothing below a sibling is
      read;
    - each node's of the subtree.

    That is 26, 24 and 22 metadata requests for a group 1, 2 and 3 deep in
    a 9-group test store.
- Any other open of a group below the root of a store without consolidated
  metadata at its root reads the root's `zarr.json` first, as zarr-python
  does. The other opens are `open_dataset(group=)`, `open_groups(group=)` and
  `open_datatree(group=, include_ancestor_coords=False)`.

  A root has no map to use in the following cases, and the group is then
  read from the store:
  - the root is missing;
  - it does not parse;
  - it is not a Zarr v3 group;
  - the credentials may not read it (HTTP 403 or 401, a local file the
    process may not open).

  The group is also read from the store if zarrs cannot read the root's map.
  Any other error reading the root fails the open with `RuntimeError: failed
  to read the consolidated metadata of /: ...`. That includes a server error
  after the store's retries, and any other refusal.
- **A `group=` open of a consolidated store reads and parses the root's
  whole `zarr.json`**, as zarr-python does, however small the group. The
  open's time and memory grow with the store's map. Only the nodes the open
  needs are built: the group's subtree and its ancestors' children. Every
  other entry is parsed as JSON and skipped. The map is let go before
  anything is decoded.

  For a store of 2,000 groups of 10 arrays (a root `zarr.json` of 8.9 MB),
  `open_dataset(group="/g1")` takes 0.028 s. It peaks at 127 MiB in a fresh
  interpreter of 81 MiB. With `engine="zarr"`, the figures are 2.9 s and
  195 MiB. The times and peak memory come from release builds on a 12-thread
  i7-9750H with a local disk. They are medians of 3 fresh processes, for the
  second open.

  Pass `consolidated=False` to read the group from the store instead. An
  entry the open does not need is not checked. So such an entry does not make
  the open ignore the map, even if zarrs could not read it.

:::{warning}
**Consolidated metadata older than the store is trusted**, as by
`engine="zarr"`: the tree is the map's. The following shows what that
means:

- A node added after the store was consolidated is not in the tree, and a
  `group=` naming it raises the `KeyError` above.
- A removed node is still there. Its chunks read as the fill
  value.
- Shapes, data types, dimensions and attributes are the map's.
:::

- `consolidated=False` opts out, as with `engine="zarr"`. The root's
  consolidated metadata is not read, and the opened group's own is not used.
  The store is listed and every node read from it. A group below the opened
  one keeps the consolidated metadata of its own `zarr.json`, as with
  `engine="zarr"` (xarray writes consolidated metadata on the root only).

  On a consolidated store with `consolidated=False`, rustytree sends the
  following metadata requests:
  - an `open_dataset()` of the root: 6 (5 reads and a listing);
  - an `open_datatree()`: 28;
  - an `open_datatree(group="/a/b/c")`, in the 9-group store above: 22.

  zarr-python reads 5, 45 and 13 `zarr.json` for the same opens with
  `consolidated=False`. The last of these opens, with 13 reads, does not
  include the ancestors that rustytree merges.
- `consolidated=True` raises `NotImplementedError` (see [Errors](errors.md#errors)):
  omit the keyword to use the consolidated metadata. icechunk stores ignore
  `consolidated`.

## Edge cases

With `consolidated` omitted:

- A store whose root has no consolidated metadata but a group has
  (`zarr.consolidate_metadata(path, path="g")`) is read node by node,
  except for the following:
  - that group takes its arrays from its map;
  - its child groups are those the map names (each read from the store);
  - an open of that group (`group=`) takes its whole subtree from the map.
- A key of the map that holds a name no node can have is never read as a
  path. Such a name is empty, `.` or `..`, as in `g/..`, `g//w` and `../w`.

  The key fails only the opens that take the children of the group it names
  a child of. That group is given by the key's names before the first such
  name: `/g` for `g/..` and `g/../w`, the root for `..`. The error is
  zarrs's (``RuntimeError: failed to list arrays in /g: invalid node path
  invalid node name `..` in 'g/..'``). The following opens fail:
  - an `open_dataset`, `open_groups` or `open_datatree` (with or without the
    ancestors' coordinates) of that group;
  - a tree or groups open of a group above it.

  Every other open succeeds. The ancestors that a default
  `open_datatree(group=)` merges leave the key out.

  `engine="zarr"` behaves as follows:
  - it refuses the opens of `/g` for `g/..`;
  - it refuses every open of the store for `g/../w`;
  - it opens `g/` with a child named "".
