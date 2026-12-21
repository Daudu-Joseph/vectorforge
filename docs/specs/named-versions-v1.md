# Named versions

A version is a manifest file. The bytes are `docs/specs/collection-manifest-v1.md`. The human name is not stored inside the manifest.

## Directory

| Path | Role |
| --- | --- |
| `store.vfst` | Object-store dimension. |
| `s00000001.vfsg`, … | Immutable vector segments. |
| `versions/v-{name}.vfml` | One published manifest. |

`{name}` is 1 to 64 characters from `a-z`, `0-9`, `-`, and `_`. Empty names, uppercase letters, dots, slashes, and the Windows device names `con`, `prn`, `aux`, `nul`, `com1`–`com9`, and `lpt1`–`lpt9` are rejected. The caller never supplies a path.

The file `v-v1.vfml` is the version named `v1`. Publishing the same name again fails and leaves the file unchanged. Two names may contain identical manifest bytes. The SHA-256 trailer is the manifest content identity. It is not a unique publication event, a timestamp, or a parent pointer.

## Publication order

1. Reject a bad or existing name.
2. Resolve the manifest against the object store. This builds one collection, checks the metric (including cosine zero-norm), and drops that collection. It reads each needed segment once.
3. On Unix, sync the object directory. If that fails, stop. No version file is published. On Windows the standard library cannot sync a directory, so this step does not add a durability claim.
4. Write a temporary file in `versions/`, flush it, and `sync_all` the file.
5. `hard_link` it onto `v-{name}.vfml`. The link fails if the name exists.
6. Remove the temporary name. On Unix, sync `versions/`.

`PublishedUnconfirmed` means step 6 saw the new name and a later sync or cleanup failed. The version is visible. A crash before the link leaves the name absent. A crash after the link leaves the name present. Neither is a power-loss test. Temporary files are not promoted. Unreferenced objects are not deleted.

## Discovery

`list_versions` returns the names of files that match `v-{name}.vfml`, in ascending order. It does not decode them and does not resolve objects. `get_manifest` decodes one file and checks its trailer. A damaged file remains listed and `get_manifest` returns the format error. `version_exists` reports only that the file is present.

Opening the store does not decode every version and does not load every collection.

## Search

`search_version(name, query, k)` decodes one manifest and runs the existing exact scan on the logical records in that file. A vector that another version names is not a hit unless this manifest names it too. Two logical records may share one content id, and both can be hits.

The checks run in this order:

1. A bad name is `Format(Name)` and does not open a file.
2. A missing file is `Io(NotFound)`, message `version is not published`.
3. A file that fails its trailer is a format error. The name stays listed. The result is not an empty hit list.
4. `k = 0`, a query whose length is not the manifest dimension, a non-finite component, or a cosine query of norm zero is `Rejected`. These are checked on an empty collection before any segment is read.
5. Resolving the objects can then report a missing segment, a damaged segment, or a content-id mismatch. That is also not an empty hit list.
6. `k` larger than the version returns every hit.

`prepare_version(name)` returns the resolved `Collection`. Later `Collection::search` calls use that matrix and do not read segments. The collection is an independent in-memory copy. `Collection::insert` can change that copy and does not change the published manifest or the object files. It does not notice a segment that is damaged afterwards. Dropping it frees the matrix. There is no cache, and two prepared versions each own a matrix even when they share objects on disk. On-disk sharing is not in-memory sharing.

## A small directory can be larger

The five-vector demonstration stores seven payloads and three manifests in 1,232 bytes: a 16-byte config, a 252-byte segment, two 92-byte segments, and three 260-byte manifests. Three VFCL files of the same five-record versions are 100 bytes each, 300 bytes together. Each payload there is 8 bytes. The shared store adds a 32-byte content id per object, 52 bytes of header and trailer per segment, and a 40-byte manifest record per logical id. That overhead is larger than the saved copies when the vectors are this short. It is not the 768-dimensional reference workload.
