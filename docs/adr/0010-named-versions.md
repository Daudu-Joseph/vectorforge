# A version name is a manifest file

Each published name is one immutable file under `versions/`. There is no mutable pointer from the name to a second manifest id. Publishing is one `hard_link`, the same operation that publishes a segment, so an existing name cannot be replaced.

The manifest trailer is the content identity of that byte string. The file name is the caller's label. Identical manifests may be stored under two names. A name does not record a parent, an author, or a time.

Objects are resolved before the link. On Unix the object directory is synced after that resolve and before the link. A failed sync does not publish the name. Windows has no standard-library directory sync, so that barrier is not available there. This is one writer in a trusted directory, not a power-loss proof.

Listing names does not decode manifests. A damaged published file stays visible and fails when it is read.
