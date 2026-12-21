# Publish a collection by renaming a temporary file

A direct write to the destination can leave a half-written file under the name a later load will open. The save path therefore creates a new file in the destination directory, syncs that file, closes it, and renames it onto the destination.

`std::fs::rename` replaces an existing file on the same mount. The destination is not deleted first. Rust documents Unix `rename` and Windows `MoveFileExW` with a fallback. A directory is not a valid destination. A copy-and-delete fallback is not used.

On Unix the parent directory is synced after the rename. Safe standard-library code on Windows cannot do that directory sync. Success on Windows is the file sync plus the rename, not a matching directory-durability claim.

`File::sync_all` is an operating-system request. It is not a power-loss proof. Process-crash behaviour is not measured here.
