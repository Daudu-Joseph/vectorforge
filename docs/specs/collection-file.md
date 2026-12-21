# Collection file

Status: one destination file, replaced by rename. This is not a crash-recovery proof and not a power-loss proof. There is no checksum. Insert does not save.

`Collection::save` writes the version 1 bytes from `docs/specs/collection-binary-v1.md`. `Collection::load` reads them back through `Collection::decode`. The 256 MiB payload cap is still an implementation policy, not a field in the file.

## Steps

1. Reject a dimension or payload the decoder would reject, before creating a file.
2. Require the parent directory to exist. Missing parents are not created.
3. Create a temporary file in that directory with `OpenOptions::create_new`. The name is the destination file name plus `.vf-tmp-{process id}-{attempt}`, for at most 128 attempts.
4. Encode into a `BufWriter`, `flush`, then `File::sync_all`.
5. Close the handle.
6. `std::fs::rename` the temporary file onto the destination. An existing file is replaced. The destination is not deleted first.
7. On Unix, open the parent directory and `sync_all` it.

A failure before step 6 deletes only that temporary file. An existing destination is left as it was, including when cleanup of the temporary file also fails: both errors are returned. If step 6 succeeds and step 7 fails, the error is `PublishedUnconfirmed`. The new name may already be visible. Success does not mean the previous file is still the published one.

## What each word means

| Word | Meaning here |
| --- | --- |
| Encoding | The collection's version 1 bytes are correct. |
| Write | Those bytes were handed to the file. A buffer may still hold them. |
| Flush | `BufWriter::flush` forwarded the buffer to the `File`. That is not durability. |
| File sync | `File::sync_all` asked the operating system to sync that file's contents and metadata. Rust's docs describe an attempt. Dropping a `File` ignores close errors, so the handle is synced before it is dropped. |
| Replacement | `rename` returned. Rust maps this to Unix `rename` and Windows `MoveFileExW` with a fallback. It replaces an existing file on the same mount. It does not replace a directory. It is not a claim about every filesystem. |
| Process crash | Not measured in this ticket. The intended outcome is that a crash before rename leaves the old name, and a crash after rename shows the new name. Ticket 07 is the test. |
| Power loss | Not claimed. Linux `fsync` does not by itself sync the directory entry. A successful `sync_all` is not evidence the next power cut keeps the file. |

## Platform

Unix directory sync uses `File::open` on the parent and `sync_all`. Linux documents that `fsync` of a file does not sync the directory entry; the directory needs its own `fsync`.

Windows has no equivalent in safe standard-library code. `File::open` on a directory does not request the access a directory sync needs. A successful Windows save means the file sync and the rename returned. It does not mean the directory entry was synced.

These tests ran on Windows: round trip, replacement, a failure injected before rename, a failure injected after rename, a destination held open so the replace fails, and a file name that is not valid UTF-8. Linux CI compiles and runs the same suite except the two Windows-only tests. That is not a power-cut experiment.

## Assumptions

One writer for a destination. The directory is controlled by the application. Paths are local. This does not coordinate processes, lock files, or define network-filesystem behaviour. It does not defend every symlink race. An interrupted process may leave a `.vf-tmp-` file. This ticket does not scan the directory to delete those.

An owner who has confirmed that no writer is still using the directory can delete a leftover name that ends in `.vf-tmp-` followed by a process id and an attempt number. `load` does not do that, and it does not open those names unless the caller passes that path.

Process-crash results are in `docs/specs/persistence-recovery.md`.

## Cost

Save and load are O(n × d). The write buffer is the extra memory, not a second copy of the matrix. Load does not read the whole file into a separate byte array. During replacement the disk holds the old file and the new file. This does not deduplicate anything.
