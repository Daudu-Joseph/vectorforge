# Persistence and recovery

This note separates what a test showed from what the operating system is asked to do, and from what has not been tried. It is not a promise that a power cut keeps the file.

## Verified

These runs killed a child process with `Child::kill` while it was blocked inside `Collection::save`. Destructors did not get a chance to finish the save. The parent then loaded the destination. Each stage ran 3 times for a new file and 3 times for a replacement.

Local machine: Windows NT 10.0.26300, NTFS on `D:`, rustc 1.100.1. The child exit was unsuccessful, which is the kill. The old collection was id 1 and vector `[1.0]`. The new collection was ids 2 and 8, vectors `[4.0]` and `[5.0]`. Search of `[1.0]` returns id 1 at score 1 before publication, and id 8 at score 5 after it.

| Stage | Initial save | Replacement |
| --- | --- | --- |
| Before the temporary file is created | Destination absent. No temporary file | Id 1 remains. No new temporary file |
| After the 20-byte header is flushed, before the rows | Destination absent. The temporary file is 20 bytes and does not load | Id 1 remains. The temporary file is 20 bytes and does not load |
| After the buffer is flushed, before `sync_all` | Destination absent. The temporary file is the full new encoding | Id 1 remains. The temporary file is the full new encoding |
| After `sync_all`, before `rename` | Destination absent. The temporary file is the full new encoding | Id 1 remains. The temporary file is the full new encoding |
| After `rename` | Id 8 at score 5. The temporary name is gone | Id 8 at score 5. The temporary name is gone |

`load` of the destination never returned a mix of the two collections. A sibling `notes.txt` was still `keep`. A planted `.vf-tmp-` file, valid or malformed, did not change `load` of the destination and was not deleted.

The table above is the Windows run. Ubuntu CI run `49181727884` reported `a_killed_save_after_directory_sync_keeps_the_new_collection ... ok`, and 78 library tests, 8 harness tests, and 2 documentation tests passed. Windows in that same run reported 80 library tests: it ran `directory_sync_is_not_a_crash_stage_on_this_platform` and did not compile the Unix directory-sync kill. A power cut is not either of those runs.

## Supported under the stated assumptions

One writer. A local directory the application controls. `rename` replaces a file on the same mount. Rust documents Unix `rename` and Windows `MoveFileExW`. Linux `fsync` of a file does not sync the directory entry; the Unix path opens the parent and calls `sync_all` after rename. Windows safe standard-library code does not do that directory sync, so a successful Windows save is the file sync plus the rename.

`PublishedUnconfirmed` means the rename already happened and a later directory sync failed. The new name may already be the one a load opens. It does not mean the old collection is still active.

## Not verified

A power cut. A kernel crash. A network filesystem. Two writers. A bit flip that is still a valid id or a finite `f32`. There is no checksum, write-ahead log, history, or automatic promotion of a temporary file.

An owner who has confirmed that no writer is active may delete a leftover name ending in `.vf-tmp-`, a process id, and an attempt number. The library does not scan the directory to do that.
