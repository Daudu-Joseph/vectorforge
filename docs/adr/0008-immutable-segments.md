# Immutable segments are new files

`ObjectStore` publishes each batch of new payloads as a new `sNNNNNNNN.vfsg` file. It does not append to a published segment and it does not use the collection rename, which replaces the destination.

`std::fs::hard_link` publishes the synced temporary file onto a new name. The call fails if that name exists. There is no fallback to `rename`. One writer in a trusted directory is assumed. A crash after the link and before the directory sync can leave the name visible; that error is `PublishedUnconfirmed`. This is not a power-loss proof.

One file per vector was rejected because the directory cost dominates short payloads. One growing mutable file was rejected because a crash could tear a segment that other batches already rely on. Compaction can move bytes later. It must not change a content id. That mover is not in this ticket.

Many small batches can create many files. Merging them is a later job.
