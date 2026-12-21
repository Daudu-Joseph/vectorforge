# Versioning waits until exact search can judge it

The long-term question is whether immutable payloads, manifests, and snapshots can share bytes across edits without hiding a wrong neighbour. Git, Dolt, Lance, LakeFS, and TerminusDB already share or version data in their own domains. That research is recorded in `docs/research/versioned-storage.md`. It is not a module in v0.1.

v0.1 stores one mutable in-memory collection. There is no hash, no snapshot, and no historical query. Adding those now would make the oracle harder to test and would not measure the hypothesis. The first persistent format, when it is approved, should be able to name a version of this exact collection before any approximate index is shared across versions.
