# Milestone 04 proposal: versioned collections

This is a proposal. `ObjectStore` can publish immutable segments (`docs/specs/object-segment-v1.md`). `Manifest` can name those objects (`docs/specs/collection-manifest-v1.md`). Named publication is now implemented (`docs/specs/named-versions-v1.md`). Historical search is not. The storage measurement is `docs/research/cross-version-storage-results.md`. The within-file measurement is `docs/research/packed-storage-benchmark.md`. Packed storage (`VFPK`) deduplicates inside one collection file and rewrites that file on every save. Those measurements do not carry over to shared objects across versions: a smaller packed file is still one complete rewrite. A `u32` ordinal in that file is not an identity another file can keep. Git, Dolt, Lance, and LakeFS already version data and share unchanged bytes in their own formats. The comparison is in `docs/research/versioned-storage.md`. Using a content id and a snapshot does not make this design new.

## What has to become true

A retained version, loaded later, must produce the same logical records the collection had when that version was published: the same ids, the same `f32` bits, the same metric, and the same dimension. Search on that restored collection is the existing exact scan. An approximate index is out of scope.

If 100,000 vectors are published and a later version changes 5,000 of them, the new version stores the new payloads and a new manifest. It does not need to copy the unchanged payloads. It still stores a manifest entry for every logical record that remains visible. Sharing payloads does not remove the manifest, an index, or the record of which version is current.

## Storage choices

Three shapes were compared.

| Shape | What is shared | Cost that remains |
| --- | --- | --- |
| Packed file, one per version | Duplicates inside that file only | The next version rewrites every object it still needs |
| One filesystem file per vector | Unchanged paths can be linked by name | Directory and inode cost dominates short vectors. This is not the default |
| Immutable segments plus a manifest | Many payloads in one append-only segment, referenced by content id | Manifest bytes, segment headers, and publication metadata |

The proposed default is the third. A segment is a file of immutable vector payloads. A payload is written once for its content id. A later version names that id again. The segment is not a collection: it has no metric and no logical ids.

An append-only segment is a better fit than a packed file here because a packed file's object ordinals change when the file is rewritten. A content id does not. The implementation writes the new payloads of one batch into a new segment file. It does not extend a file that was already published.

## Manifest

A manifest is the version. It records the metric, the dimension, and the logical id of every visible record, each pointing at a content id. It does not point at a packed ordinal.

The manifest can be a dense table of `u64` logical id plus 32-byte content id, or a tighter encoding later. At 100,000 records the dense table is 4,000,000 bytes before its header. That cost is paid even when 95,000 payloads are reused. A manifest may also name a parent version. The parent is history, not a substitute for the membership list: a reader of this version must not need the parent to find every payload.

## Snapshot

A snapshot is one manifest that has been published. Resolving it means reading that manifest and loading each named payload into an ordinary `Collection`. The in-memory rows are copies. Deduplication on disk does not deduplicate the loaded matrix. That matches packed loading today.

## Publication

Order:

1. Write any new payloads into a segment. A payload whose content id is already stored is not written again. A digest match with different bits is a collision and stops publication.
2. Flush and `sync_all` the segment data that this version needs.
3. Write the manifest to a temporary file, flush, `sync_all`, and rename it into the version name.

The manifest rename is the publication point, the same idea as the current collection save. If the process dies before that rename, the previous manifest is still the published version. New segment bytes may exist and are not yet named. If the process dies after the rename, the new manifest is visible. On Unix the parent directory sync stays part of publication. On Windows, safe standard-library code still cannot sync the directory. This is a process-crash rule, not a power-loss proof.

A version is published only after every content id it names is already in a synced segment. The manifest must not be renamed first.

## Incremental reuse

For 100,000 logical records and 5,000 changed payloads, the new segment data is on the order of `5,000 × (32 + 4D)` bytes plus the segment's own header and any unused tail. The other 95,000 payloads stay where they were. The new manifest is still about 100,000 references. If each reference is 40 bytes, the manifest is about 4 MB even though most payloads were reused. An index rebuilt for the new version is extra and is not saved by payload sharing. Two versions that both keep a logical row with the same bits share the payload and still each store a manifest entry.

## Recovery and garbage collection

Do not delete a payload until retention is defined. A retained manifest owns every content id it names. Unreferenced segment bytes from a failed publication are not automatically live, and they are not automatically garbage. The first implementation records ownership and does not collect.

Objects named by a retained version must survive a later publication. Deleting them because the newest version no longer names them would make the old version wrong.

## Tickets

These are independently testable. Segments, manifest bytes, and named publication now exist. Historical search does not.

1. **Segment put.** Done as `ObjectStore`: one new immutable file per batch of new payloads. The same bits do not add a second object. Positive zero and negative zero stay distinct. A digest match with different bits does not publish and does not remove the existing payload. A segment location is not a version id.
2. **Manifest bytes.** Done as `Manifest` (`docs/specs/collection-manifest-v1.md`). A manifest maps each logical id and the collection metric to a content id. It does not store a segment number. Two manifests can name the same content id. Resolving reads each needed segment once. This is not a published name.
3. **Resolve.** Given a manifest and the segments it needs, build a `Collection` whose version-1 encoding matches the collection that was published. Metric and dimension come from the manifest.
4. **Publish.** Sync new segment bytes before the manifest rename. A killed process before rename leaves the previous version resolvable. A kill after rename resolves the new version. State that this is not a power-loss test.
5. **Incremental publish.** Start from 100,000 records, change 5,000 payloads, publish again. The second version resolves to the edited collection. Payload bytes added are the new objects, not a second full copy. The test records the manifest size and does not treat it as zero.
6. **Retention note, no collector.** An object named by a retained manifest is not eligible for deletion. Do not add a deleter in this milestone.

Historical search as a public operation is the following milestone: resolve a named version, then use the existing exact scan. HNSW is not part of these tickets.

## Ticket 13: named publication

`VersionStore` publishes each name as `versions/v-{name}.vfml` (`docs/specs/named-versions-v1.md`). The file is the manifest. The trailer is the manifest content identity. The name is the label. There is no parent pointer.

Objects are resolved before the link. On Unix the object directory is synced after that resolve; a failed sync does not publish the name. Reopening shows which names are visible. It does not prove an earlier failed sync has succeeded, and it is not a power-loss proof. On Windows the standard library still cannot sync a directory. A kill before the link leaves the new name absent. A kill after the link leaves it readable. Listing names does not decode the files. No branches, rollback, or garbage collection are included.
