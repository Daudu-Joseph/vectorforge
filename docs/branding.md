# Official component names

These names are the public-alpha vocabulary. Source identifiers stay
unchanged until after validation.

| Name | Meaning |
| --- | --- |
| ForgeSearch | Internally maintained TurboVec-derived search engine |
| ForgeAdaptive | Adaptive candidate collection |
| ForgePrecision | Formerly Method D: compressed shortlist, then sequential `f64` rerank |
| ForgeExact | Authoritative exact search |
| ForgeHistory | Historical search over named versions |
| ForgeStore | Content-addressed object storage |
| ForgeRouter | Reserved for future intelligent routing. Not implemented |

ForgeSearch is VectorForge's integration of TurboVec 1.1.2 from revision
`c3b043b992290ff223b903046af7f6683768241c`. TurboVec and TurboQuant remain
upstream work by Ryan Codrai. The internal crate stays MIT-licensed.
VectorForge stays Apache-2.0.

Research notes keep their historical terms, including Method D, TurboVec
and adaptive collector. Public APIs remain `SearchPolicy`,
`TurboVecIndex`, `TurboVecVersionedIndex`, `Collection::search` and
`VersionStore::search_version`.
