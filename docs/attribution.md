# Attribution and licensing

VectorForge is Apache-2.0. See the root `LICENSE`.

The default build includes an internally maintained copy of TurboVec 1.1.2
from `https://github.com/RyanCodrai/turbovec` revision
`c3b043b992290ff223b903046af7f6683768241c`. That crate is MIT-licensed.
Copyright remains with Ryan Codrai. The copied `LICENSE` is
`crates/turbovec/LICENSE`. Provenance is recorded in
`crates/turbovec/UPSTREAM.md`.

TurboVec implements compressed search derived from TurboQuant-style methods,
described in the [Phase 7 research record](research/advanced-search-phase7a.md).
The VectorForge integration includes ForgeStore, ForgeExact reranking,
derived-index lifecycle, ForgeHistory, and explicit Fast, Standard,
ForgePrecision and ForgeExact search policies.
ForgeSearch is the internally maintained TurboVec-derived engine.
ForgeAdaptive remains a research feature of the internal crate.
ForgeRouter is reserved and is not implemented. Official names are in
`docs/branding.md`.

The research copy in `benchmarks/native-compressed-vendored` is the same
upstream source, kept as Phase 2 through 5 evidence. It is not the production
dependency.

Direct TurboVec dependencies and their licenses, from the locked default
tree:

| Crate | License |
| --- | --- |
| turbovec 1.1.2 | MIT |
| ordered-float 4.6.0 | MIT |
| rand 0.8.8 | MIT OR Apache-2.0 |
| rand_chacha 0.3.1 | MIT OR Apache-2.0 |
| rayon 1.12.0 | MIT OR Apache-2.0 |
| statrs 0.17.1 | MIT |
| sha2 0.11.3 | MIT OR Apache-2.0 |

The transitive graph also includes MIT, Apache-2.0, BSD-2-Clause,
BSD-3-Clause, Zlib and Unicode-3.0 licensed crates. `paste` 1.0.15 is
unmaintained (RUSTSEC-2024-0436), an informational advisory rather than a
runtime vulnerability. `--no-default-features` leaves only `sha2` and its
MIT/Apache-2.0 dependencies.

The root `Cargo.lock` no longer records a git source for TurboVec. The
parity harness still fetches the pinned git crate so external-versus-internal
numerical comparison remains possible.
