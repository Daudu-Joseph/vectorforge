# Phase 7F embedding-dataset provenance

Phase 7F identifies licensed real-world embedding sets that could
later test selective exact search. None of these sets was downloaded
or scored in this checkpoint. Synthetic fixtures remain the only
measured data.

`docs/research/benchmark-methodology.md` already requires generated
vectors first. A public set is used only after a separate approval,
and the files stay outside the source tree.

## Candidate sets

| Set | What it is | Licence / terms to verify before use | Why it is listed |
| --- | --- | --- | --- |
| SIFT1M / TEXMEX | 128-d SIFT descriptors, 1,000,000 base vectors | Confirm the current TEXMEX terms and citation before download | Standard ANN fixture; not a text embedding |
| GloVe 6B | 50-d to 300-d word vectors from Wikipedia and Gigaword | Confirm the Stanford GloVe distribution terms before download | Dense text embeddings with a public source |
| ANN-Benchmarks GloVe-100 | Pre-normalized GloVe vectors used by ANN-Benchmarks | Confirm both the GloVe terms and the ANN-Benchmarks packaging terms | Held-out queries and published neighbour lists |
| dbPedia OpenAI embeddings in ANN-Benchmarks | 1536-d text embeddings | Confirm the dataset card, OpenAI terms, and ANN-Benchmarks packaging before any copy | Closer to the 768-d research dimension than SIFT |

## Rules before use

1. Record the URL, version, licence, checksum, dimension, metric, and
   query split in the research note.
2. Store the files under the machine dataset directory, not in git.
3. Do not claim recall or latency on a set that was not run.
4. Keep the synthetic clustered, near-identical, spread, duplicate,
   magnitude, historical, and selective fixtures as the matched
   comparison until a licensed set is approved.

No checksum is recorded here because no file was fetched.
