# Advanced search research, Phase 7G-R cloud review

> Historical GitHub Actions links identify private development runs in `Daudu-Joseph/vectorforge-development` and are not publicly accessible. The preserved public benchmark matrix and artifacts are documented in [`the benchmark archive`](../benchmarks/run-50678640229/README.md).

This note records the single authorized Phase 7G-R cloud
validation. It is not a production change, a safety sign-off, or
a release. Default VectorForge search behaviour is unchanged.

The correction commit is
`a27dd01ed8ee5b1f4fef904ad9a95646521f64aa`. The failed Phase 7G
run remains
[50327502168](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50327502168)
on commit `944f4eaa4822e94039447bf7101125463f752689`. The failed-run
review remains `54d786463bbb02406f7a6b5e87dc53840f2e18fc`.

## 1. Job

The maintainer confirmed that sufficient included GitHub Actions
allowance remains and that additional paid spending is blocked.
Billing settings and token permissions were not changed.

The single authorized job is workflow_dispatch run
[50388576953](https://github.com/Daudu-Joseph/vectorforge-development/actions/runs/50388576953)
on commit `a27dd01ed8ee5b1f4fef904ad9a95646521f64aa`. No second
job was dispatched. The job was not retried to obtain a
different processor.

Job wall time was 8 min 9 s, from 21:07:26Z to 21:15:35Z. The
runner was an AMD EPYC 7763 with 2 vCPU, 8,122,960 kB RAM, AVX2
and FMA, and without AVX-512. The harness reported
`kernel=Avx2`, `avx512f=false`, `threads=2`, planes env unset.

Artifacts are under
`[local path redacted]`. The log ends in
`incomplete,missing=preflight_layout rows=32768 layout=planes`,
not `complete`.

## 2. Preflight

This host cannot take the 4-bit planes layout. Preflight
therefore recorded `preflight_require_planes=false` and
`layout=classic` at both 32,768 and 50,000 vectors.

On that classic cache:

- Packed rows were dropped after add, then reconstructed.
- Research compressed top-k at budgets 10 and 8,000 matched a
  classic-layout child reference in set, order and scores.
- Production search ran.
- Add, remove, calibrate and lazy append left the derived
  classic cache empty, as expected on a classic cache.
- Native planes search was not exercised.

The 50,000-vector classic preflight measured packed-row
reconstruction at 71.207 ms, cold compressed top-k at 2.652 ms,
and warm compressed top-k at 2.485 ms. Derived classic bytes
were 0. Packed rows were 19,200,000 bytes. Peak RSS during that
preflight was 478,636 kB.

The cloud script required planes markers after the matrix. That
check failed. The preflight process itself did not stop the
matrix when AVX-512 was absent. That is a methodology gap: a
non-AVX-512 runner should have stopped before the 4,096-vector
steps.

## 3. What this run did not validate

This run did not construct a native planes cache, reconstruct
packed rows from a planes cache, rebuild the derived classic
cache, or run native planes search. The layout bug that failed
run 50327502168 remains unvalidated on AVX-512. The derived
classic cache of 19,206,144 bytes was not allocated on this
host.

## 4. Classic-layout matrix on this runner

The matrix did run on the classic AVX2 path. Those numbers are
not a planes-layout claim and are not a substitute for the
missing AVX-512 validation.

Collector parity held at every printed budget. On 50,000
clustered vectors the buffered collector stayed near 3.4 ms at
budget 8,000, while the production heap took 120.232 ms. The
large-candidate regression did not return on this classic path.

Clustered 50,000-vector Method D, sequential canonical scores:

```text
phase7g_d_sign size=2000 recall=0.9900 e2e_p50_ms=5.401
phase7g_d_sign size=3000 recall=1.0000 e2e_p50_ms=6.295
phase7g_d_faithful4 size=2000 recall=0.9920 e2e_p50_ms=9.012
phase7g_d_sign_simd_verify size=4000 printed_recall=1.0000 e2e_p50_ms=5.074
# printed_recall was copied from sequential Method D size 4000;
# it was not measured from the verified hits.
upstream_tv4 budget=500 recall=0.9060 e2e_p50_ms=4.877
exact_f64 recall=1.0000 e2e_p50_ms=78.638
```

Near 50,000-vector Method D needed a larger candidate set:
faithful 4-bit size 2,000 reached recall 0.9940 at 9.233 ms.
Historical budget 500 stayed at recall 0.9010 clustered and
0.2370 near. Canonical storage was 153,600,000 bytes. Persistent
TurboVec bytes were 19,400,000. Isolated buffered 8,000 RSS was
626,820 kB.

On this classic AVX2 sample, clustered Method D reached at least
99% recall below 10 ms. The 5 ms stretch was not met by the
canonical clustered sign path at size 2,000. These objective
readings apply only to this AVX2 classic-layout run.

## 5. Outstanding validation

Still required on AVX-512:

- Native planes cache construction at 32,768 and 50,000 × 768.
- Packed-row reconstruction from that planes cache.
- Derived classic-cache reconstruction and its cold cost.
- Research compressed top-k against that derived cache.
- Native production planes search.
- Preflight that stops the matrix when planes markers are
  absent.

Do not retry this job to obtain an AVX-512 processor. Do not
change production defaults. Do not treat the AVX2 matrix as
planes-layout evidence.
