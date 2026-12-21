# Contributing

The library provides exact search and an optional-by-feature, default-enabled
TurboVec accelerated API. The licence is Apache-2.0. See `LICENSE` and
`docs/production-integration.md` for the pinned third-party dependency review.

## Workflow

`main` holds reviewed work. Use a short branch for one change. Commit messages say why, in plain English.

A substantial change goes through a pull request. CI runs format, Clippy, tests, and a build on Linux and Windows. Those checks use `Cargo.lock`. Review the diff. The maintainer merges. Do not push to `main` to skip that.

Automated checks passing with zero tests only means the package builds.

## One implementation task

1. Agree the observable result before writing code.
2. Write a failing test when that is practical.
3. Implement the smallest correct change. The standard library remains the
   default for canonical storage and exact scoring; TurboVec is the pinned
   accelerated backend when the default feature is enabled.
4. Run `cargo fmt -p vectorforge -- --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked`, and `cargo build --locked`.
5. Read the diff.
6. Explain the behaviour and wait for approval.
7. Commit only after that approval.

Do not add a crate, a network service, or a secret to CI without asking. Do not claim a speed result from one untuned run.
