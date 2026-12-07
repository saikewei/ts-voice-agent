# AGENTS.md -- Project Conventions for ts-voice-agent

## 1. Overview

Ultra-low-memory resident TeamSpeak 3 voice AI assistant written in Rust.
Target production host is a Celeron N5105 NAS running Docker (`mem_limit: 256m`, target RSS 80-130 MB).

## 2. Hard Constraints & Security Boundaries

- **Target CPU (`x86-64-v2`)**: The production NAS (Intel Celeron N5105) has **no AVX and no AVX2**.
  Linux release builds MUST set `RUSTFLAGS="-C target-cpu=x86-64-v2"` and never use `-C target-cpu=native`.
- **No compilation on NAS**: The NAS only pulls and runs prebuilt Docker images.
- **No heavy runtimes**: Do not introduce Python, .NET, or `ffmpeg` subprocesses. All audio processing happens in-process.
- **Secrets stay out of git**: Never commit `.env*`, `config.toml`, `data/`, `models/`, or `tmp/`.
  Never read, print, or log `.env` files or password/API key values.
- **Deploy via CI**: Do not manually mutate production container state on the NAS unless CI is unavailable.

## 3. Git Workflow & Coding Discipline

- **Branch discipline**: Commit only on `dev`. `main` accepts only user-approved merges; never rewrite history.
- **Author identity**: `saikewei <saikewei27@gmail.com>`.
- **Commit format**: Use English (ASCII) commit messages with prefixes:
  `feat | fix | perf | test | ci | style | docs | chore`.
- **Code comments**: All code comments and docstrings must be in English (ASCII).

## 4. Verification Commands

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo run -- --smoke-test
```
