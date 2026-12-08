# Contributing to ts-voice-agent

Thank you for your interest in contributing to `ts-voice-agent`. Please review the repository conventions below before opening a pull request.

## Branch Workflow & Commits

- **Branches**: Develop and commit on `dev`. The `main` branch only accepts reviewed, fast-forward/approved merges for production releases. Never rewrite published history.
- **Commit Messages**: Write commit messages in **English (ASCII)** using a conventional prefix:
  `feat | fix | perf | test | ci | style | docs | chore`
  (e.g., `feat: add runtime TS3 nickname update via #nick and web console`).
- **Code Comments & Docstrings**: All source comments and docstrings must be written in English (ASCII).

## Engineering & Runtime Constraints

`ts-voice-agent` is engineered to stay resident inside a `256m` memory limit on an Intel Celeron N5105 NAS (targeting 80-130 MB RSS):

- **Target CPU (`x86-64-v2`)**: The N5105 lacks AVX and AVX2 instructions. Linux release builds must use `RUSTFLAGS="-C target-cpu=x86-64-v2"` (and never `-C target-cpu=native`).
- **In-Process Audio Only**: Do not introduce Python, .NET, `ffmpeg`, or similar external subprocesses. All Opus, resampling, KWS, VAD, and WAV handling runs in-process.
- **Memory & Threading Hygiene**: Avoid heavy ORT/parallel model allocations or unbounded audio buffers. Note that existing ONNX Runtime (`sherpa-onnx`) tests share a global singleton logger and should not race concurrently across separate unit tests.
- **Secrets Discipline**: Never commit `.env*`, `config.toml`, `data/`, `models/`, or `tmp/`. Never log API keys, passwords, or Bearer tokens.

## Verification Checklist

Run all checks locally before submitting changes:

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --locked
cargo run -- --smoke-test
docker compose --env-file /dev/null config --quiet
```

The optional live DashScope integration test (`live_dashscope_e2e_text_search_reminder_audio_and_tts`) is `#[ignore]`d by default and requires a valid `DASHSCOPE_API_KEY` in `.env` when run explicitly with `cargo test -- --ignored`.
