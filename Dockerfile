# syntax=docker/dockerfile:1

ARG SHERPA_ONNX_VERSION=2.0.3

# Stage 1: Fetch prebuilt generic linux-x64 sherpa-onnx + onnxruntime shared libs.
# Using generic x64 prebuilt binaries avoids AVX/AVX2-only instructions on Celeron N5105.
FROM debian:bookworm-slim AS sherpa-libs
ARG SHERPA_ONNX_VERSION

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        bzip2 \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /opt/sherpa-onnx /opt/sherpa-onnx-runtime \
    && curl -fL --retry 5 --retry-delay 3 --retry-all-errors \
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/v${SHERPA_ONNX_VERSION}/sherpa-onnx-v${SHERPA_ONNX_VERSION}-linux-x64-shared-lib.tar.bz2" \
        -o /tmp/sherpa-onnx.tar.bz2 \
    && tar -xjf /tmp/sherpa-onnx.tar.bz2 --strip-components=1 -C /opt/sherpa-onnx \
    && rm -f /tmp/sherpa-onnx.tar.bz2 \
    && cp -a /opt/sherpa-onnx/lib/lib*.so* /opt/sherpa-onnx-runtime/ \
    && test -e /opt/sherpa-onnx-runtime/libsherpa-onnx-c-api.so \
    && test -e /opt/sherpa-onnx-runtime/libonnxruntime.so

# Stage 2: Fetch and trim minimal int8 KWS + Silero VAD ONNX models (~5.5 MB).
FROM debian:bookworm-slim AS model-assets

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        bzip2 \
    && rm -rf /var/lib/apt/lists/*

RUN KWS_NAME="sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01" \
    && mkdir -p /tmp/models /opt/models/"${KWS_NAME}" \
    && curl -fL --retry 5 --retry-delay 3 --retry-all-errors \
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/${KWS_NAME}.tar.bz2" \
        -o /tmp/kws.tar.bz2 \
    && tar -xjf /tmp/kws.tar.bz2 -C /tmp/models \
    && curl -fL --retry 5 --retry-delay 3 --retry-all-errors \
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx" \
        -o /opt/models/silero_vad.onnx \
    && cp "/tmp/models/${KWS_NAME}/encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx" "/opt/models/${KWS_NAME}/" \
    && cp "/tmp/models/${KWS_NAME}/decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx" "/opt/models/${KWS_NAME}/" \
    && cp "/tmp/models/${KWS_NAME}/joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx" "/opt/models/${KWS_NAME}/" \
    && cp "/tmp/models/${KWS_NAME}/tokens.txt" "/opt/models/${KWS_NAME}/" \
    && rm -rf /tmp/models /tmp/kws.tar.bz2 \
    && test -s /opt/models/silero_vad.onnx \
    && test -s "/opt/models/${KWS_NAME}/tokens.txt"

# Stage 3: Base Rust toolchain with cargo-chef and native build deps (bundled static libopus).
FROM lukemathwalker/cargo-chef:latest-rust-1-bookworm AS chef
WORKDIR /src

RUN apt-get update && apt-get install -y --no-install-recommends \
        pkg-config \
        cmake \
    && rm -rf /var/lib/apt/lists/*

COPY --from=sherpa-libs /opt/sherpa-onnx /opt/sherpa-onnx

# Lock target CPU to x86-64-v2 (SSE4.2, no AVX/AVX2) and link libopus statically.
ENV RUSTFLAGS="-C target-cpu=x86-64-v2" \
    SHERPA_ONNX_LIB_DIR="/opt/sherpa-onnx/lib" \
    LIBOPUS_STATIC=1 \
    LIBOPUS_NO_PKG=1 \
    CMAKE_POLICY_VERSION_MINIMUM=3.5

# Stage 4: Compute dependency recipe for caching third-party crates.
FROM chef AS planner
COPY Cargo.toml Cargo.lock build.rs ./
COPY src ./src
RUN cargo chef prepare --recipe-path recipe.json

# Stage 5: Build dependencies cleanly and then compile ts-voice-agent.
FROM chef AS builder
COPY --from=planner /src/recipe.json recipe.json
RUN cargo chef cook --release --recipe-path recipe.json

COPY Cargo.toml Cargo.lock build.rs ./
COPY src ./src
RUN cargo build --release --locked

# Stage 6: Self-contained non-root Debian Bookworm runtime image.
FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        tzdata \
        libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=sherpa-libs /opt/sherpa-onnx-runtime/ /usr/local/lib/
RUN ldconfig

RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --home-dir /app --shell /usr/sbin/nologin app \
    && mkdir -p /app/data /app/models \
    && chown -R 10001:10001 /app

WORKDIR /app
COPY --from=model-assets --chown=10001:10001 /opt/models/ /app/models/
COPY --from=builder /src/target/release/ts-voice-agent /app/ts-voice-agent
RUN chmod 0755 /app/ts-voice-agent

ENV TZ=Asia/Shanghai \
    OMP_NUM_THREADS=1 \
    ORT_NUM_THREADS=1 \
    TS_DATA_DIR=/app/data \
    TS_MODELS_DIR=/app/models \
    TS_HEALTH_FILE=/tmp/ts-voice-agent-healthy \
    TS_WEB_LISTEN=0.0.0.0:8095 \
    TS_MUSIC_BOT_ENABLED=false

USER 10001:10001
EXPOSE 8095
ENTRYPOINT ["/app/ts-voice-agent"]
