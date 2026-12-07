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

# Stage 2: Base Rust toolchain with cargo-chef and native build deps.
FROM lukemathwalker/cargo-chef:latest-rust-1-bookworm AS chef
WORKDIR /src

RUN apt-get update && apt-get install -y --no-install-recommends \
        pkg-config \
        libopus-dev \
        cmake \
    && rm -rf /var/lib/apt/lists/*

COPY --from=sherpa-libs /opt/sherpa-onnx /opt/sherpa-onnx

# Lock target CPU to x86-64-v2 (SSE4.2, no AVX/AVX2) for Celeron N5105 compatibility.
ENV RUSTFLAGS="-C target-cpu=x86-64-v2" \
    SHERPA_ONNX_LIB_DIR="/opt/sherpa-onnx/lib"

# Stage 3: Compute dependency recipe for caching third-party crates.
FROM chef AS planner
COPY Cargo.toml Cargo.lock build.rs ./
COPY src ./src
RUN cargo chef prepare --recipe-path recipe.json

# Stage 4: Build dependencies cleanly and then compile ts-voice-agent.
FROM chef AS builder
COPY --from=planner /src/recipe.json recipe.json
RUN cargo chef cook --release --recipe-path recipe.json

COPY Cargo.toml Cargo.lock build.rs ./
COPY src ./src
RUN cargo build --release --locked

# Stage 5: Minimal non-root Debian Bookworm runtime image.
FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        tzdata \
        libopus0 \
        libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=sherpa-libs /opt/sherpa-onnx-runtime/ /usr/local/lib/
RUN ldconfig

RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --home-dir /app --shell /usr/sbin/nologin app \
    && mkdir -p /app/data /app/models \
    && chown -R 10001:10001 /app

WORKDIR /app
COPY --from=builder /src/target/release/ts-voice-agent /app/ts-voice-agent
RUN chmod 0755 /app/ts-voice-agent

ENV TZ=Asia/Shanghai \
    OMP_NUM_THREADS=1 \
    ORT_NUM_THREADS=1 \
    TS_HEALTH_FILE=/tmp/ts-voice-agent-healthy

USER 10001:10001
EXPOSE 8095
ENTRYPOINT ["/app/ts-voice-agent"]
