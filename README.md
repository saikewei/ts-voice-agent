# ts-voice-agent

<p>
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a>
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2021-orange.svg?logo=rust)](Cargo.toml)
[![Docker](https://img.shields.io/badge/Docker-linux%2Famd64-2496ED.svg?logo=docker)](Dockerfile)
[![Build and Deploy](https://github.com/saikewei/ts-voice-agent/actions/workflows/deploy.yml/badge.svg)](.github/workflows/deploy.yml)
[![Release](https://github.com/saikewei/ts-voice-agent/actions/workflows/release.yml/badge.svg)](.github/workflows/release.yml)

An ultra-low-memory resident **TeamSpeak 3** voice AI assistant written in Rust. Engineered to run 24/7 inside a `256m` Docker memory cap on low-power x86 hosts (such as an Intel Celeron N5105 NAS targeting 80-130 MB RSS), with zero external database dependencies out of the box (local atomic JSON persistence + baked-in ~5.5 MB ONNX models) and all Opus audio decoding, keyword spotting, VAD, resampling, and streaming TTS pipelining running in-process—without Python, .NET, or `ffmpeg` subprocesses.

---

## Quick Start (Zero External Dependencies)

### Prerequisites: DashScope API Key

Before starting, obtain an Alibaba Cloud Model Studio (**DashScope**) API Key (`sk-...`) from the [Alibaba Cloud Bailian Console](https://bailian.console.aliyun.com/) (the assistant uses `qwen3.8-omni-flash` for multimodal audio/text chat and `cosyvoice-v2` / `cosyvoice-v3-flash` for streaming TTS & voice cloning).

### Option 1: One-Step Interactive Installer (Recommended)

Supports both **Docker Compose** and **Linux `x86_64` Bare-Metal** (with optional `systemd` service setup), writing `.env` interactively and launching immediately:

```sh
curl -fsSL https://raw.githubusercontent.com/saikewei/ts-voice-agent/main/scripts/install.sh | sh
```

### Option 2: Single-Command `docker run`

The published `linux/amd64` Docker image comes with quantized KWS + Silero VAD models baked into `/app/models`, statically linked `libopus`, and local JSON persistence in `/app/data`:

```sh
docker run -d --name ts-voice-agent --restart unless-stopped \
  -p 127.0.0.1:8095:8095 \
  -v ts-voice-data:/app/data \
  -e TS_SERVER_ADDRESS="your-ts3.example.com:9987" \
  -e DASHSCOPE_API_KEY="sk-your-dashscope-key" \
  ghcr.io/saikewei/ts-voice-agent:latest
```

### Option 3: Docker Compose

1. Download [docker-compose.yml](docker-compose.yml) and [.env.example](.env.example):

   ```sh
   mkdir -p ts-voice-agent && cd ts-voice-agent
   curl -fsSL https://raw.githubusercontent.com/saikewei/ts-voice-agent/main/docker-compose.yml -o docker-compose.yml
   curl -fsSL https://raw.githubusercontent.com/saikewei/ts-voice-agent/main/.env.example -o .env
   ```

2. Edit `.env` (`TS_SERVER_ADDRESS` and `DASHSCOPE_API_KEY` are the only required fields; `TS_STORE_BACKEND=auto` persists reminders, voices, and settings to local JSON files automatically when `REDIS_HOST` is empty).

3. Prepare writable `./data` (container runs as UID `10001`):

   ```sh
   mkdir -p data && sudo chown -R 10001:10001 data
   # Or without root: chmod 777 data
   docker compose up -d
   docker compose logs -f ts-voice-agent
   ```

> **NAS / Redis Production Overlay**: If running alongside Redis Stack and an external NAS models directory, apply [docker-compose.nas.yml](docker-compose.nas.yml):
> `docker compose -f docker-compose.yml -f docker-compose.nas.yml up -d`

### Option 4: Linux `x86_64` Bare-Metal Release Tarball

Download `ts-voice-agent-<tag>-linux-x86_64.tar.gz` from [GitHub Releases](https://github.com/saikewei/ts-voice-agent/releases):

```sh
tar -xzf ts-voice-agent-<tag>-linux-x86_64.tar.gz
cd ts-voice-agent-<tag>-linux-x86_64
cp .env.example .env
# Edit .env with TS_SERVER_ADDRESS and DASHSCOPE_API_KEY
./ts-voice-agent --smoke-test
./ts-voice-agent
```

Runtime requirements: Linux `x86_64` with **`glibc >= 2.35`** (Ubuntu 22.04+ / Debian 12+ / Fedora / Arch), `libstdc++6`, and `ca-certificates` — no Docker, no `libopus0`, no Redis, no Python, and no `ffmpeg`.

### Docker vs Bare-Metal Comparison

| Feature | Docker (`docker run` / Compose) | Linux `x86_64` Bare-Metal |
| :--- | :--- | :--- |
| **Host Requirements** | Docker Engine + Compose v2 | Linux `x86_64`, `glibc >= 2.35`, `libstdc++6`, `ca-certificates` |
| **External DB / Models** | None (baked models + local JSON) | None (bundled `models/` + `lib/` + local JSON) |
| **Memory & Security** | Built-in `256m` cap, `read_only`, `cap_drop: ALL` | Native host execution (optional `systemd` `MemoryMax=256M`) |
| **NAS (`glibc < 2.35`)** | Recommended (`x86-64-v2` static-opus) | Use Docker if NAS OS has older `glibc` |

---

## Key Features

- **Low-Footprint Native Audio Pipeline**: Connects directly as a real TS3 client via `tsclientlib` + `audiopus`, handling 48 kHz <-> 16 kHz resampling and multi-speaker Opus decoding in pure Rust (`x86-64-v2`, no AVX/AVX2 required).
- **Local Offline Wake-Word Spotting & Silero VAD**: Uses `sherpa-onnx` (`wenetspeech-3.3M` Zipformer KWS + Silero VAD) for always-on local wake detection and endpointing before calling cloud APIs, with hot-reloaded `data/keywords.txt` and per-keyword `:score` / `#threshold` sensitivity modifiers. Supports TS3 Whisper direct wake and barge-in interruption during TTS playback.
- **Multimodal Conversational AI (`qwen3.8-omni-flash`)**: Sends native WAV audio or text to the DashScope Responses API with stateful `previous_response_id` session memory, automatic background context compaction, live web search, and tool calling.
- **Streaming Neural TTS (`cosyvoice-v2` / `cosyvoice-v3-flash`)**: Streams sentences token-by-token over DashScope CosyVoice WebSocket and dynamically switches model/voice per turn—or seamlessly mid-reply using inline `<voice:alias>` / `<voice:default>` tags for two-person crosstalk and mini-theater skits.
- **Multi-User Voice Cloning (`cosyvoice-v3-flash`)**: Keeps an in-RAM 15-second rolling speech ring buffer per active speaker (up to 8 LRU speakers, ~3.84 MB cap). Anyone in the TS3 channel can clone their own or another member's voice via natural speech, `#clone`, or the Web Console, with cloned voice metadata persisted in local JSON files (`data/voices.json`) or optional Redis.
- **Rolling Channel Discussion History (`read_recent_channel_audio`)**: Mixes non-whisper TS3 channel speech onto a fixed 60-second RAM-only timeline (~1.92 MB) with speaker turn tracking and silence-compressed WAV export so the AI can listen back on demand when asked *"What were we just talking about?"* or asked to weigh in on recent discussion.
- **Optional Bilibili MV Requesting & Music Bot Control (`TS_MUSIC_BOT_ENABLED`)**: Toggleable integration (off by default in standalone public installs; switchable at runtime via the Web Console). Searches Bilibili via pure-Rust WBI signing, prioritizes clean MVs and user-favorite MV uploaders, verifies exact `BV` IDs against search candidates to prevent hallucination, dispatches `!b v <bvid>` / `!b add <bvid>` and playback controls (`!pause`, `!play`, `!stop`, `!b next`, `!b pre`, `!b clear`) to an external TS3AudioBot with Bilibili plugin, and optionally excludes the music bot's audio stream from voice cloning and channel history.
- **Scheduled Reminders & `#` Chat Commands**: Persistent local JSON (`data/reminders.json`) or optional Redis reminder queue with live channel announcements, plus `#`-prefixed TS3 chat commands that avoid conflicts with `!` music bots and TS3 built-in `/` commands, including non-persistent runtime nickname switching (`#nick`).
- **Embedded Web Console (`:8095`)**: Lightweight Axum single-page control panel with optional Bearer token auth (`TS_WEB_TOKEN`), live status telemetry, runtime toggles, direct speak/ask, reminder queue, voice clone library, nickname & TS3 identity UID modal, and wake-word editor.

---

## Architecture

```mermaid
flowchart LR
    TS["TS3 Server (Opus UDP / Text)"] -->|"Audio Packets"| PERC["audio::perception (KWS / Silero VAD / RollingSpeechBank)"]
    TS -->|"BookEvents & #Commands"| CLIENT["ts3::client Coordinator"]
    PERC -->|"Wake + WAV Utterance"| CLIENT
    CLIENT -->|"Responses API + Audio"| LLM["llm (qwen3.8-omni-flash)"]
    LLM -->|"Streaming Sentences"| TTS["tts::cosyvoice (v2 / v3-flash)"]
    TTS -->|"48 kHz PCM"| PLAY["audio::playback (Opus Encoder)"]
    PLAY -->|"Outbound Audio"| TS
    CLIENT --- STORE["storage (Local JSON / Redis / Memory)"]
    CLIENT --- WEB["web (Axum Console :8095)"]
```

---

## Build & Run from Source

### Prerequisites

- **Rust** toolchain (`cargo` / `rustc`, Edition 2021)
- Native build tools: `pkg-config`, `cmake` (uses bundled static `libopus` when `LIBOPUS_STATIC=1 LIBOPUS_NO_PKG=1`, or system `libopus-dev` / `opus` via Homebrew)
- Prebuilt `sherpa-onnx` **v2.0.3** shared libraries (`libsherpa-onnx-c-api.so` / `.dylib` and `libonnxruntime.so` / `.dylib`), pointed to by `SHERPA_ONNX_LIB_DIR`

```sh
# Fetch ONNX models into models/
sh scripts/fetch-models.sh

# Build release binary for x86-64-v2 Linux targets (e.g., Celeron N5105) with static libopus
LIBOPUS_STATIC=1 LIBOPUS_NO_PKG=1 RUSTFLAGS="-C target-cpu=x86-64-v2" cargo build --release --locked

# Run offline Opus + runtime self-check
cargo run -- --smoke-test

# Start with .env or an explicit TOML file
cargo run --release
cargo run --release -- --config config.toml
```

Available CLI flags:

- `--smoke-test`: Offline libopus roundtrip & runtime version verification (no network or model files required)
- `--healthcheck`: Validates the connection heartbeat file (`TS_HEALTH_FILE` / `TS_HEALTH_MAX_AGE_SECS`) for container health probes
- `--config <PATH>`: Optional TOML config file path (overrides `TS_CONFIG_FILE` / `./config.toml`)

---

## Usage

### Wake Modes & Hot-Reloaded Keywords

Two voice wake paths run in parallel (toggleable via `TS_WAKE_KWS_ENABLED`, `TS_WAKE_WHISPER_ENABLED`, or the Web Console):

1. **Local KWS + Silero VAD**: Continuously listens offline; triggers once a wake rule matches in `data/keywords.txt` (`TS_KEYWORDS_PATH`) and streams the ensuing speech until VAD silence (`TS_VAD_SILENCE_MS`). Editing `data/keywords.txt` is picked up automatically without restart. Example format from [config/keywords.example.txt](config/keywords.example.txt):

   ```text
   x iǎo ài t óng x ué :2.2 #0.15 @小爱同学
   ```

   Optional `:score` boosts matching weight and `#threshold` tunes per-phrase trigger sensitivity (`(0.0, 1.0]`).

2. **TS3 Whisper Wake**: Sending a TS3 voice whisper directly to the bot immediately wakes it (even pre-empting active playback).

### TS3 Chat Commands (`#` Prefix)

Send `#`-prefixed commands in the bot's TS3 channel or private chat. Only `#` is parsed so `!` music bots and TS3 built-in `/` commands never conflict.

| Command | Aliases | Description | Example |
| :--- | :--- | :--- | :--- |
| `#clone [member] [alias]` | `#复刻`, `#克隆` | Clone recent speech (>= 3.0s buffered) from yourself or a channel member via `cosyvoice-v3-flash` | `#clone`<br>`#clone Alice ali` |
| `#voices` | `#voice`, `#音色`, `#声音` | Show active voice, saved cloned voices, pending jobs, and buffered speech durations | `#voices` |
| `#use <alias\|default>` | `#switch`, `#切换` | Switch default reply voice (`default` / `默认` restores `DASHSCOPE_TTS_VOICE`) | `#use ali`<br>`#use default` |
| `#say [@alias] <text>` | `#说话` | Speak text directly via TTS (`@alias` switches one utterance; inline `<voice:alias>` tags enable multi-voice scripts) | `#say Hello`<br>`#say @ali Ready!` |
| `#sayas <alias> <text>` | `#用说` | Speak a single utterance with the specified cloned voice | `#sayas ali Testing` |
| `#theater [topic]` | `#skit`, `#crosstalk`, `#剧场`, `#小剧场`, `#相声`, `#演` | Ask the AI to perform a short crosstalk or channel mini-theater using available voices | `#theater`<br>`#theater gaming night` |
| `#delvoice <alias>` | `#deletevoice`, `#删除音色` | Delete a cloned voice locally and from DashScope | `#delvoice ali` |
| `#nick <name\|reset>` | `#nickname`, `#rename`, `#改名`, `#昵称` | Temporarily change the bot's TS3 nickname (3-30 chars; resets to `TS_NICKNAME` on restart) | `#nick XiaoAi 2.0`<br>`#nick reset` |
| `#vol [value\|+N\|-N\|up\|down\|mute\|reset]` | `#volume`, `#音量` | Show or adjust live playback volume (`0..=100`, default `50`; takes effect immediately per frame) | `#vol`<br>`#vol 80`<br>`#vol +10` |
| `#song <query>` | `#点歌`, `#music` | Search Bilibili for clean MVs (boosting preferred uploaders) and send `!b v <bvid>` to play immediately | `#song 周杰伦 晴天` |
| `#addsong <query>` | `#加歌`, `#加入队列` | Search Bilibili and add the best MV match to the Bilibili queue (`!b add <bvid>`) | `#addsong 晴天` |
| `#mctrl <action>` | `#音响`, `#切歌`, `#上一首`, `#暂停音乐`, `#继续播放`, `#停止音乐` | Send playback control commands (`pause` / `play` / `next` / `prev` / `stop` / `clear`) to the music bot | `#mctrl pause`<br>`#切歌`<br>`#上一首` |
| `#biliup [list\|add\|del <up>]` | `#mvup` | Manage favorite MV Bilibili uploaders (nickname or UID) | `#biliup add 音乐私藏馆` |
| `#stop` | `#闭嘴`, `#停止` | Abort active turn and stop audio playback immediately | `#stop` |
| `#clear` | `#清空`, `#重置` | Clear conversation session context (`previous_response_id` & compacted summary) | `#clear` |
| `#help` | `#帮助`, `#指令` | Display chat command reference | `#help` |

### Natural Voice Examples

After waking the assistant by voice:
- *"Remind me to drink water in 5 minutes."* / *"List my reminders."*
- *"Clone my voice and name it Bob."* / *"Clone Alice's voice."*
- *"What voices are available?"* / *"Switch back to your default voice."*
- *"Say hello to everyone using Bob's voice."*
- *"Perform a short comedy crosstalk skit using Alice and Bob's voices."*
- *"What were we just talking about? What do you think?"*
- *"Play Jay Chou's Qing Tian."* / *"Switch to another version."* / *"Pause the music."* / *"Skip to the next song."* / *"Add that uploader to favorites."*
- *"Clear our conversation history."*

### Embedded Web Console & API

When `TS_WEB_ENABLED=true`, the embedded Axum UI is served on `TS_WEB_LISTEN` (bound on host to `127.0.0.1:8095` in Docker). If `TS_WEB_TOKEN` is set, all `/api/*` endpoints require `Authorization: Bearer <TS_WEB_TOKEN>`.

- `GET /` — Single-page Web Console
- `GET /api/status` & `POST /api/switches` — Live connection/memory telemetry and runtime feature switches
- `POST /api/volume` — Adjust live playback volume (`0..=100`, `delta`, or `reset: true`)
- `POST /api/nickname` — Live non-persistent TS3 nickname update (`{"nickname":"..."}` or `"reset"`)
- `POST /api/identity` — Regenerate or import a persistent TS3 identity UID (`.ini`, `counterV...`, or JSON) and immediately reconnect
- `POST /api/stop`, `POST /api/speak`, `POST /api/ask` — Playback stop, direct TTS speak (with optional `voice`), and simulated AI turn
- `POST /api/context/clear`, `POST /api/context/compact` — Session memory reset and manual compaction
- `GET/POST /api/reminders`, `DELETE /api/reminders/{id}` — Reminder queue management
- `GET/PUT /api/keywords` — Validate against `tokens.txt` and hot-reload `keywords.txt`
- `GET /api/voices`, `POST /api/voices/clone`, `POST /api/voices/active`, `DELETE /api/voices/{alias}` — Manage cloned voices and buffered speakers
- `GET /api/music`, `POST /api/music/search`, `POST /api/music/play`, `POST /api/music/control`, `POST/DELETE /api/music/ups`, `POST /api/music/settings` — Search Bilibili MVs, dispatch music bot commands, manage favorite uploaders, and set audio exclusion rules

---

## Configuration

Configuration loads with precedence **`Environment Variables > TOML file (--config / TS_CONFIG_FILE / ./config.toml) > Defaults`**. See [.env.example](.env.example) and [config.example.toml](config.example.toml) for the full list.

| Category | Key Variables | Defaults / Notes |
| :--- | :--- | :--- |
| **TS3 Connection** | `TS_SERVER_ADDRESS`, `TS_SERVER_PASSWORD`, `TS_CHANNEL`, `TS_CHANNEL_ID`, `TS_CHANNEL_PASSWORD`, `TS_NICKNAME` | Required address; `TS_NICKNAME` 3-30 chars (default `小爱同学`) |
| **Identity & Health** | `TS_DATA_DIR`, `TS_IDENTITY_PATH`, `TS_IDENTITY_SECURITY_LEVEL`, `TS_HEALTH_FILE`, `TS_HEALTH_MAX_AGE_SECS` | `data/`, `data/identity.key`, level `8`, `/tmp/ts-voice-agent-healthy` (`30`s) |
| **Wake, KWS & VAD** | `TS_WAKE_KWS_ENABLED`, `TS_WAKE_WHISPER_ENABLED`, `TS_MODELS_DIR`, `TS_KEYWORDS_PATH`, `TS_KWS_SCORE`, `TS_KWS_THRESHOLD`, `TS_VAD_THRESHOLD`, `TS_VAD_SILENCE_MS`, `TS_MAX_RECORD_SECS` | KWS `2.0`/`0.15`, VAD `0.5`/`1200`ms silence, max `15`s utterance |
| **LLM & Context** | `DASHSCOPE_API_KEY`, `DASHSCOPE_CHAT_MODEL`, `TS_LLM_ENABLE_SEARCH`, `TS_CONTEXT_WINDOW_SECS`, `TS_CONTEXT_MAX_TURNS`, `TS_CONTEXT_MAX_TOKENS` | `qwen3.8-omni-flash`, `900`s idle window, `20` turns, `16000` tokens |
| **TTS & Voice Clone** | `DASHSCOPE_TTS_MODEL`, `DASHSCOPE_TTS_VOICE`, `DASHSCOPE_TTS_SAMPLE_RATE`, `TS_VOICE_CLONE_ENABLED`, `TS_VOICE_CLONE_MODEL`, `DASHSCOPE_VOICE_ENROLLMENT_URL` | `cosyvoice-v2` (`longxiaochun_v2`, `48000` Hz), clone model `cosyvoice-v3-flash` |
| **Channel Audio History** | `TS_CHANNEL_HISTORY_ENABLED`, `TS_CHANNEL_HISTORY_SECS` | `true`, `60`s rolling window (`10..=120`s, RAM-only) |
| **Bilibili Music & Bot Control** | `TS_MUSIC_BOT_ENABLED`, `TS_BILI_COOKIE`, `TS_BILI_PREFERRED_UPS`, `TS_MUSIC_BOT_PLAY_PREFIX`, `TS_MUSIC_BOT_ADD_PREFIX`, `TS_MUSIC_BOT_PAUSE_CMD`, `TS_MUSIC_BOT_RESUME_CMD`, `TS_MUSIC_BOT_STOP_CMD`, `TS_MUSIC_BOT_NEXT_CMD`, `TS_MUSIC_BOT_PREV_CMD`, `TS_MUSIC_BOT_CLEAR_CMD`, `TS_MUSIC_BOT_NICKNAME` | `false` in standalone Docker / Compose / installer (`true` Rust default & NAS overlay); defaults `!b v`, `!b add`, `!pause`, `!play`, `!stop`, `!b next`, `!b pre`, `!b clear` |
| **Storage (`file` / `redis`)** | `TS_STORE_BACKEND` (`TS_REMINDER_STORE` alias), `REDIS_HOST`, `REDIS_PORT`, `REDIS_PASSWORD`, `REDIS_DB`, `REDIS_KEY_PREFIX` | `auto` (`redis` if `REDIS_HOST` set, else local JSON files in `TS_DATA_DIR`), DB `3`, prefix `ts_voice_agent` |
| **Web Console** | `TS_WEB_ENABLED`, `TS_WEB_LISTEN`, `TS_WEB_PORT`, `TS_WEB_TOKEN` | `true`, `127.0.0.1:8095` (Docker exposes loopback `8095`), optional Bearer auth |
| **Diagnostics** | `TS_ECHO_MODE`, `TS_LOG_TS_COMMANDS`, `ORT_NUM_THREADS`, `OMP_NUM_THREADS` | `false`, single-threaded ORT/OMP (`1`) |

---

## Privacy & Security

- **RAM-Only Rolling Speech & Channel History Buffers**: Both `RollingSpeechBank` (per-speaker ~3.84 MB cap) and `ChannelAudioHistory` (60s mixed timeline ~1.92 MB, excluding TS3 whispers) stay strictly in memory, are **never written to disk or Redis**, are cleared on disconnect or when toggled off, and are sent to DashScope **only** when someone triggers voice cloning or asks the AI to recall recent channel discussion.
- **No Unauthenticated Public Exposure by Default**: [docker-compose.yml](docker-compose.yml) binds port `8095` strictly to `127.0.0.1`. Use Tailscale Serve or an authenticated reverse proxy alongside `TS_WEB_TOKEN` for remote access.
- See [SECURITY.md](SECURITY.md) for vulnerability reporting and credential hygiene.

---

## CI/CD & Development

Two GitHub Actions workflows share the single `dev -> main` codebase:

- **NAS Production Deploy** ([.github/workflows/deploy.yml](.github/workflows/deploy.yml), triggers on push to `main`):
  1. Validates both standalone [docker-compose.yml](docker-compose.yml) and NAS overlay [docker-compose.nas.yml](docker-compose.nas.yml), plus shell scripts (`scripts/deploy.sh`, `scripts/fetch-models.sh`, `scripts/install.sh`).
  2. Runs `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test --locked`.
  3. Builds the self-contained `linux/amd64` container image (`x86-64-v2`, static `libopus`, baked models) and verifies `--smoke-test` inside a read-only `256m` container.
  4. Publishes to GHCR (with optional ACR mirror) and deploys to the target NAS over Tailscale + SSH.
- **Public Releases** ([.github/workflows/release.yml](.github/workflows/release.yml), triggers on `v*` tags or `workflow_dispatch`):
  1. Publishes versioned & `latest` self-contained `linux/amd64` Docker images to GHCR.
  2. Builds a portable `ts-voice-agent-<tag>-linux-x86_64.tar.gz` bundle on Ubuntu 22.04 (`glibc 2.35`, static `libopus`, `patchelf` `$ORIGIN` RPATH, ~5.5 MB ONNX models), verifies it cleanly inside `ubuntu:22.04`, and attaches it with `.sha256` checksums to GitHub Releases.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines and local test commands.

---

## Acknowledgments & License

Built with [tsclientlib](https://github.com/ReSpeak/tsclientlib), [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), [Silero VAD](https://github.com/snakers4/silero-vad), [audiopus](https://github.com/Lakelezz/audiopus), [axum](https://github.com/tokio-rs/axum), and Alibaba Cloud DashScope (Qwen & CosyVoice).

Licensed under the [MIT License](LICENSE).
