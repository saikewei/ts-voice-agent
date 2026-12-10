# ts-voice-agent

<p>
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2021-orange.svg?logo=rust)](Cargo.toml)
[![Docker](https://img.shields.io/badge/Docker-linux%2Famd64-2496ED.svg?logo=docker)](Dockerfile)
[![Build and Deploy](https://github.com/saikewei/ts-voice-agent/actions/workflows/deploy.yml/badge.svg)](.github/workflows/deploy.yml)
[![Release](https://github.com/saikewei/ts-voice-agent/actions/workflows/release.yml/badge.svg)](.github/workflows/release.yml)

使用 Rust 编写的超低内存常驻 **TeamSpeak 3** 语音 AI 助手。专为低功耗 x86 主机（如 Intel Celeron N5105 NAS）7x24 小时运行而设计，在 `256m` Docker 内存上限内稳定运行（目标 RSS 80-130 MB）；默认**零外部数据库依赖**（本地原子 JSON 持久化 + 内置约 5.5 MB ONNX 模型），Opus 编解码、离线唤醒词检测、VAD 断句、重采样与流式 TTS 播报全部进程内完成，无需 Python、.NET 或 `ffmpeg` 子进程。

---

## 快速开始（零外部依赖，开箱即用）

### 准备工作：获取阿里云百炼 DashScope API Key

启动前请前往 [阿里云百炼控制台](https://bailian.console.aliyun.com/) 开通并获取一个 **DashScope API Key**（形如 `sk-...`），项目对话使用 `qwen3.8-omni-flash`，流式语音合成与声音复刻使用 `cosyvoice-v2` / `cosyvoice-v3-flash`。

### 方式一：一键交互安装脚本（推荐）

自动识别/选择 **Docker Compose** 或 **Linux `x86_64` 裸装**（支持自动生成 `systemd` 服务），交互写入 `.env` 后直接启动：

```sh
curl -fsSL https://raw.githubusercontent.com/saikewei/ts-voice-agent/main/scripts/install.sh | sh
```

### 方式二：单条 `docker run` 直接启动

官方 `linux/amd64` 镜像已内置裁剪后的量化 KWS + Silero VAD 模型（`/app/models`）、静态链接 `libopus`，并将数据自动持久化到 `/app/data` 本地 JSON 文件，无需额外挂载模型或启动 Redis：

```sh
docker run -d --name ts-voice-agent --restart unless-stopped \
  -p 127.0.0.1:8095:8095 \
  -v ts-voice-data:/app/data \
  -e TS_SERVER_ADDRESS="your-ts3.example.com:9987" \
  -e DASHSCOPE_API_KEY="sk-your-dashscope-key" \
  ghcr.io/saikewei/ts-voice-agent:latest
```

### 方式三：Docker Compose 部署

1. 下载 [docker-compose.yml](docker-compose.yml) 与 [.env.example](.env.example)：

   ```sh
   mkdir -p ts-voice-agent && cd ts-voice-agent
   curl -fsSL https://raw.githubusercontent.com/saikewei/ts-voice-agent/main/docker-compose.yml -o docker-compose.yml
   curl -fsSL https://raw.githubusercontent.com/saikewei/ts-voice-agent/main/.env.example -o .env
   ```

2. 编辑 `.env`（只需必填 `TS_SERVER_ADDRESS` 与 `DASHSCOPE_API_KEY`；留空 `REDIS_HOST` 时 `TS_STORE_BACKEND=auto` 会自动使用本地 JSON 持久化）。

3. 准备可写的数据目录 `./data`（容器以非 root UID `10001` 运行）：

   ```sh
   mkdir -p data && sudo chown -R 10001:10001 data
   # 无 sudo 权限可执行：chmod 777 data
   docker compose up -d
   docker compose logs -f ts-voice-agent
   ```

> **NAS + Redis 生产环境叠加**：若需对接 NAS 上的 Redis Stack 与外部模型目录，请叠加 [docker-compose.nas.yml](docker-compose.nas.yml)：
> `docker compose -f docker-compose.yml -f docker-compose.nas.yml up -d`

### 方式四：Linux `x86_64` 裸装绿色压缩包

从 [GitHub Releases](https://github.com/saikewei/ts-voice-agent/releases) 下载 `ts-voice-agent-<tag>-linux-x86_64.tar.gz`：

```sh
tar -xzf ts-voice-agent-<tag>-linux-x86_64.tar.gz
cd ts-voice-agent-<tag>-linux-x86_64
cp .env.example .env
# 编辑 .env 填入 TS_SERVER_ADDRESS 与 DASHSCOPE_API_KEY
./ts-voice-agent --smoke-test
./ts-voice-agent
```

系统要求：Linux `x86_64`，**`glibc >= 2.35`**（Ubuntu 22.04+ / Debian 12+ / Fedora / Arch 等主流发行版默认自带 `libstdc++6` 与 `ca-certificates`），无需安装 `libopus0`、Docker、Redis、Python 或 `ffmpeg`。

### Docker 与裸装方案对比

| 特性 | Docker（`docker run` / Compose） | Linux `x86_64` 裸装二进制包 |
| :--- | :--- | :--- |
| **宿主环境要求** | Docker Engine + Compose v2 | Linux `x86_64`、`glibc >= 2.35`、`libstdc++6`、`ca-certificates` |
| **外部数据库 / 模型** | 无（镜像内置模型 + 本地 JSON） | 无（压缩包内置 `models/` + `lib/` + 本地 JSON） |
| **内存与安全隔离** | 内置 `256m` 内存上限、`read_only`、`cap_drop: ALL` | 宿主机原生进程（可选 `systemd` 配置 `MemoryMax=256M`） |
| **老系统 / NAS（`glibc < 2.35`）** | 推荐（内建 `x86-64-v2` 与静态 Opus） | 若宿主 `glibc` 过旧请改用 Docker 方式 |

---

## 核心特性

- **极低内存原生音频流水线**：通过 `tsclientlib` + `audiopus` 作为真实 TS3 客户端接入频道，在纯 Rust 进程内完成多人 Opus 解码及 48 kHz <-> 16 kHz 重采样（面向 `x86-64-v2`，不依赖 AVX/AVX2）。
- **本地离线唤醒词 + Silero VAD**：使用 `sherpa-onnx`（`wenetspeech-3.3M` Zipformer KWS 与 Silero VAD）在本地完成持续唤醒监听与静音断句，减少无效云端请求；支持 `data/keywords.txt` 热重载以及每条规则独立的 `:score` / `#threshold` 灵敏度调节，支持 TS3 Whisper 私密语音直唤及播报期间随时打断。
- **多模态对话引擎（`qwen3.8-omni-flash`）**：通过 DashScope Responses API 发送原生 WAV 语音或文本，支持基于 `previous_response_id` 的有状态多轮会话、后台自动压缩上下文、联网搜索与工具调用。
- **流式神经 TTS（`cosyvoice-v2` / `cosyvoice-v3-flash`）**：按句通过 CosyVoice WebSocket 流式合成语音，不仅支持按单轮动态切换模型与音色，还支持在同一次回复中通过 `<voice:音色名>` / `<voice:default>` 自由切换多角色声音，实现双人对口相声与频道小剧场。
- **频道多用户声音复刻（`cosyvoice-v3-flash`）**：在本地内存中为近期发言的最多 8 位成员滚动保留最后 15 秒有效人声（约 3.84 MB 上限）。频道内任何成员都可通过自然语音、`#clone` 指令或 Web 控制台一键复刻自己或他人的声音，复刻音色元数据自动持久化到本地 JSON（`data/voices.json`）或可选 Redis。
- **频道近期讨论回溯（`read_recent_channel_audio`）**：在定长内存中维护最近 60 秒非私聊频道混音时间轴（约 1.92 MB），当成员询问“我们刚刚在聊什么”或让助手评价/接续刚才的讨论时，自动压缩长静音并连同发言人时间轴回传给大模型回听。
- **可选 B 站语音点歌与频道音响联动（`TS_MUSIC_BOT_ENABLED`）**：独立发布版默认关闭（可在 Web 控制台热开启，适用于频道内有 TS3AudioBot 的用户）。纯 Rust 实现 B 站 WBI 签名与免登录搜索，过滤杂音切片并优先推荐高质量 MV 与用户收藏 UP 主，严格校验 BV 号防幻觉后自动发送 `!b v <BV号>` / `!b add <BV号>` 及控制指令（`!pause`、`!play`、`!stop`、`!b next`、`!b pre`、`!b clear`），并支持屏蔽音响机器人音频以防歌声污染声音复刻与讨论缓存。
- **定时提醒与 `#` 前缀聊天指令**：基于本地 JSON（`data/reminders.json`）或可选 Redis 的定时提醒队列，到点自动频道文字 + 语音播报；提供仅以 `#` 触发的聊天指令（避开 `!` 音乐机器人和 TS3 内置 `/` 命令），包括重启不保留的实时热改名（`#nick`）。
- **内嵌 Web 控制台（`:8095`）**：基于 Axum 的轻量单页控制台，支持可选 Bearer Token 鉴权（`TS_WEB_TOKEN`）、实时遥测面板、运行开关热切换、直接播报/模拟提问、提醒队列管理、音色复刻库、昵称与 TS3 身份 UID 弹窗及唤醒词热编辑。

---

## 架构概览

```mermaid
flowchart LR
    TS["TS3 服务端 (Opus UDP / 文本消息)"] -->|"音频包"| PERC["audio::perception (KWS / Silero VAD / RollingSpeechBank)"]
    TS -->|"成员事件 & #指令"| CLIENT["ts3::client 协调循环"]
    PERC -->|"唤醒触发 + WAV 语音段"| CLIENT
    CLIENT -->|"Responses API + 音频"| LLM["llm (qwen3.8-omni-flash)"]
    LLM -->|"流式分句文本"| TTS["tts::cosyvoice (v2 / v3-flash)"]
    TTS -->|"48 kHz PCM"| PLAY["audio::playback (Opus 编码发送)"]
    PLAY -->|"上行音频"| TS
    CLIENT --- STORE["storage (本地 JSON / Redis / 内存)"]
    CLIENT --- WEB["web (Axum 控制台 :8095)"]
```

---

## 源码编译与运行

### 环境依赖

- **Rust** 工具链（Edition 2021）
- 原生构建工具：`pkg-config`、`cmake`（支持 `LIBOPUS_STATIC=1 LIBOPUS_NO_PKG=1` 静态编译内置 Opus，或使用系统 `libopus-dev` / macOS Homebrew `opus`）
- 预编译 `sherpa-onnx` **v2.0.3** 动态库（`libsherpa-onnx-c-api` 与 `libonnxruntime`），通过 `SHERPA_ONNX_LIB_DIR` 指定目录

```sh
# 下载 ONNX 模型至 models/
sh scripts/fetch-models.sh

# 面向无 AVX2 的 Linux x86-64-v2 目标静态编译 libopus Release
LIBOPUS_STATIC=1 LIBOPUS_NO_PKG=1 RUSTFLAGS="-C target-cpu=x86-64-v2" cargo build --release --locked

# 执行离线 Opus 回环与运行库自检
cargo run -- --smoke-test

# 读取 .env 或指定 TOML 启动
cargo run --release
cargo run --release -- --config config.toml
```

可用 CLI 参数：

- `--smoke-test`：离线运行 Opus 编解码回环测试并输出 `sherpa-onnx` / `onnxruntime` 版本信息（无需网络和模型文件）
- `--healthcheck`：校验健康心跳文件（`TS_HEALTH_FILE` / `TS_HEALTH_MAX_AGE_SECS`）
- `--config <PATH>`：指定可选 TOML 配置文件路径（优先级高于 `TS_CONFIG_FILE` / `./config.toml`）

---

## 使用指南

### 唤醒模式与热重载唤醒词

程序同时支持两种语音唤醒路径（可通过 `TS_WAKE_KWS_ENABLED`、`TS_WAKE_WHISPER_ENABLED` 或控制台实时开关控制）：

1. **本地 KWS + Silero VAD**：离线持续监听，命中 `data/keywords.txt`（`TS_KEYWORDS_PATH`）中的规则后进入录音，直到 VAD 检测到静音停顿（`TS_VAD_SILENCE_MS`）。修改并保存 `data/keywords.txt` 会自动热生效，无需重启。示例见 [config/keywords.example.txt](config/keywords.example.txt)：

   ```text
   x iǎo ài t óng x ué :2.2 #0.15 @小爱同学
   ```

   可选修饰符 `:score` 用于调整匹配加分，`#threshold` 用于控制单条唤醒词阈值（范围 `(0.0, 1.0]`）。

2. **TS3 Whisper 密语唤醒**：在 TS3 中直接向机器人发送语音 Whisper 即可立刻触发对话（可在播报时随时打断插话）。

### TS3 聊天框指令（仅 `#` 前缀）

在机器人所在频道或私聊窗口发送 `#` 开头的命令即可执行。系统特意仅解析 `#`，以避免与频道内的 `!` 音乐机器人和 TS3 原生 `/` 斜杠指令冲突。

| 指令 | 别名 | 说明 | 示例 |
| :--- | :--- | :--- | :--- |
| `#clone [成员] [别名]` | `#复刻`, `#克隆` | 使用 `cosyvoice-v3-flash` 复刻自己或指定成员最近说满 3 秒的声音 | `#clone`<br>`#clone 张三 老张` |
| `#voices` | `#voice`, `#音色`, `#声音` | 查看当前生效音色、已保存音色库、部署中任务及各成员缓存语音时长 | `#voices` |
| `#use <音色名\|default>` | `#switch`, `#切换` | 切换后续回复默认音色；`default` / `默认` 恢复 `DASHSCOPE_TTS_VOICE` | `#use 老张`<br>`#use default` |
| `#say [@音色名] <文本>` | `#说话` | 直接合成播报文本；支持 `@音色名` 指定音色或穿插 `<voice:音色名>` 多人对话脚本 | `#say 晚上好`<br>`#say @老张 开团了` |
| `#sayas <音色名> <文本>` | `#用说` | 显式使用指定音色朗读单句 | `#sayas 老张 大家好` |
| `#theater [主题或角色]` | `#skit`, `#crosstalk`, `#剧场`, `#小剧场`, `#相声`, `#演` | 让 AI 自由切换已有音色表演一段对口相声或频道小剧场 | `#theater`<br>`#相声 吐槽连跪` |
| `#delvoice <音色名>` | `#deletevoice`, `#删除音色` | 删除已复刻的音色（同步清理 DashScope 云端与本地记录） | `#delvoice 老张` |
| `#nick <新昵称\|reset>` | `#nickname`, `#rename`, `#改名`, `#昵称` | 运行时临时修改机器人 TS 昵称（3-30 字符，纯内存生效，重启恢复 `TS_NICKNAME`） | `#nick 小爱 2.0`<br>`#nick reset` |
| `#vol [数值\|+N\|-N\|up\|down\|mute\|reset]` | `#volume`, `#音量` | 查看或实时调节播报音量（`0..=100`，默认 `50`，下一帧立即生效） | `#vol`<br>`#vol 80`<br>`#vol +10` |
| `#song <歌名/歌手>` | `#点歌`, `#music` | 在 B 站搜索最佳 MV（优先收藏 UP 主）并发送 `!b v <BV号>` 立即播放 | `#song 周杰伦 晴天` |
| `#addsong <歌名/歌手>` | `#加歌`, `#加入队列` | 在 B 站搜索最佳 MV 并加入播放队列（`!b add <BV号>`） | `#addsong 晴天` |
| `#mctrl <动作>` | `#音响`, `#切歌`, `#上一首`, `#暂停音乐`, `#继续播放`, `#停止音乐` | 向频道音响发送控制指令（`pause` / `play` / `next` / `prev` / `stop` / `clear`） | `#mctrl pause`<br>`#切歌`<br>`#上一首` |
| `#biliup [list\|add\|del <UP主>]` | `#mvup` | 管理优先推荐的 MV B 站 UP 主收藏列表（支持昵称或 UID） | `#biliup add 音乐私藏馆` |
| `#stop` | `#闭嘴`, `#停止` | 立即打断当前思考并停止音频播报 | `#stop` |
| `#clear` | `#清空`, `#重置` | 清空会话上下文（`previous_response_id` 与压缩摘要） | `#clear` |
| `#help` | `#帮助`, `#指令` | 输出聊天指令帮助列表 | `#help` |

### 自然语言语音交互示例

语音唤醒后可直接说出指令：
- “5 分钟后提醒我喝水” / “查看我有哪些提醒”
- “复刻一下我刚才的声音，叫老王” / “克隆一下张三的声音”
- “现在有哪些音色？” / “恢复你原来的声音”
- “用老王的声音跟大家打个招呼”
- “用老王和张三的声音演一段对口相声”
- “我们刚刚在聊什么？你怎么看？”
- “点一首周杰伦的晴天” / “换一个版本” / “把音乐暂停一下” / “切下一首歌” / “把刚才那个 UP 主加到收藏”
- “清空之前的对话记录”

### 内嵌 Web 控制台与 API

开启 `TS_WEB_ENABLED=true` 后，可通过 `TS_WEB_LISTEN` 访问内嵌页面（Docker 中默认映射到宿主机 `127.0.0.1:8095`）。若设置了 `TS_WEB_TOKEN`，所有 `/api/*` 接口均需携带 `Authorization: Bearer <TS_WEB_TOKEN>` 请求头。

- `GET /` — 单页 Web 控制台界面
- `GET /api/status` & `POST /api/switches` — 获取运行遥测状态、热切换功能开关
- `POST /api/volume` — 实时调整播报音量（支持 `volume: 0..=100`、`delta` 或 `reset: true`）
- `POST /api/nickname` — 运行时热改名（`{"nickname":"..."}` 或 `"reset"`）
- `POST /api/identity` — 重新生成或导入持久化 TS3 身份 UID（支持 `.ini`、`counterV...` 或 JSON）并立即重连
- `POST /api/stop`、`POST /api/speak`、`POST /api/ask` — 停止播报、直接语音播报（支持指定 `voice`）、模拟对话提问
- `POST /api/context/clear`、`POST /api/context/compact` — 清空会话记忆或手动触发上下文压缩
- `GET/POST /api/reminders`、`DELETE /api/reminders/{id}` — 管理定时提醒队列
- `GET/PUT /api/keywords` — 结合 `tokens.txt` 校验并热保存 `keywords.txt`
- `GET /api/voices`、`POST /api/voices/clone`、`POST /api/voices/active`、`DELETE /api/voices/{alias}` — 查看语音缓存与音色库、发起复刻、切换或删除音色
- `GET /api/music`、`POST /api/music/search`、`POST /api/music/play`、`POST /api/music/control`、`POST/DELETE /api/music/ups`、`POST /api/music/settings` — 搜歌点播、控制频道音响、管理收藏 MV UP 主及音响屏蔽规则

---

## 配置说明

配置按 **`环境变量 > TOML 配置文件（--config / TS_CONFIG_FILE / ./config.toml） > 内置默认值`** 顺序覆盖。完整参数示例见 [.env.example](.env.example) 与 [config.example.toml](config.example.toml)。

| 类别 | 主要配置项 | 默认值与说明 |
| :--- | :--- | :--- |
| **TS3 连接** | `TS_SERVER_ADDRESS`, `TS_SERVER_PASSWORD`, `TS_CHANNEL`, `TS_CHANNEL_ID`, `TS_CHANNEL_PASSWORD`, `TS_NICKNAME` | 服务地址必填；`TS_NICKNAME` 限制 3-30 字符（默认 `小爱同学`） |
| **身份与健康探针** | `TS_DATA_DIR`, `TS_IDENTITY_PATH`, `TS_IDENTITY_SECURITY_LEVEL`, `TS_HEALTH_FILE`, `TS_HEALTH_MAX_AGE_SECS` | `data/`、`data/identity.key`、安全等级 `8`、`/tmp/ts-voice-agent-healthy`（`30` 秒） |
| **唤醒 / KWS / VAD** | `TS_WAKE_KWS_ENABLED`, `TS_WAKE_WHISPER_ENABLED`, `TS_MODELS_DIR`, `TS_KEYWORDS_PATH`, `TS_KWS_SCORE`, `TS_KWS_THRESHOLD`, `TS_VAD_THRESHOLD`, `TS_VAD_SILENCE_MS`, `TS_MAX_RECORD_SECS` | KWS `2.0`/`0.15`，VAD `0.5`/`1200`ms 静音判停，最长单次录音 `15` 秒 |
| **LLM 与记忆压缩** | `DASHSCOPE_API_KEY`, `DASHSCOPE_CHAT_MODEL`, `TS_LLM_ENABLE_SEARCH`, `TS_CONTEXT_WINDOW_SECS`, `TS_CONTEXT_MAX_TURNS`, `TS_CONTEXT_MAX_TOKENS` | `qwen3.8-omni-flash`、`900`s 空闲窗口、`20` 轮、`16000` tokens |
| **TTS 与声音复刻** | `DASHSCOPE_TTS_MODEL`, `DASHSCOPE_TTS_VOICE`, `DASHSCOPE_TTS_SAMPLE_RATE`, `TS_VOICE_CLONE_ENABLED`, `TS_VOICE_CLONE_MODEL`, `DASHSCOPE_VOICE_ENROLLMENT_URL` | `cosyvoice-v2`（`longxiaochun_v2`，`48000` Hz）；复刻模型 `cosyvoice-v3-flash` |
| **频道讨论回溯** | `TS_CHANNEL_HISTORY_ENABLED`, `TS_CHANNEL_HISTORY_SECS` | `true`、默认 `60` 秒滚动缓存（`10..=120` 秒，纯内存） |
| **B 站搜歌与音响控制** | `TS_MUSIC_BOT_ENABLED`, `TS_BILI_COOKIE`, `TS_BILI_PREFERRED_UPS`, `TS_MUSIC_BOT_PLAY_PREFIX`, `TS_MUSIC_BOT_ADD_PREFIX`, `TS_MUSIC_BOT_PAUSE_CMD`, `TS_MUSIC_BOT_RESUME_CMD`, `TS_MUSIC_BOT_STOP_CMD`, `TS_MUSIC_BOT_NEXT_CMD`, `TS_MUSIC_BOT_PREV_CMD`, `TS_MUSIC_BOT_CLEAR_CMD`, `TS_MUSIC_BOT_NICKNAME` | 独立 Docker / Compose / 安装脚本默认 `false`（Rust 默认及 NAS 叠加保持 `true`）；控制指令默认 `!b v`、`!b add`、`!pause`、`!play`、`!stop`、`!b next`、`!b pre`、`!b clear` |
| **持久化存储（本地 / Redis）** | `TS_STORE_BACKEND`（兼容 `TS_REMINDER_STORE`）, `REDIS_HOST`, `REDIS_PORT`, `REDIS_PASSWORD`, `REDIS_DB`, `REDIS_KEY_PREFIX` | `auto`（设置 `REDIS_HOST` 时启用 Redis，否则在 `TS_DATA_DIR` 下保存本地 JSON）、DB `3`、前缀 `ts_voice_agent` |
| **Web 控制台** | `TS_WEB_ENABLED`, `TS_WEB_LISTEN`, `TS_WEB_PORT`, `TS_WEB_TOKEN` | `true`、`127.0.0.1:8095`（Docker 仅绑定回环 `8095`）、可选 Bearer 鉴权 |
| **调试与线程控制** | `TS_ECHO_MODE`, `TS_LOG_TS_COMMANDS`, `ORT_NUM_THREADS`, `OMP_NUM_THREADS` | `false`，限制单线程 ORT/OMP（`1`） |

---

## 隐私与安全设计

- **纯内存滚动语音与讨论缓冲**：声音复刻缓存（每成员 15 秒，总量约 3.84 MB）与频道讨论回溯缓存（60 秒混音时间轴，约 1.92 MB，且不录制 Whisper 密语）均**纯内存驻留、绝不落盘、绝不写入 Redis**；断开连接或关闭开关时立即清空，仅在用户触发声音复刻或明确需要回顾刚才的讨论时才会上传对应片段至 DashScope。
- **默认最小暴露面**：[docker-compose.yml](docker-compose.yml) 仅把 `8095` 绑定到宿主机 `127.0.0.1`。若需远程访问，建议配合 Tailscale Serve 或带 HTTPS 鉴权的反向代理并设置 `TS_WEB_TOKEN`。
- 安全漏洞披露与敏感文件规范见 [SECURITY.md](SECURITY.md)。

---

## CI/CD 与发行工作流

同一条 `dev -> main` 主线同时支撑 NAS 自用部署与公开多形态发布：

- **NAS 生产部署**（[.github/workflows/deploy.yml](.github/workflows/deploy.yml)，推送 `main` 时触发）：
  1. 校验独立 [docker-compose.yml](docker-compose.yml) 与 NAS 叠加 [docker-compose.nas.yml](docker-compose.nas.yml) 配置，以及脚本语法（`scripts/deploy.sh`、`scripts/fetch-models.sh`、`scripts/install.sh`）。
  2. 执行 `cargo fmt --check`、`cargo clippy --all-targets -- -D warnings` 与 `cargo test --locked`。
  3. 构建内置模型且静态链接 Opus 的 `linux/amd64` 镜像（`x86-64-v2`），并在只读 `256m` 容器内通过 `--smoke-test` 校验。
  4. 推送至 GHCR（及可选 ACR 镜像仓库），并通过 Tailscale + SSH 自动部署到目标 NAS。
- **公开版本发布**（[.github/workflows/release.yml](.github/workflows/release.yml)，推送 `v*` 标签或手动触发）：
  1. 构建并发布带版本号与 `latest` 标签的自包含 Docker 镜像至 GHCR。
  2. 在 Ubuntu 22.04（`glibc 2.35`）环境下编译便携绿色包 `ts-voice-agent-<tag>-linux-x86_64.tar.gz`（静态 `libopus`、`patchelf` `$ORIGIN` RPATH、内置 5.5 MB ONNX 模型），并在纯净 `ubuntu:22.04` 容器中实测 `--smoke-test` 后随 `.sha256` 校验文件一起发布到 GitHub Releases。

开发规范与本地自检流程见 [CONTRIBUTING.md](CONTRIBUTING.md)。

---

## 致谢与开源协议

本项目基于以下优秀开源项目与云服务构建：[tsclientlib](https://github.com/ReSpeak/tsclientlib)、[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)、[Silero VAD](https://github.com/snakers4/silero-vad)、[audiopus](https://github.com/Lakelezz/audiopus)、[axum](https://github.com/tokio-rs/axum) 以及阿里云百炼 DashScope（Qwen 与 CosyVoice）。

本项目采用 [MIT 开源协议](LICENSE)。
