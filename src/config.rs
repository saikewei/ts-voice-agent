use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::Deserialize;

use crate::audio::history::{
    DEFAULT_CHANNEL_HISTORY_SECS, MAX_CHANNEL_HISTORY_SECS, MIN_CHANNEL_HISTORY_SECS,
};

const DEFAULT_NICKNAME: &str = "小星助手";
const DEFAULT_DATA_DIR: &str = "data";
const DEFAULT_IDENTITY_SECURITY_LEVEL: u8 = 8;
pub const DEFAULT_HEALTH_FILE: &str = "/tmp/ts-voice-agent-healthy";
pub const DEFAULT_HEALTH_MAX_AGE_SECS: u64 = 30;
const DEFAULT_RECONNECT_INITIAL_SECS: u64 = 2;
const DEFAULT_RECONNECT_MAX_SECS: u64 = 60;
const DEFAULT_DECODER_IDLE_SECS: u64 = 3;
const DEFAULT_ECHO_MODE: bool = false;
const DEFAULT_ECHO_MAX_SECS: u64 = 3;
const DEFAULT_ECHO_SILENCE_FLUSH_MS: u64 = 700;

const DEFAULT_KWS_MODEL_SUBDIR: &str = "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01";
const DEFAULT_MODELS_DIR: &str = "models";
const DEFAULT_KWS_PREFER_INT8: bool = true;
const DEFAULT_KWS_SCORE: f32 = 2.0;
const DEFAULT_KWS_THRESHOLD: f32 = 0.15;
const DEFAULT_VAD_THRESHOLD: f32 = 0.5;
const DEFAULT_VAD_SILENCE_MS: u64 = 1_200;
const DEFAULT_VAD_MIN_SPEECH_MS: u64 = 250;
const DEFAULT_MAX_RECORD_SECS: u64 = 15;
const DEFAULT_WAKE_NO_SPEECH_TIMEOUT_MS: u64 = 4_000;
const DEFAULT_WHISPER_EOS_GRACE_MS: u64 = 350;
const DEFAULT_ORT_NUM_THREADS: i32 = 1;

const DEFAULT_DASHSCOPE_RESPONSES_URL: &str =
    "https://dashscope.aliyuncs.com/compatible-mode/v1/responses";
const DEFAULT_DASHSCOPE_CHAT_MODEL: &str = "qwen3.8-omni-flash";
const DEFAULT_LLM_TIMEOUT_SECS: u64 = 45;
const DEFAULT_CONTEXT_WINDOW_SECS: u64 = 900;
const DEFAULT_CONTEXT_MAX_TURNS: usize = 20;
const DEFAULT_CONTEXT_MAX_TOKENS: u64 = 16_000;

const DEFAULT_TTS_WS_URL: &str = "wss://dashscope.aliyuncs.com/api-ws/v1/inference";
const DEFAULT_TTS_MODEL: &str = "cosyvoice-v2";
const DEFAULT_TTS_VOICE: &str = "longxiaochun_v2";
const DEFAULT_TTS_SAMPLE_RATE: u32 = 48_000;
const DEFAULT_TTS_VOLUME: u8 = 50;
const DEFAULT_TTS_RATE: f32 = 1.0;

const DEFAULT_REMINDER_STORE: &str = "auto";
const DEFAULT_REDIS_PORT: u16 = 6379;
const DEFAULT_REDIS_DB: i64 = 3;
const DEFAULT_REDIS_KEY_PREFIX: &str = "ts_voice_agent";

const DEFAULT_WEB_LISTEN: &str = "127.0.0.1:8095";
const DEFAULT_VOICE_CLONE_MODEL: &str = "cosyvoice-v3-flash";
const DEFAULT_DASHSCOPE_VOICE_ENROLLMENT_URL: &str =
    "https://dashscope.aliyuncs.com/api/v1/services/audio/tts/customization";
const DEFAULT_CHANNEL_HISTORY_ENABLED: bool = true;
const DEFAULT_MUSIC_BOT_ENABLED: bool = true;
const DEFAULT_MUSIC_BOT_PLAY_PREFIX: &str = "!b v";
const DEFAULT_MUSIC_BOT_ADD_PREFIX: &str = "!b add";
const DEFAULT_MUSIC_BOT_PAUSE_CMD: &str = "!pause";
const DEFAULT_MUSIC_BOT_RESUME_CMD: &str = "!play";
const DEFAULT_MUSIC_BOT_STOP_CMD: &str = "!stop";
const DEFAULT_MUSIC_BOT_NEXT_CMD: &str = "!b next";
const DEFAULT_MUSIC_BOT_PREV_CMD: &str = "!b pre";
const DEFAULT_MUSIC_BOT_CLEAR_CMD: &str = "!b clear";

/// Runtime configuration loaded from optional TOML file and environment variables.
#[derive(Clone)]
pub struct Config {
    pub server_address: String,
    pub server_password: Option<String>,
    pub channel: Option<String>,
    pub channel_id: Option<u64>,
    pub channel_password: Option<String>,
    pub nickname: String,
    pub data_dir: PathBuf,
    pub identity_path: PathBuf,
    pub identity_security_level: u8,
    pub health_file: PathBuf,
    pub health_max_age_secs: u64,
    pub reconnect_initial_secs: u64,
    pub reconnect_max_secs: u64,
    pub decoder_idle_secs: u64,
    pub echo_mode: bool,
    pub echo_max_secs: u64,
    pub echo_silence_flush_ms: u64,
    pub log_ts_commands: bool,
    pub wake_kws_enabled: bool,
    pub wake_whisper_enabled: bool,
    pub models_dir: PathBuf,
    pub kws_model_dir: Option<PathBuf>,
    pub kws_keywords_path: PathBuf,
    pub kws_prefer_int8: bool,
    pub kws_score: f32,
    pub kws_threshold: f32,
    pub vad_model_path: Option<PathBuf>,
    pub vad_threshold: f32,
    pub vad_min_silence_ms: u64,
    pub vad_min_speech_ms: u64,
    pub max_record_secs: u64,
    pub wake_no_speech_timeout_ms: u64,
    pub whisper_eos_grace_ms: u64,
    pub chime_on_wake: bool,
    pub chime_on_whisper: bool,
    pub ort_num_threads: i32,
    pub dashscope_api_key: Option<String>,
    pub dashscope_responses_url: String,
    pub dashscope_chat_model: String,
    pub llm_enable_search: bool,
    pub llm_enable_thinking: bool,
    pub llm_timeout_secs: u64,
    pub context_window_secs: u64,
    pub context_max_turns: usize,
    pub context_max_tokens: u64,
    pub tts_ws_url: String,
    pub tts_model: String,
    pub tts_voice: String,
    pub tts_sample_rate: u32,
    pub tts_volume: u8,
    pub tts_rate: f32,
    pub reminder_store: String,
    pub redis_host: Option<String>,
    pub redis_port: u16,
    pub redis_password: Option<String>,
    pub redis_db: i64,
    pub redis_key_prefix: String,
    pub web_enabled: bool,
    pub web_listen: String,
    pub web_token: Option<String>,
    pub voice_clone_enabled: bool,
    pub voice_clone_model: String,
    pub dashscope_voice_enrollment_url: String,
    pub channel_history_enabled: bool,
    pub channel_history_secs: u64,
    pub music_bot_enabled: bool,
    pub bili_cookie: Option<String>,
    pub bili_preferred_ups: Vec<String>,
    pub music_bot_play_prefix: String,
    pub music_bot_add_prefix: String,
    pub music_bot_pause_cmd: String,
    pub music_bot_resume_cmd: String,
    pub music_bot_stop_cmd: String,
    pub music_bot_next_cmd: String,
    pub music_bot_prev_cmd: String,
    pub music_bot_clear_cmd: String,
    pub music_bot_nickname: Option<String>,
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("server_address", &self.server_address)
            .field(
                "server_password",
                &self.server_password.as_ref().map(|_| "[REDACTED]"),
            )
            .field("channel", &self.channel)
            .field("channel_id", &self.channel_id)
            .field(
                "channel_password",
                &self.channel_password.as_ref().map(|_| "[REDACTED]"),
            )
            .field("nickname", &self.nickname)
            .field("data_dir", &self.data_dir)
            .field("identity_path", &self.identity_path)
            .field("identity_security_level", &self.identity_security_level)
            .field("health_file", &self.health_file)
            .field("health_max_age_secs", &self.health_max_age_secs)
            .field("reconnect_initial_secs", &self.reconnect_initial_secs)
            .field("reconnect_max_secs", &self.reconnect_max_secs)
            .field("decoder_idle_secs", &self.decoder_idle_secs)
            .field("echo_mode", &self.echo_mode)
            .field("echo_max_secs", &self.echo_max_secs)
            .field("echo_silence_flush_ms", &self.echo_silence_flush_ms)
            .field("log_ts_commands", &self.log_ts_commands)
            .field("wake_kws_enabled", &self.wake_kws_enabled)
            .field("wake_whisper_enabled", &self.wake_whisper_enabled)
            .field("models_dir", &self.models_dir)
            .field("kws_model_dir", &self.resolved_kws_model_dir())
            .field("kws_keywords_path", &self.kws_keywords_path)
            .field("kws_prefer_int8", &self.kws_prefer_int8)
            .field("kws_score", &self.kws_score)
            .field("kws_threshold", &self.kws_threshold)
            .field("vad_model_path", &self.resolved_vad_model_path())
            .field("vad_threshold", &self.vad_threshold)
            .field("vad_min_silence_ms", &self.vad_min_silence_ms)
            .field("vad_min_speech_ms", &self.vad_min_speech_ms)
            .field("max_record_secs", &self.max_record_secs)
            .field("wake_no_speech_timeout_ms", &self.wake_no_speech_timeout_ms)
            .field("whisper_eos_grace_ms", &self.whisper_eos_grace_ms)
            .field("chime_on_wake", &self.chime_on_wake)
            .field("chime_on_whisper", &self.chime_on_whisper)
            .field("ort_num_threads", &self.ort_num_threads)
            .field(
                "dashscope_api_key",
                &self.dashscope_api_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("dashscope_responses_url", &self.dashscope_responses_url)
            .field("dashscope_chat_model", &self.dashscope_chat_model)
            .field("llm_enable_search", &self.llm_enable_search)
            .field("llm_enable_thinking", &self.llm_enable_thinking)
            .field("llm_timeout_secs", &self.llm_timeout_secs)
            .field("context_window_secs", &self.context_window_secs)
            .field("context_max_turns", &self.context_max_turns)
            .field("context_max_tokens", &self.context_max_tokens)
            .field("tts_ws_url", &self.tts_ws_url)
            .field("tts_model", &self.tts_model)
            .field("tts_voice", &self.tts_voice)
            .field("tts_sample_rate", &self.tts_sample_rate)
            .field("tts_volume", &self.tts_volume)
            .field("tts_rate", &self.tts_rate)
            .field("reminder_store", &self.reminder_store)
            .field("resolved_store_backend", &self.resolved_store_backend())
            .field("redis_host", &self.redis_host)
            .field("redis_port", &self.redis_port)
            .field(
                "redis_password",
                &self.redis_password.as_ref().map(|_| "[REDACTED]"),
            )
            .field("redis_db", &self.redis_db)
            .field("redis_key_prefix", &self.redis_key_prefix)
            .field("web_enabled", &self.web_enabled)
            .field("web_listen", &self.web_listen)
            .field("web_token", &self.web_token.as_ref().map(|_| "[REDACTED]"))
            .field("voice_clone_enabled", &self.voice_clone_enabled)
            .field("voice_clone_model", &self.voice_clone_model)
            .field(
                "dashscope_voice_enrollment_url",
                &self.dashscope_voice_enrollment_url,
            )
            .field("channel_history_enabled", &self.channel_history_enabled)
            .field("channel_history_secs", &self.channel_history_secs)
            .field("music_bot_enabled", &self.music_bot_enabled)
            .field(
                "bili_cookie",
                &self.bili_cookie.as_ref().map(|_| "[REDACTED]"),
            )
            .field("bili_preferred_ups", &self.bili_preferred_ups)
            .field("music_bot_play_prefix", &self.music_bot_play_prefix)
            .field("music_bot_add_prefix", &self.music_bot_add_prefix)
            .field("music_bot_pause_cmd", &self.music_bot_pause_cmd)
            .field("music_bot_resume_cmd", &self.music_bot_resume_cmd)
            .field("music_bot_stop_cmd", &self.music_bot_stop_cmd)
            .field("music_bot_next_cmd", &self.music_bot_next_cmd)
            .field("music_bot_prev_cmd", &self.music_bot_prev_cmd)
            .field("music_bot_clear_cmd", &self.music_bot_clear_cmd)
            .field("music_bot_nickname", &self.music_bot_nickname)
            .finish()
    }
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct FileConfig {
    server_address: Option<String>,
    server_password: Option<String>,
    channel: Option<String>,
    channel_id: Option<u64>,
    channel_password: Option<String>,
    nickname: Option<String>,
    data_dir: Option<PathBuf>,
    identity_path: Option<PathBuf>,
    identity_security_level: Option<u8>,
    health_file: Option<PathBuf>,
    health_max_age_secs: Option<u64>,
    reconnect_initial_secs: Option<u64>,
    reconnect_max_secs: Option<u64>,
    decoder_idle_secs: Option<u64>,
    echo_mode: Option<bool>,
    echo_max_secs: Option<u64>,
    echo_silence_flush_ms: Option<u64>,
    log_ts_commands: Option<bool>,
    wake_kws_enabled: Option<bool>,
    wake_whisper_enabled: Option<bool>,
    models_dir: Option<PathBuf>,
    kws_model_dir: Option<PathBuf>,
    kws_keywords_path: Option<PathBuf>,
    kws_prefer_int8: Option<bool>,
    kws_score: Option<f32>,
    kws_threshold: Option<f32>,
    vad_model_path: Option<PathBuf>,
    vad_threshold: Option<f32>,
    vad_min_silence_ms: Option<u64>,
    vad_min_speech_ms: Option<u64>,
    max_record_secs: Option<u64>,
    wake_no_speech_timeout_ms: Option<u64>,
    whisper_eos_grace_ms: Option<u64>,
    chime_on_wake: Option<bool>,
    chime_on_whisper: Option<bool>,
    ort_num_threads: Option<i32>,
    dashscope_api_key: Option<String>,
    dashscope_responses_url: Option<String>,
    dashscope_chat_model: Option<String>,
    llm_enable_search: Option<bool>,
    llm_enable_thinking: Option<bool>,
    llm_timeout_secs: Option<u64>,
    context_window_secs: Option<u64>,
    context_max_turns: Option<usize>,
    context_max_tokens: Option<u64>,
    tts_ws_url: Option<String>,
    tts_model: Option<String>,
    tts_voice: Option<String>,
    tts_sample_rate: Option<u32>,
    tts_volume: Option<u8>,
    tts_rate: Option<f32>,
    store_backend: Option<String>,
    reminder_store: Option<String>,
    redis_host: Option<String>,
    redis_port: Option<u16>,
    redis_password: Option<String>,
    redis_db: Option<i64>,
    redis_key_prefix: Option<String>,
    web_enabled: Option<bool>,
    web_listen: Option<String>,
    web_token: Option<String>,
    voice_clone_enabled: Option<bool>,
    voice_clone_model: Option<String>,
    dashscope_voice_enrollment_url: Option<String>,
    channel_history_enabled: Option<bool>,
    channel_history_secs: Option<u64>,
    music_bot_enabled: Option<bool>,
    bili_cookie: Option<String>,
    bili_preferred_ups: Option<Vec<String>>,
    music_bot_play_prefix: Option<String>,
    music_bot_add_prefix: Option<String>,
    music_bot_pause_cmd: Option<String>,
    music_bot_resume_cmd: Option<String>,
    music_bot_stop_cmd: Option<String>,
    music_bot_next_cmd: Option<String>,
    music_bot_prev_cmd: Option<String>,
    music_bot_clear_cmd: Option<String>,
    music_bot_nickname: Option<String>,
}

trait EnvLookup {
    fn get(&self, key: &str) -> Option<String>;
}

struct ProcessEnv;

impl EnvLookup for ProcessEnv {
    fn get(&self, key: &str) -> Option<String> {
        std::env::var(key).ok()
    }
}

impl EnvLookup for HashMap<String, String> {
    fn get(&self, key: &str) -> Option<String> {
        self.get(key).cloned()
    }
}

impl Config {
    /// Load configuration from `.env`, optional TOML config file, and environment variables.
    pub fn load(cli_config_path: Option<&Path>) -> Result<Self> {
        dotenvy::dotenv().ok();

        let explicit_path = cli_config_path
            .map(PathBuf::from)
            .or_else(|| non_empty_env(&ProcessEnv, "TS_CONFIG_FILE").map(PathBuf::from));

        let file_cfg = match explicit_path {
            Some(path) => {
                let raw = fs::read_to_string(&path)
                    .with_context(|| format!("failed to read config file {}", path.display()))?;
                toml::from_str::<FileConfig>(&raw)
                    .with_context(|| format!("failed to parse TOML config {}", path.display()))?
            }
            None => {
                let default_path = Path::new("config.toml");
                if default_path.exists() {
                    let raw = fs::read_to_string(default_path).with_context(|| {
                        format!("failed to read config file {}", default_path.display())
                    })?;
                    toml::from_str::<FileConfig>(&raw).with_context(|| {
                        format!("failed to parse TOML config {}", default_path.display())
                    })?
                } else {
                    FileConfig::default()
                }
            }
        };

        Self::from_sources(file_cfg, &ProcessEnv)
    }

    fn from_sources(file: FileConfig, env: &impl EnvLookup) -> Result<Self> {
        let server_address = non_empty_env(env, "TS_SERVER_ADDRESS")
            .or(file.server_address)
            .unwrap_or_default();
        let data_dir = non_empty_env(env, "TS_DATA_DIR")
            .map(PathBuf::from)
            .or(file.data_dir)
            .unwrap_or_else(|| PathBuf::from(DEFAULT_DATA_DIR));
        let identity_path = non_empty_env(env, "TS_IDENTITY_PATH")
            .map(PathBuf::from)
            .or(file.identity_path)
            .unwrap_or_else(|| data_dir.join("identity.key"));
        let kws_keywords_path = non_empty_env(env, "TS_KEYWORDS_PATH")
            .map(PathBuf::from)
            .or(file.kws_keywords_path)
            .unwrap_or_else(|| data_dir.join("keywords.txt"));

        let cfg = Self {
            server_address,
            server_password: non_empty_env(env, "TS_SERVER_PASSWORD").or(file.server_password),
            channel: non_empty_env(env, "TS_CHANNEL").or(file.channel),
            channel_id: parse_env(env, "TS_CHANNEL_ID")?.or(file.channel_id),
            channel_password: non_empty_env(env, "TS_CHANNEL_PASSWORD").or(file.channel_password),
            nickname: non_empty_env(env, "TS_NICKNAME")
                .or(file.nickname)
                .unwrap_or_else(|| DEFAULT_NICKNAME.to_string()),
            data_dir,
            identity_path,
            identity_security_level: parse_env(env, "TS_IDENTITY_SECURITY_LEVEL")?
                .or(file.identity_security_level)
                .unwrap_or(DEFAULT_IDENTITY_SECURITY_LEVEL),
            health_file: non_empty_env(env, "TS_HEALTH_FILE")
                .map(PathBuf::from)
                .or(file.health_file)
                .unwrap_or_else(|| PathBuf::from(DEFAULT_HEALTH_FILE)),
            health_max_age_secs: parse_env(env, "TS_HEALTH_MAX_AGE_SECS")?
                .or(file.health_max_age_secs)
                .unwrap_or(DEFAULT_HEALTH_MAX_AGE_SECS),
            reconnect_initial_secs: parse_env(env, "TS_RECONNECT_INITIAL_SECS")?
                .or(file.reconnect_initial_secs)
                .unwrap_or(DEFAULT_RECONNECT_INITIAL_SECS),
            reconnect_max_secs: parse_env(env, "TS_RECONNECT_MAX_SECS")?
                .or(file.reconnect_max_secs)
                .unwrap_or(DEFAULT_RECONNECT_MAX_SECS),
            decoder_idle_secs: parse_env(env, "TS_DECODER_IDLE_SECS")?
                .or(file.decoder_idle_secs)
                .unwrap_or(DEFAULT_DECODER_IDLE_SECS),
            echo_mode: parse_bool_env(env, "TS_ECHO_MODE")?
                .or(file.echo_mode)
                .unwrap_or(DEFAULT_ECHO_MODE),
            echo_max_secs: parse_env(env, "TS_ECHO_MAX_SECS")?
                .or(file.echo_max_secs)
                .unwrap_or(DEFAULT_ECHO_MAX_SECS),
            echo_silence_flush_ms: parse_env(env, "TS_ECHO_SILENCE_FLUSH_MS")?
                .or(file.echo_silence_flush_ms)
                .unwrap_or(DEFAULT_ECHO_SILENCE_FLUSH_MS),
            log_ts_commands: parse_bool_env(env, "TS_LOG_TS_COMMANDS")?
                .or(file.log_ts_commands)
                .unwrap_or(false),
            wake_kws_enabled: parse_bool_env(env, "TS_WAKE_KWS_ENABLED")?
                .or(file.wake_kws_enabled)
                .unwrap_or(true),
            wake_whisper_enabled: parse_bool_env(env, "TS_WAKE_WHISPER_ENABLED")?
                .or(file.wake_whisper_enabled)
                .unwrap_or(true),
            models_dir: non_empty_env(env, "TS_MODELS_DIR")
                .map(PathBuf::from)
                .or(file.models_dir)
                .unwrap_or_else(|| PathBuf::from(DEFAULT_MODELS_DIR)),
            kws_model_dir: non_empty_env(env, "TS_KWS_MODEL_DIR")
                .map(PathBuf::from)
                .or(file.kws_model_dir),
            kws_keywords_path,
            kws_prefer_int8: parse_bool_env(env, "TS_KWS_PREFER_INT8")?
                .or(file.kws_prefer_int8)
                .unwrap_or(DEFAULT_KWS_PREFER_INT8),
            kws_score: parse_env(env, "TS_KWS_SCORE")?
                .or(file.kws_score)
                .unwrap_or(DEFAULT_KWS_SCORE),
            kws_threshold: parse_env(env, "TS_KWS_THRESHOLD")?
                .or(file.kws_threshold)
                .unwrap_or(DEFAULT_KWS_THRESHOLD),
            vad_model_path: non_empty_env(env, "TS_VAD_MODEL_PATH")
                .map(PathBuf::from)
                .or(file.vad_model_path),
            vad_threshold: parse_env(env, "TS_VAD_THRESHOLD")?
                .or(file.vad_threshold)
                .unwrap_or(DEFAULT_VAD_THRESHOLD),
            vad_min_silence_ms: parse_env(env, "TS_VAD_SILENCE_MS")?
                .or(file.vad_min_silence_ms)
                .unwrap_or(DEFAULT_VAD_SILENCE_MS),
            vad_min_speech_ms: parse_env(env, "TS_VAD_MIN_SPEECH_MS")?
                .or(file.vad_min_speech_ms)
                .unwrap_or(DEFAULT_VAD_MIN_SPEECH_MS),
            max_record_secs: parse_env(env, "TS_MAX_RECORD_SECS")?
                .or(file.max_record_secs)
                .unwrap_or(DEFAULT_MAX_RECORD_SECS),
            wake_no_speech_timeout_ms: parse_env(env, "TS_WAKE_NO_SPEECH_TIMEOUT_MS")?
                .or(file.wake_no_speech_timeout_ms)
                .unwrap_or(DEFAULT_WAKE_NO_SPEECH_TIMEOUT_MS),
            whisper_eos_grace_ms: parse_env(env, "TS_WHISPER_EOS_GRACE_MS")?
                .or(file.whisper_eos_grace_ms)
                .unwrap_or(DEFAULT_WHISPER_EOS_GRACE_MS),
            chime_on_wake: parse_bool_env(env, "TS_CHIME_ON_WAKE")?
                .or(file.chime_on_wake)
                .unwrap_or(true),
            chime_on_whisper: parse_bool_env(env, "TS_CHIME_ON_WHISPER")?
                .or(file.chime_on_whisper)
                .unwrap_or(true),
            ort_num_threads: parse_env(env, "ORT_NUM_THREADS")?
                .or(file.ort_num_threads)
                .unwrap_or(DEFAULT_ORT_NUM_THREADS),
            dashscope_api_key: non_empty_env(env, "DASHSCOPE_API_KEY").or(file.dashscope_api_key),
            dashscope_responses_url: non_empty_env(env, "DASHSCOPE_RESPONSES_URL")
                .or(file.dashscope_responses_url)
                .unwrap_or_else(|| DEFAULT_DASHSCOPE_RESPONSES_URL.to_string()),
            dashscope_chat_model: non_empty_env(env, "DASHSCOPE_CHAT_MODEL")
                .or(file.dashscope_chat_model)
                .unwrap_or_else(|| DEFAULT_DASHSCOPE_CHAT_MODEL.to_string()),
            llm_enable_search: parse_bool_env(env, "TS_LLM_ENABLE_SEARCH")?
                .or(file.llm_enable_search)
                .unwrap_or(true),
            llm_enable_thinking: parse_bool_env(env, "TS_LLM_ENABLE_THINKING")?
                .or(file.llm_enable_thinking)
                .unwrap_or(false),
            llm_timeout_secs: parse_env(env, "TS_LLM_TIMEOUT_SECS")?
                .or(file.llm_timeout_secs)
                .unwrap_or(DEFAULT_LLM_TIMEOUT_SECS),
            context_window_secs: parse_env(env, "TS_CONTEXT_WINDOW_SECS")?
                .or(file.context_window_secs)
                .unwrap_or(DEFAULT_CONTEXT_WINDOW_SECS),
            context_max_turns: parse_env(env, "TS_CONTEXT_MAX_TURNS")?
                .or(file.context_max_turns)
                .unwrap_or(DEFAULT_CONTEXT_MAX_TURNS),
            context_max_tokens: parse_env(env, "TS_CONTEXT_MAX_TOKENS")?
                .or(file.context_max_tokens)
                .unwrap_or(DEFAULT_CONTEXT_MAX_TOKENS),
            tts_ws_url: non_empty_env(env, "DASHSCOPE_TTS_WS_URL")
                .or(file.tts_ws_url)
                .unwrap_or_else(|| DEFAULT_TTS_WS_URL.to_string()),
            tts_model: non_empty_env(env, "DASHSCOPE_TTS_MODEL")
                .or(file.tts_model)
                .unwrap_or_else(|| DEFAULT_TTS_MODEL.to_string()),
            tts_voice: non_empty_env(env, "DASHSCOPE_TTS_VOICE")
                .or(file.tts_voice)
                .unwrap_or_else(|| DEFAULT_TTS_VOICE.to_string()),
            tts_sample_rate: parse_env(env, "DASHSCOPE_TTS_SAMPLE_RATE")?
                .or(file.tts_sample_rate)
                .unwrap_or(DEFAULT_TTS_SAMPLE_RATE),
            tts_volume: parse_env(env, "DASHSCOPE_TTS_VOLUME")?
                .or(file.tts_volume)
                .unwrap_or(DEFAULT_TTS_VOLUME),
            tts_rate: parse_env(env, "DASHSCOPE_TTS_RATE")?
                .or(file.tts_rate)
                .unwrap_or(DEFAULT_TTS_RATE),
            reminder_store: non_empty_env(env, "TS_STORE_BACKEND")
                .or_else(|| non_empty_env(env, "TS_REMINDER_STORE"))
                .or(file.store_backend)
                .or(file.reminder_store)
                .unwrap_or_else(|| DEFAULT_REMINDER_STORE.to_string())
                .to_ascii_lowercase(),
            redis_host: non_empty_env(env, "REDIS_HOST").or(file.redis_host),
            redis_port: parse_env(env, "REDIS_PORT")?
                .or(file.redis_port)
                .unwrap_or(DEFAULT_REDIS_PORT),
            redis_password: non_empty_env(env, "REDIS_PASSWORD").or(file.redis_password),
            redis_db: parse_env(env, "REDIS_DB")?
                .or(file.redis_db)
                .unwrap_or(DEFAULT_REDIS_DB),
            redis_key_prefix: non_empty_env(env, "REDIS_KEY_PREFIX")
                .or(file.redis_key_prefix)
                .unwrap_or_else(|| DEFAULT_REDIS_KEY_PREFIX.to_string()),
            web_enabled: parse_bool_env(env, "TS_WEB_ENABLED")?
                .or(file.web_enabled)
                .unwrap_or(true),
            web_listen: non_empty_env(env, "TS_WEB_LISTEN")
                .or(file.web_listen)
                .unwrap_or_else(|| DEFAULT_WEB_LISTEN.to_string()),
            web_token: non_empty_env(env, "TS_WEB_TOKEN").or(file.web_token),
            voice_clone_enabled: parse_bool_env(env, "TS_VOICE_CLONE_ENABLED")?
                .or(file.voice_clone_enabled)
                .unwrap_or(true),
            voice_clone_model: non_empty_env(env, "TS_VOICE_CLONE_MODEL")
                .or(file.voice_clone_model)
                .unwrap_or_else(|| DEFAULT_VOICE_CLONE_MODEL.to_string()),
            dashscope_voice_enrollment_url: non_empty_env(env, "DASHSCOPE_VOICE_ENROLLMENT_URL")
                .or(file.dashscope_voice_enrollment_url)
                .unwrap_or_else(|| DEFAULT_DASHSCOPE_VOICE_ENROLLMENT_URL.to_string()),
            channel_history_enabled: parse_bool_env(env, "TS_CHANNEL_HISTORY_ENABLED")?
                .or(file.channel_history_enabled)
                .unwrap_or(DEFAULT_CHANNEL_HISTORY_ENABLED),
            channel_history_secs: parse_env(env, "TS_CHANNEL_HISTORY_SECS")?
                .or(file.channel_history_secs)
                .unwrap_or(DEFAULT_CHANNEL_HISTORY_SECS),
            music_bot_enabled: parse_bool_env(env, "TS_MUSIC_BOT_ENABLED")?
                .or(file.music_bot_enabled)
                .unwrap_or(DEFAULT_MUSIC_BOT_ENABLED),
            bili_cookie: non_empty_env(env, "TS_BILI_COOKIE").or(file.bili_cookie),
            bili_preferred_ups: parse_csv_env(env, "TS_BILI_PREFERRED_UPS")
                .or(file.bili_preferred_ups)
                .unwrap_or_default()
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect(),
            music_bot_play_prefix: non_empty_env(env, "TS_MUSIC_BOT_PLAY_PREFIX")
                .or(file.music_bot_play_prefix)
                .unwrap_or_else(|| DEFAULT_MUSIC_BOT_PLAY_PREFIX.to_string()),
            music_bot_add_prefix: non_empty_env(env, "TS_MUSIC_BOT_ADD_PREFIX")
                .or(file.music_bot_add_prefix)
                .unwrap_or_else(|| DEFAULT_MUSIC_BOT_ADD_PREFIX.to_string()),
            music_bot_pause_cmd: non_empty_env(env, "TS_MUSIC_BOT_PAUSE_CMD")
                .or(file.music_bot_pause_cmd)
                .unwrap_or_else(|| DEFAULT_MUSIC_BOT_PAUSE_CMD.to_string()),
            music_bot_resume_cmd: non_empty_env(env, "TS_MUSIC_BOT_RESUME_CMD")
                .or(file.music_bot_resume_cmd)
                .unwrap_or_else(|| DEFAULT_MUSIC_BOT_RESUME_CMD.to_string()),
            music_bot_stop_cmd: non_empty_env(env, "TS_MUSIC_BOT_STOP_CMD")
                .or(file.music_bot_stop_cmd)
                .unwrap_or_else(|| DEFAULT_MUSIC_BOT_STOP_CMD.to_string()),
            music_bot_next_cmd: non_empty_env(env, "TS_MUSIC_BOT_NEXT_CMD")
                .or(file.music_bot_next_cmd)
                .unwrap_or_else(|| DEFAULT_MUSIC_BOT_NEXT_CMD.to_string()),
            music_bot_prev_cmd: non_empty_env(env, "TS_MUSIC_BOT_PREV_CMD")
                .or(file.music_bot_prev_cmd)
                .unwrap_or_else(|| DEFAULT_MUSIC_BOT_PREV_CMD.to_string()),
            music_bot_clear_cmd: non_empty_env(env, "TS_MUSIC_BOT_CLEAR_CMD")
                .or(file.music_bot_clear_cmd)
                .unwrap_or_else(|| DEFAULT_MUSIC_BOT_CLEAR_CMD.to_string()),
            music_bot_nickname: non_empty_env(env, "TS_MUSIC_BOT_NICKNAME")
                .or(file.music_bot_nickname)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
        };

        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        if self.server_address.trim().is_empty() {
            bail!("TS_SERVER_ADDRESS (or server_address in config.toml) must be set");
        }
        let nick_len = self.nickname.chars().count();
        if !(3..=30).contains(&nick_len) {
            bail!(
                "TS_NICKNAME must be 3..=30 characters (TeamSpeak 3 requirement), got {nick_len}"
            );
        }
        if !self.wake_kws_enabled && !self.wake_whisper_enabled {
            bail!("at least one wake mode (TS_WAKE_KWS_ENABLED or TS_WAKE_WHISPER_ENABLED) must be enabled");
        }
        if self.decoder_idle_secs == 0 {
            bail!("TS_DECODER_IDLE_SECS must be >= 1");
        }
        if self.echo_max_secs == 0 {
            bail!("TS_ECHO_MAX_SECS must be >= 1");
        }
        if self.echo_silence_flush_ms == 0 {
            bail!("TS_ECHO_SILENCE_FLUSH_MS must be >= 1");
        }
        if self.reconnect_initial_secs == 0 {
            bail!("TS_RECONNECT_INITIAL_SECS must be >= 1");
        }
        if self.reconnect_max_secs < self.reconnect_initial_secs {
            bail!("TS_RECONNECT_MAX_SECS must be >= TS_RECONNECT_INITIAL_SECS");
        }
        if self.health_max_age_secs == 0 {
            bail!("TS_HEALTH_MAX_AGE_SECS must be >= 1");
        }
        if !(0.0..1.0).contains(&self.vad_threshold) {
            bail!("TS_VAD_THRESHOLD must be in (0.0, 1.0)");
        }
        if self.vad_min_silence_ms < 100 {
            bail!("TS_VAD_SILENCE_MS must be >= 100");
        }
        if self.vad_min_speech_ms < 50 {
            bail!("TS_VAD_MIN_SPEECH_MS must be >= 50");
        }
        if self.max_record_secs == 0 {
            bail!("TS_MAX_RECORD_SECS must be >= 1");
        }
        if self.ort_num_threads < 1 {
            bail!("ORT_NUM_THREADS must be >= 1");
        }
        if self.llm_timeout_secs == 0 {
            bail!("TS_LLM_TIMEOUT_SECS must be >= 1");
        }
        if !matches!(
            self.tts_sample_rate,
            8_000 | 16_000 | 22_050 | 24_000 | 44_100 | 48_000
        ) {
            bail!(
                "DASHSCOPE_TTS_SAMPLE_RATE must be one of 8000/16000/22050/24000/44100/48000, got {}",
                self.tts_sample_rate
            );
        }
        if self.tts_volume > 100 {
            bail!("DASHSCOPE_TTS_VOLUME must be <= 100");
        }
        if !(0.5..=2.0).contains(&self.tts_rate) {
            bail!("DASHSCOPE_TTS_RATE must be in 0.5..=2.0");
        }
        match self.reminder_store.as_str() {
            "auto" | "redis" | "file" | "memory" => {}
            other => bail!(
                "TS_STORE_BACKEND / TS_REMINDER_STORE must be auto, redis, file, or memory (got {other})"
            ),
        }
        if self.reminder_store == "redis" && self.redis_host.is_none() {
            bail!(
                "REDIS_HOST must be set when TS_STORE_BACKEND=redis (or TS_REMINDER_STORE=redis)"
            );
        }
        if self.web_enabled {
            let _: std::net::SocketAddr = self
                .web_listen
                .parse()
                .with_context(|| format!("invalid TS_WEB_LISTEN address: {}", self.web_listen))?;
        }
        if self.voice_clone_model.trim().is_empty() {
            bail!("TS_VOICE_CLONE_MODEL must not be empty");
        }
        if self.dashscope_voice_enrollment_url.trim().is_empty() {
            bail!("DASHSCOPE_VOICE_ENROLLMENT_URL must not be empty");
        }
        if !(MIN_CHANNEL_HISTORY_SECS..=MAX_CHANNEL_HISTORY_SECS)
            .contains(&self.channel_history_secs)
        {
            bail!(
                "TS_CHANNEL_HISTORY_SECS must be in {}..={}, got {}",
                MIN_CHANNEL_HISTORY_SECS,
                MAX_CHANNEL_HISTORY_SECS,
                self.channel_history_secs
            );
        }
        for (name, val) in [
            ("TS_MUSIC_BOT_PLAY_PREFIX", &self.music_bot_play_prefix),
            ("TS_MUSIC_BOT_ADD_PREFIX", &self.music_bot_add_prefix),
            ("TS_MUSIC_BOT_PAUSE_CMD", &self.music_bot_pause_cmd),
            ("TS_MUSIC_BOT_RESUME_CMD", &self.music_bot_resume_cmd),
            ("TS_MUSIC_BOT_STOP_CMD", &self.music_bot_stop_cmd),
            ("TS_MUSIC_BOT_NEXT_CMD", &self.music_bot_next_cmd),
            ("TS_MUSIC_BOT_PREV_CMD", &self.music_bot_prev_cmd),
            ("TS_MUSIC_BOT_CLEAR_CMD", &self.music_bot_clear_cmd),
        ] {
            if val.trim().is_empty() || val.chars().any(char::is_control) {
                bail!("{name} must be non-empty and contain no control characters");
            }
        }
        Ok(())
    }

    pub fn resolved_data_dir(&self) -> &Path {
        &self.data_dir
    }

    pub fn resolved_store_backend(&self) -> &'static str {
        match self.reminder_store.as_str() {
            "redis" => "redis",
            "file" => "file",
            "memory" => "memory",
            _ => {
                if self.redis_host.is_some() {
                    "redis"
                } else {
                    "file"
                }
            }
        }
    }

    pub fn resolved_kws_model_dir(&self) -> PathBuf {
        self.kws_model_dir
            .clone()
            .unwrap_or_else(|| self.models_dir.join(DEFAULT_KWS_MODEL_SUBDIR))
    }

    pub fn resolved_vad_model_path(&self) -> PathBuf {
        self.vad_model_path
            .clone()
            .unwrap_or_else(|| self.models_dir.join("silero_vad.onnx"))
    }

    pub fn decoder_idle_timeout(&self) -> Duration {
        Duration::from_secs(self.decoder_idle_secs)
    }

    pub fn wake_no_speech_timeout(&self) -> Duration {
        Duration::from_millis(self.wake_no_speech_timeout_ms)
    }

    pub fn whisper_eos_grace(&self) -> Duration {
        Duration::from_millis(self.whisper_eos_grace_ms)
    }

    pub fn vad_min_silence_duration(&self) -> Duration {
        Duration::from_millis(self.vad_min_silence_ms)
    }

    #[cfg(test)]
    pub(crate) fn for_tests() -> Self {
        let mut env = HashMap::new();
        env.insert(
            "TS_SERVER_ADDRESS".to_string(),
            "127.0.0.1:9987".to_string(),
        );
        Self::from_sources(FileConfig::default(), &env).expect("default test config must be valid")
    }
}

/// Read only healthcheck settings without requiring `TS_SERVER_ADDRESS`.
pub fn health_config_from_env() -> Result<(PathBuf, u64)> {
    dotenvy::dotenv().ok();
    let path = non_empty_env(&ProcessEnv, "TS_HEALTH_FILE")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_HEALTH_FILE));
    let max_age =
        parse_env(&ProcessEnv, "TS_HEALTH_MAX_AGE_SECS")?.unwrap_or(DEFAULT_HEALTH_MAX_AGE_SECS);
    Ok((path, max_age))
}

fn non_empty_env(env: &impl EnvLookup, key: &str) -> Option<String> {
    env.get(key)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn parse_env<T: std::str::FromStr>(env: &impl EnvLookup, key: &str) -> Result<Option<T>>
where
    T::Err: fmt::Display,
{
    match non_empty_env(env, key) {
        Some(raw) => {
            let parsed = raw
                .parse::<T>()
                .map_err(|e| anyhow::anyhow!("invalid value for {key}: {e}"))?;
            Ok(Some(parsed))
        }
        None => Ok(None),
    }
}

fn parse_csv_env(env: &impl EnvLookup, key: &str) -> Option<Vec<String>> {
    non_empty_env(env, key).map(|raw| {
        raw.split([',', '，', ';'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect()
    })
}

fn parse_bool_env(env: &impl EnvLookup, key: &str) -> Result<Option<bool>> {
    match non_empty_env(env, key) {
        Some(raw) => match raw.to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Ok(Some(true)),
            "0" | "false" | "no" | "off" => Ok(Some(false)),
            _ => bail!("invalid boolean value for {key}: {raw}"),
        },
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_overrides_file_and_debug_masks_secrets() {
        let file_cfg: FileConfig = toml::from_str(
            r#"
            server_address = "ts.from-file.local:9987"
            server_password = "file-secret-password"
            channel = "Lobby"
            echo_max_secs = 5
            vad_min_silence_ms = 1400
            "#,
        )
        .unwrap();

        let mut env = HashMap::new();
        env.insert(
            "TS_SERVER_ADDRESS".to_string(),
            "ts.from-env.local:9987".to_string(),
        );
        env.insert(
            "TS_CHANNEL_PASSWORD".to_string(),
            "chan-secret-password".to_string(),
        );
        env.insert("DASHSCOPE_API_KEY".to_string(), "sk-secret-key".to_string());
        env.insert("REDIS_PASSWORD".to_string(), "redis-secret-pw".to_string());
        env.insert("TS_WEB_TOKEN".to_string(), "web-secret-tok".to_string());
        env.insert("TS_BILI_COOKIE".to_string(), "bili-secret-sess".to_string());
        env.insert(
            "TS_BILI_PREFERRED_UPS".to_string(),
            "UP主甲, 123456 , UP主乙".to_string(),
        );
        env.insert("TS_ECHO_MODE".to_string(), "true".to_string());
        env.insert("TS_WAKE_KWS_ENABLED".to_string(), "false".to_string());

        let cfg = Config::from_sources(file_cfg, &env).unwrap();
        assert_eq!(cfg.server_address, "ts.from-env.local:9987");
        assert_eq!(cfg.channel.as_deref(), Some("Lobby"));
        assert_eq!(cfg.echo_max_secs, 5);
        assert!(cfg.echo_mode);
        assert!(!cfg.wake_kws_enabled);
        assert!(cfg.wake_whisper_enabled);
        assert_eq!(cfg.vad_min_silence_ms, 1400);
        assert_eq!(
            cfg.bili_preferred_ups,
            vec![
                "UP主甲".to_string(),
                "123456".to_string(),
                "UP主乙".to_string()
            ]
        );
        assert_eq!(cfg.music_bot_play_prefix, "!b v");
        assert_eq!(cfg.music_bot_add_prefix, "!b add");
        assert_eq!(cfg.music_bot_pause_cmd, "!pause");
        assert_eq!(cfg.music_bot_resume_cmd, "!play");
        assert_eq!(cfg.music_bot_stop_cmd, "!stop");
        assert_eq!(cfg.music_bot_next_cmd, "!b next");
        assert_eq!(cfg.music_bot_prev_cmd, "!b pre");
        assert_eq!(cfg.music_bot_clear_cmd, "!b clear");

        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("file-secret-password"));
        assert!(!dbg.contains("chan-secret-password"));
        assert!(!dbg.contains("sk-secret-key"));
        assert!(!dbg.contains("redis-secret-pw"));
        assert!(!dbg.contains("web-secret-tok"));
        assert!(!dbg.contains("bili-secret-sess"));
        assert!(dbg.contains("[REDACTED]"));
    }

    #[test]
    fn default_preferred_ups_are_empty() {
        let cfg = Config::for_tests();
        assert!(cfg.bili_preferred_ups.is_empty());
    }

    #[test]
    fn rejects_missing_server_address() {
        let env = HashMap::new();
        let err = Config::from_sources(FileConfig::default(), &env).unwrap_err();
        assert!(err.to_string().contains("TS_SERVER_ADDRESS"));
    }

    #[test]
    fn rejects_short_nickname() {
        let mut env = HashMap::new();
        env.insert(
            "TS_SERVER_ADDRESS".to_string(),
            "ts.example.local:9987".to_string(),
        );
        env.insert("TS_NICKNAME".to_string(), "小星".to_string());
        let err = Config::from_sources(FileConfig::default(), &env).unwrap_err();
        assert!(err.to_string().contains("3..=30"));
    }

    #[test]
    fn rejects_all_wake_modes_disabled() {
        let mut env = HashMap::new();
        env.insert(
            "TS_SERVER_ADDRESS".to_string(),
            "ts.example.local:9987".to_string(),
        );
        env.insert("TS_WAKE_KWS_ENABLED".to_string(), "false".to_string());
        env.insert("TS_WAKE_WHISPER_ENABLED".to_string(), "false".to_string());
        let err = Config::from_sources(FileConfig::default(), &env).unwrap_err();
        assert!(err.to_string().contains("wake mode"));
    }

    #[test]
    fn rejects_redis_mode_without_host() {
        let mut env = HashMap::new();
        env.insert(
            "TS_SERVER_ADDRESS".to_string(),
            "ts.example.local:9987".to_string(),
        );
        env.insert("TS_REMINDER_STORE".to_string(), "redis".to_string());
        let err = Config::from_sources(FileConfig::default(), &env).unwrap_err();
        assert!(err.to_string().contains("REDIS_HOST"));
    }

    #[test]
    fn store_backend_auto_resolves_file_without_redis_and_redis_with_host() {
        let cfg = Config::for_tests();
        assert_eq!(cfg.resolved_store_backend(), "file");
        assert!(cfg.music_bot_enabled);

        let mut env = HashMap::new();
        env.insert(
            "TS_SERVER_ADDRESS".to_string(),
            "ts.example.local:9987".to_string(),
        );
        env.insert("REDIS_HOST".to_string(), "redis".to_string());
        let with_redis = Config::from_sources(FileConfig::default(), &env).unwrap();
        assert_eq!(with_redis.resolved_store_backend(), "redis");

        env.insert("TS_STORE_BACKEND".to_string(), "file".to_string());
        let forced_file = Config::from_sources(FileConfig::default(), &env).unwrap();
        assert_eq!(forced_file.resolved_store_backend(), "file");

        env.insert("TS_DATA_DIR".to_string(), "/var/lib/ts-voice".to_string());
        env.insert("TS_MUSIC_BOT_ENABLED".to_string(), "false".to_string());
        let custom_data = Config::from_sources(FileConfig::default(), &env).unwrap();
        assert_eq!(
            custom_data.resolved_data_dir(),
            Path::new("/var/lib/ts-voice")
        );
        assert_eq!(
            custom_data.identity_path,
            PathBuf::from("/var/lib/ts-voice/identity.key")
        );
        assert_eq!(
            custom_data.kws_keywords_path,
            PathBuf::from("/var/lib/ts-voice/keywords.txt")
        );
        assert!(!custom_data.music_bot_enabled);
    }
}
