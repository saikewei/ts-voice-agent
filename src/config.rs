use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::Deserialize;

const DEFAULT_NICKNAME: &str = "小星助手";
const DEFAULT_IDENTITY_PATH: &str = "data/identity.key";
const DEFAULT_IDENTITY_SECURITY_LEVEL: u8 = 8;
pub const DEFAULT_HEALTH_FILE: &str = "/tmp/ts-voice-agent-healthy";
pub const DEFAULT_HEALTH_MAX_AGE_SECS: u64 = 30;
const DEFAULT_RECONNECT_INITIAL_SECS: u64 = 2;
const DEFAULT_RECONNECT_MAX_SECS: u64 = 60;
const DEFAULT_DECODER_IDLE_SECS: u64 = 3;
const DEFAULT_ECHO_MODE: bool = true;
const DEFAULT_ECHO_MAX_SECS: u64 = 3;
const DEFAULT_ECHO_SILENCE_FLUSH_MS: u64 = 700;

const DEFAULT_KWS_MODEL_SUBDIR: &str = "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01";
const DEFAULT_MODELS_DIR: &str = "models";
const DEFAULT_KEYWORDS_PATH: &str = "data/keywords.txt";
const DEFAULT_KWS_PREFER_INT8: bool = true;
const DEFAULT_KWS_SCORE: f32 = 1.5;
const DEFAULT_KWS_THRESHOLD: f32 = 0.25;
const DEFAULT_VAD_THRESHOLD: f32 = 0.5;
const DEFAULT_VAD_SILENCE_MS: u64 = 1_200;
const DEFAULT_VAD_MIN_SPEECH_MS: u64 = 250;
const DEFAULT_MAX_RECORD_SECS: u64 = 15;
const DEFAULT_WAKE_NO_SPEECH_TIMEOUT_MS: u64 = 4_000;
const DEFAULT_WHISPER_EOS_GRACE_MS: u64 = 350;
const DEFAULT_ORT_NUM_THREADS: i32 = 1;

/// Runtime configuration loaded from optional TOML file and `TS_*` env vars.
#[derive(Clone)]
pub struct Config {
    pub server_address: String,
    pub server_password: Option<String>,
    pub channel: Option<String>,
    pub channel_id: Option<u64>,
    pub channel_password: Option<String>,
    pub nickname: String,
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

        let cfg = Self {
            server_address,
            server_password: non_empty_env(env, "TS_SERVER_PASSWORD").or(file.server_password),
            channel: non_empty_env(env, "TS_CHANNEL").or(file.channel),
            channel_id: parse_env(env, "TS_CHANNEL_ID")?.or(file.channel_id),
            channel_password: non_empty_env(env, "TS_CHANNEL_PASSWORD").or(file.channel_password),
            nickname: non_empty_env(env, "TS_NICKNAME")
                .or(file.nickname)
                .unwrap_or_else(|| DEFAULT_NICKNAME.to_string()),
            identity_path: non_empty_env(env, "TS_IDENTITY_PATH")
                .map(PathBuf::from)
                .or(file.identity_path)
                .unwrap_or_else(|| PathBuf::from(DEFAULT_IDENTITY_PATH)),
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
            kws_keywords_path: non_empty_env(env, "TS_KEYWORDS_PATH")
                .map(PathBuf::from)
                .or(file.kws_keywords_path)
                .unwrap_or_else(|| PathBuf::from(DEFAULT_KEYWORDS_PATH)),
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
        Ok(())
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
    fn env_overrides_file_and_debug_masks_passwords() {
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
        env.insert("TS_ECHO_MODE".to_string(), "false".to_string());
        env.insert("TS_WAKE_KWS_ENABLED".to_string(), "false".to_string());

        let cfg = Config::from_sources(file_cfg, &env).unwrap();
        assert_eq!(cfg.server_address, "ts.from-env.local:9987");
        assert_eq!(cfg.channel.as_deref(), Some("Lobby"));
        assert_eq!(cfg.echo_max_secs, 5);
        assert!(!cfg.echo_mode);
        assert!(!cfg.wake_kws_enabled);
        assert!(cfg.wake_whisper_enabled);
        assert_eq!(cfg.vad_min_silence_ms, 1400);

        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("file-secret-password"));
        assert!(!dbg.contains("chan-secret-password"));
        assert!(dbg.contains("[REDACTED]"));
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
}
