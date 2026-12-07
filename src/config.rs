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
        Ok(())
    }

    pub fn decoder_idle_timeout(&self) -> Duration {
        Duration::from_secs(self.decoder_idle_secs)
    }

    pub fn echo_silence_flush(&self) -> Duration {
        Duration::from_millis(self.echo_silence_flush_ms)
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

        let cfg = Config::from_sources(file_cfg, &env).unwrap();
        assert_eq!(cfg.server_address, "ts.from-env.local:9987");
        assert_eq!(cfg.channel.as_deref(), Some("Lobby"));
        assert_eq!(cfg.echo_max_secs, 5);
        assert!(!cfg.echo_mode);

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
}
