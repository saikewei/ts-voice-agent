use std::collections::VecDeque;
use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};

use crate::audio::history::ChannelAudioHistory;
use crate::config::Config;
use crate::llm::{ContextSnapshot, SessionContext};
use crate::music::MusicManager;
use crate::reminder::{format_cst, ReminderStore};
use crate::voice::VoiceManager;

const MAX_RECENT_TURNS: usize = 30;

/// Live runtime toggles editable from the Web console without restart.
pub struct RuntimeSwitches {
    pub wake_kws_enabled: AtomicBool,
    pub wake_whisper_enabled: AtomicBool,
    pub chime_on_wake: AtomicBool,
    pub chime_on_whisper: AtomicBool,
    pub llm_enable_search: AtomicBool,
    pub echo_mode: AtomicBool,
    pub voice_clone_enabled: AtomicBool,
    pub channel_history_enabled: AtomicBool,
    pub music_bot_enabled: AtomicBool,
}

impl RuntimeSwitches {
    pub fn from_config(cfg: &Config) -> Self {
        Self {
            wake_kws_enabled: AtomicBool::new(cfg.wake_kws_enabled),
            wake_whisper_enabled: AtomicBool::new(cfg.wake_whisper_enabled),
            chime_on_wake: AtomicBool::new(cfg.chime_on_wake),
            chime_on_whisper: AtomicBool::new(cfg.chime_on_whisper),
            llm_enable_search: AtomicBool::new(cfg.llm_enable_search),
            echo_mode: AtomicBool::new(cfg.echo_mode),
            voice_clone_enabled: AtomicBool::new(cfg.voice_clone_enabled),
            channel_history_enabled: AtomicBool::new(cfg.channel_history_enabled),
            music_bot_enabled: AtomicBool::new(cfg.music_bot_enabled),
        }
    }

    pub fn snapshot(&self) -> SwitchesSnapshot {
        SwitchesSnapshot {
            wake_kws_enabled: self.wake_kws_enabled.load(Ordering::Relaxed),
            wake_whisper_enabled: self.wake_whisper_enabled.load(Ordering::Relaxed),
            chime_on_wake: self.chime_on_wake.load(Ordering::Relaxed),
            chime_on_whisper: self.chime_on_whisper.load(Ordering::Relaxed),
            llm_enable_search: self.llm_enable_search.load(Ordering::Relaxed),
            echo_mode: self.echo_mode.load(Ordering::Relaxed),
            voice_clone_enabled: self.voice_clone_enabled.load(Ordering::Relaxed),
            channel_history_enabled: self.channel_history_enabled.load(Ordering::Relaxed),
            music_bot_enabled: self.music_bot_enabled.load(Ordering::Relaxed),
        }
    }

    pub fn apply_patch(&self, patch: &SwitchesPatch) {
        if let Some(v) = patch.wake_kws_enabled {
            self.wake_kws_enabled.store(v, Ordering::Relaxed);
        }
        if let Some(v) = patch.wake_whisper_enabled {
            self.wake_whisper_enabled.store(v, Ordering::Relaxed);
        }
        if let Some(v) = patch.chime_on_wake {
            self.chime_on_wake.store(v, Ordering::Relaxed);
        }
        if let Some(v) = patch.chime_on_whisper {
            self.chime_on_whisper.store(v, Ordering::Relaxed);
        }
        if let Some(v) = patch.llm_enable_search {
            self.llm_enable_search.store(v, Ordering::Relaxed);
        }
        if let Some(v) = patch.echo_mode {
            self.echo_mode.store(v, Ordering::Relaxed);
        }
        if let Some(v) = patch.voice_clone_enabled {
            self.voice_clone_enabled.store(v, Ordering::Relaxed);
        }
        if let Some(v) = patch.channel_history_enabled {
            self.channel_history_enabled.store(v, Ordering::Relaxed);
        }
        if let Some(v) = patch.music_bot_enabled {
            self.music_bot_enabled.store(v, Ordering::Relaxed);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwitchesSnapshot {
    pub wake_kws_enabled: bool,
    pub wake_whisper_enabled: bool,
    pub chime_on_wake: bool,
    pub chime_on_whisper: bool,
    pub llm_enable_search: bool,
    pub echo_mode: bool,
    pub voice_clone_enabled: bool,
    pub channel_history_enabled: bool,
    pub music_bot_enabled: bool,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct SwitchesPatch {
    pub wake_kws_enabled: Option<bool>,
    pub wake_whisper_enabled: Option<bool>,
    pub chime_on_wake: Option<bool>,
    pub chime_on_whisper: Option<bool>,
    pub llm_enable_search: Option<bool>,
    pub echo_mode: Option<bool>,
    pub voice_clone_enabled: Option<bool>,
    pub channel_history_enabled: Option<bool>,
    pub music_bot_enabled: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentActivity {
    Idle,
    Listening,
    Thinking,
    Speaking,
}

#[derive(Debug, Clone, Serialize)]
pub struct TurnRecord {
    pub timestamp_cst: String,
    pub speaker: String,
    pub trigger: String,
    pub input_summary: String,
    pub reply: String,
    pub tools_used: Vec<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ConnectionSnapshot {
    pub connected: bool,
    pub server_name: String,
    pub channel_name: String,
    pub nickname: String,
    pub uid: String,
    pub identity_level: u8,
    pub members: Vec<String>,
    pub activity: AgentActivity,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChannelClientInfo {
    pub client_id: u16,
    pub nickname: String,
}

/// Validate a runtime TS3 nickname according to TeamSpeak 3 constraints (3..=30 chars, no control chars).
pub fn validate_ts_nickname(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("昵称不能为空");
    }
    if trimmed.chars().any(char::is_control) {
        bail!("昵称不能包含控制字符");
    }
    let len = trimmed.chars().count();
    if !(3..=30).contains(&len) {
        bail!("昵称长度需为 3~30 个字符（TeamSpeak 3 要求），当前 {len} 个字符");
    }
    Ok(trimmed.to_string())
}

/// Wrapper around `tsclientlib::Identity` whose `Debug` impl redacts private key material.
pub struct RedactedIdentity(Box<tsclientlib::Identity>);

impl RedactedIdentity {
    pub fn new(identity: tsclientlib::Identity) -> Self {
        Self(Box::new(identity))
    }

    pub fn into_inner(self) -> tsclientlib::Identity {
        *self.0
    }

    pub fn uid(&self) -> String {
        self.0.key().to_pub().get_uid()
    }

    pub fn level(&self) -> u8 {
        self.0.level()
    }
}

impl fmt::Debug for RedactedIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RedactedIdentity")
            .field("uid", &self.uid())
            .field("level", &self.level())
            .finish()
    }
}

/// Public confirmation returned after updating the bot's TS3 identity.
#[derive(Debug, Clone, Serialize)]
pub struct IdentityUpdated {
    pub uid: String,
    pub security_level: u8,
}

/// Commands dispatched from the Web console into the TS3 coordinator loop.
#[derive(Debug)]
pub enum ControlCommand {
    StopPlayback,
    SpeakText {
        text: String,
        send_channel_message: bool,
        voice: Option<String>,
    },
    AskText {
        speaker: String,
        text: String,
    },
    SetNickname {
        nickname: String,
        reply: oneshot::Sender<std::result::Result<String, String>>,
    },
    UpdateIdentity {
        identity: RedactedIdentity,
        reply: oneshot::Sender<std::result::Result<IdentityUpdated, String>>,
    },
    SendChannelText {
        text: String,
        reply: oneshot::Sender<std::result::Result<(), String>>,
    },
    RefreshIgnoredAudioClients,
    ClearContext,
    CompactContext,
}

/// Shared application state used by the TS3 loop and the embedded Web console.
#[derive(Clone)]
pub struct AppState {
    pub started_at: Instant,
    pub switches: Arc<RuntimeSwitches>,
    pub active_decoders: Arc<AtomicUsize>,
    pub reminders: Arc<dyn ReminderStore>,
    pub voice_manager: Arc<VoiceManager>,
    pub music_manager: Arc<MusicManager>,
    pub channel_history: Arc<ChannelAudioHistory>,
    pub keywords_path: PathBuf,
    pub kws_model_dir: PathBuf,
    pub llm_configured: bool,
    pub chat_model: String,
    pub tts_configured: bool,
    pub tts_model: String,
    pub tts_voice: String,
    pub default_volume: u8,
    pub volume: Arc<AtomicU8>,
    pub default_nickname: String,
    pub identity_security_level: u8,
    pub control_tx: mpsc::Sender<ControlCommand>,
    pub context: Arc<Mutex<SessionContext>>,
    conn: Arc<Mutex<ConnectionSnapshot>>,
    channel_clients: Arc<Mutex<Vec<ChannelClientInfo>>>,
    turns: Arc<Mutex<VecDeque<TurnRecord>>>,
}

impl AppState {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: &Config,
        uid: String,
        identity_level: u8,
        switches: Arc<RuntimeSwitches>,
        active_decoders: Arc<AtomicUsize>,
        reminders: Arc<dyn ReminderStore>,
        voice_manager: Arc<VoiceManager>,
        music_manager: Arc<MusicManager>,
        channel_history: Arc<ChannelAudioHistory>,
        llm_configured: bool,
        tts_configured: bool,
        control_tx: mpsc::Sender<ControlCommand>,
    ) -> Self {
        let default_volume = cfg.tts_volume.min(100);
        Self {
            started_at: Instant::now(),
            switches,
            active_decoders,
            reminders,
            voice_manager,
            music_manager,
            channel_history,
            keywords_path: cfg.kws_keywords_path.clone(),
            kws_model_dir: cfg.resolved_kws_model_dir(),
            llm_configured,
            chat_model: cfg.dashscope_chat_model.clone(),
            tts_configured,
            tts_model: cfg.tts_model.clone(),
            tts_voice: cfg.tts_voice.clone(),
            default_volume,
            volume: Arc::new(AtomicU8::new(default_volume)),
            default_nickname: cfg.nickname.clone(),
            identity_security_level: cfg.identity_security_level,
            control_tx,
            context: Arc::new(Mutex::new(SessionContext::new(
                cfg.context_window_secs,
                cfg.context_max_turns,
                cfg.context_max_tokens,
            ))),
            conn: Arc::new(Mutex::new(ConnectionSnapshot {
                connected: false,
                server_name: String::new(),
                channel_name: String::new(),
                nickname: cfg.nickname.clone(),
                uid,
                identity_level,
                members: Vec::new(),
                activity: AgentActivity::Idle,
            })),
            channel_clients: Arc::new(Mutex::new(Vec::new())),
            turns: Arc::new(Mutex::new(VecDeque::with_capacity(MAX_RECENT_TURNS))),
        }
    }

    pub fn set_connected(
        &self,
        connected: bool,
        server_name: String,
        channel_name: String,
        members: Vec<String>,
    ) {
        let mut guard = self.conn.lock().expect("conn snapshot lock poisoned");
        guard.connected = connected;
        guard.server_name = server_name;
        guard.channel_name = channel_name;
        guard.members = members;
        if !connected {
            guard.activity = AgentActivity::Idle;
            self.channel_clients
                .lock()
                .expect("channel clients lock poisoned")
                .clear();
        }
    }

    pub fn update_channel_clients(&self, channel_name: String, clients: Vec<ChannelClientInfo>) {
        let members: Vec<String> = clients.iter().map(|c| c.nickname.clone()).collect();
        {
            let mut guard = self.conn.lock().expect("conn snapshot lock poisoned");
            guard.channel_name = channel_name;
            guard.members = members;
        }
        *self
            .channel_clients
            .lock()
            .expect("channel clients lock poisoned") = clients;
    }

    pub fn channel_clients(&self) -> Vec<ChannelClientInfo> {
        self.channel_clients
            .lock()
            .expect("channel clients lock poisoned")
            .clone()
    }

    pub fn set_activity(&self, activity: AgentActivity) {
        let mut guard = self.conn.lock().expect("conn snapshot lock poisoned");
        guard.activity = activity;
    }

    pub fn connection_snapshot(&self) -> ConnectionSnapshot {
        self.conn
            .lock()
            .expect("conn snapshot lock poisoned")
            .clone()
    }

    pub fn push_turn(
        &self,
        speaker: String,
        trigger: &str,
        input_summary: String,
        reply: String,
        tools_used: Vec<String>,
        error: Option<String>,
    ) {
        let mut guard = self.turns.lock().expect("turns lock poisoned");
        while guard.len() >= MAX_RECENT_TURNS {
            guard.pop_back();
        }
        guard.push_front(TurnRecord {
            timestamp_cst: format_cst(chrono::Utc::now().timestamp()),
            speaker,
            trigger: trigger.to_string(),
            input_summary,
            reply,
            tools_used,
            error,
        });
    }

    pub fn recent_turns(&self) -> Vec<TurnRecord> {
        self.turns
            .lock()
            .expect("turns lock poisoned")
            .iter()
            .cloned()
            .collect()
    }

    pub fn context_snapshot(&self) -> ContextSnapshot {
        self.context
            .lock()
            .expect("context lock poisoned")
            .snapshot()
    }

    pub fn nickname(&self) -> String {
        self.conn
            .lock()
            .expect("conn snapshot lock poisoned")
            .nickname
            .clone()
    }

    pub fn set_nickname(&self, nickname: String) {
        let mut guard = self.conn.lock().expect("conn snapshot lock poisoned");
        if guard.nickname != nickname {
            guard.nickname = nickname;
        }
    }

    pub fn set_identity(&self, uid: String, identity_level: u8) {
        let mut guard = self.conn.lock().expect("conn snapshot lock poisoned");
        guard.uid = uid;
        guard.identity_level = identity_level;
    }

    pub fn volume(&self) -> u8 {
        self.volume.load(Ordering::Relaxed)
    }

    pub fn set_volume(&self, vol: u8) -> u8 {
        let clamped = vol.min(100);
        self.volume.store(clamped, Ordering::Relaxed);
        clamped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_ts3_nickname_constraints() {
        assert_eq!(validate_ts_nickname("小爱同学").unwrap(), "小爱同学");
        assert_eq!(validate_ts_nickname("  小爱 2.0  ").unwrap(), "小爱 2.0");
        assert!(validate_ts_nickname("").is_err());
        assert!(validate_ts_nickname("  ").is_err());
        assert!(validate_ts_nickname("小星").is_err());
        assert!(validate_ts_nickname(&"a".repeat(31)).is_err());
        assert!(validate_ts_nickname("小爱\n同学").is_err());
    }

    #[test]
    fn redacted_identity_debug_hides_private_key() {
        let id = tsclientlib::Identity::create();
        let serialized: serde_json::Value = serde_json::to_value(&id).unwrap();
        let priv_key = serialized["key"].as_str().unwrap();

        let wrapped = RedactedIdentity::new(id);
        let debug_str = format!("{wrapped:?}");
        assert!(debug_str.contains(&wrapped.uid()));
        assert!(!debug_str.contains(priv_key));
    }
}
