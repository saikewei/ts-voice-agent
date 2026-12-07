use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::config::Config;
use crate::llm::{ContextSnapshot, SessionContext};
use crate::reminder::{format_cst, ReminderStore};

const MAX_RECENT_TURNS: usize = 30;

/// Live runtime toggles editable from the Web console without restart.
pub struct RuntimeSwitches {
    pub wake_kws_enabled: AtomicBool,
    pub wake_whisper_enabled: AtomicBool,
    pub chime_on_wake: AtomicBool,
    pub chime_on_whisper: AtomicBool,
    pub llm_enable_search: AtomicBool,
    pub echo_mode: AtomicBool,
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
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct SwitchesPatch {
    pub wake_kws_enabled: Option<bool>,
    pub wake_whisper_enabled: Option<bool>,
    pub chime_on_wake: Option<bool>,
    pub chime_on_whisper: Option<bool>,
    pub llm_enable_search: Option<bool>,
    pub echo_mode: Option<bool>,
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
    pub members: Vec<String>,
    pub activity: AgentActivity,
}

/// Commands dispatched from the Web console into the TS3 coordinator loop.
#[derive(Debug)]
pub enum ControlCommand {
    StopPlayback,
    SpeakText {
        text: String,
        send_channel_message: bool,
    },
    AskText {
        speaker: String,
        text: String,
    },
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
    pub keywords_path: PathBuf,
    pub kws_model_dir: PathBuf,
    pub llm_configured: bool,
    pub chat_model: String,
    pub tts_configured: bool,
    pub tts_model: String,
    pub tts_voice: String,
    pub control_tx: mpsc::Sender<ControlCommand>,
    pub context: Arc<Mutex<SessionContext>>,
    conn: Arc<Mutex<ConnectionSnapshot>>,
    turns: Arc<Mutex<VecDeque<TurnRecord>>>,
}

impl AppState {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: &Config,
        uid: String,
        switches: Arc<RuntimeSwitches>,
        active_decoders: Arc<AtomicUsize>,
        reminders: Arc<dyn ReminderStore>,
        llm_configured: bool,
        tts_configured: bool,
        control_tx: mpsc::Sender<ControlCommand>,
    ) -> Self {
        Self {
            started_at: Instant::now(),
            switches,
            active_decoders,
            reminders,
            keywords_path: cfg.kws_keywords_path.clone(),
            kws_model_dir: cfg.resolved_kws_model_dir(),
            llm_configured,
            chat_model: cfg.dashscope_chat_model.clone(),
            tts_configured,
            tts_model: cfg.tts_model.clone(),
            tts_voice: cfg.tts_voice.clone(),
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
                members: Vec::new(),
                activity: AgentActivity::Idle,
            })),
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
        }
    }

    pub fn update_members(&self, channel_name: String, members: Vec<String>) {
        let mut guard = self.conn.lock().expect("conn snapshot lock poisoned");
        guard.channel_name = channel_name;
        guard.members = members;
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
}
