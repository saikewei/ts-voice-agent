use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use chrono::Utc;
use redis::aio::ConnectionManager;
use redis::{AsyncCommands, ConnectionAddr, IntoConnectionInfo, RedisConnectionInfo};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::Mutex as AsyncMutex;

use crate::audio::wav::pcm16_to_wav_data_uri;
use crate::audio::DECODE_SAMPLE_RATE;
use crate::config::Config;
use crate::reminder::format_cst;
use crate::state::{ChannelClientInfo, RuntimeSwitches};
use crate::storage::{read_json_file, write_json_atomic};
use crate::tts::TtsVoiceOverride;

/// Maximum per-speaker rolling audio buffer duration in seconds (16 kHz * 15s * 2B = 480 KB).
pub const MAX_BUFFER_SECS: usize = 15;
/// Maximum distinct speakers cached simultaneously (~3.84 MB total RAM cap).
pub const MAX_BUFFERED_SPEAKERS: usize = 8;
/// Minimum speech duration required before sending to DashScope voice cloning.
pub const MIN_CLONE_SECS: f32 = 3.0;
/// RMS amplitude floor below which decoded frames are treated as silence/noise.
pub const SPEECH_RMS_THRESHOLD: f32 = 0.012;
/// Idle buffer expiration window.
pub const BUFFER_IDLE_TTL: Duration = Duration::from_secs(1800);
/// Maximum time a pending voice enrollment job waits for deployment before timing out.
const CLONE_POLL_TIMEOUT: Duration = Duration::from_secs(120);
/// Interval between DashScope `query_voice` checks.
const CLONE_POLL_INTERVAL: Duration = Duration::from_secs(2);

/// Reserved keywords that always mean the default system voice instead of a custom alias.
const RESERVED_DEFAULT_NAMES: &[&str] = &["default", "默认", "原声", "system", "xiaoai", "小爱"];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ClonedVoice {
    pub alias: String,
    pub voice_id: String,
    pub target_model: String,
    pub source_nickname: String,
    pub created_by: String,
    pub created_at_unix: i64,
    pub created_at_cst: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct BufferedSpeakerInfo {
    pub client_id: u16,
    pub nickname: String,
    pub duration_secs: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct PendingCloneInfo {
    pub alias: String,
    pub voice_id: String,
    pub target_model: String,
    pub source_nickname: String,
    pub created_by: String,
    pub status: String,
    pub elapsed_secs: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct VoiceLibrarySnapshot {
    pub store_backend: String,
    pub clone_model: String,
    pub default_model: String,
    pub default_voice: String,
    pub active_alias: Option<String>,
    pub voices: Vec<ClonedVoice>,
    pub buffered_speakers: Vec<BufferedSpeakerInfo>,
    pub pending_clones: Vec<PendingCloneInfo>,
}

#[derive(Debug, Clone)]
pub struct StartCloneResult {
    pub alias: String,
    pub voice_id: String,
    pub source_nickname: String,
    pub duration_secs: f32,
}

#[derive(Debug, Clone)]
pub struct VoiceNotification {
    pub alias: String,
    pub voice_id: String,
    pub target_model: String,
    pub source_nickname: String,
    pub created_by: String,
    pub auto_activate: bool,
    pub notify_client_id: Option<u16>,
    pub result: std::result::Result<(), String>,
}

#[derive(Debug)]
struct SpeakerSpeechBuffer {
    nickname: String,
    samples: VecDeque<i16>,
    last_active: Instant,
}

/// Bounded in-memory LRU ring buffers holding recent 16 kHz speech PCM per channel speaker.
pub struct RollingSpeechBank {
    max_samples_per_speaker: usize,
    max_speakers: usize,
    idle_ttl: Duration,
    speakers: Mutex<HashMap<u16, SpeakerSpeechBuffer>>,
}

impl Default for RollingSpeechBank {
    fn default() -> Self {
        Self::new(
            DECODE_SAMPLE_RATE * MAX_BUFFER_SECS,
            MAX_BUFFERED_SPEAKERS,
            BUFFER_IDLE_TTL,
        )
    }
}

impl RollingSpeechBank {
    pub fn new(max_samples_per_speaker: usize, max_speakers: usize, idle_ttl: Duration) -> Self {
        Self {
            max_samples_per_speaker: max_samples_per_speaker.max(1),
            max_speakers: max_speakers.max(1),
            idle_ttl,
            speakers: Mutex::new(HashMap::new()),
        }
    }

    /// Append a decoded 16 kHz PCM frame for `client_id` if RMS exceeds the speech floor.
    pub fn push_pcm(&self, client_id: u16, nickname: Option<&str>, pcm_16k: &[i16]) {
        if pcm_16k.is_empty() || frame_rms(pcm_16k) < SPEECH_RMS_THRESHOLD {
            return;
        }

        let now = Instant::now();
        let mut guard = self
            .speakers
            .lock()
            .expect("rolling speech bank lock poisoned");

        if !guard.contains_key(&client_id) && guard.len() >= self.max_speakers {
            if let Some(evict_id) = guard
                .iter()
                .min_by_key(|(_, entry)| entry.last_active)
                .map(|(&id, _)| id)
            {
                guard.remove(&evict_id);
            }
        }

        let max_samples = self.max_samples_per_speaker;
        let entry = guard
            .entry(client_id)
            .or_insert_with(|| SpeakerSpeechBuffer {
                nickname: nickname
                    .filter(|n| !n.trim().is_empty())
                    .map(ToString::to_string)
                    .unwrap_or_else(|| format!("client-{client_id}")),
                samples: VecDeque::with_capacity(max_samples.min(DECODE_SAMPLE_RATE * 5)),
                last_active: now,
            });

        if let Some(name) = nickname.map(str::trim).filter(|n| !n.is_empty()) {
            if entry.nickname != name {
                entry.nickname = name.to_string();
            }
        }
        entry.last_active = now;

        for &sample in pcm_16k {
            if entry.samples.len() >= max_samples {
                entry.samples.pop_front();
            }
            entry.samples.push_back(sample);
        }
    }

    /// Synchronize known TS3 client nicknames without creating empty buffers.
    pub fn sync_nicknames(&self, clients: &[(u16, String)]) {
        let mut guard = self
            .speakers
            .lock()
            .expect("rolling speech bank lock poisoned");
        for (client_id, nickname) in clients {
            if let Some(entry) = guard.get_mut(client_id) {
                let clean = nickname.trim();
                if !clean.is_empty() && entry.nickname != clean {
                    entry.nickname = clean.to_string();
                }
            }
        }
    }

    pub fn remove_speaker(&self, client_id: u16) {
        let mut guard = self
            .speakers
            .lock()
            .expect("rolling speech bank lock poisoned");
        guard.remove(&client_id);
    }

    pub fn clear(&self) {
        let mut guard = self
            .speakers
            .lock()
            .expect("rolling speech bank lock poisoned");
        guard.clear();
    }

    pub fn prune_idle(&self) {
        let now = Instant::now();
        let mut guard = self
            .speakers
            .lock()
            .expect("rolling speech bank lock poisoned");
        guard.retain(|_, entry| now.saturating_duration_since(entry.last_active) <= self.idle_ttl);
    }

    pub fn list_buffered(&self) -> Vec<BufferedSpeakerInfo> {
        let guard = self
            .speakers
            .lock()
            .expect("rolling speech bank lock poisoned");
        let mut list: Vec<BufferedSpeakerInfo> = guard
            .iter()
            .map(|(&client_id, entry)| BufferedSpeakerInfo {
                client_id,
                nickname: entry.nickname.clone(),
                duration_secs: entry.samples.len() as f32 / DECODE_SAMPLE_RATE as f32,
            })
            .collect();
        list.sort_by(|a, b| a.nickname.cmp(&b.nickname));
        list
    }

    pub fn snapshot_pcm(&self, client_id: u16) -> Option<(String, Vec<i16>)> {
        let guard = self
            .speakers
            .lock()
            .expect("rolling speech bank lock poisoned");
        let entry = guard.get(&client_id)?;
        let pcm: Vec<i16> = entry.samples.iter().copied().collect();
        Some((entry.nickname.clone(), pcm))
    }
}

fn frame_rms(pcm: &[i16]) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = pcm
        .iter()
        .map(|&s| {
            let norm = (s as f64) / 32768.0;
            norm * norm
        })
        .sum();
    (sum_sq / pcm.len() as f64).sqrt() as f32
}

#[async_trait]
pub trait VoiceStore: Send + Sync {
    fn backend_name(&self) -> &'static str;
    async fn upsert(&self, voice: ClonedVoice) -> Result<()>;
    async fn get(&self, alias: &str) -> Result<Option<ClonedVoice>>;
    async fn list(&self) -> Result<Vec<ClonedVoice>>;
    async fn delete(&self, alias: &str) -> Result<Option<ClonedVoice>>;
    async fn get_active(&self) -> Result<Option<String>>;
    async fn set_active(&self, alias: Option<&str>) -> Result<()>;
}

/// Build the configured cloned voice metadata store (`redis`, `file`, or `memory`).
pub async fn build_voice_store(cfg: &Config) -> Result<Arc<dyn VoiceStore>> {
    match cfg.resolved_store_backend() {
        "redis" => {
            let host = cfg
                .redis_host
                .as_deref()
                .context("REDIS_HOST is required for Redis voice store")?;
            let store = RedisVoiceStore::connect(
                host,
                cfg.redis_port,
                cfg.redis_password.as_deref(),
                cfg.redis_db,
                &cfg.redis_key_prefix,
            )
            .await?;
            Ok(Arc::new(store))
        }
        "file" => {
            let path = cfg.resolved_data_dir().join("voices.json");
            let store = FileVoiceStore::open(path).await?;
            tracing::info!(path = %store.path.display(), "using local file voice store");
            Ok(Arc::new(store))
        }
        _ => {
            tracing::info!(
                "using in-memory voice store (cloned voices will not persist across restarts)"
            );
            Ok(Arc::new(MemoryVoiceStore::default()))
        }
    }
}

/// Local JSON file-backed cloned voice store.
pub struct FileVoiceStore {
    path: PathBuf,
    inner: AsyncMutex<MemoryVoiceInner>,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct FileVoiceSnapshot {
    items: Vec<ClonedVoice>,
    active: Option<String>,
}

impl FileVoiceStore {
    pub async fn open(path: PathBuf) -> Result<Self> {
        let snapshot: FileVoiceSnapshot = read_json_file(&path).await?.unwrap_or_default();
        let mut items = HashMap::new();
        for voice in snapshot.items {
            items.insert(voice.alias.clone(), voice);
        }
        Ok(Self {
            path,
            inner: AsyncMutex::new(MemoryVoiceInner {
                items,
                active: snapshot.active,
            }),
        })
    }

    fn snapshot_from(state: &MemoryVoiceInner) -> FileVoiceSnapshot {
        let mut items: Vec<ClonedVoice> = state.items.values().cloned().collect();
        items.sort_by(|a, b| a.alias.cmp(&b.alias));
        FileVoiceSnapshot {
            items,
            active: state.active.clone(),
        }
    }
}

#[async_trait]
impl VoiceStore for FileVoiceStore {
    fn backend_name(&self) -> &'static str {
        "file"
    }

    async fn upsert(&self, voice: ClonedVoice) -> Result<()> {
        let mut guard = self.inner.lock().await;
        let mut next_state = guard.clone();
        next_state.items.insert(voice.alias.clone(), voice);
        write_json_atomic(&self.path, &Self::snapshot_from(&next_state)).await?;
        *guard = next_state;
        Ok(())
    }

    async fn get(&self, alias: &str) -> Result<Option<ClonedVoice>> {
        let guard = self.inner.lock().await;
        Ok(guard.items.get(alias).cloned())
    }

    async fn list(&self) -> Result<Vec<ClonedVoice>> {
        let guard = self.inner.lock().await;
        let mut list: Vec<ClonedVoice> = guard.items.values().cloned().collect();
        list.sort_by(|a, b| {
            b.created_at_unix
                .cmp(&a.created_at_unix)
                .then_with(|| a.alias.cmp(&b.alias))
        });
        Ok(list)
    }

    async fn delete(&self, alias: &str) -> Result<Option<ClonedVoice>> {
        let mut guard = self.inner.lock().await;
        let mut next_state = guard.clone();
        let removed = next_state.items.remove(alias);
        if removed.is_none() && next_state.active.as_deref() != Some(alias) {
            return Ok(None);
        }
        if next_state.active.as_deref() == Some(alias) {
            next_state.active = None;
        }
        write_json_atomic(&self.path, &Self::snapshot_from(&next_state)).await?;
        *guard = next_state;
        Ok(removed)
    }

    async fn get_active(&self) -> Result<Option<String>> {
        let guard = self.inner.lock().await;
        Ok(guard.active.clone())
    }

    async fn set_active(&self, alias: Option<&str>) -> Result<()> {
        let mut guard = self.inner.lock().await;
        let mut next_state = guard.clone();
        next_state.active = alias.map(ToString::to_string);
        write_json_atomic(&self.path, &Self::snapshot_from(&next_state)).await?;
        *guard = next_state;
        Ok(())
    }
}

#[derive(Default)]
pub struct MemoryVoiceStore {
    inner: Mutex<MemoryVoiceInner>,
}

#[derive(Default, Clone)]
struct MemoryVoiceInner {
    items: HashMap<String, ClonedVoice>,
    active: Option<String>,
}

#[async_trait]
impl VoiceStore for MemoryVoiceStore {
    fn backend_name(&self) -> &'static str {
        "memory"
    }

    async fn upsert(&self, voice: ClonedVoice) -> Result<()> {
        let mut guard = self.inner.lock().expect("memory voice store lock poisoned");
        guard.items.insert(voice.alias.clone(), voice);
        Ok(())
    }

    async fn get(&self, alias: &str) -> Result<Option<ClonedVoice>> {
        let guard = self.inner.lock().expect("memory voice store lock poisoned");
        Ok(guard.items.get(alias).cloned())
    }

    async fn list(&self) -> Result<Vec<ClonedVoice>> {
        let guard = self.inner.lock().expect("memory voice store lock poisoned");
        let mut list: Vec<ClonedVoice> = guard.items.values().cloned().collect();
        list.sort_by(|a, b| {
            b.created_at_unix
                .cmp(&a.created_at_unix)
                .then_with(|| a.alias.cmp(&b.alias))
        });
        Ok(list)
    }

    async fn delete(&self, alias: &str) -> Result<Option<ClonedVoice>> {
        let mut guard = self.inner.lock().expect("memory voice store lock poisoned");
        let removed = guard.items.remove(alias);
        if guard.active.as_deref() == Some(alias) {
            guard.active = None;
        }
        Ok(removed)
    }

    async fn get_active(&self) -> Result<Option<String>> {
        let guard = self.inner.lock().expect("memory voice store lock poisoned");
        Ok(guard.active.clone())
    }

    async fn set_active(&self, alias: Option<&str>) -> Result<()> {
        let mut guard = self.inner.lock().expect("memory voice store lock poisoned");
        guard.active = alias.map(ToString::to_string);
        Ok(())
    }
}

pub struct RedisVoiceStore {
    conn: ConnectionManager,
    items_key: String,
    active_key: String,
}

impl RedisVoiceStore {
    pub async fn connect(
        host: &str,
        port: u16,
        password: Option<&str>,
        db: i64,
        prefix: &str,
    ) -> Result<Self> {
        let mut redis_settings = RedisConnectionInfo::default().set_db(db);
        if let Some(pw) = password.filter(|s| !s.is_empty()) {
            redis_settings = redis_settings.set_password(pw);
        }

        let info = "redis://127.0.0.1:6379"
            .into_connection_info()?
            .set_addr(ConnectionAddr::Tcp(host.to_string(), port))
            .set_redis_settings(redis_settings);

        let client = redis::Client::open(info).context("failed to build Redis client")?;
        let mut conn = ConnectionManager::new(client)
            .await
            .context("failed to connect to Redis server")?;

        let _: String = redis::cmd("PING")
            .query_async(&mut conn)
            .await
            .context("Redis PING failed")?;
        tracing::info!(host, port, db, prefix, "connected to Redis voice store");

        let clean_prefix = prefix.trim_end_matches(':');
        Ok(Self {
            conn,
            items_key: format!("{clean_prefix}:voices:items"),
            active_key: format!("{clean_prefix}:voices:active"),
        })
    }
}

#[async_trait]
impl VoiceStore for RedisVoiceStore {
    fn backend_name(&self) -> &'static str {
        "redis"
    }

    async fn upsert(&self, voice: ClonedVoice) -> Result<()> {
        let mut conn = self.conn.clone();
        let payload = serde_json::to_string(&voice)?;
        let _: i64 = conn
            .hset(&self.items_key, &voice.alias, payload)
            .await
            .context("Redis HSET voice failed")?;
        Ok(())
    }

    async fn get(&self, alias: &str) -> Result<Option<ClonedVoice>> {
        let mut conn = self.conn.clone();
        let raw: Option<String> = conn
            .hget(&self.items_key, alias)
            .await
            .context("Redis HGET voice failed")?;
        match raw {
            Some(json_str) => Ok(Some(serde_json::from_str(&json_str)?)),
            None => Ok(None),
        }
    }

    async fn list(&self) -> Result<Vec<ClonedVoice>> {
        let mut conn = self.conn.clone();
        let map: HashMap<String, String> = conn
            .hgetall(&self.items_key)
            .await
            .context("Redis HGETALL voices failed")?;
        let mut list = Vec::with_capacity(map.len());
        for raw in map.into_values() {
            if let Ok(voice) = serde_json::from_str::<ClonedVoice>(&raw) {
                list.push(voice);
            }
        }
        list.sort_by(|a, b| {
            b.created_at_unix
                .cmp(&a.created_at_unix)
                .then_with(|| a.alias.cmp(&b.alias))
        });
        Ok(list)
    }

    async fn delete(&self, alias: &str) -> Result<Option<ClonedVoice>> {
        let mut conn = self.conn.clone();
        let existing = self.get(alias).await?;
        let _: i64 = conn
            .hdel(&self.items_key, alias)
            .await
            .context("Redis HDEL voice failed")?;
        let active: Option<String> = conn
            .get(&self.active_key)
            .await
            .context("Redis GET active voice failed")?;
        if active.as_deref() == Some(alias) {
            let _: i64 = conn
                .del(&self.active_key)
                .await
                .context("Redis DEL active voice failed")?;
        }
        Ok(existing)
    }

    async fn get_active(&self) -> Result<Option<String>> {
        let mut conn = self.conn.clone();
        let active: Option<String> = conn
            .get(&self.active_key)
            .await
            .context("Redis GET active voice failed")?;
        Ok(active.filter(|s| !s.trim().is_empty()))
    }

    async fn set_active(&self, alias: Option<&str>) -> Result<()> {
        let mut conn = self.conn.clone();
        match alias.map(str::trim).filter(|s| !s.is_empty()) {
            Some(name) => {
                let _: () = conn
                    .set(&self.active_key, name)
                    .await
                    .context("Redis SET active voice failed")?;
            }
            None => {
                let _: i64 = conn
                    .del(&self.active_key)
                    .await
                    .context("Redis DEL active voice failed")?;
            }
        }
        Ok(())
    }
}

/// HTTP client for DashScope CosyVoice `voice-enrollment` API.
pub struct VoiceEnrollmentClient {
    http: Client,
    endpoint: String,
    api_key: String,
}

impl VoiceEnrollmentClient {
    pub fn new(endpoint: String, api_key: String) -> Result<Self> {
        let http = Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .context("failed to build voice enrollment HTTP client")?;
        Ok(Self {
            http,
            endpoint,
            api_key,
        })
    }

    async fn post_action(&self, input: Value) -> Result<Value> {
        let body = json!({
            "model": "voice-enrollment",
            "input": input,
        });
        let resp = self
            .http
            .post(&self.endpoint)
            .bearer_auth(&self.api_key)
            .json(&body)
            .send()
            .await
            .context("failed to call DashScope voice-enrollment API")?;

        let status = resp.status();
        let text = resp
            .text()
            .await
            .context("failed to read voice-enrollment response body")?;
        if !status.is_success() {
            bail!("DashScope voice-enrollment error ({status}): {text}");
        }

        let parsed: Value = serde_json::from_str(&text)
            .with_context(|| format!("invalid JSON from voice-enrollment: {text}"))?;
        if let Some(code) = parsed.get("code").and_then(Value::as_str) {
            if !code.is_empty() && !code.eq_ignore_ascii_case("Success") {
                let msg = parsed
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown error");
                bail!("DashScope voice-enrollment rejected ({code}): {msg}");
            }
        }
        Ok(parsed)
    }

    pub async fn create_voice(
        &self,
        target_model: &str,
        prefix: &str,
        wav_data_uri: &str,
    ) -> Result<String> {
        let resp = self
            .post_action(json!({
                "action": "create_voice",
                "target_model": target_model,
                "prefix": prefix,
                "audio": wav_data_uri,
            }))
            .await?;

        let voice_id = resp
            .pointer("/output/voice_id")
            .and_then(Value::as_str)
            .or_else(|| resp.pointer("/output/voice").and_then(Value::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .context("voice-enrollment create_voice response missing output.voice_id")?;

        Ok(voice_id.to_string())
    }

    pub async fn query_voice_status(&self, voice_id: &str) -> Result<VoiceQueryStatus> {
        let resp = self
            .post_action(json!({
                "action": "query_voice",
                "voice_id": voice_id,
            }))
            .await?;

        let status = resp
            .pointer("/output/status")
            .and_then(Value::as_str)
            .unwrap_or("DEPLOYING")
            .trim()
            .to_ascii_uppercase();
        let reason = resp
            .pointer("/output/message")
            .and_then(Value::as_str)
            .or_else(|| {
                resp.pointer("/output/status_message")
                    .and_then(Value::as_str)
            })
            .map(ToString::to_string);

        match status.as_str() {
            "OK" => Ok(VoiceQueryStatus::Ready),
            "UNDEPLOYED" | "FAILED" | "ERROR" => Ok(VoiceQueryStatus::Failed(
                reason.unwrap_or_else(|| format!("enrollment status {status}")),
            )),
            _ => Ok(VoiceQueryStatus::Pending(status)),
        }
    }

    pub async fn delete_voice(&self, voice_id: &str) -> Result<()> {
        let _ = self
            .post_action(json!({
                "action": "delete_voice",
                "voice_id": voice_id,
            }))
            .await?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceQueryStatus {
    Ready,
    Pending(String),
    Failed(String),
}

#[derive(Debug, Clone)]
struct PendingCloneJob {
    alias: String,
    voice_id: String,
    target_model: String,
    source_nickname: String,
    created_by: String,
    auto_activate: bool,
    notify_client_id: Option<u16>,
    status: String,
    started_at: Instant,
    next_poll_at: Instant,
}

/// Coordinates rolling PCM speech capture, DashScope voice enrollment, and voice switching.
pub struct VoiceManager {
    pub store: Arc<dyn VoiceStore>,
    pub bank: Arc<RollingSpeechBank>,
    pub enrollment: Option<Arc<VoiceEnrollmentClient>>,
    pub switches: Arc<RuntimeSwitches>,
    pub clone_model: String,
    pub default_model: String,
    pub default_voice: String,
    pending: Mutex<Vec<PendingCloneJob>>,
}

impl VoiceManager {
    pub fn from_config(
        cfg: &Config,
        store: Arc<dyn VoiceStore>,
        bank: Arc<RollingSpeechBank>,
        switches: Arc<RuntimeSwitches>,
    ) -> Result<Self> {
        let enrollment = match cfg
            .dashscope_api_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(api_key) => Some(Arc::new(VoiceEnrollmentClient::new(
                cfg.dashscope_voice_enrollment_url.clone(),
                api_key.to_string(),
            )?)),
            None => None,
        };

        Ok(Self {
            store,
            bank,
            enrollment,
            switches,
            clone_model: cfg.voice_clone_model.clone(),
            default_model: cfg.tts_model.clone(),
            default_voice: cfg.tts_voice.clone(),
            pending: Mutex::new(Vec::new()),
        })
    }

    pub fn is_clone_enabled(&self) -> bool {
        self.switches
            .voice_clone_enabled
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Start async voice cloning from the rolling speech buffer of `client_id`.
    pub async fn start_clone_from_buffer(
        &self,
        client_id: u16,
        source_nickname_hint: Option<&str>,
        requested_alias: Option<&str>,
        created_by: &str,
        auto_activate: bool,
        notify_client_id: Option<u16>,
    ) -> Result<StartCloneResult> {
        if !self.is_clone_enabled() {
            bail!("声音复刻功能当前已关闭，可在控制台开启 voice_clone_enabled");
        }
        let enrollment = self
            .enrollment
            .as_ref()
            .context("未配置 DASHSCOPE_API_KEY，无法调用声音复刻接口")?;

        let (buf_nick, pcm) =
            self.bank
                .snapshot_pcm(client_id)
                .with_context(|| match source_nickname_hint {
                    Some(nick) => format!(
                        "还没有缓存到 {nick} 的足够语音，请让 {nick} 先在频道里说几秒钟再试"
                    ),
                    None => "还没有缓存到该说话人的语音，请先在频道里说几秒钟再试".to_string(),
                })?;

        let source_nickname = source_nickname_hint
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&buf_nick)
            .to_string();

        let duration_secs = pcm.len() as f32 / DECODE_SAMPLE_RATE as f32;
        if duration_secs < MIN_CLONE_SECS {
            bail!(
                "{source_nickname} 当前仅缓存了 {duration_secs:.1} 秒有效语音，至少需要 {MIN_CLONE_SECS:.1} 秒才能复刻"
            );
        }

        let alias = sanitize_alias(
            requested_alias.unwrap_or(&source_nickname),
            &source_nickname,
        )?;
        if self.has_pending_alias(&alias) {
            bail!("音色「{alias}」正在创建中，请稍候完成");
        }

        let prefix = sanitize_prefix(&alias);
        let wav_data_uri = pcm16_to_wav_data_uri(&pcm, DECODE_SAMPLE_RATE as u32);
        let voice_id = enrollment
            .create_voice(&self.clone_model, &prefix, &wav_data_uri)
            .await?;

        let now = Instant::now();
        {
            let mut guard = self.pending.lock().expect("pending clones lock poisoned");
            guard.push(PendingCloneJob {
                alias: alias.clone(),
                voice_id: voice_id.clone(),
                target_model: self.clone_model.clone(),
                source_nickname: source_nickname.clone(),
                created_by: created_by.to_string(),
                auto_activate,
                notify_client_id,
                status: "DEPLOYING".to_string(),
                started_at: now,
                next_poll_at: now + CLONE_POLL_INTERVAL,
            });
        }

        Ok(StartCloneResult {
            alias,
            voice_id,
            source_nickname,
            duration_secs,
        })
    }

    fn has_pending_alias(&self, alias: &str) -> bool {
        let guard = self.pending.lock().expect("pending clones lock poisoned");
        guard
            .iter()
            .any(|job| job.alias.eq_ignore_ascii_case(alias))
    }

    /// Poll due pending enrollment jobs and finalize ready/failed voices.
    pub async fn poll_pending_clones(&self) -> Vec<VoiceNotification> {
        let Some(enrollment) = self.enrollment.as_ref() else {
            return Vec::new();
        };

        let now = Instant::now();
        let due_jobs: Vec<PendingCloneJob> = {
            let guard = self.pending.lock().expect("pending clones lock poisoned");
            guard
                .iter()
                .filter(|job| now >= job.next_poll_at)
                .cloned()
                .collect()
        };

        if due_jobs.is_empty() {
            return Vec::new();
        }

        let mut notifications = Vec::new();
        for job in due_jobs {
            if now.saturating_duration_since(job.started_at) > CLONE_POLL_TIMEOUT {
                self.remove_pending_job(&job.voice_id);
                notifications.push(VoiceNotification {
                    alias: job.alias,
                    voice_id: job.voice_id,
                    target_model: job.target_model,
                    source_nickname: job.source_nickname,
                    created_by: job.created_by,
                    auto_activate: job.auto_activate,
                    notify_client_id: job.notify_client_id,
                    result: Err("等待声音复刻部署超时，请稍后重试".to_string()),
                });
                continue;
            }

            match enrollment.query_voice_status(&job.voice_id).await {
                Ok(VoiceQueryStatus::Ready) => {
                    let now_unix = Utc::now().timestamp();
                    let voice = ClonedVoice {
                        alias: job.alias.clone(),
                        voice_id: job.voice_id.clone(),
                        target_model: job.target_model.clone(),
                        source_nickname: job.source_nickname.clone(),
                        created_by: job.created_by.clone(),
                        created_at_unix: now_unix,
                        created_at_cst: format_cst(now_unix),
                    };
                    let save_res = match self.store.upsert(voice).await {
                        Ok(()) => {
                            if job.auto_activate {
                                self.store
                                    .set_active(Some(&job.alias))
                                    .await
                                    .map_err(|e| e.to_string())
                            } else {
                                Ok(())
                            }
                        }
                        Err(err) => Err(err.to_string()),
                    };

                    self.remove_pending_job(&job.voice_id);
                    notifications.push(VoiceNotification {
                        alias: job.alias,
                        voice_id: job.voice_id,
                        target_model: job.target_model,
                        source_nickname: job.source_nickname,
                        created_by: job.created_by,
                        auto_activate: job.auto_activate,
                        notify_client_id: job.notify_client_id,
                        result: save_res,
                    });
                }
                Ok(VoiceQueryStatus::Pending(status)) => {
                    self.reschedule_pending_job(&job.voice_id, status);
                }
                Ok(VoiceQueryStatus::Failed(reason)) => {
                    self.remove_pending_job(&job.voice_id);
                    notifications.push(VoiceNotification {
                        alias: job.alias,
                        voice_id: job.voice_id,
                        target_model: job.target_model,
                        source_nickname: job.source_nickname,
                        created_by: job.created_by,
                        auto_activate: job.auto_activate,
                        notify_client_id: job.notify_client_id,
                        result: Err(reason),
                    });
                }
                Err(err) => {
                    tracing::warn!(
                        alias = %job.alias,
                        voice_id = %job.voice_id,
                        error = %err,
                        "voice-enrollment query_voice failed; will retry"
                    );
                    self.reschedule_pending_job(&job.voice_id, "RETRYING".to_string());
                }
            }
        }

        notifications
    }

    fn remove_pending_job(&self, voice_id: &str) {
        let mut guard = self.pending.lock().expect("pending clones lock poisoned");
        guard.retain(|job| job.voice_id != voice_id);
    }

    fn reschedule_pending_job(&self, voice_id: &str, status: String) {
        let next = Instant::now() + CLONE_POLL_INTERVAL;
        let mut guard = self.pending.lock().expect("pending clones lock poisoned");
        if let Some(job) = guard.iter_mut().find(|j| j.voice_id == voice_id) {
            job.status = status;
            job.next_poll_at = next;
        }
    }

    /// Resolve a voice by alias (exact -> case-insensitive -> latest source_nickname match).
    pub async fn resolve_voice(&self, query: &str) -> Result<Option<ClonedVoice>> {
        let needle = query.trim();
        if needle.is_empty() || is_reserved_default_name(needle) {
            return Ok(None);
        }
        if let Some(exact) = self.store.get(needle).await? {
            return Ok(Some(exact));
        }
        let all = self.store.list().await?;
        if let Some(ci) = all
            .iter()
            .find(|v| v.alias.eq_ignore_ascii_case(needle))
            .cloned()
        {
            return Ok(Some(ci));
        }
        Ok(all
            .into_iter()
            .find(|v| v.source_nickname.eq_ignore_ascii_case(needle)))
    }

    /// Resolve per-utterance TTS model/voice override from an explicit alias or the active voice.
    pub async fn resolve_tts_override(
        &self,
        explicit_target: Option<&str>,
    ) -> Result<Option<TtsVoiceOverride>> {
        let target_name = match explicit_target.map(str::trim).filter(|s| !s.is_empty()) {
            Some(name) => {
                if is_reserved_default_name(name) {
                    return Ok(None);
                }
                name.to_string()
            }
            None => match self.store.get_active().await? {
                Some(active) => active,
                None => return Ok(None),
            },
        };

        let Some(voice) = self.resolve_voice(&target_name).await? else {
            return Ok(None);
        };

        Ok(Some(TtsVoiceOverride {
            model: Some(voice.target_model),
            voice: Some(voice.voice_id),
        }))
    }

    /// Switch the channel's active voice (`default` / `默认` resets to system default).
    pub async fn switch_active(&self, target: &str) -> Result<Option<ClonedVoice>> {
        let clean = target.trim();
        if clean.is_empty() || is_reserved_default_name(clean) {
            self.store.set_active(None).await?;
            return Ok(None);
        }
        let voice = self
            .resolve_voice(clean)
            .await?
            .with_context(|| format!("未找到已复刻的音色「{clean}」"))?;
        self.store.set_active(Some(&voice.alias)).await?;
        Ok(Some(voice))
    }

    /// Delete a cloned voice remotely from DashScope and locally from `VoiceStore`.
    pub async fn delete_voice(&self, query: &str) -> Result<ClonedVoice> {
        let voice = self
            .resolve_voice(query)
            .await?
            .with_context(|| format!("未找到已复刻的音色「{query}」"))?;

        if let Some(enrollment) = self.enrollment.as_ref() {
            if let Err(err) = enrollment.delete_voice(&voice.voice_id).await {
                tracing::warn!(
                    alias = %voice.alias,
                    voice_id = %voice.voice_id,
                    error = %err,
                    "remote DashScope delete_voice failed; removing local metadata anyway"
                );
            }
        }

        self.store.delete(&voice.alias).await?;
        Ok(voice)
    }

    pub async fn list_snapshot(&self) -> Result<VoiceLibrarySnapshot> {
        let voices = self.store.list().await?;
        let active_alias = self.store.get_active().await?;
        let buffered_speakers = self.bank.list_buffered();
        let now = Instant::now();
        let pending_clones = {
            let guard = self.pending.lock().expect("pending clones lock poisoned");
            guard
                .iter()
                .map(|job| PendingCloneInfo {
                    alias: job.alias.clone(),
                    voice_id: job.voice_id.clone(),
                    target_model: job.target_model.clone(),
                    source_nickname: job.source_nickname.clone(),
                    created_by: job.created_by.clone(),
                    status: job.status.clone(),
                    elapsed_secs: now.saturating_duration_since(job.started_at).as_secs(),
                })
                .collect()
        };

        Ok(VoiceLibrarySnapshot {
            store_backend: self.store.backend_name().to_string(),
            clone_model: self.clone_model.clone(),
            default_model: self.default_model.clone(),
            default_voice: self.default_voice.clone(),
            active_alias,
            voices,
            buffered_speakers,
            pending_clones,
        })
    }
}

pub fn is_reserved_default_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    RESERVED_DEFAULT_NAMES
        .iter()
        .any(|reserved| *reserved == lower)
}

/// Resolve a channel member by nickname (exact, case-insensitive, or unique substring).
pub fn resolve_channel_client<'a>(
    clients: &'a [ChannelClientInfo],
    query: &str,
) -> Result<&'a ChannelClientInfo> {
    let needle = query.trim().trim_start_matches('@').trim();
    if needle.is_empty() {
        bail!("未指定目标成员名称");
    }

    if let Some(exact) = clients.iter().find(|c| c.nickname == needle) {
        return Ok(exact);
    }

    let needle_lower = needle.to_ascii_lowercase();
    if let Some(ci) = clients
        .iter()
        .find(|c| c.nickname.to_ascii_lowercase() == needle_lower)
    {
        return Ok(ci);
    }

    let partials: Vec<&ChannelClientInfo> = clients
        .iter()
        .filter(|c| {
            c.nickname.to_ascii_lowercase().contains(&needle_lower)
                || needle_lower.contains(&c.nickname.to_ascii_lowercase())
        })
        .collect();

    match partials.len() {
        1 => Ok(partials[0]),
        0 => {
            let available: Vec<&str> = clients.iter().map(|c| c.nickname.as_str()).collect();
            if available.is_empty() {
                bail!("频道里当前没有其他在线成员");
            }
            bail!(
                "频道里找不到成员「{needle}」，当前在线：{}",
                available.join("、")
            );
        }
        _ => {
            let matched: Vec<&str> = partials.iter().map(|c| c.nickname.as_str()).collect();
            bail!("匹配到多个成员（{}），请写更完整的昵称", matched.join("、"));
        }
    }
}

fn sanitize_alias(requested: &str, fallback_source: &str) -> Result<String> {
    let clean = requested.trim();
    if clean.is_empty() {
        bail!("音色名称不能为空");
    }
    if is_reserved_default_name(clean) {
        let alt = format!("{}_voice", fallback_source.trim());
        if !is_reserved_default_name(&alt) && alt.chars().count() <= 32 {
            return Ok(alt);
        }
        bail!("音色名称「{clean}」为系统保留字，请换个名字");
    }
    if clean.chars().count() > 32 {
        bail!("音色名称最多 32 个字符");
    }
    Ok(clean.to_string())
}

/// Build an ASCII `[a-z0-9]{1,10}` DashScope `prefix` from a user alias.
pub fn sanitize_prefix(alias: &str) -> String {
    let ascii: String = alias
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .take(10)
        .collect();
    if !ascii.is_empty() {
        return ascii;
    }

    // Deterministic FNV-1a base36 tag for non-ASCII aliases such as Chinese nicknames.
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in alias.as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    let mut suffix = String::new();
    let mut val = hash;
    for _ in 0..7 {
        let digit = (val % 36) as u32;
        let ch = std::char::from_digit(digit, 36).unwrap_or('x');
        suffix.push(ch);
        val /= 36;
    }
    format!("v{suffix}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rolling_bank_skips_silence_caps_duration_and_evicts_lru() {
        let bank = RollingSpeechBank::new(8, 2, Duration::from_secs(60));

        // Silence frames are ignored.
        bank.push_pcm(1, Some("Alice"), &[0, 10, -10, 5]);
        assert!(bank.snapshot_pcm(1).is_none());

        // Loud frames accumulate and cap at max_samples (8).
        let loud = [8000_i16; 6];
        bank.push_pcm(1, Some("Alice"), &loud);
        bank.push_pcm(1, Some("Alice"), &[9000_i16; 5]);
        let (nick, pcm) = bank.snapshot_pcm(1).unwrap();
        assert_eq!(nick, "Alice");
        assert_eq!(pcm.len(), 8);
        assert_eq!(pcm, vec![8000, 8000, 8000, 9000, 9000, 9000, 9000, 9000]);

        // Add speaker 2 and speaker 3 -> LRU speaker 1 gets evicted (capacity=2).
        std::thread::sleep(Duration::from_millis(2));
        bank.push_pcm(2, Some("Bob"), &loud);
        std::thread::sleep(Duration::from_millis(2));
        bank.push_pcm(3, Some("Carol"), &loud);

        assert!(bank.snapshot_pcm(1).is_none());
        assert!(bank.snapshot_pcm(2).is_some());
        assert!(bank.snapshot_pcm(3).is_some());

        bank.remove_speaker(2);
        assert!(bank.snapshot_pcm(2).is_none());
        bank.clear();
        assert!(bank.list_buffered().is_empty());
    }

    #[tokio::test]
    async fn memory_voice_store_and_manager_switch_resolve() {
        let cfg = Config::for_tests();
        let store = Arc::new(MemoryVoiceStore::default());
        let bank = Arc::new(RollingSpeechBank::default());
        let switches = Arc::new(RuntimeSwitches::from_config(&cfg));
        let mgr = VoiceManager::from_config(&cfg, store.clone(), bank, switches).unwrap();

        let voice = ClonedVoice {
            alias: "张三".to_string(),
            voice_id: "cosyvoice-v3-flash-v123-abc".to_string(),
            target_model: "cosyvoice-v3-flash".to_string(),
            source_nickname: "ZhangSan".to_string(),
            created_by: "Tester".to_string(),
            created_at_unix: 1_700_000_000,
            created_at_cst: format_cst(1_700_000_000),
        };
        store.upsert(voice.clone()).await.unwrap();

        // Active starts as None (system default).
        assert!(mgr.resolve_tts_override(None).await.unwrap().is_none());

        // Switch by alias or source_nickname.
        let switched = mgr.switch_active("张三").await.unwrap().unwrap();
        assert_eq!(switched.voice_id, voice.voice_id);

        let active_ov = mgr.resolve_tts_override(None).await.unwrap().unwrap();
        assert_eq!(active_ov.model.as_deref(), Some("cosyvoice-v3-flash"));
        assert_eq!(active_ov.voice.as_deref(), Some(voice.voice_id.as_str()));

        // Explicit "default" overrides back to system voice without mutating active.
        assert!(mgr
            .resolve_tts_override(Some("default"))
            .await
            .unwrap()
            .is_none());

        // Switch back to default resets active selection.
        assert!(mgr.switch_active("默认").await.unwrap().is_none());
        assert!(mgr.resolve_tts_override(None).await.unwrap().is_none());

        // Delete removes voice.
        let deleted = mgr.delete_voice("zhangsan").await.unwrap();
        assert_eq!(deleted.alias, "张三");
        assert!(store.list().await.unwrap().is_empty());
    }

    #[test]
    fn sanitize_prefix_produces_valid_dashscope_tokens() {
        let p1 = sanitize_prefix("Alice_123456");
        assert_eq!(p1, "alice12345");
        assert!(p1.len() <= 10 && p1.chars().all(|c| c.is_ascii_alphanumeric()));

        let p2 = sanitize_prefix("老王");
        assert!(p2.starts_with('v'));
        assert!(p2.len() <= 10 && p2.chars().all(|c| c.is_ascii_alphanumeric()));
    }

    #[tokio::test]
    async fn file_voice_store_persists_across_reopen() {
        let dir = std::env::temp_dir().join(format!(
            "ts_voice_voice_test_{}_{}",
            std::process::id(),
            Utc::now().timestamp_nanos_opt().unwrap_or_default()
        ));
        let path = dir.join("voices.json");

        {
            let store = FileVoiceStore::open(path.clone()).await.unwrap();
            assert_eq!(store.backend_name(), "file");
            store
                .upsert(ClonedVoice {
                    alias: "张三".to_string(),
                    voice_id: "cosyvoice-v3-flash-zs-1".to_string(),
                    target_model: "cosyvoice-v3-flash".to_string(),
                    source_nickname: "ZhangSan".to_string(),
                    created_by: "Tester".to_string(),
                    created_at_unix: 1_700_000_000,
                    created_at_cst: "2023-11-15 06:13:20".to_string(),
                })
                .await
                .unwrap();
            store.set_active(Some("张三")).await.unwrap();
        }

        let reopened = FileVoiceStore::open(path.clone()).await.unwrap();
        assert_eq!(
            reopened.get_active().await.unwrap().as_deref(),
            Some("张三")
        );
        let voices = reopened.list().await.unwrap();
        assert_eq!(voices.len(), 1);
        assert_eq!(voices[0].voice_id, "cosyvoice-v3-flash-zs-1");

        let deleted = reopened.delete("张三").await.unwrap();
        assert!(deleted.is_some());
        assert_eq!(reopened.get_active().await.unwrap(), None);

        let reopened2 = FileVoiceStore::open(path).await.unwrap();
        assert!(reopened2.list().await.unwrap().is_empty());
        assert_eq!(reopened2.get_active().await.unwrap(), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
