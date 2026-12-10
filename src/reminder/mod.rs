use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use chrono::{DateTime, FixedOffset, NaiveDateTime, TimeZone, Utc};
use redis::aio::ConnectionManager;
use redis::{AsyncCommands, ConnectionAddr, IntoConnectionInfo, RedisConnectionInfo};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, watch, Mutex as AsyncMutex};
use tokio::time::MissedTickBehavior;

use crate::config::Config;
use crate::storage::{read_json_file, write_json_atomic};

const BEIJING_OFFSET_SECS: i32 = 8 * 3_600;

/// Return Beijing timezone (`+08:00`).
pub fn beijing_tz() -> FixedOffset {
    FixedOffset::east_opt(BEIJING_OFFSET_SECS).expect("valid +08:00 offset")
}

/// Return current Beijing time (`+08:00`).
pub fn beijing_now() -> DateTime<FixedOffset> {
    Utc::now().with_timezone(&beijing_tz())
}

/// Format a Unix timestamp in seconds as `YYYY-MM-DD HH:MM:SS` in Beijing time.
pub fn format_cst(unix_secs: i64) -> String {
    Utc.timestamp_opt(unix_secs, 0)
        .single()
        .map(|dt| {
            dt.with_timezone(&beijing_tz())
                .format("%Y-%m-%d %H:%M:%S")
                .to_string()
        })
        .unwrap_or_else(|| unix_secs.to_string())
}

/// Parse `delay_seconds` or `due_at` (`YYYY-MM-DD HH:MM[:SS]` or RFC3339) into a Unix timestamp.
pub fn parse_due_time_cst(
    delay_seconds: Option<i64>,
    due_at: Option<&str>,
    now: DateTime<FixedOffset>,
) -> Result<i64> {
    if let Some(delay) = delay_seconds {
        if delay <= 0 {
            bail!("delay_seconds must be > 0");
        }
        return Ok(now.timestamp() + delay);
    }

    let raw = due_at
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .context("either delay_seconds or due_at is required")?;

    if let Ok(dt) = DateTime::parse_from_rfc3339(raw) {
        return Ok(dt.timestamp());
    }

    let tz = beijing_tz();
    for fmt in [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M",
    ] {
        if let Ok(naive) = NaiveDateTime::parse_from_str(raw, fmt) {
            if let Some(dt) = tz.from_local_datetime(&naive).single() {
                return Ok(dt.timestamp());
            }
        }
    }

    if let Ok(time_only) = chrono::NaiveTime::parse_from_str(raw, "%H:%M")
        .or_else(|_| chrono::NaiveTime::parse_from_str(raw, "%H:%M:%S"))
    {
        let today = now.date_naive().and_time(time_only);
        if let Some(mut dt) = tz.from_local_datetime(&today).single() {
            if dt <= now {
                dt += chrono::Duration::days(1);
            }
            return Ok(dt.timestamp());
        }
    }

    bail!("unsupported due_at time format: {raw}")
}

/// Persisted reminder item.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Reminder {
    pub id: u64,
    pub creator: String,
    pub content: String,
    pub due_at_unix: i64,
    pub due_at_cst: String,
    pub created_at_unix: i64,
}

#[async_trait]
pub trait ReminderStore: Send + Sync {
    fn backend_name(&self) -> &'static str;
    async fn create(&self, creator: &str, content: &str, due_at_unix: i64) -> Result<Reminder>;
    async fn list_pending(&self) -> Result<Vec<Reminder>>;
    async fn cancel(&self, id: u64) -> Result<bool>;
    async fn pop_due(&self, now_unix: i64) -> Result<Vec<Reminder>>;
}

/// Build the configured reminder store (`redis`, `file`, or `memory`).
pub async fn build_reminder_store(cfg: &Config) -> Result<Arc<dyn ReminderStore>> {
    match cfg.resolved_store_backend() {
        "redis" => {
            let host = cfg
                .redis_host
                .as_deref()
                .context("REDIS_HOST is required for Redis reminder store")?;
            let store = RedisReminderStore::connect(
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
            let path = cfg.resolved_data_dir().join("reminders.json");
            let store = FileReminderStore::open(path).await?;
            tracing::info!(path = %store.path.display(), "using local file reminder store");
            Ok(Arc::new(store))
        }
        _ => {
            tracing::info!(
                "using in-memory reminder store (reminders will not persist across restarts)"
            );
            Ok(Arc::new(MemoryReminderStore::default()))
        }
    }
}

/// Local JSON file-backed reminder store for zero-dependency standalone setups.
pub struct FileReminderStore {
    path: PathBuf,
    inner: AsyncMutex<MemoryInner>,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct FileReminderSnapshot {
    next_id: u64,
    items: Vec<Reminder>,
}

impl FileReminderStore {
    pub async fn open(path: PathBuf) -> Result<Self> {
        let snapshot: FileReminderSnapshot = read_json_file(&path).await?.unwrap_or_default();
        let mut items = BTreeMap::new();
        let mut max_id = snapshot.next_id;
        for item in snapshot.items {
            max_id = max_id.max(item.id);
            items.insert(item.id, item);
        }
        Ok(Self {
            path,
            inner: AsyncMutex::new(MemoryInner {
                next_id: max_id,
                items,
            }),
        })
    }

    fn snapshot_from(state: &MemoryInner) -> FileReminderSnapshot {
        FileReminderSnapshot {
            next_id: state.next_id,
            items: state.items.values().cloned().collect(),
        }
    }
}

#[async_trait]
impl ReminderStore for FileReminderStore {
    fn backend_name(&self) -> &'static str {
        "file"
    }

    async fn create(&self, creator: &str, content: &str, due_at_unix: i64) -> Result<Reminder> {
        let mut guard = self.inner.lock().await;
        let next_id = guard.next_id + 1;
        let reminder = Reminder {
            id: next_id,
            creator: creator.to_string(),
            content: content.to_string(),
            due_at_unix,
            due_at_cst: format_cst(due_at_unix),
            created_at_unix: Utc::now().timestamp(),
        };
        let mut next_state = MemoryInner {
            next_id,
            items: guard.items.clone(),
        };
        next_state.items.insert(next_id, reminder.clone());
        write_json_atomic(&self.path, &Self::snapshot_from(&next_state)).await?;
        *guard = next_state;
        Ok(reminder)
    }

    async fn list_pending(&self) -> Result<Vec<Reminder>> {
        let guard = self.inner.lock().await;
        let mut list: Vec<Reminder> = guard.items.values().cloned().collect();
        list.sort_by_key(|r| (r.due_at_unix, r.id));
        Ok(list)
    }

    async fn cancel(&self, id: u64) -> Result<bool> {
        let mut guard = self.inner.lock().await;
        if !guard.items.contains_key(&id) {
            return Ok(false);
        }
        let mut next_state = MemoryInner {
            next_id: guard.next_id,
            items: guard.items.clone(),
        };
        next_state.items.remove(&id);
        write_json_atomic(&self.path, &Self::snapshot_from(&next_state)).await?;
        *guard = next_state;
        Ok(true)
    }

    async fn pop_due(&self, now_unix: i64) -> Result<Vec<Reminder>> {
        let mut guard = self.inner.lock().await;
        let due_ids: Vec<u64> = guard
            .items
            .iter()
            .filter(|(_, item)| item.due_at_unix <= now_unix)
            .map(|(&id, _)| id)
            .collect();
        if due_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut next_state = MemoryInner {
            next_id: guard.next_id,
            items: guard.items.clone(),
        };
        let mut popped = Vec::with_capacity(due_ids.len());
        for id in due_ids {
            if let Some(item) = next_state.items.remove(&id) {
                popped.push(item);
            }
        }
        popped.sort_by_key(|r| (r.due_at_unix, r.id));
        write_json_atomic(&self.path, &Self::snapshot_from(&next_state)).await?;
        *guard = next_state;
        Ok(popped)
    }
}

/// In-memory reminder store for offline development and unit tests.
#[derive(Default)]
pub struct MemoryReminderStore {
    inner: Mutex<MemoryInner>,
}

#[derive(Default)]
struct MemoryInner {
    next_id: u64,
    items: BTreeMap<u64, Reminder>,
}

#[async_trait]
impl ReminderStore for MemoryReminderStore {
    fn backend_name(&self) -> &'static str {
        "memory"
    }

    async fn create(&self, creator: &str, content: &str, due_at_unix: i64) -> Result<Reminder> {
        let mut guard = self.inner.lock().expect("memory reminder lock poisoned");
        guard.next_id += 1;
        let id = guard.next_id;
        let reminder = Reminder {
            id,
            creator: creator.to_string(),
            content: content.to_string(),
            due_at_unix,
            due_at_cst: format_cst(due_at_unix),
            created_at_unix: Utc::now().timestamp(),
        };
        guard.items.insert(id, reminder.clone());
        Ok(reminder)
    }

    async fn list_pending(&self) -> Result<Vec<Reminder>> {
        let guard = self.inner.lock().expect("memory reminder lock poisoned");
        let mut list: Vec<Reminder> = guard.items.values().cloned().collect();
        list.sort_by_key(|r| (r.due_at_unix, r.id));
        Ok(list)
    }

    async fn cancel(&self, id: u64) -> Result<bool> {
        let mut guard = self.inner.lock().expect("memory reminder lock poisoned");
        Ok(guard.items.remove(&id).is_some())
    }

    async fn pop_due(&self, now_unix: i64) -> Result<Vec<Reminder>> {
        let mut guard = self.inner.lock().expect("memory reminder lock poisoned");
        let due_ids: Vec<u64> = guard
            .items
            .iter()
            .filter(|(_, item)| item.due_at_unix <= now_unix)
            .map(|(&id, _)| id)
            .collect();
        let mut popped = Vec::with_capacity(due_ids.len());
        for id in due_ids {
            if let Some(item) = guard.items.remove(&id) {
                popped.push(item);
            }
        }
        popped.sort_by_key(|r| (r.due_at_unix, r.id));
        Ok(popped)
    }
}

/// Redis-backed reminder store (`ZSET` due index + `HASH` items + `INCR` seq).
pub struct RedisReminderStore {
    conn: ConnectionManager,
    seq_key: String,
    due_key: String,
    items_key: String,
}

impl RedisReminderStore {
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

        let pong: String = redis::cmd("PING")
            .query_async(&mut conn)
            .await
            .context("Redis PING failed")?;
        tracing::info!(host, port, db, prefix, pong = %pong, "connected to Redis reminder store");

        let clean_prefix = prefix.trim_end_matches(':');
        Ok(Self {
            conn,
            seq_key: format!("{clean_prefix}:reminders:seq"),
            due_key: format!("{clean_prefix}:reminders:due"),
            items_key: format!("{clean_prefix}:reminders:items"),
        })
    }
}

#[async_trait]
impl ReminderStore for RedisReminderStore {
    fn backend_name(&self) -> &'static str {
        "redis"
    }

    async fn create(&self, creator: &str, content: &str, due_at_unix: i64) -> Result<Reminder> {
        let mut conn = self.conn.clone();
        let id: u64 = conn
            .incr(&self.seq_key, 1_u64)
            .await
            .context("Redis INCR failed")?;

        let reminder = Reminder {
            id,
            creator: creator.to_string(),
            content: content.to_string(),
            due_at_unix,
            due_at_cst: format_cst(due_at_unix),
            created_at_unix: Utc::now().timestamp(),
        };
        let payload = serde_json::to_string(&reminder)?;
        let id_str = id.to_string();

        let _: () = redis::pipe()
            .atomic()
            .hset(&self.items_key, &id_str, payload)
            .zadd(&self.due_key, &id_str, due_at_unix as f64)
            .query_async(&mut conn)
            .await
            .context("Redis reminder insert pipeline failed")?;

        Ok(reminder)
    }

    async fn list_pending(&self) -> Result<Vec<Reminder>> {
        let mut conn = self.conn.clone();
        let ids: Vec<String> = conn
            .zrangebyscore(&self.due_key, "-inf", "+inf")
            .await
            .context("Redis ZRANGEBYSCORE failed")?;
        if ids.is_empty() {
            return Ok(Vec::new());
        }

        let raw_items: Vec<Option<String>> = redis::cmd("HMGET")
            .arg(&self.items_key)
            .arg(&ids)
            .query_async(&mut conn)
            .await
            .context("Redis HMGET failed")?;

        let mut list = Vec::with_capacity(raw_items.len());
        for raw in raw_items.into_iter().flatten() {
            if let Ok(rem) = serde_json::from_str::<Reminder>(&raw) {
                list.push(rem);
            }
        }
        list.sort_by_key(|r| (r.due_at_unix, r.id));
        Ok(list)
    }

    async fn cancel(&self, id: u64) -> Result<bool> {
        let mut conn = self.conn.clone();
        let id_str = id.to_string();
        let (zrem_count, _hdel_count): (i64, i64) = redis::pipe()
            .atomic()
            .zrem(&self.due_key, &id_str)
            .hdel(&self.items_key, &id_str)
            .query_async(&mut conn)
            .await
            .context("Redis reminder cancel failed")?;
        Ok(zrem_count > 0)
    }

    async fn pop_due(&self, now_unix: i64) -> Result<Vec<Reminder>> {
        let mut conn = self.conn.clone();
        let due_ids: Vec<String> = conn
            .zrangebyscore(&self.due_key, "-inf", now_unix)
            .await
            .context("Redis ZRANGEBYSCORE due query failed")?;
        if due_ids.is_empty() {
            return Ok(Vec::new());
        }

        let mut due = Vec::new();
        for id_str in due_ids {
            // Claim atomically via ZREM count == 1 before reading and deleting the hash entry.
            let removed: i64 = conn.zrem(&self.due_key, &id_str).await?;
            if removed == 1 {
                let raw: Option<String> = conn.hget(&self.items_key, &id_str).await?;
                let _: i64 = conn.hdel(&self.items_key, &id_str).await?;
                if let Some(json) = raw {
                    if let Ok(rem) = serde_json::from_str::<Reminder>(&json) {
                        due.push(rem);
                    }
                }
            }
        }
        due.sort_by_key(|r| (r.due_at_unix, r.id));
        Ok(due)
    }
}

/// Spawn a 1-second background loop that forwards due reminders over `due_tx`.
pub fn spawn_reminder_scheduler(
    store: Arc<dyn ReminderStore>,
    due_tx: mpsc::UnboundedSender<Reminder>,
    mut shutdown_rx: watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_secs(1));
        ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);

        loop {
            tokio::select! {
                _ = ticker.tick() => {
                    let now_unix = Utc::now().timestamp();
                    match store.pop_due(now_unix).await {
                        Ok(due_list) => {
                            for rem in due_list {
                                if due_tx.send(rem).is_err() {
                                    return;
                                }
                            }
                        }
                        Err(err) => {
                            tracing::warn!(error = %err, "reminder scheduler poll failed");
                        }
                    }
                }
                res = shutdown_rx.changed() => {
                    if res.is_ok() && *shutdown_rx.borrow() {
                        break;
                    }
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn memory_store_crud_and_pop_due() {
        let store = MemoryReminderStore::default();
        assert_eq!(store.backend_name(), "memory");

        let r1 = store.create("Alice", "喝水", 1_700_000_100).await.unwrap();
        let r2 = store.create("Bob", "开会", 1_700_000_200).await.unwrap();
        assert_eq!(r1.id, 1);
        assert_eq!(r2.id, 2);

        let pending = store.list_pending().await.unwrap();
        assert_eq!(pending.len(), 2);

        let due = store.pop_due(1_700_000_150).await.unwrap();
        assert_eq!(due, vec![r1]);
        assert!(store.pop_due(1_700_000_150).await.unwrap().is_empty());

        assert!(store.cancel(r2.id).await.unwrap());
        assert!(!store.cancel(r2.id).await.unwrap());
        assert!(store.list_pending().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn file_store_persists_across_reopen() {
        let dir = std::env::temp_dir().join(format!(
            "ts_voice_rem_test_{}_{}",
            std::process::id(),
            Utc::now().timestamp_nanos_opt().unwrap_or_default()
        ));
        let path = dir.join("reminders.json");

        {
            let store = FileReminderStore::open(path.clone()).await.unwrap();
            assert_eq!(store.backend_name(), "file");
            let r1 = store.create("Alice", "喝水", 1_700_000_100).await.unwrap();
            let r2 = store.create("Bob", "开会", 1_700_000_200).await.unwrap();
            assert_eq!(r1.id, 1);
            assert_eq!(r2.id, 2);
        }

        let reopened = FileReminderStore::open(path.clone()).await.unwrap();
        let pending = reopened.list_pending().await.unwrap();
        assert_eq!(pending.len(), 2);
        assert_eq!(pending[0].content, "喝水");

        let due = reopened.pop_due(1_700_000_150).await.unwrap();
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].id, 1);

        let r3 = reopened
            .create("Carol", "跑步", 1_700_000_300)
            .await
            .unwrap();
        assert_eq!(r3.id, 3);

        let reopened2 = FileReminderStore::open(path).await.unwrap();
        let pending2 = reopened2.list_pending().await.unwrap();
        assert_eq!(pending2.len(), 2);
        assert_eq!(pending2[0].id, 2);
        assert_eq!(pending2[1].id, 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_delay_and_cst_datetime() {
        let tz = beijing_tz();
        let now = tz.with_ymd_and_hms(2026, 12, 7, 15, 0, 0).unwrap();

        assert_eq!(
            parse_due_time_cst(Some(60), None, now).unwrap(),
            now.timestamp() + 60
        );
        assert!(parse_due_time_cst(Some(0), None, now).is_err());

        let exact = parse_due_time_cst(None, Some("2026-12-07 16:30"), now).unwrap();
        assert_eq!(format_cst(exact), "2026-12-07 16:30:00");

        let next_day_hhmm = parse_due_time_cst(None, Some("14:00"), now).unwrap();
        assert_eq!(format_cst(next_day_hhmm), "2026-12-08 14:00:00");
    }
}
