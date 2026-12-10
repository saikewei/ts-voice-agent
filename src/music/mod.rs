use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use chrono::Utc;
use redis::aio::ConnectionManager;
use redis::{AsyncCommands, ConnectionAddr, IntoConnectionInfo, RedisConnectionInfo};
use reqwest::{header, Client};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{mpsc, oneshot, Mutex as AsyncMutex};

use crate::config::Config;
use crate::reminder::format_cst;
use crate::state::ControlCommand;
use crate::storage::{read_json_file, write_json_atomic};

const BILI_USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";
const BILI_HOME_REFERER: &str = "https://www.bilibili.com/";
const BILI_SEARCH_REFERER: &str = "https://search.bilibili.com/";
const BILI_FINGER_SPI_URL: &str = "https://api.bilibili.com/x/frontend/finger/spi";
const BILI_NAV_URL: &str = "https://api.bilibili.com/x/web-interface/nav";
const BILI_SEARCH_URL: &str = "https://api.bilibili.com/x/web-interface/wbi/search/type";
const BILI_SESSION_TTL: Duration = Duration::from_secs(6 * 3600);
const BILI_HTTP_TIMEOUT: Duration = Duration::from_secs(12);
const CHANNEL_SEND_TIMEOUT: Duration = Duration::from_secs(5);
const SEARCH_PAGE_SIZE: usize = 15;
const TOP_RANKED_LIMIT: usize = 5;
const MAX_CACHED_CANDIDATES: usize = 60;
const MAX_RECENT_PLAYS: usize = 20;

const MIXIN_KEY_ENC_TAB: [usize; 64] = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35, 27, 43, 5, 49, 33, 9, 42, 19, 29,
    28, 14, 39, 12, 38, 41, 13, 37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4, 22, 25,
    54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
];

/// Music bot playback control actions mapped to configured TS3 channel commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MusicControlAction {
    Pause,
    Resume,
    Stop,
    Next,
    Previous,
    Clear,
}

impl MusicControlAction {
    pub fn parse_action(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        match trimmed.to_ascii_lowercase().as_str() {
            "pause" | "暂停" | "暂停播放" | "暂停音乐" => Some(Self::Pause),
            "resume" | "play" | "continue" | "unpause" | "继续" | "继续播放" | "播放" | "恢复" => {
                Some(Self::Resume)
            }
            "stop" | "停止" | "停止播放" | "停止放歌" | "停" => Some(Self::Stop),
            "next" | "skip" | "下一首" | "切歌" | "跳过" => Some(Self::Next),
            "prev" | "previous" | "pre" | "上一首" | "前一首" => Some(Self::Previous),
            "clear" | "empty" | "清空" | "清空队列" | "清空歌单" => Some(Self::Clear),
            _ => None,
        }
    }

    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Pause => "暂停播放",
            Self::Resume => "继续播放",
            Self::Stop => "停止播放",
            Self::Next => "切换下一首",
            Self::Previous => "切换上一首",
            Self::Clear => "清空队列",
        }
    }
}

fn default_add_prefix() -> String {
    "!b add".to_string()
}

fn default_prev_cmd() -> String {
    "!b pre".to_string()
}

/// Persisted settings for controlling the external TS3 music bot and filtering its audio stream.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MusicBotSettings {
    pub play_prefix: String,
    #[serde(default = "default_add_prefix")]
    pub add_prefix: String,
    pub pause_cmd: String,
    pub resume_cmd: String,
    pub stop_cmd: String,
    pub next_cmd: String,
    #[serde(default = "default_prev_cmd")]
    pub prev_cmd: String,
    pub clear_cmd: String,
    pub bot_nickname: Option<String>,
}

impl MusicBotSettings {
    pub fn from_config(cfg: &Config) -> Self {
        Self {
            play_prefix: cfg.music_bot_play_prefix.clone(),
            add_prefix: cfg.music_bot_add_prefix.clone(),
            pause_cmd: cfg.music_bot_pause_cmd.clone(),
            resume_cmd: cfg.music_bot_resume_cmd.clone(),
            stop_cmd: cfg.music_bot_stop_cmd.clone(),
            next_cmd: cfg.music_bot_next_cmd.clone(),
            prev_cmd: cfg.music_bot_prev_cmd.clone(),
            clear_cmd: cfg.music_bot_clear_cmd.clone(),
            bot_nickname: cfg.music_bot_nickname.clone(),
        }
    }

    pub fn validate_and_normalize(&self) -> Result<Self> {
        let norm_cmd = |name: &str, raw: &str| -> Result<String> {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                bail!("{name} 不能为空");
            }
            if trimmed.chars().any(char::is_control) {
                bail!("{name} 不能包含控制字符");
            }
            Ok(trimmed.to_string())
        };

        let bot_nickname = match self
            .bot_nickname
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(nick) => {
                if nick.chars().any(char::is_control) {
                    bail!("音响机器人昵称过滤规则不能包含控制字符");
                }
                Some(nick.to_string())
            }
            None => None,
        };

        Ok(Self {
            play_prefix: norm_cmd("立即播放前缀", &self.play_prefix)?,
            add_prefix: norm_cmd("加入队列前缀", &self.add_prefix)?,
            pause_cmd: norm_cmd("暂停命令", &self.pause_cmd)?,
            resume_cmd: norm_cmd("播放/继续命令", &self.resume_cmd)?,
            stop_cmd: norm_cmd("停止命令", &self.stop_cmd)?,
            next_cmd: norm_cmd("下一首命令", &self.next_cmd)?,
            prev_cmd: norm_cmd("上一首命令", &self.prev_cmd)?,
            clear_cmd: norm_cmd("清空队列命令", &self.clear_cmd)?,
            bot_nickname,
        })
    }

    pub fn command_for(&self, action: MusicControlAction) -> &str {
        match action {
            MusicControlAction::Pause => &self.pause_cmd,
            MusicControlAction::Resume => &self.resume_cmd,
            MusicControlAction::Stop => &self.stop_cmd,
            MusicControlAction::Next => &self.next_cmd,
            MusicControlAction::Previous => &self.prev_cmd,
            MusicControlAction::Clear => &self.clear_cmd,
        }
    }
}

/// Favorite Bilibili MV uploader entry (matches either uploader nickname or UID string).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreferredUp {
    pub label: String,
    pub added_at_cst: String,
}

/// Options controlling Bilibili music search and ranking behavior.
#[derive(Debug, Clone, Deserialize)]
pub struct MusicSearchOptions {
    pub query: String,
    #[serde(default = "default_true")]
    pub prefer_mv: bool,
    #[serde(default)]
    pub up_name: Option<String>,
    #[serde(default)]
    pub allow_cover_or_live: bool,
    #[serde(default)]
    pub allow_long_mix: bool,
}

fn default_true() -> bool {
    true
}

/// Cleaned and ranked Bilibili video candidate returned from search.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BiliVideoCandidate {
    pub bvid: String,
    pub title: String,
    pub author: String,
    pub mid: u64,
    pub duration: String,
    pub duration_secs: u64,
    pub play: u64,
    pub typename: String,
    pub typeid: String,
    pub preferred_up: bool,
    pub score: f64,
}

/// Recorded song request sent to the channel music bot.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PlayedSongRecord {
    pub bvid: String,
    pub title: String,
    pub author: String,
    pub mid: u64,
    pub duration: String,
    pub requested_by: String,
    pub played_at_cst: String,
}

/// Full music subsystem snapshot exposed to the Web console.
#[derive(Debug, Clone, Serialize)]
pub struct MusicSnapshot {
    pub store_backend: String,
    pub settings: MusicBotSettings,
    pub preferred_ups: Vec<PreferredUp>,
    pub recent_plays: Vec<PlayedSongRecord>,
}

/// Compute lowercase hexadecimal RFC 1321 MD5 digest.
pub fn md5_hex(input: &[u8]) -> String {
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
        0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
        0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
        0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
        0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
        0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
        0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
        0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
        0xeb86d391,
    ];
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];

    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut buf = input.to_vec();
    buf.push(0x80);
    while (buf.len() % 64) != 56 {
        buf.push(0);
    }
    buf.extend_from_slice(&bit_len.to_le_bytes());

    let mut a0: u32 = 0x6745_2301;
    let mut b0: u32 = 0xefcd_ab89;
    let mut c0: u32 = 0x98ba_dcfe;
    let mut d0: u32 = 0x1032_5476;

    for chunk in buf.as_chunks::<64>().0 {
        let mut m = [0u32; 16];
        for (i, word) in m.iter_mut().enumerate() {
            let off = i * 4;
            *word =
                u32::from_le_bytes([chunk[off], chunk[off + 1], chunk[off + 2], chunk[off + 3]]);
        }

        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let temp = d;
            d = c;
            c = b;
            let sum = a.wrapping_add(f).wrapping_add(K[i]).wrapping_add(m[g]);
            b = b.wrapping_add(sum.rotate_left(S[i]));
            a = temp;
        }

        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }

    let mut out = String::with_capacity(32);
    for word in [a0, b0, c0, d0] {
        for byte in word.to_le_bytes() {
            use std::fmt::Write;
            let _ = write!(&mut out, "{byte:02x}");
        }
    }
    out
}

/// Extract the filename stem from a Bilibili WBI `img_url` / `sub_url`.
pub fn extract_wbi_key_from_url(url: &str) -> Option<String> {
    let without_query = url.split('?').next().unwrap_or(url);
    let last_segment = without_query.rsplit('/').next()?;
    let stem = last_segment
        .split('.')
        .next()
        .unwrap_or(last_segment)
        .trim();
    if stem.is_empty() {
        None
    } else {
        Some(stem.to_string())
    }
}

/// Compute Bilibili's 32-char `mixin_key` from `img_key` and `sub_key`.
pub fn derive_mixin_key(img_key: &str, sub_key: &str) -> String {
    let combined = format!("{img_key}{sub_key}");
    let bytes = combined.as_bytes();
    MIXIN_KEY_ENC_TAB
        .iter()
        .filter_map(|&idx| bytes.get(idx).copied())
        .take(32)
        .map(char::from)
        .collect()
}

/// Sign query parameters with Bilibili WBI (`wts` + `w_rid`) using strict RFC 3986 `%20` encoding.
pub fn sign_wbi_params(params: &[(&str, String)], mixin_key: &str, wts: u64) -> String {
    let mut pairs: Vec<(String, String)> = params
        .iter()
        .map(|(k, v)| ((*k).to_string(), sanitize_wbi_value(v)))
        .collect();
    pairs.push(("wts".to_string(), wts.to_string()));
    pairs.sort_by(|a, b| a.0.cmp(&b.0));

    let query = pairs
        .iter()
        .map(|(k, v)| format!("{}={}", percent_encode_wbi(k), percent_encode_wbi(v)))
        .collect::<Vec<_>>()
        .join("&");

    let w_rid = md5_hex(format!("{query}{mixin_key}").as_bytes());
    format!("{query}&w_rid={w_rid}")
}

fn sanitize_wbi_value(val: &str) -> String {
    val.chars()
        .filter(|&c| !matches!(c, '!' | '\'' | '(' | ')' | '*'))
        .collect()
}

fn percent_encode_wbi(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 3);
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            use std::fmt::Write;
            let _ = write!(&mut out, "%{b:02X}");
        }
    }
    out
}

/// Validate strict Bilibili BV identifier format (`BV` followed by 10 ASCII alphanumerics).
pub fn is_valid_bvid(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed.len() == 12
        && trimmed.starts_with("BV")
        && trimmed[2..].bytes().all(|b| b.is_ascii_alphanumeric())
}

/// Strip `<em class="keyword">...</em>` HTML tags and decode common HTML entities.
pub fn clean_bili_title(raw: &str) -> String {
    let mut stripped = String::with_capacity(raw.len());
    let mut in_tag = false;
    for ch in raw.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => stripped.push(ch),
            _ => {}
        }
    }
    let decoded = stripped
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&nbsp;", " ");
    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Parse Bilibili duration strings (`"4:29"` or `"1:04:29"`) into total seconds.
pub fn parse_duration_secs(raw: &str) -> u64 {
    let parts: Vec<u64> = raw
        .trim()
        .split(':')
        .filter_map(|p| p.trim().parse::<u64>().ok())
        .collect();
    match parts.as_slice() {
        [secs] => *secs,
        [mins, secs] => mins.saturating_mul(60).saturating_add(*secs),
        [hours, mins, secs] => hours
            .saturating_mul(3600)
            .saturating_add(mins.saturating_mul(60))
            .saturating_add(*secs),
        _ => 0,
    }
}

#[derive(Debug, Clone)]
struct BiliSession {
    cookie_header: String,
    mixin_key: String,
    fetched_at: Instant,
}

/// Lightweight pure-Rust Bilibili search client with WBI signing and guest cookie bootstrap.
pub struct BilibiliClient {
    http: Client,
    cookie_override: Option<String>,
    session: AsyncMutex<Option<BiliSession>>,
}

impl BilibiliClient {
    pub fn new(cookie_override: Option<String>) -> Result<Self> {
        let http = Client::builder()
            .timeout(BILI_HTTP_TIMEOUT)
            .build()
            .context("failed to initialize HTTP client for Bilibili")?;
        Ok(Self {
            http,
            cookie_override: cookie_override
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            session: AsyncMutex::new(None),
        })
    }

    async fn get_session(&self, force_refresh: bool) -> Result<BiliSession> {
        let mut guard = self.session.lock().await;
        if !force_refresh {
            if let Some(sess) = guard.as_ref() {
                if sess.fetched_at.elapsed() < BILI_SESSION_TTL {
                    return Ok(sess.clone());
                }
            }
        }

        let sess = self.bootstrap_session().await?;
        *guard = Some(sess.clone());
        Ok(sess)
    }

    async fn invalidate_session(&self) {
        let mut guard = self.session.lock().await;
        *guard = None;
    }

    async fn bootstrap_session(&self) -> Result<BiliSession> {
        let cookie_header = if let Some(override_cookie) = &self.cookie_override {
            override_cookie.clone()
        } else {
            self.fetch_guest_cookies().await?
        };

        let nav_resp = self
            .http
            .get(BILI_NAV_URL)
            .header(header::USER_AGENT, BILI_USER_AGENT)
            .header(header::REFERER, BILI_HOME_REFERER)
            .header(header::ACCEPT, "application/json, text/plain, */*")
            .header(header::COOKIE, &cookie_header)
            .send()
            .await
            .context("failed to request Bilibili /x/web-interface/nav")?;

        let status = nav_resp.status();
        let body_text = nav_resp
            .text()
            .await
            .context("failed to read Bilibili /nav response body")?;
        let nav_json: Value = serde_json::from_str(&body_text)
            .with_context(|| format!("invalid JSON from Bilibili /nav (HTTP {status})"))?;

        // Note: unauthenticated /nav returns code == -101 while still populating data.wbi_img.
        let img_url = nav_json["data"]["wbi_img"]["img_url"]
            .as_str()
            .unwrap_or_default();
        let sub_url = nav_json["data"]["wbi_img"]["sub_url"]
            .as_str()
            .unwrap_or_default();

        let img_key = extract_wbi_key_from_url(img_url)
            .context("missing wbi_img.img_url in Bilibili /nav response")?;
        let sub_key = extract_wbi_key_from_url(sub_url)
            .context("missing wbi_img.sub_url in Bilibili /nav response")?;
        let mixin_key = derive_mixin_key(&img_key, &sub_key);
        if mixin_key.len() < 32 {
            bail!("derived Bilibili WBI mixin_key too short");
        }

        tracing::debug!(
            img_key_len = img_key.len(),
            sub_key_len = sub_key.len(),
            "refreshed Bilibili guest session and WBI keys"
        );

        Ok(BiliSession {
            cookie_header,
            mixin_key,
            fetched_at: Instant::now(),
        })
    }

    async fn fetch_guest_cookies(&self) -> Result<String> {
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        if let Ok(resp) = self
            .http
            .get(BILI_FINGER_SPI_URL)
            .header(header::USER_AGENT, BILI_USER_AGENT)
            .header(header::REFERER, BILI_HOME_REFERER)
            .header(header::ACCEPT, "application/json, text/plain, */*")
            .send()
            .await
        {
            if let Ok(text) = resp.text().await {
                if let Ok(json_val) = serde_json::from_str::<Value>(&text) {
                    let b3 = json_val["data"]["b_3"]
                        .as_str()
                        .map(str::trim)
                        .unwrap_or("");
                    let b4 = json_val["data"]["b_4"]
                        .as_str()
                        .map(str::trim)
                        .unwrap_or("");
                    if !b3.is_empty() {
                        let mut parts = vec![format!("buvid3={b3}"), format!("b_nut={now_secs}")];
                        if !b4.is_empty() {
                            parts.push(format!("buvid4={b4}"));
                        }
                        return Ok(parts.join("; "));
                    }
                }
            }
        }

        // Fallback: parse Set-Cookie headers directly from bilibili.com homepage.
        let home_resp = self
            .http
            .get(BILI_HOME_REFERER)
            .header(header::USER_AGENT, BILI_USER_AGENT)
            .header(header::ACCEPT, "text/html,application/xhtml+xml")
            .send()
            .await
            .context("failed to fetch bilibili.com guest cookies")?;

        let mut cookies = Vec::new();
        for hv in home_resp.headers().get_all(header::SET_COOKIE) {
            if let Ok(raw) = hv.to_str() {
                if let Some(kv) = raw.split(';').next() {
                    let kv = kv.trim();
                    if kv.starts_with("buvid3=") || kv.starts_with("b_nut=") {
                        cookies.push(kv.to_string());
                    }
                }
            }
        }
        if cookies.is_empty() {
            bail!("failed to obtain guest buvid3 cookie from Bilibili");
        }
        Ok(cookies.join("; "))
    }

    /// Query Bilibili's WBI video search API, retrying once after session refresh on -352/412.
    pub async fn search_videos(
        &self,
        keyword: &str,
        tids: Option<u32>,
        page_size: usize,
    ) -> Result<Vec<BiliVideoCandidate>> {
        let keyword = keyword.trim();
        if keyword.is_empty() {
            return Ok(Vec::new());
        }

        match self
            .search_videos_once(keyword, tids, page_size, false)
            .await
        {
            Ok(list) => Ok(list),
            Err(SearchFailure::RiskControl(msg)) => {
                tracing::warn!(reason = %msg, "Bilibili risk control hit; refreshing guest session and retrying");
                self.invalidate_session().await;
                self.search_videos_once(keyword, tids, page_size, true)
                    .await
                    .map_err(SearchFailure::into_anyhow)
            }
            Err(SearchFailure::Other(err)) => Err(err),
        }
    }

    async fn search_videos_once(
        &self,
        keyword: &str,
        tids: Option<u32>,
        page_size: usize,
        force_refresh: bool,
    ) -> std::result::Result<Vec<BiliVideoCandidate>, SearchFailure> {
        let session = self
            .get_session(force_refresh)
            .await
            .map_err(SearchFailure::Other)?;

        let wts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        let mut params = vec![
            ("search_type", "video".to_string()),
            ("keyword", keyword.to_string()),
            ("page", "1".to_string()),
            ("page_size", page_size.clamp(1, 30).to_string()),
            ("order", "totalrank".to_string()),
        ];
        if let Some(tid) = tids {
            params.push(("tids", tid.to_string()));
        }

        let signed = sign_wbi_params(&params, &session.mixin_key, wts);
        let url = format!("{BILI_SEARCH_URL}?{signed}");

        let resp = self
            .http
            .get(&url)
            .header(header::USER_AGENT, BILI_USER_AGENT)
            .header(header::REFERER, BILI_SEARCH_REFERER)
            .header(header::ACCEPT, "application/json, text/plain, */*")
            .header(header::COOKIE, &session.cookie_header)
            .send()
            .await
            .context("Bilibili search HTTP request failed")
            .map_err(SearchFailure::Other)?;

        let status = resp.status();
        if status.as_u16() == 412 {
            return Err(SearchFailure::RiskControl(
                "HTTP 412 Precondition Failed".to_string(),
            ));
        }
        if !status.is_success() {
            return Err(SearchFailure::Other(anyhow::anyhow!(
                "Bilibili search returned HTTP {status}"
            )));
        }

        let body_text = resp
            .text()
            .await
            .context("failed to read Bilibili search body")
            .map_err(SearchFailure::Other)?;
        let root: Value = serde_json::from_str(&body_text)
            .context("invalid JSON returned by Bilibili search API")
            .map_err(SearchFailure::Other)?;

        let code = root["code"].as_i64().unwrap_or(0);
        if matches!(code, -352 | -412) {
            let msg = root["message"].as_str().unwrap_or("risk control");
            return Err(SearchFailure::RiskControl(format!("code {code}: {msg}")));
        }
        if code != 0 {
            let msg = root["message"].as_str().unwrap_or("unknown error");
            return Err(SearchFailure::Other(anyhow::anyhow!(
                "Bilibili search error code {code}: {msg}"
            )));
        }

        let Some(items) = root["data"]["result"].as_array() else {
            return Ok(Vec::new());
        };

        let mut out = Vec::with_capacity(items.len());
        for item in items {
            let bvid = item["bvid"].as_str().unwrap_or("").trim().to_string();
            if !is_valid_bvid(&bvid) {
                continue;
            }
            let title = clean_bili_title(item["title"].as_str().unwrap_or(""));
            if title.is_empty() {
                continue;
            }
            let author = item["author"].as_str().unwrap_or("").trim().to_string();
            let mid = json_to_u64(&item["mid"]);
            let duration = item["duration"].as_str().unwrap_or("").trim().to_string();
            let duration_secs = parse_duration_secs(&duration);
            let play = json_to_u64(&item["play"]);
            let typename = item["typename"].as_str().unwrap_or("").trim().to_string();
            let typeid = item["typeid"]
                .as_str()
                .map(|s| s.trim().to_string())
                .or_else(|| item["typeid"].as_i64().map(|n| n.to_string()))
                .unwrap_or_default();

            out.push(BiliVideoCandidate {
                bvid,
                title,
                author,
                mid,
                duration,
                duration_secs,
                play,
                typename,
                typeid,
                preferred_up: false,
                score: 0.0,
            });
        }

        Ok(out)
    }
}

enum SearchFailure {
    RiskControl(String),
    Other(anyhow::Error),
}

impl SearchFailure {
    fn into_anyhow(self) -> anyhow::Error {
        match self {
            Self::RiskControl(msg) => anyhow::anyhow!("Bilibili risk control triggered ({msg})"),
            Self::Other(err) => err,
        }
    }
}

fn json_to_u64(val: &Value) -> u64 {
    val.as_u64()
        .or_else(|| val.as_i64().and_then(|v| u64::try_from(v).ok()))
        .or_else(|| val.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
        .unwrap_or(0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum UpMatchKind {
    None,
    Fuzzy,
    Exact,
}

fn compact_uploader_text(raw: &str) -> String {
    raw.trim()
        .to_lowercase()
        .chars()
        .filter(|&c| {
            !c.is_whitespace()
                && !matches!(
                    c,
                    '_' | '-' | '·' | '・' | '/' | '.' | '（' | '）' | '(' | ')'
                )
        })
        .collect()
}

fn match_uploader_tier(author: &str, mid_str: &str, label: &str) -> UpMatchKind {
    let lbl_trim = label.trim();
    if lbl_trim.is_empty() {
        return UpMatchKind::None;
    }
    let author_lower = author.trim().to_lowercase();
    let lbl_lower = lbl_trim.to_lowercase();

    if mid_str == lbl_lower || author_lower == lbl_lower {
        return UpMatchKind::Exact;
    }
    if author_lower.contains(&lbl_lower) {
        return UpMatchKind::Fuzzy;
    }

    let lbl_compact = compact_uploader_text(lbl_trim);
    if lbl_compact.chars().count() >= 2 && compact_uploader_text(author).contains(&lbl_compact) {
        return UpMatchKind::Fuzzy;
    }

    UpMatchKind::None
}

/// Rank and filter Bilibili video candidates favoring clean MVs and user-preferred uploaders.
pub fn rank_music_candidates(
    candidates: Vec<BiliVideoCandidate>,
    opts: &MusicSearchOptions,
    preferred_ups: &[PreferredUp],
) -> Vec<BiliVideoCandidate> {
    let query_lower = opts.query.to_ascii_lowercase();
    let requested_up = opts
        .up_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let tokens: Vec<String> = query_lower
        .split_whitespace()
        .filter(|t| t.len() >= 2 || !t.is_ascii())
        .map(ToString::to_string)
        .collect();

    let mut deduped: HashMap<String, BiliVideoCandidate> = HashMap::new();
    for cand in candidates {
        deduped.entry(cand.bvid.clone()).or_insert(cand);
    }

    let mut ranked = Vec::with_capacity(deduped.len());
    for mut item in deduped.into_values() {
        let title_lower = item.title.to_ascii_lowercase();
        let author_lower = item.author.to_ascii_lowercase();
        let mid_str = item.mid.to_string();
        let combined_lower = format!("{title_lower} {author_lower}");

        let pref_match = preferred_ups
            .iter()
            .map(|u| match_uploader_tier(&item.author, &mid_str, &u.label))
            .max()
            .unwrap_or(UpMatchKind::None);
        item.preferred_up = pref_match != UpMatchKind::None;

        let mut score = match pref_match {
            UpMatchKind::Exact => 100.0,
            UpMatchKind::Fuzzy => 70.0,
            UpMatchKind::None => 0.0,
        };
        if let Some(up_q) = requested_up {
            score += match match_uploader_tier(&item.author, &mid_str, up_q) {
                UpMatchKind::Exact => 120.0,
                UpMatchKind::Fuzzy => 85.0,
                UpMatchKind::None => 0.0,
            };
        }

        // Music zone & MV subzone bonuses
        if item.typeid == "193" || item.typename.eq_ignore_ascii_case("MV") {
            score += if opts.prefer_mv { 28.0 } else { 10.0 };
        } else if matches!(
            item.typename.as_str(),
            "音乐综合" | "原创音乐" | "音乐现场" | "演奏" | "翻唱" | "电音" | "乐评盘点"
        ) {
            score += 10.0;
        }

        // MV & quality keywords in title
        if opts.prefer_mv {
            if title_lower.contains("官方mv") || title_lower.contains("official mv") {
                score += 20.0;
            } else if contains_ascii_word(&title_lower, "mv") || title_lower.contains("mv") {
                score += 12.0;
            }
        }

        let mut tag_bonus = 0.0_f64;
        for tag in ["4k", "hi-res", "hires", "无损", "官方", "原版"] {
            if title_lower.contains(tag) {
                tag_bonus += 8.0;
            }
        }
        score += tag_bonus.min(24.0);

        for tok in &tokens {
            if combined_lower.contains(tok) {
                score += 6.0;
            }
        }

        // Duration hygiene
        match item.duration_secs {
            0 => {}
            1..=89 => score -= 60.0,
            90..=149 => score += 4.0,
            150..=390 => score += 12.0,
            391..=600 => score += 4.0,
            _ => {
                if !opts.allow_long_mix {
                    score -= 50.0;
                }
            }
        }

        // Penalize noisy non-MV videos unless user explicitly asked for them
        const ALWAYS_NOISE: &[&str] = &[
            "reaction",
            "赏析",
            "乐评",
            "教学",
            "教程",
            "吉他谱",
            "钢琴谱",
            "伴奏",
            "ktv",
            "鬼畜",
            "翻跳",
            "舞蹈",
            "amv",
            "mad",
            "混剪",
            "铃声",
            "试听",
        ];
        const COVER_OR_LIVE_NOISE: &[&str] = &["翻唱", "cover", "ai翻唱"];

        for kw in ALWAYS_NOISE {
            if !query_lower.contains(kw) && title_lower.contains(kw) {
                score -= 35.0;
            }
        }
        if !opts.allow_cover_or_live {
            for kw in COVER_OR_LIVE_NOISE {
                if !query_lower.contains(kw) && title_lower.contains(kw) {
                    score -= 35.0;
                }
            }
        }

        // Log-scaled view popularity tiebreaker
        score += ((item.play.saturating_add(10)) as f64).log10() * 4.0;
        item.score = (score * 100.0).round() / 100.0;
        ranked.push(item);
    }

    ranked.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.play.cmp(&a.play))
            .then_with(|| a.bvid.cmp(&b.bvid))
    });
    ranked.truncate(TOP_RANKED_LIMIT);
    ranked
}

fn contains_ascii_word(haystack: &str, word: &str) -> bool {
    haystack
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|part| part.eq_ignore_ascii_case(word))
}

#[async_trait]
pub trait MusicStore: Send + Sync {
    fn backend_name(&self) -> &'static str;
    async fn list_preferred_ups(&self) -> Result<Option<Vec<PreferredUp>>>;
    async fn save_preferred_ups(&self, ups: &[PreferredUp]) -> Result<()>;
    async fn get_settings(&self) -> Result<Option<MusicBotSettings>>;
    async fn save_settings(&self, settings: &MusicBotSettings) -> Result<()>;
    async fn list_recent_plays(&self) -> Result<Vec<PlayedSongRecord>>;
    async fn push_recent_play(&self, record: PlayedSongRecord) -> Result<()>;
}

pub async fn build_music_store(cfg: &Config) -> Result<Arc<dyn MusicStore>> {
    match cfg.resolved_store_backend() {
        "redis" => {
            let host = cfg
                .redis_host
                .as_deref()
                .context("REDIS_HOST is required for Redis music store")?;
            let store = RedisMusicStore::connect(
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
            let path = cfg.resolved_data_dir().join("music.json");
            let store = FileMusicStore::open(path).await?;
            tracing::info!(path = %store.path.display(), "using local file music store");
            Ok(Arc::new(store))
        }
        _ => {
            tracing::info!(
                "using in-memory music store (preferred MV uploaders and play history will not persist across restarts)"
            );
            Ok(Arc::new(MemoryMusicStore::default()))
        }
    }
}

/// Local JSON file-backed store for music bot settings, preferred uploaders, and play history.
pub struct FileMusicStore {
    path: PathBuf,
    inner: AsyncMutex<FileMusicSnapshot>,
}

#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(default)]
struct FileMusicSnapshot {
    preferred_ups: Option<Vec<PreferredUp>>,
    settings: Option<MusicBotSettings>,
    recent_plays: VecDeque<PlayedSongRecord>,
}

impl FileMusicStore {
    pub async fn open(path: PathBuf) -> Result<Self> {
        let snapshot: FileMusicSnapshot = read_json_file(&path).await?.unwrap_or_default();
        Ok(Self {
            path,
            inner: AsyncMutex::new(snapshot),
        })
    }
}

#[async_trait]
impl MusicStore for FileMusicStore {
    fn backend_name(&self) -> &'static str {
        "file"
    }

    async fn list_preferred_ups(&self) -> Result<Option<Vec<PreferredUp>>> {
        let guard = self.inner.lock().await;
        Ok(guard.preferred_ups.clone())
    }

    async fn save_preferred_ups(&self, ups: &[PreferredUp]) -> Result<()> {
        let mut guard = self.inner.lock().await;
        let mut next = guard.clone();
        next.preferred_ups = Some(ups.to_vec());
        write_json_atomic(&self.path, &next).await?;
        *guard = next;
        Ok(())
    }

    async fn get_settings(&self) -> Result<Option<MusicBotSettings>> {
        let guard = self.inner.lock().await;
        Ok(guard.settings.clone())
    }

    async fn save_settings(&self, settings: &MusicBotSettings) -> Result<()> {
        let mut guard = self.inner.lock().await;
        let mut next = guard.clone();
        next.settings = Some(settings.clone());
        write_json_atomic(&self.path, &next).await?;
        *guard = next;
        Ok(())
    }

    async fn list_recent_plays(&self) -> Result<Vec<PlayedSongRecord>> {
        let guard = self.inner.lock().await;
        Ok(guard.recent_plays.iter().cloned().collect())
    }

    async fn push_recent_play(&self, record: PlayedSongRecord) -> Result<()> {
        let mut guard = self.inner.lock().await;
        let mut next = guard.clone();
        next.recent_plays.push_front(record);
        while next.recent_plays.len() > MAX_RECENT_PLAYS {
            next.recent_plays.pop_back();
        }
        write_json_atomic(&self.path, &next).await?;
        *guard = next;
        Ok(())
    }
}

#[derive(Default)]
pub struct MemoryMusicStore {
    inner: Mutex<MemoryMusicInner>,
}

#[derive(Default)]
struct MemoryMusicInner {
    preferred_ups: Option<Vec<PreferredUp>>,
    settings: Option<MusicBotSettings>,
    recent_plays: VecDeque<PlayedSongRecord>,
}

#[async_trait]
impl MusicStore for MemoryMusicStore {
    fn backend_name(&self) -> &'static str {
        "memory"
    }

    async fn list_preferred_ups(&self) -> Result<Option<Vec<PreferredUp>>> {
        let guard = self.inner.lock().expect("memory music store lock poisoned");
        Ok(guard.preferred_ups.clone())
    }

    async fn save_preferred_ups(&self, ups: &[PreferredUp]) -> Result<()> {
        let mut guard = self.inner.lock().expect("memory music store lock poisoned");
        guard.preferred_ups = Some(ups.to_vec());
        Ok(())
    }

    async fn get_settings(&self) -> Result<Option<MusicBotSettings>> {
        let guard = self.inner.lock().expect("memory music store lock poisoned");
        Ok(guard.settings.clone())
    }

    async fn save_settings(&self, settings: &MusicBotSettings) -> Result<()> {
        let mut guard = self.inner.lock().expect("memory music store lock poisoned");
        guard.settings = Some(settings.clone());
        Ok(())
    }

    async fn list_recent_plays(&self) -> Result<Vec<PlayedSongRecord>> {
        let guard = self.inner.lock().expect("memory music store lock poisoned");
        Ok(guard.recent_plays.iter().cloned().collect())
    }

    async fn push_recent_play(&self, record: PlayedSongRecord) -> Result<()> {
        let mut guard = self.inner.lock().expect("memory music store lock poisoned");
        guard.recent_plays.push_front(record);
        while guard.recent_plays.len() > MAX_RECENT_PLAYS {
            guard.recent_plays.pop_back();
        }
        Ok(())
    }
}

pub struct RedisMusicStore {
    conn: ConnectionManager,
    ups_key: String,
    settings_key: String,
    recent_plays_key: String,
}

impl RedisMusicStore {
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
        tracing::info!(host, port, db, prefix, "connected to Redis music store");

        let clean_prefix = prefix.trim_end_matches(':');
        Ok(Self {
            conn,
            ups_key: format!("{clean_prefix}:music:preferred_ups"),
            settings_key: format!("{clean_prefix}:music:bot_settings"),
            recent_plays_key: format!("{clean_prefix}:music:recent_plays"),
        })
    }
}

#[async_trait]
impl MusicStore for RedisMusicStore {
    fn backend_name(&self) -> &'static str {
        "redis"
    }

    async fn list_preferred_ups(&self) -> Result<Option<Vec<PreferredUp>>> {
        let mut conn = self.conn.clone();
        let raw: Option<String> = conn
            .get(&self.ups_key)
            .await
            .context("Redis GET preferred_ups failed")?;
        match raw {
            Some(s) => Ok(Some(serde_json::from_str(&s)?)),
            None => Ok(None),
        }
    }

    async fn save_preferred_ups(&self, ups: &[PreferredUp]) -> Result<()> {
        let mut conn = self.conn.clone();
        let payload = serde_json::to_string(ups)?;
        let _: () = conn
            .set(&self.ups_key, payload)
            .await
            .context("Redis SET preferred_ups failed")?;
        Ok(())
    }

    async fn get_settings(&self) -> Result<Option<MusicBotSettings>> {
        let mut conn = self.conn.clone();
        let raw: Option<String> = conn
            .get(&self.settings_key)
            .await
            .context("Redis GET music bot_settings failed")?;
        match raw {
            Some(s) => Ok(Some(serde_json::from_str(&s)?)),
            None => Ok(None),
        }
    }

    async fn save_settings(&self, settings: &MusicBotSettings) -> Result<()> {
        let mut conn = self.conn.clone();
        let payload = serde_json::to_string(settings)?;
        let _: () = conn
            .set(&self.settings_key, payload)
            .await
            .context("Redis SET music bot_settings failed")?;
        Ok(())
    }

    async fn list_recent_plays(&self) -> Result<Vec<PlayedSongRecord>> {
        let mut conn = self.conn.clone();
        let raw_items: Vec<String> = conn
            .lrange(&self.recent_plays_key, 0, (MAX_RECENT_PLAYS as isize) - 1)
            .await
            .context("Redis LRANGE recent_plays failed")?;
        let mut out = Vec::with_capacity(raw_items.len());
        for raw in raw_items {
            if let Ok(rec) = serde_json::from_str::<PlayedSongRecord>(&raw) {
                out.push(rec);
            }
        }
        Ok(out)
    }

    async fn push_recent_play(&self, record: PlayedSongRecord) -> Result<()> {
        let mut conn = self.conn.clone();
        let payload = serde_json::to_string(&record)?;
        let _: isize = conn
            .lpush(&self.recent_plays_key, payload)
            .await
            .context("Redis LPUSH recent_plays failed")?;
        let _: () = conn
            .ltrim(&self.recent_plays_key, 0, (MAX_RECENT_PLAYS as isize) - 1)
            .await
            .context("Redis LTRIM recent_plays failed")?;
        Ok(())
    }
}

/// High-level coordinator for Bilibili search, preferred uploader management, and TS3 music bot controls.
pub struct MusicManager {
    bili: BilibiliClient,
    store: Arc<dyn MusicStore>,
    control_tx: mpsc::Sender<ControlCommand>,
    settings: Mutex<MusicBotSettings>,
    preferred_ups: Mutex<Vec<PreferredUp>>,
    recent_candidates: Mutex<HashMap<String, BiliVideoCandidate>>,
    candidate_order: Mutex<VecDeque<String>>,
    last_played: Mutex<Option<PlayedSongRecord>>,
}

impl MusicManager {
    pub async fn new(
        cfg: &Config,
        store: Arc<dyn MusicStore>,
        control_tx: mpsc::Sender<ControlCommand>,
    ) -> Result<Self> {
        let bili = BilibiliClient::new(cfg.bili_cookie.clone())?;

        let settings = match store.get_settings().await? {
            Some(saved) => saved,
            None => MusicBotSettings::from_config(cfg),
        };

        let preferred_ups = match store.list_preferred_ups().await? {
            Some(saved) => saved,
            None => {
                let now_cst = format_cst(Utc::now().timestamp());
                let seeded: Vec<PreferredUp> = cfg
                    .bili_preferred_ups
                    .iter()
                    .map(|lbl| PreferredUp {
                        label: lbl.clone(),
                        added_at_cst: now_cst.clone(),
                    })
                    .collect();
                if !seeded.is_empty() {
                    store.save_preferred_ups(&seeded).await?;
                }
                seeded
            }
        };

        let last_played = store.list_recent_plays().await?.into_iter().next();

        Ok(Self {
            bili,
            store,
            control_tx,
            settings: Mutex::new(settings),
            preferred_ups: Mutex::new(preferred_ups),
            recent_candidates: Mutex::new(HashMap::new()),
            candidate_order: Mutex::new(VecDeque::new()),
            last_played: Mutex::new(last_played),
        })
    }

    pub fn settings(&self) -> MusicBotSettings {
        self.settings
            .lock()
            .expect("music settings lock poisoned")
            .clone()
    }

    pub fn preferred_ups(&self) -> Vec<PreferredUp> {
        self.preferred_ups
            .lock()
            .expect("preferred_ups lock poisoned")
            .clone()
    }

    pub fn last_played(&self) -> Option<PlayedSongRecord> {
        self.last_played
            .lock()
            .expect("last_played lock poisoned")
            .clone()
    }

    pub fn matches_music_bot_nickname(&self, nickname: &str) -> bool {
        let settings = self.settings();
        let Some(pattern_raw) = settings.bot_nickname.as_deref() else {
            return false;
        };
        let nick_lower = nickname.to_ascii_lowercase();
        pattern_raw
            .split([',', '，', ';'])
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .any(|p| nick_lower.contains(&p.to_ascii_lowercase()))
    }

    pub async fn update_settings(&self, next: MusicBotSettings) -> Result<MusicBotSettings> {
        let normalized = next.validate_and_normalize()?;
        self.store.save_settings(&normalized).await?;
        {
            let mut guard = self.settings.lock().expect("music settings lock poisoned");
            *guard = normalized.clone();
        }
        let _ = self
            .control_tx
            .try_send(ControlCommand::RefreshIgnoredAudioClients);
        Ok(normalized)
    }

    pub async fn add_preferred_up(&self, raw_label: &str) -> Result<bool> {
        let label = raw_label.trim();
        if label.is_empty() {
            bail!("UP 主名称或 UID 不能为空");
        }
        if label.chars().any(char::is_control) {
            bail!("UP 主名称不能包含控制字符");
        }

        let updated = {
            let mut guard = self
                .preferred_ups
                .lock()
                .expect("preferred_ups lock poisoned");
            if guard.iter().any(|u| u.label.eq_ignore_ascii_case(label)) {
                return Ok(false);
            }
            guard.push(PreferredUp {
                label: label.to_string(),
                added_at_cst: format_cst(Utc::now().timestamp()),
            });
            guard.clone()
        };

        self.store.save_preferred_ups(&updated).await?;
        Ok(true)
    }

    pub async fn remove_preferred_up(&self, raw_label: &str) -> Result<bool> {
        let target = raw_label.trim();
        if target.is_empty() {
            bail!("UP 主名称或 UID 不能为空");
        }

        let (removed, updated) = {
            let mut guard = self
                .preferred_ups
                .lock()
                .expect("preferred_ups lock poisoned");
            let before = guard.len();
            guard.retain(|u| !u.label.eq_ignore_ascii_case(target));
            (guard.len() < before, guard.clone())
        };

        if removed {
            self.store.save_preferred_ups(&updated).await?;
        }
        Ok(removed)
    }

    pub async fn search_music(&self, opts: MusicSearchOptions) -> Result<Vec<BiliVideoCandidate>> {
        let base_query = opts.query.trim();
        if base_query.is_empty() {
            bail!("搜索关键词不能为空");
        }

        let mut combined_query = base_query.to_string();
        if let Some(up) = opts
            .up_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if !combined_query
                .to_ascii_lowercase()
                .contains(&up.to_ascii_lowercase())
            {
                combined_query = format!("{combined_query} {up}");
            }
        }

        let query_has_mv = combined_query.to_ascii_lowercase().contains("mv");
        let primary_kw =
            if opts.prefer_mv && !opts.allow_cover_or_live && !opts.allow_long_mix && !query_has_mv
            {
                format!("{combined_query} MV")
            } else {
                combined_query.clone()
            };

        // Stage 1: Music zone search (tids = 3)
        let mut pool = self
            .bili
            .search_videos(&primary_kw, Some(3), SEARCH_PAGE_SIZE)
            .await?;

        // Stage 2: Broaden search if Music + MV yielded too few results
        if pool.len() < 5 {
            let fallback_tids = if primary_kw != combined_query {
                Some(3)
            } else {
                None
            };
            if let Ok(extra) = self
                .bili
                .search_videos(&combined_query, fallback_tids, SEARCH_PAGE_SIZE)
                .await
            {
                pool.extend(extra);
            }
        }

        if pool.len() < 5 {
            if let Ok(extra) = self
                .bili
                .search_videos(&combined_query, None, SEARCH_PAGE_SIZE)
                .await
            {
                pool.extend(extra);
            }
        }

        let preferred_ups = self.preferred_ups();
        let ranked = rank_music_candidates(pool, &opts, &preferred_ups);
        self.cache_candidates(&ranked);
        Ok(ranked)
    }

    pub fn cache_candidates(&self, candidates: &[BiliVideoCandidate]) {
        let mut map = self
            .recent_candidates
            .lock()
            .expect("recent_candidates lock poisoned");
        let mut order = self
            .candidate_order
            .lock()
            .expect("candidate_order lock poisoned");

        for cand in candidates {
            if !map.contains_key(&cand.bvid) {
                order.push_back(cand.bvid.clone());
            }
            map.insert(cand.bvid.clone(), cand.clone());
        }
        while order.len() > MAX_CACHED_CANDIDATES {
            if let Some(oldest) = order.pop_front() {
                map.remove(&oldest);
            }
        }
    }

    /// Dispatch `!b v <bvid>` (or `!b add <bvid>` when `enqueue`) to the TS3 channel,
    /// enforcing verified search results when requested by LLM.
    pub async fn play_bvid(
        &self,
        raw_bvid: &str,
        requested_by: &str,
        require_verified_candidate: bool,
        enqueue: bool,
    ) -> Result<PlayedSongRecord> {
        let bvid = raw_bvid.trim();
        if !is_valid_bvid(bvid) {
            bail!("无效的 B 站 BV 号：{bvid}");
        }

        let cached = self
            .recent_candidates
            .lock()
            .expect("recent_candidates lock poisoned")
            .get(bvid)
            .cloned();

        let recent_match = if cached.is_none() {
            self.store
                .list_recent_plays()
                .await
                .unwrap_or_default()
                .into_iter()
                .find(|r| r.bvid == bvid)
        } else {
            None
        };

        if require_verified_candidate && cached.is_none() && recent_match.is_none() {
            bail!("BV 号 {bvid} 不在本次检索候选列表中，禁止猜测或编造 BV 号，请先调用 search_bilibili_music 搜索。");
        }

        let settings = self.settings();
        let prefix = if enqueue {
            settings.add_prefix
        } else {
            settings.play_prefix
        };
        let chat_cmd = format!("{prefix} {bvid}");
        self.send_channel_command(&chat_cmd).await?;

        let now_cst = format_cst(Utc::now().timestamp());
        let record = match (cached, recent_match) {
            (Some(c), _) => PlayedSongRecord {
                bvid: c.bvid,
                title: c.title,
                author: c.author,
                mid: c.mid,
                duration: c.duration,
                requested_by: requested_by.to_string(),
                played_at_cst: now_cst,
            },
            (None, Some(prev)) => PlayedSongRecord {
                bvid: prev.bvid,
                title: prev.title,
                author: prev.author,
                mid: prev.mid,
                duration: prev.duration,
                requested_by: requested_by.to_string(),
                played_at_cst: now_cst,
            },
            (None, None) => PlayedSongRecord {
                bvid: bvid.to_string(),
                title: format!("手动点播 {bvid}"),
                author: "-".to_string(),
                mid: 0,
                duration: "-".to_string(),
                requested_by: requested_by.to_string(),
                played_at_cst: now_cst,
            },
        };

        self.store.push_recent_play(record.clone()).await?;
        *self.last_played.lock().expect("last_played lock poisoned") = Some(record.clone());
        Ok(record)
    }

    pub async fn control_playback(&self, action: MusicControlAction) -> Result<String> {
        let cmd = self.settings().command_for(action).to_string();
        self.send_channel_command(&cmd).await?;
        Ok(cmd)
    }

    async fn send_channel_command(&self, text: &str) -> Result<()> {
        let (tx, rx) = oneshot::channel();
        self.control_tx
            .send(ControlCommand::SendChannelText {
                text: text.to_string(),
                reply: tx,
            })
            .await
            .map_err(|_| anyhow::anyhow!("TS3 主循环未运行，无法发送频道指令"))?;

        match tokio::time::timeout(CHANNEL_SEND_TIMEOUT, rx).await {
            Ok(Ok(Ok(()))) => Ok(()),
            Ok(Ok(Err(msg))) => bail!("{msg}"),
            Ok(Err(_)) => bail!("等待 TS3 发送频道消息确认超时"),
            Err(_) => bail!("等待 TS3 发送频道消息响应超时"),
        }
    }

    pub async fn snapshot(&self) -> Result<MusicSnapshot> {
        let recent_plays = self.store.list_recent_plays().await?;
        Ok(MusicSnapshot {
            store_backend: self.store.backend_name().to_string(),
            settings: self.settings(),
            preferred_ups: self.preferred_ups(),
            recent_plays,
        })
    }
}

/// Format tool-friendly JSON summary of a `BiliVideoCandidate`.
pub fn candidate_to_json(cand: &BiliVideoCandidate) -> Value {
    json!({
        "bvid": cand.bvid,
        "title": cand.title,
        "author": cand.author,
        "mid": cand.mid,
        "duration": cand.duration,
        "duration_secs": cand.duration_secs,
        "play": cand.play,
        "typename": cand.typename,
        "preferred_up": cand.preferred_up,
        "score": cand.score
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn md5_matches_rfc1321_vectors() {
        assert_eq!(md5_hex(b""), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(md5_hex(b"a"), "0cc175b9c0f1b6a831c399e269772661");
        assert_eq!(md5_hex(b"abc"), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(
            md5_hex(b"message digest"),
            "f96b697d7cb7938d525a2f31aaf161d0"
        );
        assert_eq!(
            md5_hex(b"abcdefghijklmnopqrstuvwxyz"),
            "c3fcd3d76192e4007dfb496cca67e13b"
        );
    }

    #[test]
    fn wbi_signing_and_mixin_key_match_spec() {
        let img = extract_wbi_key_from_url(
            "https://i0.hdslb.com/bfs/wbi/7cd084941338484aae1ad9425b84077c.png",
        )
        .unwrap();
        let sub = extract_wbi_key_from_url(
            "https://i0.hdslb.com/bfs/wbi/4932caff0ff746eab6f01bf08b70ac45.png",
        )
        .unwrap();
        let mixin = derive_mixin_key(&img, &sub);
        assert_eq!(mixin, "ea1db124af3c7062474693fa704f4ff8");

        let query = sign_wbi_params(
            &[
                ("foo", "114".to_string()),
                ("bar", "514".to_string()),
                ("baz", "hello world!".to_string()),
            ],
            &mixin,
            1_700_000_000,
        );
        assert!(query.contains("bar=514&baz=hello%20world&foo=114&wts=1700000000&w_rid="));
        assert!(!query.contains('+'));
        assert!(!query.contains('!'));
    }

    #[test]
    fn clean_title_and_duration_and_bvid_work() {
        assert_eq!(
            clean_bili_title(r#"周杰伦 <em class="keyword">晴天</em> 官方MV &amp; 4K"#),
            "周杰伦 晴天 官方MV & 4K"
        );
        assert_eq!(parse_duration_secs("4:29"), 269);
        assert_eq!(parse_duration_secs("1:02:03"), 3723);
        assert!(is_valid_bvid("BV1xx411c7mD"));
        assert!(!is_valid_bvid("BV123"));
        assert!(!is_valid_bvid("av170001"));
    }

    #[test]
    fn rank_candidates_prefers_mv_and_favorite_ups_and_penalizes_noise() {
        let candidates = vec![
            BiliVideoCandidate {
                bvid: "BV1noise00001".to_string(),
                title: "周杰伦 晴天 reaction 乐评赏析".to_string(),
                author: "路人甲".to_string(),
                mid: 111,
                duration: "12:30".to_string(),
                duration_secs: 750,
                play: 500_000,
                typename: "音乐综合".to_string(),
                typeid: "130".to_string(),
                preferred_up: false,
                score: 0.0,
            },
            BiliVideoCandidate {
                bvid: "BV1short00002".to_string(),
                title: "晴天副歌 30秒".to_string(),
                author: "路人乙".to_string(),
                mid: 222,
                duration: "0:30".to_string(),
                duration_secs: 30,
                play: 300_000,
                typename: "MV".to_string(),
                typeid: "193".to_string(),
                preferred_up: false,
                score: 0.0,
            },
            BiliVideoCandidate {
                bvid: "BV1mv00000003".to_string(),
                title: "周杰伦 晴天 官方MV 4K修复".to_string(),
                author: "音乐私藏馆".to_string(),
                mid: 333,
                duration: "4:30".to_string(),
                duration_secs: 270,
                play: 120_000,
                typename: "MV".to_string(),
                typeid: "193".to_string(),
                preferred_up: false,
                score: 0.0,
            },
        ];

        let opts = MusicSearchOptions {
            query: "周杰伦 晴天".to_string(),
            prefer_mv: true,
            up_name: None,
            allow_cover_or_live: false,
            allow_long_mix: false,
        };
        let ranked = rank_music_candidates(
            candidates,
            &opts,
            &[PreferredUp {
                label: "音乐私藏馆".to_string(),
                added_at_cst: "2026-12-09 10:00:00".to_string(),
            }],
        );
        assert_eq!(ranked[0].bvid, "BV1mv00000003");
        assert!(ranked[0].preferred_up);
        assert!(ranked[0].score > ranked[1].score);
    }

    #[test]
    fn rank_candidates_scores_exact_above_fuzzy_above_unmatched() {
        let make_cand = |bvid: &str, author: &str, play: u64| BiliVideoCandidate {
            bvid: bvid.to_string(),
            title: "周杰伦 晴天 官方MV 4K".to_string(),
            author: author.to_string(),
            mid: 1000,
            duration: "4:30".to_string(),
            duration_secs: 270,
            play,
            typename: "MV".to_string(),
            typeid: "193".to_string(),
            preferred_up: false,
            score: 0.0,
        };

        let candidates = vec![
            make_cand("BV1other00001", "音乐", 1_000_000),
            make_cand("BV1fuzzy00002", "J.L.R.S.小号", 50_000),
            make_cand("BV1exact00003", "JLRS", 50_000),
            make_cand("BV1fuzzy00004", "JLRS-4K搬运", 80_000),
        ];

        let opts = MusicSearchOptions {
            query: "周杰伦 晴天".to_string(),
            prefer_mv: true,
            up_name: None,
            allow_cover_or_live: false,
            allow_long_mix: false,
        };
        let ranked = rank_music_candidates(
            candidates,
            &opts,
            &[
                PreferredUp {
                    label: "音乐私藏馆".to_string(),
                    added_at_cst: "2026-12-09 11:30:00".to_string(),
                },
                PreferredUp {
                    label: "JLRS".to_string(),
                    added_at_cst: "2026-12-09 11:30:00".to_string(),
                },
            ],
        );

        assert_eq!(ranked[0].bvid, "BV1exact00003");
        assert!(ranked[0].preferred_up);
        assert!(ranked[1].bvid == "BV1fuzzy00004" || ranked[1].bvid == "BV1fuzzy00002");
        assert!(ranked[1].preferred_up);
        assert!(ranked[2].preferred_up);
        assert_eq!(ranked[3].bvid, "BV1other00001");
        assert!(!ranked[3].preferred_up);
        assert!(ranked[0].score > ranked[1].score);
        assert!(ranked[1].score > ranked[3].score);
    }

    #[tokio::test]
    async fn music_manager_prevents_unverified_bvid_and_dispatches_commands() {
        let cfg = Config::for_tests();
        let store = Arc::new(MemoryMusicStore::default());
        let (tx, mut rx) = mpsc::channel(8);
        let mgr = Arc::new(MusicManager::new(&cfg, store, tx).await.unwrap());

        mgr.cache_candidates(&[BiliVideoCandidate {
            bvid: "BV1xx411c7mD".to_string(),
            title: "测试MV".to_string(),
            author: "MV搬运君".to_string(),
            mid: 999,
            duration: "4:20".to_string(),
            duration_secs: 260,
            play: 50_000,
            typename: "MV".to_string(),
            typeid: "193".to_string(),
            preferred_up: false,
            score: 100.0,
        }]);

        // Unverified BV rejected when require_verified_candidate == true
        let err = mgr
            .play_bvid("BV1yyyyyyyyy", "tester", true, false)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("不在本次检索候选列表中"));

        let mgr_ref = Arc::clone(&mgr);
        let responder = tokio::spawn(async move {
            let mut sent = Vec::new();
            for _ in 0..8 {
                if let Some(ControlCommand::SendChannelText { text, reply }) = rx.recv().await {
                    sent.push(text);
                    let _ = reply.send(Ok(()));
                }
            }
            sent
        });

        let rec = mgr_ref
            .play_bvid("BV1xx411c7mD", "tester", true, false)
            .await
            .unwrap();
        assert_eq!(rec.bvid, "BV1xx411c7mD");
        mgr_ref
            .play_bvid("BV1xx411c7mD", "tester", true, true)
            .await
            .unwrap();
        assert_eq!(
            mgr_ref
                .control_playback(MusicControlAction::Pause)
                .await
                .unwrap(),
            "!pause"
        );
        assert_eq!(
            mgr_ref
                .control_playback(MusicControlAction::Resume)
                .await
                .unwrap(),
            "!play"
        );
        assert_eq!(
            mgr_ref
                .control_playback(MusicControlAction::Stop)
                .await
                .unwrap(),
            "!stop"
        );
        assert_eq!(
            mgr_ref
                .control_playback(MusicControlAction::Next)
                .await
                .unwrap(),
            "!b next"
        );
        assert_eq!(
            mgr_ref
                .control_playback(MusicControlAction::Previous)
                .await
                .unwrap(),
            "!b pre"
        );
        assert_eq!(
            mgr_ref
                .control_playback(MusicControlAction::Clear)
                .await
                .unwrap(),
            "!b clear"
        );

        let sent = responder.await.unwrap();
        assert_eq!(
            sent,
            vec![
                "!b v BV1xx411c7mD".to_string(),
                "!b add BV1xx411c7mD".to_string(),
                "!pause".to_string(),
                "!play".to_string(),
                "!stop".to_string(),
                "!b next".to_string(),
                "!b pre".to_string(),
                "!b clear".to_string(),
            ]
        );
    }

    #[tokio::test]
    #[ignore = "hits live Bilibili WBI search API; run with cargo test -- --ignored live_bilibili_wbi_search_and_ranking --nocapture"]
    async fn live_bilibili_wbi_search_and_ranking() {
        let _ = dotenvy::dotenv();
        let cookie_override = std::env::var("TS_BILI_COOKIE")
            .ok()
            .filter(|s| !s.trim().is_empty());
        let client = BilibiliClient::new(cookie_override).unwrap();

        let opts = MusicSearchOptions {
            query: "周杰伦 晴天".to_string(),
            prefer_mv: true,
            up_name: None,
            allow_cover_or_live: false,
            allow_long_mix: false,
        };

        let mut pool = client
            .search_videos("周杰伦 晴天 MV", Some(3), 15)
            .await
            .unwrap();
        if pool.len() < 5 {
            pool.extend(
                client
                    .search_videos("周杰伦 晴天", Some(3), 15)
                    .await
                    .unwrap(),
            );
        }
        let ranked = rank_music_candidates(pool.clone(), &opts, &[]);
        println!("[live bili search] got {} ranked candidates:", ranked.len());
        for (idx, c) in ranked.iter().enumerate() {
            println!(
                "  #{}: {} | {} | UP={} (mid={}) | dur={} | play={} | zone={} | score={}",
                idx + 1,
                c.bvid,
                c.title,
                c.author,
                c.mid,
                c.duration,
                c.play,
                c.typename,
                c.score
            );
        }
        assert!(
            ranked.len() >= 3,
            "expected at least 3 valid Bilibili candidates"
        );
        assert!(ranked
            .iter()
            .all(|c| is_valid_bvid(&c.bvid) && !c.title.is_empty()));

        // Re-rank boosting the last candidate's uploader as preferred UP and confirm promotion
        let target_up = ranked.last().unwrap().author.clone();
        let reranked = rank_music_candidates(
            pool,
            &opts,
            &[PreferredUp {
                label: target_up.clone(),
                added_at_cst: "2026-12-09 11:00:00".to_string(),
            }],
        );
        assert!(reranked[0].preferred_up);
        assert_eq!(reranked[0].author, target_up);
    }

    #[tokio::test]
    #[ignore = "writes TS_SEED_PREFERRED_UPS labels into the configured Redis store; run manually with --ignored"]
    async fn live_seed_preferred_ups_to_store() {
        let raw = std::env::var("TS_SEED_PREFERRED_UPS")
            .expect("TS_SEED_PREFERRED_UPS must be set (comma-separated uploader labels)");
        let labels: Vec<String> = raw
            .split([',', '，', ';'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();
        assert!(
            !labels.is_empty(),
            "TS_SEED_PREFERRED_UPS must contain at least one non-empty label"
        );

        let cfg = Config::load(None).expect("Config::load should succeed");
        let store = build_music_store(&cfg)
            .await
            .expect("build_music_store should connect cleanly");
        assert_eq!(
            store.backend_name(),
            "redis",
            "expected Redis backend so preferred uploaders persist remotely"
        );

        let (tx, _rx) = mpsc::channel(4);
        let mgr = MusicManager::new(&cfg, Arc::clone(&store), tx)
            .await
            .expect("MusicManager::new should load existing Redis state");

        for label in &labels {
            let added = mgr
                .add_preferred_up(label)
                .await
                .expect("add_preferred_up should succeed");
            println!(
                "seeded_up={label} status={}",
                if added { "added" } else { "already_present" }
            );
        }

        let persisted = store
            .list_preferred_ups()
            .await
            .expect("list_preferred_ups should read back from Redis")
            .unwrap_or_default();
        for label in &labels {
            assert!(
                persisted
                    .iter()
                    .any(|u| u.label.eq_ignore_ascii_case(label)),
                "expected '{label}' to be persisted in Redis"
            );
        }
        let persisted_labels: Vec<&str> = persisted.iter().map(|u| u.label.as_str()).collect();
        println!(
            "backend={} preferred_ups={persisted_labels:?}",
            store.backend_name()
        );
    }

    #[tokio::test]
    async fn file_music_store_persists_across_reopen() {
        let dir = std::env::temp_dir().join(format!(
            "ts_voice_music_test_{}_{}",
            std::process::id(),
            Utc::now().timestamp_nanos_opt().unwrap_or_default()
        ));
        let path = dir.join("music.json");

        {
            let store = FileMusicStore::open(path.clone()).await.unwrap();
            assert_eq!(store.backend_name(), "file");
            store
                .save_preferred_ups(&[PreferredUp {
                    label: "音乐私藏馆".to_string(),
                    added_at_cst: "2026-12-10 12:00:00".to_string(),
                }])
                .await
                .unwrap();
            let mut settings = MusicBotSettings::from_config(&Config::for_tests());
            settings.play_prefix = "!b v".to_string();
            store.save_settings(&settings).await.unwrap();
            store
                .push_recent_play(PlayedSongRecord {
                    bvid: "BV1xx411c7mD".to_string(),
                    title: "稻香".to_string(),
                    author: "音乐私藏馆".to_string(),
                    mid: 12345,
                    duration: "03:43".to_string(),
                    requested_by: "Alice".to_string(),
                    played_at_cst: "2026-12-10 12:00:00".to_string(),
                })
                .await
                .unwrap();
        }

        let reopened = FileMusicStore::open(path).await.unwrap();
        let ups = reopened.list_preferred_ups().await.unwrap().unwrap();
        assert_eq!(ups.len(), 1);
        assert_eq!(ups[0].label, "音乐私藏馆");
        let settings = reopened.get_settings().await.unwrap().unwrap();
        assert_eq!(settings.play_prefix, "!b v");
        let recent = reopened.list_recent_plays().await.unwrap();
        assert_eq!(recent.len(), 1);
        assert_eq!(recent[0].bvid, "BV1xx411c7mD");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
