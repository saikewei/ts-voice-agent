use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use axum::extract::{Path as AxumPath, Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tokio::sync::{oneshot, watch};
use tokio::task::JoinHandle;

use crate::audio::history::ChannelHistorySnapshot;
use crate::llm::ContextSnapshot;
use crate::music::{MusicBotSettings, MusicControlAction, MusicSearchOptions};
use crate::reminder::{beijing_now, parse_due_time_cst};
use crate::state::{
    validate_ts_nickname, AppState, ChannelClientInfo, ConnectionSnapshot, ControlCommand,
    RedactedIdentity, SwitchesPatch, SwitchesSnapshot, TurnRecord,
};
use crate::ts3::identity as ts_identity;
use crate::voice::resolve_channel_client;

#[derive(Clone)]
struct WebState {
    app: AppState,
    token: Option<String>,
    identity_busy: Arc<AtomicBool>,
}

struct AtomicFlagGuard(Arc<AtomicBool>);

impl Drop for AtomicFlagGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Build the Axum router (shared between production server and unit tests).
pub fn build_router(app: AppState, token: Option<String>) -> Router {
    let web_state = WebState {
        app,
        token,
        identity_busy: Arc::new(AtomicBool::new(false)),
    };

    let api = Router::new()
        .route("/status", get(get_status))
        .route("/switches", post(post_switches))
        .route("/volume", post(post_volume))
        .route("/nickname", post(post_nickname))
        .route("/identity", post(post_identity))
        .route("/stop", post(post_stop))
        .route("/speak", post(post_speak))
        .route("/ask", post(post_ask))
        .route("/context/clear", post(post_context_clear))
        .route("/context/compact", post(post_context_compact))
        .route("/reminders", get(list_reminders).post(create_reminder))
        .route("/reminders/{id}", delete(delete_reminder))
        .route("/keywords", get(get_keywords).put(put_keywords))
        .route("/voices", get(list_voices))
        .route("/voices/clone", post(clone_voice))
        .route("/voices/active", post(set_active_voice))
        .route("/voices/{alias}", delete(delete_voice))
        .route("/music", get(get_music_snapshot))
        .route("/music/search", post(search_music))
        .route("/music/play", post(play_music_bvid))
        .route("/music/control", post(control_music_bot))
        .route("/music/ups", post(add_preferred_up))
        .route("/music/ups/{label}", delete(remove_preferred_up))
        .route("/music/settings", post(update_music_settings))
        .route_layer(middleware::from_fn_with_state(
            web_state.clone(),
            require_bearer_token,
        ));

    Router::new()
        .route("/", get(index_html))
        .nest("/api", api)
        .with_state(web_state)
}

/// Bind and spawn the embedded Web console server until `shutdown_rx` becomes `true`.
pub async fn spawn_server(
    listen_addr: &str,
    app: AppState,
    token: Option<String>,
    mut shutdown_rx: watch::Receiver<bool>,
) -> Result<JoinHandle<()>> {
    let listener = TcpListener::bind(listen_addr)
        .await
        .with_context(|| format!("failed to bind Web console on {listen_addr}"))?;
    tracing::info!(
        listen = %listen_addr,
        auth_enabled = token.is_some(),
        "started embedded Web control panel"
    );

    let router = build_router(app, token);
    let handle = tokio::spawn(async move {
        let server = axum::serve(listener, router).with_graceful_shutdown(async move {
            loop {
                if *shutdown_rx.borrow() {
                    break;
                }
                if shutdown_rx.changed().await.is_err() {
                    break;
                }
            }
        });
        if let Err(err) = server.await {
            tracing::error!(error = %err, "Web console server stopped with error");
        }
    });

    Ok(handle)
}

async fn require_bearer_token(State(state): State<WebState>, req: Request, next: Next) -> Response {
    if let Some(expected) = &state.token {
        let provided = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer "))
            .map(str::trim);
        if provided != Some(expected.as_str()) {
            return (
                StatusCode::UNAUTHORIZED,
                Json(serde_json::json!({ "error": "unauthorized" })),
            )
                .into_response();
        }
    }
    next.run(req).await
}

async fn index_html() -> Html<&'static str> {
    Html(include_str!("ui.html"))
}

#[derive(Serialize)]
struct StatusResponse {
    connection: ConnectionSnapshot,
    channel_clients: Vec<ChannelClientInfo>,
    default_nickname: String,
    identity_min_level: u8,
    identity_max_level: u8,
    uptime_secs: u64,
    active_decoders: usize,
    rss_kb: Option<u64>,
    reminder_backend: &'static str,
    llm_configured: bool,
    chat_model: String,
    tts_configured: bool,
    tts_model: String,
    tts_voice: String,
    volume: u8,
    default_volume: u8,
    voice_clone_model: String,
    switches: SwitchesSnapshot,
    channel_history: ChannelHistorySnapshot,
    context: ContextSnapshot,
    recent_turns: Vec<TurnRecord>,
}

async fn get_status(State(state): State<WebState>) -> Json<StatusResponse> {
    let app = &state.app;
    let switches = app.switches.snapshot();
    let channel_history = app
        .channel_history
        .status_snapshot(switches.channel_history_enabled, Instant::now());
    Json(StatusResponse {
        connection: app.connection_snapshot(),
        channel_clients: app.channel_clients(),
        default_nickname: app.default_nickname.clone(),
        identity_min_level: app.identity_security_level,
        identity_max_level: app
            .identity_security_level
            .max(ts_identity::MAX_WEB_IDENTITY_SECURITY_LEVEL),
        uptime_secs: app.started_at.elapsed().as_secs(),
        active_decoders: app.active_decoders.load(Ordering::Relaxed),
        rss_kb: read_process_rss_kb(),
        reminder_backend: app.reminders.backend_name(),
        llm_configured: app.llm_configured,
        chat_model: app.chat_model.clone(),
        tts_configured: app.tts_configured,
        tts_model: app.tts_model.clone(),
        tts_voice: app.tts_voice.clone(),
        volume: app.volume(),
        default_volume: app.default_volume,
        voice_clone_model: app.voice_manager.clone_model.clone(),
        switches,
        channel_history,
        context: app.context_snapshot(),
        recent_turns: app.recent_turns(),
    })
}

async fn post_switches(
    State(state): State<WebState>,
    Json(patch): Json<SwitchesPatch>,
) -> Json<SwitchesSnapshot> {
    state.app.switches.apply_patch(&patch);
    if patch.channel_history_enabled == Some(false) {
        state.app.channel_history.clear();
    }
    Json(state.app.switches.snapshot())
}

#[derive(Deserialize)]
struct SetVolumeRequest {
    #[serde(default)]
    volume: Option<i32>,
    #[serde(default)]
    delta: Option<i32>,
    #[serde(default)]
    reset: Option<bool>,
}

async fn post_volume(
    State(state): State<WebState>,
    Json(req): Json<SetVolumeRequest>,
) -> impl IntoResponse {
    let target = if req.reset == Some(true) {
        state.app.default_volume
    } else if let Some(v) = req.volume {
        if !(0..=100).contains(&v) {
            return api_error(
                StatusCode::BAD_REQUEST,
                format!("音量须为 0~100 之间的整数（收到 {v}）"),
            );
        }
        v as u8
    } else if let Some(d) = req.delta {
        ((state.app.volume() as i32) + d).clamp(0, 100) as u8
    } else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "请提供 volume (0~100)、delta 或 reset=true",
        );
    };

    let applied = state.app.set_volume(target);
    tracing::info!(volume = applied, "updated playback volume via web console");
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "ok": true,
            "volume": applied,
            "default_volume": state.app.default_volume,
        })),
    )
        .into_response()
}

#[derive(Deserialize)]
struct SetNicknameRequest {
    nickname: Option<String>,
}

async fn post_nickname(
    State(state): State<WebState>,
    Json(req): Json<SetNicknameRequest>,
) -> impl IntoResponse {
    let target_nick = match req
        .nickname
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        None => state.app.default_nickname.clone(),
        Some(raw) => {
            let lower = raw.to_ascii_lowercase();
            if raw == "默认" || lower == "reset" || lower == "default" {
                state.app.default_nickname.clone()
            } else {
                match validate_ts_nickname(raw) {
                    Ok(valid) => valid,
                    Err(err) => return api_error(StatusCode::BAD_REQUEST, err.to_string()),
                }
            }
        }
    };

    if !state.app.connection_snapshot().connected {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "TS3 当前未连接，无法实时改名",
        );
    }

    let (reply_tx, reply_rx) = oneshot::channel();
    if let Err(err) = state
        .app
        .control_tx
        .send(ControlCommand::SetNickname {
            nickname: target_nick,
            reply: reply_tx,
        })
        .await
    {
        return api_error(StatusCode::SERVICE_UNAVAILABLE, err.to_string());
    }

    match tokio::time::timeout(Duration::from_secs(5), reply_rx).await {
        Ok(Ok(Ok(nick))) => (
            StatusCode::OK,
            Json(serde_json::json!({ "ok": true, "nickname": nick })),
        )
            .into_response(),
        Ok(Ok(Err(msg))) => api_error(StatusCode::CONFLICT, msg),
        Ok(Err(_)) => api_error(StatusCode::SERVICE_UNAVAILABLE, "改名请求已取消"),
        Err(_) => api_error(StatusCode::GATEWAY_TIMEOUT, "等待 TS3 服务器确认超时"),
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum IdentityUpdateMode {
    Generate,
    Import,
}

#[derive(Deserialize)]
struct UpdateIdentityRequest {
    mode: IdentityUpdateMode,
    #[serde(default)]
    key: Option<String>,
    #[serde(default)]
    security_level: Option<u8>,
}

async fn post_identity(
    State(state): State<WebState>,
    Json(req): Json<UpdateIdentityRequest>,
) -> impl IntoResponse {
    if state
        .identity_busy
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return api_error(
            StatusCode::CONFLICT,
            "正在更新 TS3 身份，请等待当前操作完成",
        );
    }
    let _busy_guard = AtomicFlagGuard(Arc::clone(&state.identity_busy));

    let min_level = state.app.identity_security_level;
    let max_level = min_level.max(ts_identity::MAX_WEB_IDENTITY_SECURITY_LEVEL);
    let target_level = req.security_level.unwrap_or(min_level);
    if target_level < min_level || target_level > max_level {
        return api_error(
            StatusCode::BAD_REQUEST,
            format!("安全等级需在 {min_level}~{max_level} 之间"),
        );
    }

    let raw_key = match req.mode {
        IdentityUpdateMode::Generate => None,
        IdentityUpdateMode::Import => {
            let Some(raw) = req.key else {
                return api_error(StatusCode::BAD_REQUEST, "请粘贴或上传 TS3 身份密钥");
            };
            if raw.trim().is_empty() {
                return api_error(StatusCode::BAD_REQUEST, "TS3 身份密钥内容不能为空");
            }
            if raw.len() > 8192 {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "TS3 身份密钥内容过长（上限 8192 字节）",
                );
            }
            Some(raw)
        }
    };

    let parsed = tokio::task::spawn_blocking(move || match raw_key {
        None => Ok(ts_identity::generate_identity(target_level)),
        Some(raw) => ts_identity::parse_identity_input(&raw, target_level),
    })
    .await;

    let identity = match parsed {
        Ok(Ok(id)) => id,
        Ok(Err(err)) => return api_error(StatusCode::BAD_REQUEST, err.to_string()),
        Err(err) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("身份处理任务异常：{err}"),
            )
        }
    };

    let (reply_tx, reply_rx) = oneshot::channel();
    if let Err(err) = state
        .app
        .control_tx
        .send(ControlCommand::UpdateIdentity {
            identity: RedactedIdentity::new(identity),
            reply: reply_tx,
        })
        .await
    {
        return api_error(StatusCode::SERVICE_UNAVAILABLE, err.to_string());
    }

    match tokio::time::timeout(Duration::from_secs(10), reply_rx).await {
        Ok(Ok(Ok(updated))) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "ok": true,
                "uid": updated.uid,
                "security_level": updated.security_level,
                "reconnecting": true,
            })),
        )
            .into_response(),
        Ok(Ok(Err(msg))) => api_error(StatusCode::INTERNAL_SERVER_ERROR, msg),
        Ok(Err(_)) => api_error(StatusCode::SERVICE_UNAVAILABLE, "身份更新请求已取消"),
        Err(_) => api_error(StatusCode::GATEWAY_TIMEOUT, "等待应用新身份超时"),
    }
}

async fn post_stop(State(state): State<WebState>) -> impl IntoResponse {
    if let Err(err) = state
        .app
        .control_tx
        .send(ControlCommand::StopPlayback)
        .await
    {
        return api_error(StatusCode::SERVICE_UNAVAILABLE, err.to_string());
    }
    (StatusCode::OK, Json(serde_json::json!({ "ok": true }))).into_response()
}

#[derive(Deserialize)]
struct SpeakRequest {
    text: String,
    #[serde(default)]
    send_channel_message: bool,
    voice: Option<String>,
}

async fn post_speak(
    State(state): State<WebState>,
    Json(req): Json<SpeakRequest>,
) -> impl IntoResponse {
    let text = req.text.trim().to_string();
    if text.is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "text must not be empty");
    }
    let voice = req
        .voice
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    if let Err(err) = state
        .app
        .control_tx
        .send(ControlCommand::SpeakText {
            text,
            send_channel_message: req.send_channel_message,
            voice,
        })
        .await
    {
        return api_error(StatusCode::SERVICE_UNAVAILABLE, err.to_string());
    }
    (StatusCode::OK, Json(serde_json::json!({ "ok": true }))).into_response()
}

#[derive(Deserialize)]
struct AskRequest {
    text: String,
    speaker: Option<String>,
}

async fn post_ask(State(state): State<WebState>, Json(req): Json<AskRequest>) -> impl IntoResponse {
    let text = req.text.trim().to_string();
    if text.is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "text must not be empty");
    }
    let speaker = req
        .speaker
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("控制台用户")
        .to_string();

    if let Err(err) = state
        .app
        .control_tx
        .send(ControlCommand::AskText { speaker, text })
        .await
    {
        return api_error(StatusCode::SERVICE_UNAVAILABLE, err.to_string());
    }
    (StatusCode::OK, Json(serde_json::json!({ "ok": true }))).into_response()
}

async fn post_context_clear(State(state): State<WebState>) -> impl IntoResponse {
    let snap = {
        let mut ctx = state.app.context.lock().expect("context lock poisoned");
        ctx.clear();
        ctx.snapshot()
    };
    let _ = state.app.control_tx.try_send(ControlCommand::ClearContext);
    tracing::info!("cleared conversation context via web console");
    (
        StatusCode::OK,
        Json(serde_json::json!({ "ok": true, "context": snap })),
    )
        .into_response()
}

async fn post_context_compact(State(state): State<WebState>) -> impl IntoResponse {
    let snap = state.app.context_snapshot();
    if snap.compacting {
        return api_error(StatusCode::CONFLICT, "compaction already in progress");
    }
    if !snap.active || snap.turn_count == 0 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "no active session turns to compact",
        );
    }
    if let Err(err) = state
        .app
        .control_tx
        .send(ControlCommand::CompactContext)
        .await
    {
        return api_error(StatusCode::SERVICE_UNAVAILABLE, err.to_string());
    }
    (StatusCode::OK, Json(serde_json::json!({ "ok": true }))).into_response()
}

async fn list_reminders(State(state): State<WebState>) -> impl IntoResponse {
    match state.app.reminders.list_pending().await {
        Ok(items) => (StatusCode::OK, Json(serde_json::json!({ "items": items }))).into_response(),
        Err(err) => api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

#[derive(Deserialize)]
struct CreateReminderRequest {
    content: String,
    creator: Option<String>,
    delay_seconds: Option<i64>,
    due_at: Option<String>,
}

async fn create_reminder(
    State(state): State<WebState>,
    Json(req): Json<CreateReminderRequest>,
) -> impl IntoResponse {
    let content = req.content.trim();
    if content.is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "content must not be empty");
    }
    let creator = req
        .creator
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("控制台");

    let due_unix = match parse_due_time_cst(req.delay_seconds, req.due_at.as_deref(), beijing_now())
    {
        Ok(ts) => ts,
        Err(err) => return api_error(StatusCode::BAD_REQUEST, err.to_string()),
    };

    match state.app.reminders.create(creator, content, due_unix).await {
        Ok(rem) => (StatusCode::CREATED, Json(rem)).into_response(),
        Err(err) => api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

async fn delete_reminder(
    State(state): State<WebState>,
    AxumPath(id): AxumPath<u64>,
) -> impl IntoResponse {
    match state.app.reminders.cancel(id).await {
        Ok(true) => (
            StatusCode::OK,
            Json(serde_json::json!({ "ok": true, "cancelled": true })),
        )
            .into_response(),
        Ok(false) => api_error(StatusCode::NOT_FOUND, "reminder not found"),
        Err(err) => api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

#[derive(Serialize)]
struct KeywordsResponse {
    path: String,
    content: String,
}

async fn get_keywords(State(state): State<WebState>) -> impl IntoResponse {
    let path = &state.app.keywords_path;
    let content = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };
    (
        StatusCode::OK,
        Json(KeywordsResponse {
            path: path.display().to_string(),
            content,
        }),
    )
        .into_response()
}

#[derive(Deserialize)]
struct UpdateKeywordsRequest {
    content: String,
}

async fn put_keywords(
    State(state): State<WebState>,
    Json(req): Json<UpdateKeywordsRequest>,
) -> impl IntoResponse {
    let tokens_file = state.app.kws_model_dir.join("tokens.txt");
    let line_count = match validate_keywords_content(&req.content, &tokens_file) {
        Ok(n) => n,
        Err(err) => return api_error(StatusCode::BAD_REQUEST, err.to_string()),
    };

    if let Err(err) = write_atomic(&state.app.keywords_path, req.content.as_bytes()) {
        return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string());
    }

    (
        StatusCode::OK,
        Json(serde_json::json!({ "ok": true, "lines": line_count })),
    )
        .into_response()
}

async fn list_voices(State(state): State<WebState>) -> impl IntoResponse {
    match state.app.voice_manager.list_snapshot().await {
        Ok(snap) => (StatusCode::OK, Json(snap)).into_response(),
        Err(err) => api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

#[derive(Deserialize)]
struct CloneVoiceRequest {
    client_id: Option<u16>,
    source_nickname: Option<String>,
    alias: Option<String>,
    auto_activate: Option<bool>,
}

async fn clone_voice(
    State(state): State<WebState>,
    Json(req): Json<CloneVoiceRequest>,
) -> impl IntoResponse {
    let clients = state.app.channel_clients();
    let buffered = state.app.voice_manager.bank.list_buffered();

    let resolved = if let Some(cid) = req.client_id {
        let hint = clients
            .iter()
            .find(|c| c.client_id == cid)
            .map(|c| c.nickname.clone())
            .or_else(|| {
                buffered
                    .iter()
                    .find(|b| b.client_id == cid)
                    .map(|b| b.nickname.clone())
            });
        Ok((cid, hint))
    } else if let Some(name) = req
        .source_nickname
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        // Search channel clients first, then buffered speakers as fallback.
        if let Ok(c) = resolve_channel_client(&clients, name) {
            Ok((c.client_id, Some(c.nickname.clone())))
        } else {
            let as_clients: Vec<ChannelClientInfo> = buffered
                .iter()
                .map(|b| ChannelClientInfo {
                    client_id: b.client_id,
                    nickname: b.nickname.clone(),
                })
                .collect();
            resolve_channel_client(&as_clients, name)
                .map(|c| (c.client_id, Some(c.nickname.clone())))
        }
    } else {
        Err(anyhow::anyhow!(
            "client_id or source_nickname is required to select a speaker"
        ))
    };

    let (client_id, source_hint) = match resolved {
        Ok(pair) => pair,
        Err(err) => return api_error(StatusCode::BAD_REQUEST, err.to_string()),
    };

    let auto_activate = req.auto_activate.unwrap_or(true);
    match state
        .app
        .voice_manager
        .start_clone_from_buffer(
            client_id,
            source_hint.as_deref(),
            req.alias.as_deref(),
            "控制台",
            auto_activate,
            None,
        )
        .await
    {
        Ok(res) => (
            StatusCode::ACCEPTED,
            Json(serde_json::json!({
                "ok": true,
                "status": "deploying",
                "alias": res.alias,
                "voice_id": res.voice_id,
                "source_nickname": res.source_nickname,
                "duration_secs": res.duration_secs,
                "model": state.app.voice_manager.clone_model,
            })),
        )
            .into_response(),
        Err(err) => api_error(StatusCode::BAD_REQUEST, err.to_string()),
    }
}

#[derive(Deserialize)]
struct SetActiveVoiceRequest {
    alias: Option<String>,
}

async fn set_active_voice(
    State(state): State<WebState>,
    Json(req): Json<SetActiveVoiceRequest>,
) -> impl IntoResponse {
    let target = req.alias.as_deref().unwrap_or("default");
    match state.app.voice_manager.switch_active(target).await {
        Ok(Some(v)) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "ok": true,
                "active_alias": v.alias,
                "voice": v,
            })),
        )
            .into_response(),
        Ok(None) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "ok": true,
                "active_alias": serde_json::Value::Null,
            })),
        )
            .into_response(),
        Err(err) => api_error(StatusCode::NOT_FOUND, err.to_string()),
    }
}

async fn delete_voice(
    State(state): State<WebState>,
    AxumPath(alias): AxumPath<String>,
) -> impl IntoResponse {
    match state.app.voice_manager.delete_voice(&alias).await {
        Ok(removed) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "ok": true,
                "deleted": removed,
            })),
        )
            .into_response(),
        Err(err) => api_error(StatusCode::NOT_FOUND, err.to_string()),
    }
}

async fn get_music_snapshot(State(state): State<WebState>) -> impl IntoResponse {
    match state.app.music_manager.snapshot().await {
        Ok(snap) => (StatusCode::OK, Json(snap)).into_response(),
        Err(err) => api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

async fn search_music(
    State(state): State<WebState>,
    Json(req): Json<MusicSearchOptions>,
) -> impl IntoResponse {
    if req.query.trim().is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "搜索关键词不能为空");
    }
    match state.app.music_manager.search_music(req).await {
        Ok(candidates) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "ok": true,
                "candidates": candidates,
            })),
        )
            .into_response(),
        Err(err) => api_error(StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

#[derive(Deserialize)]
struct PlayMusicRequest {
    bvid: String,
    #[serde(default)]
    enqueue: bool,
}

async fn play_music_bvid(
    State(state): State<WebState>,
    Json(req): Json<PlayMusicRequest>,
) -> impl IntoResponse {
    let bvid = req.bvid.trim();
    if !crate::music::is_valid_bvid(bvid) {
        return api_error(
            StatusCode::BAD_REQUEST,
            format!("无效的 B 站 BV 号：{bvid}"),
        );
    }
    match state
        .app
        .music_manager
        .play_bvid(bvid, "控制台", false, req.enqueue)
        .await
    {
        Ok(record) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "ok": true,
                "enqueue": req.enqueue,
                "played": record,
            })),
        )
            .into_response(),
        Err(err) => api_error(StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

#[derive(Deserialize)]
struct MusicControlRequest {
    action: String,
}

async fn control_music_bot(
    State(state): State<WebState>,
    Json(req): Json<MusicControlRequest>,
) -> impl IntoResponse {
    let Some(action) = MusicControlAction::parse_action(&req.action) else {
        return api_error(
            StatusCode::BAD_REQUEST,
            format!("不支持的控制指令：{}", req.action),
        );
    };
    match state.app.music_manager.control_playback(action).await {
        Ok(sent) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "ok": true,
                "action": action.label_zh(),
                "sent_command": sent,
            })),
        )
            .into_response(),
        Err(err) => api_error(StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

#[derive(Deserialize)]
struct AddPreferredUpRequest {
    label: String,
}

async fn add_preferred_up(
    State(state): State<WebState>,
    Json(req): Json<AddPreferredUpRequest>,
) -> impl IntoResponse {
    match state.app.music_manager.add_preferred_up(&req.label).await {
        Ok(added) => (
            if added {
                StatusCode::CREATED
            } else {
                StatusCode::OK
            },
            Json(serde_json::json!({
                "ok": true,
                "added": added,
                "preferred_ups": state.app.music_manager.preferred_ups(),
            })),
        )
            .into_response(),
        Err(err) => api_error(StatusCode::BAD_REQUEST, err.to_string()),
    }
}

async fn remove_preferred_up(
    State(state): State<WebState>,
    AxumPath(label): AxumPath<String>,
) -> impl IntoResponse {
    match state.app.music_manager.remove_preferred_up(&label).await {
        Ok(true) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "ok": true,
                "preferred_ups": state.app.music_manager.preferred_ups(),
            })),
        )
            .into_response(),
        Ok(false) => api_error(StatusCode::NOT_FOUND, format!("未找到 UP 主「{label}」")),
        Err(err) => api_error(StatusCode::BAD_REQUEST, err.to_string()),
    }
}

async fn update_music_settings(
    State(state): State<WebState>,
    Json(req): Json<MusicBotSettings>,
) -> impl IntoResponse {
    match state.app.music_manager.update_settings(req).await {
        Ok(settings) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "ok": true,
                "settings": settings,
            })),
        )
            .into_response(),
        Err(err) => api_error(StatusCode::BAD_REQUEST, err.to_string()),
    }
}

fn validate_keywords_content(content: &str, tokens_path: &Path) -> Result<usize> {
    let vocab = if tokens_path.is_file() {
        let raw = fs::read_to_string(tokens_path)?;
        let set: HashSet<String> = raw
            .lines()
            .filter_map(|line| line.split_whitespace().next())
            .map(ToOwned::to_owned)
            .collect();
        Some(set)
    } else {
        None
    };

    let mut active_lines = 0usize;
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        active_lines += 1;

        let tokens_part = trimmed.split('@').next().unwrap_or("").trim();
        if tokens_part.is_empty() {
            bail!("line {} has no pinyin tokens before '@'", idx + 1);
        }

        let mut phoneme_count = 0usize;
        for tok in tokens_part.split_whitespace() {
            if let Some(raw_score) = tok.strip_prefix(':') {
                let score: f32 = raw_score.parse().map_err(|_| {
                    anyhow::anyhow!("line {} has invalid score modifier '{tok}'", idx + 1)
                })?;
                if !score.is_finite() {
                    bail!("line {} has non-finite score modifier '{tok}'", idx + 1);
                }
                continue;
            }
            if let Some(raw_thresh) = tok.strip_prefix('#') {
                let thresh: f32 = raw_thresh.parse().map_err(|_| {
                    anyhow::anyhow!("line {} has invalid threshold modifier '{tok}'", idx + 1)
                })?;
                if !thresh.is_finite() || !(thresh > 0.0 && thresh <= 1.0) {
                    bail!(
                        "line {} threshold modifier '{tok}' must be in (0.0, 1.0]",
                        idx + 1
                    );
                }
                continue;
            }

            phoneme_count += 1;
            if let Some(vocab) = &vocab {
                if !vocab.contains(tok) {
                    bail!(
                        "line {} contains unknown token '{}' not found in tokens.txt",
                        idx + 1,
                        tok
                    );
                }
            }
        }

        if phoneme_count == 0 {
            bail!("line {} has no pinyin tokens before '@'", idx + 1);
        }
    }

    if active_lines == 0 {
        bail!("keywords content must contain at least one wake-word entry");
    }

    Ok(active_lines)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp = path.with_extension("txt.tmp");
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

fn api_error(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(serde_json::json!({ "error": msg.into() }))).into_response()
}

#[cfg(target_os = "linux")]
fn read_process_rss_kb() -> Option<u64> {
    let raw = fs::read_to_string("/proc/self/statm").ok()?;
    let rss_pages: u64 = raw.split_whitespace().nth(1)?.parse().ok()?;
    Some(rss_pages * 4)
}

#[cfg(not(target_os = "linux"))]
fn read_process_rss_kb() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;

    use axum::body::Body;
    use axum::http::Method;
    use tokio::sync::mpsc;
    use tower::ServiceExt;

    use crate::audio::history::ChannelAudioHistory;
    use crate::config::Config;
    use crate::music::{MemoryMusicStore, MusicManager};
    use crate::reminder::MemoryReminderStore;
    use crate::state::RuntimeSwitches;
    use crate::voice::{ClonedVoice, MemoryVoiceStore, RollingSpeechBank, VoiceManager};

    async fn test_app_state(kw_path: std::path::PathBuf) -> AppState {
        let mut cfg = Config::for_tests();
        cfg.kws_keywords_path = kw_path;
        let (ctrl_tx, _ctrl_rx) = mpsc::channel(8);
        let reminders = Arc::new(MemoryReminderStore::default());
        let switches = Arc::new(RuntimeSwitches::from_config(&cfg));
        let voice_manager = Arc::new(
            VoiceManager::from_config(
                &cfg,
                Arc::new(MemoryVoiceStore::default()),
                Arc::new(RollingSpeechBank::default()),
                Arc::clone(&switches),
            )
            .unwrap(),
        );
        let music_manager = Arc::new(
            MusicManager::new(&cfg, Arc::new(MemoryMusicStore::default()), ctrl_tx.clone())
                .await
                .unwrap(),
        );
        AppState::new(
            &cfg,
            "test-uid".to_string(),
            8,
            switches,
            Arc::new(AtomicUsize::new(0)),
            reminders,
            voice_manager,
            music_manager,
            Arc::new(ChannelAudioHistory::new(cfg.channel_history_secs)),
            true,
            true,
            ctrl_tx,
        )
    }

    #[tokio::test]
    async fn enforces_bearer_auth_and_handles_crud_routes() {
        let kw_path = std::env::temp_dir().join(format!(
            "ts_voice_web_test_{}/keywords.txt",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(kw_path.parent().unwrap());

        let app_state = test_app_state(kw_path.clone()).await;
        let speech = vec![5_000_i16; 16_000];
        app_state
            .channel_history
            .push_pcm(1, Some("Tester"), &speech, Instant::now());
        let router = build_router(app_state.clone(), Some("secret-token".to_string()));

        // Missing token -> 401
        let unauth_resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unauth_resp.status(), StatusCode::UNAUTHORIZED);

        // Authorized status -> 200
        let ok_resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/status")
                    .header(header::AUTHORIZATION, "Bearer secret-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ok_resp.status(), StatusCode::OK);
        let ok_bytes = axum::body::to_bytes(ok_resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let ok_json: serde_json::Value = serde_json::from_slice(&ok_bytes).unwrap();
        assert_eq!(ok_json["channel_history"]["max_secs"], 60);
        assert!(ok_json["channel_history"]["buffered_speech_secs"]
            .as_f64()
            .is_some_and(|v| v > 0.0));

        // Toggle switch -> 200 (turning channel_history_enabled off also clears buffer)
        let sw_resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/switches")
                    .header(header::AUTHORIZATION, "Bearer secret-token")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"wake_kws_enabled":false,"channel_history_enabled":false}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(sw_resp.status(), StatusCode::OK);
        assert!(app_state
            .channel_history
            .export_recent(None, None, Instant::now())
            .is_none());

        // Create reminder -> 201
        let create_resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/reminders")
                    .header(header::AUTHORIZATION, "Bearer secret-token")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"content":"测试提醒","delay_seconds":120}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(create_resp.status(), StatusCode::CREATED);

        // Delete reminder -> 200
        let del_resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::DELETE)
                    .uri("/api/reminders/1")
                    .header(header::AUTHORIZATION, "Bearer secret-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(del_resp.status(), StatusCode::OK);

        // Save keywords -> 200
        let kw_resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::PUT)
                    .uri("/api/keywords")
                    .header(header::AUTHORIZATION, "Bearer secret-token")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"content":"n ǐ h ǎo x iǎo x īng @你好小星\n"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(kw_resp.status(), StatusCode::OK);
        assert!(kw_path.exists());

        // Clear context -> 200
        let clear_resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/context/clear")
                    .header(header::AUTHORIZATION, "Bearer secret-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(clear_resp.status(), StatusCode::OK);

        // Voices list -> 200
        let voices_resp = router
            .oneshot(
                Request::builder()
                    .uri("/api/voices")
                    .header(header::AUTHORIZATION, "Bearer secret-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(voices_resp.status(), StatusCode::OK);

        let _ = fs::remove_dir_all(kw_path.parent().unwrap());
    }

    #[tokio::test]
    async fn voice_endpoints_manage_active_and_delete() {
        let kw_path = std::env::temp_dir().join(format!(
            "ts_voice_web_voices_{}/keywords.txt",
            std::process::id()
        ));
        let app_state = test_app_state(kw_path).await;
        app_state
            .voice_manager
            .store
            .upsert(ClonedVoice {
                alias: "老王".to_string(),
                voice_id: "cosyvoice-v3-flash-v1-test".to_string(),
                target_model: "cosyvoice-v3-flash".to_string(),
                source_nickname: "LaoWang".to_string(),
                created_by: "Tester".to_string(),
                created_at_unix: 1_700_000_000,
                created_at_cst: "2023-11-15 06:13:20".to_string(),
            })
            .await
            .unwrap();

        let router = build_router(app_state, None);

        let act_resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/voices/active")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"alias":"老王"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(act_resp.status(), StatusCode::OK);

        let del_resp = router
            .oneshot(
                Request::builder()
                    .method(Method::DELETE)
                    .uri("/api/voices/%E8%80%81%E7%8E%8B")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(del_resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn nickname_endpoint_validates_and_forwards() {
        let mut cfg = Config::for_tests();
        cfg.kws_keywords_path = std::env::temp_dir().join(format!(
            "ts_voice_web_nick_{}/keywords.txt",
            std::process::id()
        ));
        let (ctrl_tx, mut ctrl_rx) = mpsc::channel(8);
        let reminders = Arc::new(MemoryReminderStore::default());
        let switches = Arc::new(RuntimeSwitches::from_config(&cfg));
        let voice_manager = Arc::new(
            VoiceManager::from_config(
                &cfg,
                Arc::new(MemoryVoiceStore::default()),
                Arc::new(RollingSpeechBank::default()),
                Arc::clone(&switches),
            )
            .unwrap(),
        );
        let music_manager = Arc::new(
            MusicManager::new(&cfg, Arc::new(MemoryMusicStore::default()), ctrl_tx.clone())
                .await
                .unwrap(),
        );
        let default_nick = cfg.nickname.clone();
        let app_state = AppState::new(
            &cfg,
            "test-uid".to_string(),
            8,
            switches,
            Arc::new(AtomicUsize::new(0)),
            reminders,
            voice_manager,
            music_manager,
            Arc::new(ChannelAudioHistory::new(cfg.channel_history_secs)),
            true,
            true,
            ctrl_tx,
        );
        let router = build_router(app_state.clone(), None);

        // 1. Validation rejects <3 chars and control chars -> 400
        let short_resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/nickname")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"nickname":"ab"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(short_resp.status(), StatusCode::BAD_REQUEST);

        let ctrl_char_resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/nickname")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"nickname":"bad\nname"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ctrl_char_resp.status(), StatusCode::BAD_REQUEST);

        // 2. Disconnected state -> 503
        let disconn_resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/nickname")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"nickname":"新小爱"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(disconn_resp.status(), StatusCode::SERVICE_UNAVAILABLE);

        // 3. Connected + coordinator acks Ok -> 200
        app_state.set_connected(true, "TestSrv".into(), "Main".into(), Vec::new());
        let coord = tokio::spawn(async move {
            if let Some(ControlCommand::SetNickname { nickname, reply }) = ctrl_rx.recv().await {
                assert_eq!(nickname, "新小爱");
                let _ = reply.send(Ok(nickname));
            }
            if let Some(ControlCommand::SetNickname { nickname, reply }) = ctrl_rx.recv().await {
                assert_eq!(nickname, default_nick);
                let _ = reply.send(Err("duplicate nickname".to_string()));
            }
        });

        let ok_resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/nickname")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"nickname":"新小爱"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ok_resp.status(), StatusCode::OK);

        // 4. Reset + coordinator returns error -> 409
        let conflict_resp = router
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/nickname")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"nickname":"reset"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(conflict_resp.status(), StatusCode::CONFLICT);

        coord.await.unwrap();
    }

    #[tokio::test]
    async fn identity_endpoint_generates_imports_and_validates() {
        let mut cfg = Config::for_tests();
        cfg.kws_keywords_path = std::env::temp_dir().join(format!(
            "ts_voice_web_ident_{}/keywords.txt",
            std::process::id()
        ));
        let (ctrl_tx, mut ctrl_rx) = mpsc::channel(8);
        let reminders = Arc::new(MemoryReminderStore::default());
        let switches = Arc::new(RuntimeSwitches::from_config(&cfg));
        let voice_manager = Arc::new(
            VoiceManager::from_config(
                &cfg,
                Arc::new(MemoryVoiceStore::default()),
                Arc::new(RollingSpeechBank::default()),
                Arc::clone(&switches),
            )
            .unwrap(),
        );
        let music_manager = Arc::new(
            MusicManager::new(&cfg, Arc::new(MemoryMusicStore::default()), ctrl_tx.clone())
                .await
                .unwrap(),
        );
        let app_state = AppState::new(
            &cfg,
            "initial-uid".to_string(),
            8,
            switches,
            Arc::new(AtomicUsize::new(0)),
            reminders,
            voice_manager,
            music_manager,
            Arc::new(ChannelAudioHistory::new(cfg.channel_history_secs)),
            true,
            true,
            ctrl_tx,
        );
        let router = build_router(app_state, None);

        // 1. Out-of-range security level -> 400
        let bad_level = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/identity")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"mode":"generate","security_level":99}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_level.status(), StatusCode::BAD_REQUEST);

        // 2. Empty import key -> 400
        let empty_import = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/identity")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"mode":"import","key":"   "}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(empty_import.status(), StatusCode::BAD_REQUEST);

        // 3. Malformed import key -> 400 without echoing input secret
        let bad_import = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/identity")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"mode":"import","key":"SECRET_INVALID_TOKEN"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_import.status(), StatusCode::BAD_REQUEST);
        let bad_body = axum::body::to_bytes(bad_import.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(!String::from_utf8_lossy(&bad_body).contains("SECRET_INVALID_TOKEN"));

        // Mock coordinator responding to generate + import
        let coord = tokio::spawn(async move {
            for _ in 0..2 {
                if let Some(ControlCommand::UpdateIdentity { identity, reply }) =
                    ctrl_rx.recv().await
                {
                    let uid = identity.uid();
                    let security_level = identity.level();
                    let _ = reply.send(Ok(crate::state::IdentityUpdated {
                        uid,
                        security_level,
                    }));
                }
            }
        });

        // 4. Generate -> 200 with public UID only
        let gen_resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/identity")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"mode":"generate"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(gen_resp.status(), StatusCode::OK);
        let gen_bytes = axum::body::to_bytes(gen_resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let gen_json: serde_json::Value = serde_json::from_slice(&gen_bytes).unwrap();
        assert_eq!(gen_json["ok"], true);
        assert_eq!(gen_json["reconnecting"], true);
        assert!(gen_json["uid"].as_str().is_some_and(|s| !s.is_empty()));
        assert!(gen_json.get("key").is_none());

        // 5. Import TS3 .ini snippet -> 200 with expected UID and level 21, no private key returned
        const KNOWN_TS_KEY: &str = "2792354VMG8DAgeAAgEgAiEA6rtKxDn/o/Bo50rNtAE5Ph3h2RKLHQ0gbFkvm2yA79kCIQCrfzAZts/vHP+3MOetKLjNnpZXt4c6U3UB4gWLKR4H9AIgYTyJofmztcTBjq3KZcDdxu+G4RPVwE5vg8VaN2jbQao=";
        let ini_payload = serde_json::json!({
            "mode": "import",
            "key": format!("[Identity]\nid=default\nidentity=\"{KNOWN_TS_KEY}\"\n")
        });
        let imp_resp = router
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/identity")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(ini_payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(imp_resp.status(), StatusCode::OK);
        let imp_bytes = axum::body::to_bytes(imp_resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let imp_text = String::from_utf8_lossy(&imp_bytes);
        assert!(!imp_text.contains(KNOWN_TS_KEY));
        let imp_json: serde_json::Value = serde_json::from_slice(&imp_bytes).unwrap();
        assert_eq!(imp_json["ok"], true);
        assert_eq!(imp_json["uid"], "test/9PZ9vww/Bpf5vJxtJhpz80=");
        assert_eq!(imp_json["security_level"], 21);
        assert!(imp_json.get("key").is_none());

        coord.await.unwrap();
    }

    #[tokio::test]
    async fn volume_endpoint_validates_updates_and_resets() {
        let kw_path = std::env::temp_dir().join(format!(
            "ts_voice_web_vol_{}/keywords.txt",
            std::process::id()
        ));
        let app_state = test_app_state(kw_path).await;
        let router = build_router(app_state.clone(), None);

        // Out-of-range volume -> 400
        let bad = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/volume")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"volume":120}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad.status(), StatusCode::BAD_REQUEST);

        // Missing parameters -> 400
        let empty = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/volume")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(empty.status(), StatusCode::BAD_REQUEST);

        // Set explicit volume -> 200
        let set_resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/volume")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"volume":75}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(set_resp.status(), StatusCode::OK);
        assert_eq!(app_state.volume(), 75);

        // Delta adjust -> 200 (clamped)
        let delta_resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/volume")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"delta":40}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(delta_resp.status(), StatusCode::OK);
        assert_eq!(app_state.volume(), 100);

        // Reset -> restores default_volume
        let reset_resp = router
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/volume")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"reset":true}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(reset_resp.status(), StatusCode::OK);
        assert_eq!(app_state.volume(), app_state.default_volume);
    }

    #[tokio::test]
    async fn music_endpoints_manage_ups_settings_play_and_control() {
        let mut cfg = Config::for_tests();
        cfg.kws_keywords_path = std::env::temp_dir().join(format!(
            "ts_voice_web_music_{}/keywords.txt",
            std::process::id()
        ));
        let (ctrl_tx, mut ctrl_rx) = mpsc::channel(16);
        let reminders = Arc::new(MemoryReminderStore::default());
        let switches = Arc::new(RuntimeSwitches::from_config(&cfg));
        let voice_manager = Arc::new(
            VoiceManager::from_config(
                &cfg,
                Arc::new(MemoryVoiceStore::default()),
                Arc::new(RollingSpeechBank::default()),
                Arc::clone(&switches),
            )
            .unwrap(),
        );
        let music_manager = Arc::new(
            MusicManager::new(&cfg, Arc::new(MemoryMusicStore::default()), ctrl_tx.clone())
                .await
                .unwrap(),
        );
        let app_state = AppState::new(
            &cfg,
            "test-uid".to_string(),
            8,
            switches,
            Arc::new(AtomicUsize::new(0)),
            reminders,
            voice_manager,
            music_manager,
            Arc::new(ChannelAudioHistory::new(cfg.channel_history_secs)),
            true,
            true,
            ctrl_tx,
        );
        let router = build_router(app_state, None);

        let coord = tokio::spawn(async move {
            let mut texts = Vec::new();
            let mut refreshed = false;
            while let Some(cmd) = ctrl_rx.recv().await {
                match cmd {
                    ControlCommand::SendChannelText { text, reply } => {
                        texts.push(text);
                        let _ = reply.send(Ok(()));
                    }
                    ControlCommand::RefreshIgnoredAudioClients => {
                        refreshed = true;
                    }
                    _ => {}
                }
            }
            (texts, refreshed)
        });

        // 1. Verify preferred UPs start empty by default, then add and delete a custom UP
        let initial_snap = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/music")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(initial_snap.status(), StatusCode::OK);
        let initial_bytes = axum::body::to_bytes(initial_snap.into_body(), usize::MAX)
            .await
            .unwrap();
        let initial_json: serde_json::Value = serde_json::from_slice(&initial_bytes).unwrap();
        assert_eq!(
            initial_json["preferred_ups"].as_array().map(Vec::len),
            Some(0)
        );

        let add_up = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/music/ups")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"label":"MVTester"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(add_up.status(), StatusCode::CREATED);

        let del_up = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::DELETE)
                    .uri("/api/music/ups/MVTester")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(del_up.status(), StatusCode::OK);

        // 2. Reject invalid BV and control action
        let bad_bv = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/music/play")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"bvid":"bad_bv"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_bv.status(), StatusCode::BAD_REQUEST);

        let bad_ctrl = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/music/control")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"action":"bogus"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_ctrl.status(), StatusCode::BAD_REQUEST);

        // 3. Valid play + enqueue + pause + previous + settings update
        let play_ok = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/music/play")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"bvid":"BV1xx411c7mD"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(play_ok.status(), StatusCode::OK);

        let enqueue_ok = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/music/play")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"bvid":"BV1xx411c7mD","enqueue":true}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(enqueue_ok.status(), StatusCode::OK);

        let ctrl_ok = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/music/control")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"action":"pause"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ctrl_ok.status(), StatusCode::OK);

        let prev_ok = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/music/control")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"action":"previous"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(prev_ok.status(), StatusCode::OK);

        let settings_ok = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/music/settings")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"play_prefix":"!b v","add_prefix":"!b add","pause_cmd":"!pause","resume_cmd":"!play","stop_cmd":"!stop","next_cmd":"!b next","prev_cmd":"!b pre","clear_cmd":"!b clear","bot_nickname":"音响"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(settings_ok.status(), StatusCode::OK);

        let snap_resp = router
            .oneshot(
                Request::builder()
                    .uri("/api/music")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(snap_resp.status(), StatusCode::OK);
        let snap_bytes = axum::body::to_bytes(snap_resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let snap_json: serde_json::Value = serde_json::from_slice(&snap_bytes).unwrap();
        assert_eq!(snap_json["settings"]["bot_nickname"], "音响");
        assert_eq!(snap_json["settings"]["play_prefix"], "!b v");
        assert_eq!(snap_json["settings"]["add_prefix"], "!b add");
        assert_eq!(snap_json["settings"]["next_cmd"], "!b next");
        assert_eq!(snap_json["settings"]["prev_cmd"], "!b pre");
        assert_eq!(snap_json["settings"]["clear_cmd"], "!b clear");
        assert_eq!(snap_json["recent_plays"][0]["bvid"], "BV1xx411c7mD");

        let (texts, refreshed) = coord.await.unwrap();
        assert_eq!(
            texts,
            vec![
                "!b v BV1xx411c7mD".to_string(),
                "!b add BV1xx411c7mD".to_string(),
                "!pause".to_string(),
                "!b pre".to_string(),
            ]
        );
        assert!(refreshed);
    }

    #[test]
    fn validates_keywords_with_score_and_threshold_modifiers() {
        let dir = std::env::temp_dir().join(format!("ts_voice_kw_validate_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let tokens_path = dir.join("tokens.txt");
        fs::write(&tokens_path, "x 1\niǎo 2\nài 3\nt 4\nóng 5\nué 6\n").unwrap();

        let count =
            validate_keywords_content("x iǎo ài t óng x ué :2.2 #0.15 @小爱同学\n", &tokens_path)
                .unwrap();
        assert_eq!(count, 1);

        assert!(validate_keywords_content("x iǎo ài :abc @小爱\n", &tokens_path,).is_err());
        assert!(validate_keywords_content("x iǎo ài #1.5 @小爱\n", &tokens_path,).is_err());
        assert!(validate_keywords_content("x iǎo ài #0.0 @小爱\n", &tokens_path,).is_err());
        assert!(validate_keywords_content("invalidtok :2.0 @坏词\n", &tokens_path,).is_err());
        assert!(validate_keywords_content(":2.0 #0.15 @空词\n", &tokens_path,).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
