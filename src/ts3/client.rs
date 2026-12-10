use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use futures::prelude::*;
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::JoinHandle;
use tokio::time::MissedTickBehavior;
use tsclientlib::messages::c2s::{OutClientUpdatePart, OutSendTextMessagePart};
use tsclientlib::{
    ChannelId, ClientId, Connection, DisconnectOptions, Identity, MessageHandle, OutCommandExt,
    StreamItem, TextMessageTargetMode,
};
use tsproto_packets::packets::{AudioData, OutPacket};

use crate::audio::chime::{build_thinking_chime, build_wake_chime, PreEncodedOpus};
use crate::audio::history::ChannelAudioHistory;
use crate::audio::perception::{PerceptionEvent, PerceptionHandle, WakeTrigger};
use crate::audio::playback::PlaybackHandle;
use crate::audio::wav::pcm16_to_wav_data_uri;
use crate::audio::DECODE_SAMPLE_RATE;
use crate::config::Config;
use crate::health;
use crate::llm::{split_spoken_segments, LlmClient, SpokenSegment, TurnInput, TurnMetadata};
use crate::music::{build_music_store, MusicControlAction, MusicManager, MusicSearchOptions};
use crate::reminder::{build_reminder_store, spawn_reminder_scheduler, Reminder};
use crate::state::{
    validate_ts_nickname, AgentActivity, AppState, ChannelClientInfo, ControlCommand,
    IdentityUpdated, RedactedIdentity, RuntimeSwitches,
};
use crate::ts3::commands::{
    help_text, parse_chat_command, parse_volume_arg, ChatCommand, ChatReplyTarget,
};
use crate::ts3::identity as ts_identity;
use crate::ts3::tracker::{ClientTracker, IncomingTextMessage};
use crate::tts::cosyvoice::CosyVoiceTts;
use crate::tts::{TtsProvider, TtsVoiceOverride};
use crate::voice::{
    build_voice_store, resolve_channel_client, RollingSpeechBank, VoiceManager, VoiceNotification,
};
use crate::web;

const HEALTH_REFRESH_INTERVAL: Duration = Duration::from_secs(5);
const HOUSEKEEPING_INTERVAL: Duration = Duration::from_millis(500);
const DISCONNECT_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);
const MAX_VOICE_SWITCHES_PER_TURN: usize = 16;
const SPEAKER_SWITCH_PAUSE_MS: usize = 180;

struct AiRuntime {
    llm: Option<Arc<LlmClient>>,
    tts: Option<Arc<dyn TtsProvider>>,
    thinking_chime: PreEncodedOpus,
    wake_chime: PreEncodedOpus,
    state: AppState,
}

enum NickChangeReply {
    Chat(ChatReplyTarget),
    Web(oneshot::Sender<std::result::Result<String, String>>),
}

struct PendingNickChange {
    requested: String,
    reply: NickChangeReply,
}

/// Run the resilient TS3 client loop until SIGINT / SIGTERM.
pub async fn run(cfg: Config) -> Result<()> {
    let mut identity =
        ts_identity::load_or_create(&cfg.identity_path, cfg.identity_security_level)?;
    let uid = ts_identity::uid_string(&identity);
    tracing::info!(
        uid = %uid,
        level = identity.level(),
        path = %cfg.identity_path.display(),
        "loaded TS3 identity"
    );

    let wake_chime = build_wake_chime()?;
    let thinking_chime = build_thinking_chime()?;
    let switches = Arc::new(RuntimeSwitches::from_config(&cfg));
    let active_decoders = Arc::new(AtomicUsize::new(0));
    let playback_is_playing = Arc::new(AtomicBool::new(false));
    let rolling_bank = Arc::new(RollingSpeechBank::default());
    let channel_history = Arc::new(ChannelAudioHistory::new(cfg.channel_history_secs));

    let (perception, mut perception_rx) = PerceptionHandle::spawn(
        &cfg,
        Arc::clone(&switches),
        Arc::clone(&active_decoders),
        Arc::clone(&playback_is_playing),
        Arc::clone(&rolling_bank),
        Arc::clone(&channel_history),
    )?;

    let (control_tx, mut control_rx) = mpsc::channel::<ControlCommand>(32);
    let reminders = build_reminder_store(&cfg).await?;
    let voice_store = build_voice_store(&cfg).await?;
    let voice_manager = Arc::new(VoiceManager::from_config(
        &cfg,
        voice_store,
        rolling_bank,
        Arc::clone(&switches),
    )?);
    let music_store = build_music_store(&cfg).await?;
    let music_manager = Arc::new(MusicManager::new(&cfg, music_store, control_tx.clone()).await?);
    let llm = LlmClient::new(
        &cfg,
        Arc::clone(&reminders),
        Arc::clone(&voice_manager),
        Arc::clone(&music_manager),
        Arc::clone(&channel_history),
    )?
    .map(Arc::new);
    let tts: Option<Arc<dyn TtsProvider>> =
        CosyVoiceTts::new(&cfg).map(|p| Arc::new(p) as Arc<dyn TtsProvider>);

    let app_state = AppState::new(
        &cfg,
        uid,
        identity.level(),
        Arc::clone(&switches),
        Arc::clone(&active_decoders),
        Arc::clone(&reminders),
        Arc::clone(&voice_manager),
        Arc::clone(&music_manager),
        channel_history,
        llm.is_some(),
        tts.is_some(),
        control_tx,
    );

    let ai = Arc::new(AiRuntime {
        llm,
        tts,
        thinking_chime,
        wake_chime,
        state: app_state.clone(),
    });

    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
    tokio::spawn(wait_for_shutdown_signal(shutdown_tx));

    let (due_tx, mut due_rx) = mpsc::unbounded_channel::<Reminder>();
    let scheduler_handle = spawn_reminder_scheduler(reminders, due_tx, shutdown_rx.clone());

    let (voice_notify_tx, mut voice_notify_rx) = mpsc::unbounded_channel::<VoiceNotification>();
    let clone_poll_handle =
        spawn_voice_clone_poller(voice_manager, voice_notify_tx, shutdown_rx.clone());

    let web_handle = if cfg.web_enabled {
        Some(
            web::spawn_server(
                &cfg.web_listen,
                app_state.clone(),
                cfg.web_token.clone(),
                shutdown_rx.clone(),
            )
            .await?,
        )
    } else {
        None
    };

    let mut backoff_secs = cfg.reconnect_initial_secs;

    'reconnect: loop {
        if *shutdown_rx.borrow() {
            break;
        }

        let session_start = Instant::now();
        let mut immediate_reconnect = false;
        match run_session(
            &cfg,
            &mut identity,
            &ai,
            &playback_is_playing,
            &perception,
            &mut perception_rx,
            &mut due_rx,
            &mut voice_notify_rx,
            &mut control_rx,
            &mut shutdown_rx,
        )
        .await
        {
            Ok(SessionExit::Shutdown) => break,
            Ok(SessionExit::ReconnectImmediate) => {
                immediate_reconnect = true;
            }
            Ok(SessionExit::Disconnected) => {
                tracing::warn!("TS3 event stream ended, scheduling reconnect");
            }
            Err(err) => {
                tracing::error!(error = %err, "TS3 session terminated with error");
            }
        }

        ai.state
            .set_connected(false, String::new(), String::new(), Vec::new());
        perception.reset_all();
        while perception_rx.try_recv().is_ok() {}
        health::mark_disconnected(&cfg.health_file);

        if immediate_reconnect {
            backoff_secs = cfg.reconnect_initial_secs;
            continue;
        }

        // Reset backoff if the previous connection stayed healthy for at least 30 seconds.
        if session_start.elapsed() >= Duration::from_secs(30) {
            backoff_secs = cfg.reconnect_initial_secs;
        }

        tracing::info!(backoff_secs, "waiting before TS3 reconnect");
        let sleep = tokio::time::sleep(Duration::from_secs(backoff_secs));
        tokio::pin!(sleep);
        let mut skip_backoff_growth = false;

        loop {
            tokio::select! {
                _ = &mut sleep => break,
                res = shutdown_rx.changed() => {
                    if res.is_err() || *shutdown_rx.borrow() {
                        break 'reconnect;
                    }
                }
                ctrl = control_rx.recv() => {
                    match ctrl {
                        Some(ControlCommand::UpdateIdentity { identity: new_id, reply }) => {
                            if apply_identity_update(&cfg, &mut identity, &ai.state, new_id, reply) {
                                backoff_secs = cfg.reconnect_initial_secs;
                                skip_backoff_growth = true;
                                break;
                            }
                        }
                        Some(ControlCommand::SetNickname { reply, .. }) => {
                            let _ = reply.send(Err("TS3 当前未连接，无法实时改名".to_string()));
                        }
                        Some(ControlCommand::SendChannelText { reply, .. }) => {
                            let _ = reply.send(Err("TS3 当前未连接，无法发送频道指令".to_string()));
                        }
                        Some(ControlCommand::ClearContext) => {
                            ai.state
                                .context
                                .lock()
                                .expect("context lock poisoned")
                                .clear();
                            tracing::info!("cleared conversation session context");
                        }
                        Some(_) | None => {}
                    }
                }
            }
        }
        if !skip_backoff_growth {
            backoff_secs = (backoff_secs * 2).min(cfg.reconnect_max_secs);
        }
    }

    if let Some(wh) = web_handle {
        let _ = wh.await;
    }
    let _ = scheduler_handle.await;
    let _ = clone_poll_handle.await;
    perception.shutdown();
    health::mark_disconnected(&cfg.health_file);
    tracing::info!("ts-voice-agent exited cleanly");
    Ok(())
}

enum SessionExit {
    Shutdown,
    Disconnected,
    ReconnectImmediate,
}

fn apply_identity_update(
    cfg: &Config,
    identity: &mut Identity,
    state: &AppState,
    new_identity: RedactedIdentity,
    reply: oneshot::Sender<std::result::Result<IdentityUpdated, String>>,
) -> bool {
    let candidate = new_identity.into_inner();
    if let Err(err) = ts_identity::save(&cfg.identity_path, &candidate) {
        tracing::error!(
            path = %cfg.identity_path.display(),
            error = %err,
            "failed to save updated TS3 identity"
        );
        let _ = reply.send(Err(format!("保存 TS3 身份文件失败：{err}")));
        return false;
    }

    *identity = candidate;
    let uid = ts_identity::uid_string(identity);
    let security_level = identity.level();
    state.set_identity(uid.clone(), security_level);
    tracing::info!(
        uid = %uid,
        level = security_level,
        path = %cfg.identity_path.display(),
        "updated TS3 identity via Web console, scheduling immediate reconnect"
    );
    let _ = reply.send(Ok(IdentityUpdated {
        uid,
        security_level,
    }));
    true
}

async fn disconnect_and_drain(con: &mut Connection) {
    if let Err(err) = con.disconnect(DisconnectOptions::new()) {
        tracing::warn!(error = %err, "failed to send TS3 disconnect packet");
    } else {
        let _ = tokio::time::timeout(
            DISCONNECT_DRAIN_TIMEOUT,
            con.events().for_each(|_| future::ready(())),
        )
        .await;
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_session(
    cfg: &Config,
    identity: &mut Identity,
    ai: &Arc<AiRuntime>,
    playback_is_playing: &Arc<AtomicBool>,
    perception: &PerceptionHandle,
    perception_rx: &mut mpsc::UnboundedReceiver<PerceptionEvent>,
    due_rx: &mut mpsc::UnboundedReceiver<Reminder>,
    voice_notify_rx: &mut mpsc::UnboundedReceiver<VoiceNotification>,
    control_rx: &mut mpsc::Receiver<ControlCommand>,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> Result<SessionExit> {
    let mut opts = Connection::build(cfg.server_address.clone())
        .identity(identity.clone())
        .name(ai.state.nickname())
        .input_muted(false)
        .output_muted(false)
        .input_hardware_enabled(true)
        .output_hardware_enabled(true)
        .log_commands(cfg.log_ts_commands);

    if let Some(pwd) = &cfg.server_password {
        opts = opts.password(pwd.clone());
    }
    if let Some(ch_id) = cfg.channel_id {
        opts = opts.channel_id(ChannelId(ch_id));
    } else if let Some(ch) = &cfg.channel {
        opts = opts.channel(ch.clone());
    }
    if let Some(ch_pwd) = &cfg.channel_password {
        opts = opts.channel_password(ch_pwd.clone());
    }

    tracing::info!(
        address = %cfg.server_address,
        nickname = %ai.state.nickname(),
        uid = %ts_identity::uid_string(identity),
        llm_configured = ai.llm.is_some(),
        tts_configured = ai.tts.is_some(),
        reminder_backend = ai.state.reminders.backend_name(),
        "connecting to TeamSpeak 3 server"
    );

    let mut con = opts.connect()?;

    let (outbound_tx, mut outbound_rx) = mpsc::channel::<OutPacket>(64);
    let playback = Arc::new(PlaybackHandle::spawn(
        outbound_tx,
        Arc::clone(playback_is_playing),
        Arc::clone(&ai.state.volume),
    ));

    let mut tracker = ClientTracker::new();
    let mut housekeeping = tokio::time::interval(HOUSEKEEPING_INTERVAL);
    housekeeping.set_missed_tick_behavior(MissedTickBehavior::Delay);

    let (chat_reply_tx, mut chat_reply_rx) = mpsc::unbounded_channel::<(ChatReplyTarget, String)>();
    let mut pending_nick_changes: HashMap<MessageHandle, PendingNickChange> = HashMap::new();
    let mut is_connected = false;
    let mut last_health_refresh = Instant::now() - HEALTH_REFRESH_INTERVAL;
    let mut last_bank_prune = Instant::now();
    let mut active_turn: Option<JoinHandle<()>> = None;

    let exit_reason = loop {
        enum Action {
            Event(Option<std::result::Result<StreamItem, tsclientlib::Error>>),
            Perception(Option<PerceptionEvent>),
            DueReminder(Option<Reminder>),
            VoiceNotify(Option<VoiceNotification>),
            ChatReply(Option<(ChatReplyTarget, String)>),
            Control(Option<ControlCommand>),
            Outbound(Option<OutPacket>),
            Tick,
            Shutdown,
        }

        let action = tokio::select! {
            ev = async { con.events().next().await } => Action::Event(ev),
            pe = perception_rx.recv() => Action::Perception(pe),
            rem = due_rx.recv() => Action::DueReminder(rem),
            vn = voice_notify_rx.recv() => Action::VoiceNotify(vn),
            cr = chat_reply_rx.recv() => Action::ChatReply(cr),
            ctrl = control_rx.recv() => Action::Control(ctrl),
            pkt = outbound_rx.recv() => Action::Outbound(pkt),
            _ = housekeeping.tick() => Action::Tick,
            res = shutdown_rx.changed() => {
                if res.is_ok() && *shutdown_rx.borrow() {
                    Action::Shutdown
                } else {
                    continue;
                }
            }
        };

        match action {
            Action::Shutdown => {
                tracing::info!("shutdown signal received, disconnecting from TS3");
                abort_active_turn(&mut active_turn);
                playback.stop();
                disconnect_and_drain(&mut con).await;
                break Ok(SessionExit::Shutdown);
            }
            Action::Outbound(Some(pkt)) => {
                if is_connected {
                    if !con.can_send_audio() {
                        tracing::warn!("cannot send audio (bot may be muted or lack talk power)");
                    }
                    if let Err(err) = con.send_audio(pkt) {
                        tracing::warn!(error = %err, "failed to send audio packet to TS3");
                    }
                }
            }
            Action::Outbound(None) => {
                tracing::warn!("playback task channel closed unexpectedly");
                break Ok(SessionExit::Disconnected);
            }
            Action::Perception(Some(pe)) => {
                handle_perception_event(ai, &tracker, &playback, &mut active_turn, pe);
            }
            Action::Perception(None) => {
                tracing::error!("audio perception worker exited unexpectedly");
                break Ok(SessionExit::Disconnected);
            }
            Action::DueReminder(Some(rem)) => {
                let text = format!("提醒时间到：{}。{}", rem.creator, rem.content);
                tracing::info!(id = rem.id, creator = %rem.creator, content = %rem.content, "firing due reminder");
                if is_connected {
                    send_channel_text(
                        &mut con,
                        &format!("⏰ [{}] 提醒：{}", rem.creator, rem.content),
                    );
                }
                abort_active_turn(&mut active_turn);
                active_turn = Some(spawn_speak_task(
                    Arc::clone(ai),
                    Arc::clone(&playback),
                    rem.creator,
                    "reminder",
                    text,
                    None,
                    None,
                ));
            }
            Action::DueReminder(None) => {}
            Action::VoiceNotify(Some(note)) => {
                tracing::info!(
                    alias = %note.alias,
                    voice_id = %note.voice_id,
                    source = %note.source_nickname,
                    created_by = %note.created_by,
                    ok = note.result.is_ok(),
                    "voice clone job finished"
                );
                let target = match note.notify_client_id {
                    Some(cid) => ChatReplyTarget::Private(ClientId(cid)),
                    None => ChatReplyTarget::Channel,
                };
                let text = match &note.result {
                    Ok(()) if note.auto_activate => format!(
                        "✅ 音色「{}」（来自 {}，模型 {}）已复刻完成并设为当前默认音色！",
                        note.alias, note.source_nickname, note.target_model
                    ),
                    Ok(()) => format!(
                        "✅ 音色「{}」（来自 {}，模型 {}）已复刻完成！发送 #use {} 可切换到该音色。",
                        note.alias, note.source_nickname, note.target_model, note.alias
                    ),
                    Err(err) => format!("❌ 音色「{}」复刻失败：{}", note.alias, err),
                };
                if is_connected {
                    send_reply_text(&mut con, target, &text);
                }
            }
            Action::VoiceNotify(None) => {}
            Action::ChatReply(Some((target, text))) => {
                if is_connected {
                    send_reply_text(&mut con, target, &text);
                }
            }
            Action::ChatReply(None) => {}
            Action::Control(Some(ctrl)) => match ctrl {
                ControlCommand::StopPlayback => {
                    abort_active_turn(&mut active_turn);
                    playback.stop();
                    ai.state.set_activity(AgentActivity::Idle);
                }
                ControlCommand::SpeakText {
                    text,
                    send_channel_message,
                    voice,
                } => {
                    if send_channel_message && is_connected {
                        send_channel_text(&mut con, &text);
                    }
                    abort_active_turn(&mut active_turn);
                    active_turn = Some(spawn_speak_task(
                        Arc::clone(ai),
                        Arc::clone(&playback),
                        "控制台".to_string(),
                        "web_speak",
                        text,
                        voice,
                        None,
                    ));
                }
                ControlCommand::AskText { speaker, text } => {
                    abort_active_turn(&mut active_turn);
                    let clients = tracker.own_channel_clients();
                    let members = clients.iter().map(|c| c.nickname.clone()).collect();
                    active_turn = Some(spawn_ai_turn_task(
                        Arc::clone(ai),
                        Arc::clone(&playback),
                        speaker,
                        None,
                        "web_ask".to_string(),
                        members,
                        clients,
                        None,
                        TurnInput::Text(text),
                    ));
                }
                ControlCommand::ClearContext => {
                    ai.state
                        .context
                        .lock()
                        .expect("context lock poisoned")
                        .clear();
                    tracing::info!("cleared conversation session context");
                }
                ControlCommand::SetNickname { nickname, reply } => {
                    request_nickname_change(
                        &mut con,
                        is_connected,
                        ai,
                        &mut pending_nick_changes,
                        &nickname,
                        NickChangeReply::Web(reply),
                    );
                }
                ControlCommand::UpdateIdentity {
                    identity: new_id,
                    reply,
                } => {
                    if apply_identity_update(cfg, identity, &ai.state, new_id, reply) {
                        abort_active_turn(&mut active_turn);
                        playback.stop();
                        disconnect_and_drain(&mut con).await;
                        break Ok(SessionExit::ReconnectImmediate);
                    }
                }
                ControlCommand::SendChannelText { text, reply } => {
                    if is_connected {
                        send_channel_text(&mut con, &text);
                        let _ = reply.send(Ok(()));
                    } else {
                        let _ = reply.send(Err("TS3 当前未连接，无法发送频道指令".to_string()));
                    }
                }
                ControlCommand::RefreshIgnoredAudioClients => {
                    let clients = tracker.own_channel_clients();
                    let ignored_ids =
                        collect_ignored_audio_clients(&ai.state.music_manager, &clients);
                    perception.set_ignored_audio_clients(ignored_ids);
                }
                ControlCommand::CompactContext => {
                    maybe_spawn_compaction(ai, true);
                }
            },
            Action::Control(None) => {}
            Action::Tick => {
                if is_connected && last_health_refresh.elapsed() >= HEALTH_REFRESH_INTERVAL {
                    if let Err(err) = health::mark_connected(&cfg.health_file) {
                        tracing::warn!(error = %err, "failed to refresh health heartbeat");
                    }
                    last_health_refresh = Instant::now();
                }
                if last_bank_prune.elapsed() >= Duration::from_secs(60) {
                    ai.state.voice_manager.bank.prune_idle();
                    last_bank_prune = Instant::now();
                }
            }
            Action::Event(None) => {
                break Ok(SessionExit::Disconnected);
            }
            Action::Event(Some(Err(err))) => {
                break Err(err.into());
            }
            Action::Event(Some(Ok(item))) => match item {
                StreamItem::BookEvents(events) => {
                    let mut parsed_commands = Vec::new();
                    if let Ok(state) = con.get_state() {
                        let first_connect = !is_connected;
                        let updates = tracker.handle_book_events(&events, state, !first_connect);
                        for left_id in updates.left_clients {
                            ai.state.voice_manager.bank.remove_speaker(left_id);
                        }

                        let channel_name = tracker.own_channel_name(state);
                        let clients = tracker.own_channel_clients();
                        if let Some(own) = state.clients.get(&state.own_client) {
                            ai.state.set_nickname(own.name.clone());
                        }
                        let members: Vec<String> =
                            clients.iter().map(|c| c.nickname.clone()).collect();
                        let sync_pairs: Vec<(u16, String)> = clients
                            .iter()
                            .map(|c| (c.client_id, c.nickname.clone()))
                            .collect();
                        ai.state.voice_manager.bank.sync_nicknames(&sync_pairs);
                        ai.state.channel_history.sync_nicknames(&sync_pairs);
                        let ignored_ids =
                            collect_ignored_audio_clients(&ai.state.music_manager, &clients);
                        perception.set_ignored_audio_clients(ignored_ids);

                        if first_connect {
                            is_connected = true;
                            if let Err(err) = health::mark_connected(&cfg.health_file) {
                                tracing::warn!(error = %err, "failed to write initial health heartbeat");
                            }
                            last_health_refresh = Instant::now();

                            let server_name = state.server.name.as_str().to_string();
                            ai.state.set_connected(
                                true,
                                server_name.clone(),
                                channel_name.clone(),
                                members.clone(),
                            );
                            ai.state
                                .update_channel_clients(channel_name.clone(), clients);
                            tracing::info!(
                                server = %server_name,
                                channel = %channel_name,
                                own_client = ?tracker.own_client_id().map(|c| c.0),
                                members = ?members,
                                "event=ts_connected connected to TeamSpeak 3 server"
                            );
                        } else {
                            ai.state.update_channel_clients(channel_name, clients);
                        }

                        let own_id = tracker.own_client_id();
                        for msg in updates.messages {
                            if Some(msg.invoker_id) == own_id {
                                continue;
                            }
                            let Some(reply_target) =
                                ChatReplyTarget::from_message_target(msg.target, msg.invoker_id)
                            else {
                                continue;
                            };
                            if let Some(cmd) = parse_chat_command(&msg.message) {
                                parsed_commands.push((msg, reply_target, cmd));
                            }
                        }
                    }

                    for (msg, reply_target, cmd) in parsed_commands {
                        handle_chat_command(
                            &mut con,
                            is_connected,
                            ai,
                            &tracker,
                            &playback,
                            &mut active_turn,
                            &mut pending_nick_changes,
                            &chat_reply_tx,
                            msg,
                            reply_target,
                            cmd,
                        );
                    }
                }
                StreamItem::IdentityLevelIncreasing(needed) => {
                    tracing::info!(
                        needed_level = needed,
                        "upgrading TS3 identity security level for server"
                    );
                }
                StreamItem::IdentityLevelIncreased => {
                    if let Some(updated) = con.get_options().get_identity() {
                        *identity = updated.clone();
                        ai.state
                            .set_identity(ts_identity::uid_string(identity), identity.level());
                        if let Err(err) = ts_identity::save(&cfg.identity_path, identity) {
                            tracing::warn!(error = %err, "failed to persist upgraded TS3 identity");
                        } else {
                            tracing::info!(
                                level = identity.level(),
                                "persisted upgraded TS3 identity"
                            );
                        }
                    }
                }
                StreamItem::DisconnectedTemporarily(reason) => {
                    is_connected = false;
                    health::mark_disconnected(&cfg.health_file);
                    abort_active_turn(&mut active_turn);
                    playback.stop();
                    perception.reset_all();
                    tracker.clear();
                    fail_pending_nick_changes(
                        &mut pending_nick_changes,
                        "TS3 连接已断开，改名请求未确认",
                    );
                    ai.state
                        .set_connected(false, String::new(), String::new(), Vec::new());
                    tracing::warn!(
                        ?reason,
                        "temporarily disconnected from TS3; waiting for auto-reconnect"
                    );
                }
                StreamItem::AudioChange(audio_event) => {
                    tracing::info!(?audio_event, "TS3 audio state changed");
                }
                StreamItem::Audio(packet) => {
                    let (seq_id, codec, from, is_whisper, payload) = match packet.data().data() {
                        AudioData::S2C {
                            id,
                            codec,
                            from,
                            data,
                        } => (*id, *codec, ClientId(*from), false, *data),
                        AudioData::S2CWhisper {
                            id,
                            codec,
                            from,
                            data,
                        } => (*id, *codec, ClientId(*from), true, *data),
                        _ => continue,
                    };

                    if Some(from) == tracker.own_client_id() {
                        continue;
                    }

                    perception.send_packet(from, seq_id, is_whisper, codec, payload);
                }
                StreamItem::MessageResult(handle, res) => {
                    if let Some(pending) = pending_nick_changes.remove(&handle) {
                        match res {
                            Ok(()) => {
                                ai.state.set_nickname(pending.requested.clone());
                                tracing::info!(nickname = %pending.requested, "updated TS3 bot nickname");
                                match pending.reply {
                                    NickChangeReply::Chat(target) => {
                                        if is_connected {
                                            send_reply_text(
                                                &mut con,
                                                target,
                                                &format!(
                                                    "✅ 昵称已修改为「{}」。",
                                                    pending.requested
                                                ),
                                            );
                                        }
                                    }
                                    NickChangeReply::Web(tx) => {
                                        let _ = tx.send(Ok(pending.requested));
                                    }
                                }
                            }
                            Err(err) => {
                                let msg = format!("改名被 TS3 服务器拒绝：{err}");
                                tracing::warn!(
                                    requested = %pending.requested,
                                    error = %err,
                                    "TS3 server rejected nickname change"
                                );
                                match pending.reply {
                                    NickChangeReply::Chat(target) => {
                                        if is_connected {
                                            send_reply_text(&mut con, target, &format!("❌ {msg}"));
                                        }
                                    }
                                    NickChangeReply::Web(tx) => {
                                        let _ = tx.send(Err(msg));
                                    }
                                }
                            }
                        }
                    }
                }
                StreamItem::MessageEvent(_)
                | StreamItem::FileDownload(_, _)
                | StreamItem::FileUpload(_, _)
                | StreamItem::FiletransferFailed(_, _)
                | StreamItem::NetworkStatsUpdated => {}
            },
        }
    };

    fail_pending_nick_changes(&mut pending_nick_changes, "TS3 会话已结束，改名请求未确认");
    if let Some(handle) = active_turn.take() {
        handle.abort();
        let _ = handle.await;
    }
    playback.stop();
    if let Ok(pb) = Arc::try_unwrap(playback) {
        pb.shutdown().await;
    }
    exit_reason
}

fn abort_active_turn(active_turn: &mut Option<JoinHandle<()>>) {
    if let Some(handle) = active_turn.take() {
        handle.abort();
    }
}

fn collect_ignored_audio_clients(mm: &MusicManager, clients: &[ChannelClientInfo]) -> HashSet<u16> {
    clients
        .iter()
        .filter(|c| mm.matches_music_bot_nickname(&c.nickname))
        .map(|c| c.client_id)
        .collect()
}

fn send_channel_text(con: &mut Connection, message: &str) {
    send_reply_text(con, ChatReplyTarget::Channel, message);
}

fn send_reply_text(con: &mut Connection, target: ChatReplyTarget, message: &str) {
    let (mode, target_client_id) = match target {
        ChatReplyTarget::Channel => (TextMessageTargetMode::Channel, None),
        ChatReplyTarget::Private(client_id) => (TextMessageTargetMode::Client, Some(client_id)),
    };
    let msg = OutSendTextMessagePart {
        target: mode,
        target_client_id,
        message: Cow::Borrowed(message),
    };
    if let Err(err) = msg.send(con) {
        tracing::warn!(error = %err, ?target, "failed to send TS3 text message");
    }
}

fn reply_nick_error(con: &mut Connection, is_connected: bool, reply: NickChangeReply, msg: String) {
    match reply {
        NickChangeReply::Chat(target) => {
            if is_connected {
                send_reply_text(con, target, &format!("❌ {msg}"));
            }
        }
        NickChangeReply::Web(tx) => {
            let _ = tx.send(Err(msg));
        }
    }
}

fn request_nickname_change(
    con: &mut Connection,
    is_connected: bool,
    ai: &Arc<AiRuntime>,
    pending_nick_changes: &mut HashMap<MessageHandle, PendingNickChange>,
    raw_nick: &str,
    reply: NickChangeReply,
) {
    let trimmed = raw_nick.trim();
    let lower = trimmed.to_ascii_lowercase();
    let candidate = if trimmed == "默认" || lower == "reset" || lower == "default" {
        ai.state.default_nickname.as_str()
    } else {
        trimmed
    };

    let validated = match validate_ts_nickname(candidate) {
        Ok(nick) => nick,
        Err(err) => {
            reply_nick_error(con, is_connected, reply, err.to_string());
            return;
        }
    };

    if !is_connected {
        reply_nick_error(
            con,
            is_connected,
            reply,
            "TS3 当前未连接，无法实时改名".to_string(),
        );
        return;
    }

    if validated == ai.state.nickname() {
        match reply {
            NickChangeReply::Chat(target) => {
                send_reply_text(con, target, &format!("当前昵称已经是「{validated}」。"));
            }
            NickChangeReply::Web(tx) => {
                let _ = tx.send(Ok(validated));
            }
        }
        return;
    }

    let update = OutClientUpdatePart {
        name: Some(Cow::Borrowed(&validated)),
        input_muted: None,
        output_muted: None,
        is_away: None,
        away_message: None,
        input_hardware_enabled: None,
        output_hardware_enabled: None,
        is_channel_commander: None,
        avatar_hash: None,
        phonetic_name: None,
        talk_power_request: None,
        talk_power_request_message: None,
        is_recording: None,
        badges: None,
    };

    match update.send_with_result(con) {
        Ok(handle) => {
            pending_nick_changes.insert(
                handle,
                PendingNickChange {
                    requested: validated,
                    reply,
                },
            );
        }
        Err(err) => {
            reply_nick_error(con, is_connected, reply, format!("发送改名请求失败：{err}"));
        }
    }
}

fn fail_pending_nick_changes(
    pending_nick_changes: &mut HashMap<MessageHandle, PendingNickChange>,
    reason: &str,
) {
    for (_, pending) in pending_nick_changes.drain() {
        if let NickChangeReply::Web(tx) = pending.reply {
            let _ = tx.send(Err(reason.to_string()));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_chat_command(
    con: &mut Connection,
    is_connected: bool,
    ai: &Arc<AiRuntime>,
    tracker: &ClientTracker,
    playback: &Arc<PlaybackHandle>,
    active_turn: &mut Option<JoinHandle<()>>,
    pending_nick_changes: &mut HashMap<MessageHandle, PendingNickChange>,
    chat_reply_tx: &mpsc::UnboundedSender<(ChatReplyTarget, String)>,
    msg: IncomingTextMessage,
    reply_target: ChatReplyTarget,
    cmd: ChatCommand,
) {
    let notify_client_id = match reply_target {
        ChatReplyTarget::Channel => None,
        ChatReplyTarget::Private(cid) => Some(cid.0),
    };

    match cmd {
        ChatCommand::Help => {
            send_reply_text(con, reply_target, help_text());
        }
        ChatCommand::StopPlayback => {
            abort_active_turn(active_turn);
            playback.stop();
            ai.state.set_activity(AgentActivity::Idle);
            send_reply_text(con, reply_target, "⏹️ 已停止当前播放。");
        }
        ChatCommand::ClearContext => {
            ai.state
                .context
                .lock()
                .expect("context lock poisoned")
                .clear();
            send_reply_text(con, reply_target, "🧹 已清空当前对话上下文。");
        }
        ChatCommand::ListVoices => {
            let vm = Arc::clone(&ai.state.voice_manager);
            let tx = chat_reply_tx.clone();
            tokio::spawn(async move {
                let text = match vm.list_snapshot().await {
                    Ok(snap) => format_voice_list_reply(&snap),
                    Err(err) => format!("❌ 获取音色列表失败：{err}"),
                };
                let _ = tx.send((reply_target, text));
            });
        }
        ChatCommand::UseVoice { target } => {
            let Some(target) = target
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            else {
                send_reply_text(
                    con,
                    reply_target,
                    "用法：#use <音色名|default>（使用 #voices 查看已有音色）",
                );
                return;
            };
            let vm = Arc::clone(&ai.state.voice_manager);
            let tx = chat_reply_tx.clone();
            tokio::spawn(async move {
                let text = match vm.switch_active(&target).await {
                    Ok(Some(v)) => format!(
                        "🔊 已切换当前回复音色为「{}」（来自 {}，模型 {}）。",
                        v.alias, v.source_nickname, v.target_model
                    ),
                    Ok(None) => format!("🔊 已恢复系统默认音色（{}）。", vm.default_voice),
                    Err(err) => format!("❌ {err}"),
                };
                let _ = tx.send((reply_target, text));
            });
        }
        ChatCommand::DeleteVoice { target } => {
            let Some(target) = target
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            else {
                send_reply_text(con, reply_target, "用法：#delvoice <音色名>");
                return;
            };
            let vm = Arc::clone(&ai.state.voice_manager);
            let tx = chat_reply_tx.clone();
            tokio::spawn(async move {
                let text = match vm.delete_voice(&target).await {
                    Ok(removed) => format!("🗑️ 已删除音色「{}」。", removed.alias),
                    Err(err) => format!("❌ {err}"),
                };
                let _ = tx.send((reply_target, text));
            });
        }
        ChatCommand::SetNickname { nickname } => {
            let Some(raw_nick) = nickname.as_deref().map(str::trim).filter(|s| !s.is_empty())
            else {
                send_reply_text(
                    con,
                    reply_target,
                    "用法：#nick <新昵称>（3~30 字符；#nick reset 恢复默认昵称）",
                );
                return;
            };
            request_nickname_change(
                con,
                is_connected,
                ai,
                pending_nick_changes,
                raw_nick,
                NickChangeReply::Chat(reply_target),
            );
        }
        ChatCommand::SetVolume { arg } => {
            let cur = ai.state.volume();
            let def = ai.state.default_volume;
            let Some(raw) = arg.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
                send_reply_text(
                    con,
                    reply_target,
                    &format!(
                        "🔊 当前音量：{cur} / 100（默认 {def}）。用法：#vol <0~100 | +10 | -10 | up | down | mute | reset>"
                    ),
                );
                return;
            };
            match parse_volume_arg(raw, cur, def) {
                Ok(next) => {
                    let applied = ai.state.set_volume(next);
                    tracing::info!(
                        prev = cur,
                        volume = applied,
                        invoker = %msg.invoker_name,
                        "updated playback volume via chat command"
                    );
                    let reply = if applied == 0 {
                        format!("🔇 音量已设为 0 / 100（静音，原 {cur}）。")
                    } else {
                        format!("🔊 音量已调整为 {applied} / 100（原 {cur}，实时生效）。")
                    };
                    send_reply_text(con, reply_target, &reply);
                }
                Err(err) => {
                    send_reply_text(con, reply_target, &format!("❌ {err}"));
                }
            }
        }
        ChatCommand::Clone { target, alias } => {
            let clients = tracker.own_channel_clients();
            let resolved = match target.as_deref() {
                None => Ok((msg.invoker_id.0, msg.invoker_name.clone())),
                Some(raw) => {
                    let clean = raw.trim().trim_start_matches('@').trim();
                    let lower = clean.to_ascii_lowercase();
                    if clean.is_empty()
                        || clean == "我"
                        || clean == "自己"
                        || lower == "me"
                        || lower == "self"
                    {
                        Ok((msg.invoker_id.0, msg.invoker_name.clone()))
                    } else {
                        resolve_channel_client(&clients, clean)
                            .map(|c| (c.client_id, c.nickname.clone()))
                    }
                }
            };
            let (source_id, source_name) = match resolved {
                Ok(pair) => pair,
                Err(err) => {
                    send_reply_text(con, reply_target, &format!("❌ {err}"));
                    return;
                }
            };
            let vm = Arc::clone(&ai.state.voice_manager);
            let tx = chat_reply_tx.clone();
            let created_by = msg.invoker_name.clone();
            tokio::spawn(async move {
                let text = match vm
                    .start_clone_from_buffer(
                        source_id,
                        Some(&source_name),
                        alias.as_deref(),
                        &created_by,
                        true,
                        notify_client_id,
                    )
                    .await
                {
                    Ok(res) => format!(
                        "🎙️ 已截取「{}」最近 {:.1} 秒语音提交 {} 复刻（音色名：{}），部署完成后会自动切换并通知。",
                        res.source_nickname, res.duration_secs, vm.clone_model, res.alias
                    ),
                    Err(err) => format!("❌ 复刻失败：{err}"),
                };
                let _ = tx.send((reply_target, text));
            });
        }
        ChatCommand::Say { voice, text } => {
            let clean_text = text.trim().to_string();
            if clean_text.is_empty() {
                send_reply_text(
                    con,
                    reply_target,
                    "用法：#say <文本> 或 #say @音色名 <文本>",
                );
                return;
            }
            abort_active_turn(active_turn);
            *active_turn = Some(spawn_speak_task(
                Arc::clone(ai),
                Arc::clone(playback),
                msg.invoker_name,
                "chat_say",
                clean_text,
                voice,
                Some((reply_target, chat_reply_tx.clone())),
            ));
        }
        ChatCommand::SayAs { voice, text } => {
            let (Some(voice_name), Some(clean_text)) = (
                voice
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                text.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()),
            ) else {
                send_reply_text(con, reply_target, "用法：#sayas <音色名> <文本>");
                return;
            };
            abort_active_turn(active_turn);
            *active_turn = Some(spawn_speak_task(
                Arc::clone(ai),
                Arc::clone(playback),
                msg.invoker_name,
                "chat_say",
                clean_text,
                Some(voice_name),
                Some((reply_target, chat_reply_tx.clone())),
            ));
        }
        ChatCommand::Theater { prompt } => {
            let clients = tracker.own_channel_clients();
            let members: Vec<String> = clients.iter().map(|c| c.nickname.clone()).collect();
            let text = match prompt
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                Some(topic) => format!(
                    "请用当前可用音色（在每句前加 <voice:音色名> 自由切换，必要时可穿插 <voice:default> 原声）表演一段简短有趣的 4 到 8 句对口相声或频道小剧场，主题要求：{topic}"
                ),
                None => "请用当前可用音色（在每句前加 <voice:音色名> 自由切换，必要时可穿插 <voice:default> 原声）即兴表演一段简短搞笑的 4 到 6 句频道对口相声或小剧场。".to_string(),
            };
            abort_active_turn(active_turn);
            *active_turn = Some(spawn_ai_turn_task(
                Arc::clone(ai),
                Arc::clone(playback),
                msg.invoker_name,
                Some(msg.invoker_id.0),
                "chat_theater".to_string(),
                members,
                clients,
                None,
                TurnInput::Text(text),
            ));
        }
        ChatCommand::PlaySong { query, enqueue } => {
            if !ai.state.switches.music_bot_enabled.load(Ordering::Relaxed) {
                send_reply_text(
                    con,
                    reply_target,
                    "ℹ️ 频道 B 站音响联动当前未开启，可在 Web 控制台开启「频道 B 站音响联动」或设置 TS_MUSIC_BOT_ENABLED=true。",
                );
                return;
            }
            let Some(query) = query
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            else {
                send_reply_text(
                    con,
                    reply_target,
                    if enqueue {
                        "用法：#addsong <歌名或歌手>（示例：#addsong 周杰伦 晴天）"
                    } else {
                        "用法：#song <歌名或歌手>（示例：#song 周杰伦 晴天）"
                    },
                );
                return;
            };
            let mm = Arc::clone(&ai.state.music_manager);
            let tx = chat_reply_tx.clone();
            let requester = msg.invoker_name;
            tokio::spawn(async move {
                let text = match mm
                    .search_music(MusicSearchOptions {
                        query: query.clone(),
                        prefer_mv: true,
                        up_name: None,
                        allow_cover_or_live: false,
                        allow_long_mix: false,
                    })
                    .await
                {
                    Ok(cands) => {
                        if let Some(top) = cands.first() {
                            match mm.play_bvid(&top.bvid, &requester, true, enqueue).await {
                                Ok(rec) => format!(
                                    "{}：{}（UP主：{}，时长：{}，{}）",
                                    if enqueue {
                                        "📝 已加入队列"
                                    } else {
                                        "🎵 已点播"
                                    },
                                    rec.title,
                                    rec.author,
                                    rec.duration,
                                    rec.bvid
                                ),
                                Err(err) => format!("❌ 点歌失败：{err}"),
                            }
                        } else {
                            format!("未在 B 站搜到与「{query}」匹配的歌曲视频。")
                        }
                    }
                    Err(err) => format!("❌ 搜索 B 站失败：{err}"),
                };
                let _ = tx.send((reply_target, text));
            });
        }
        ChatCommand::MusicControl { action } => {
            if !ai.state.switches.music_bot_enabled.load(Ordering::Relaxed) {
                send_reply_text(
                    con,
                    reply_target,
                    "ℹ️ 频道 B 站音响联动当前未开启，可在 Web 控制台开启「频道 B 站音响联动」或设置 TS_MUSIC_BOT_ENABLED=true。",
                );
                return;
            }
            let Some(raw) = action
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            else {
                send_reply_text(
                    con,
                    reply_target,
                    "用法：#mctrl <pause|play|next|prev|stop|clear>（或直接用 #暂停音乐 / #继续播放 / #切歌 / #上一首 / #停止音乐）",
                );
                return;
            };
            let Some(parsed) = MusicControlAction::parse_action(&raw) else {
                send_reply_text(
                    con,
                    reply_target,
                    &format!(
                        "❌ 不支持的音响指令「{raw}」，可选：pause / play / next / prev / stop / clear"
                    ),
                );
                return;
            };
            let mm = Arc::clone(&ai.state.music_manager);
            let tx = chat_reply_tx.clone();
            tokio::spawn(async move {
                let text = match mm.control_playback(parsed).await {
                    Ok(sent) => format!("🎶 已向频道音响发送「{}」({sent})。", parsed.label_zh()),
                    Err(err) => format!("❌ 控制音响失败：{err}"),
                };
                let _ = tx.send((reply_target, text));
            });
        }
        ChatCommand::BiliUp { subcommand, target } => {
            if !ai.state.switches.music_bot_enabled.load(Ordering::Relaxed) {
                send_reply_text(
                    con,
                    reply_target,
                    "ℹ️ 频道 B 站音响联动当前未开启，可在 Web 控制台开启「频道 B 站音响联动」或设置 TS_MUSIC_BOT_ENABLED=true。",
                );
                return;
            }
            let sub = subcommand
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("list")
                .to_ascii_lowercase();
            let mm = Arc::clone(&ai.state.music_manager);
            let tx = chat_reply_tx.clone();
            tokio::spawn(async move {
                let text = match sub.as_str() {
                    "list" | "ls" | "查看" => {
                        let ups = mm.preferred_ups();
                        if ups.is_empty() {
                            "⭐ 暂未配置优先 MV UP 主。可用 #biliup add <UP主名或UID> 添加。"
                                .to_string()
                        } else {
                            let names: Vec<String> = ups.into_iter().map(|u| u.label).collect();
                            format!(
                                "⭐ 优先推荐的 MV UP 主（{}）：{}",
                                names.len(),
                                names.join("、")
                            )
                        }
                    }
                    "add" | "添加" | "收藏" => {
                        let Some(label) =
                            target.as_deref().map(str::trim).filter(|s| !s.is_empty())
                        else {
                            let _ = tx.send((
                                reply_target,
                                "用法：#biliup add <UP主昵称或UID>".to_string(),
                            ));
                            return;
                        };
                        match mm.add_preferred_up(label).await {
                            Ok(true) => format!("⭐ 已将「{label}」加入优先 MV UP 主列表。"),
                            Ok(false) => format!("「{label}」已在优先 MV UP 主列表中。"),
                            Err(err) => format!("❌ 添加失败：{err}"),
                        }
                    }
                    "del" | "delete" | "rm" | "remove" | "删除" | "取消" => {
                        let Some(label) =
                            target.as_deref().map(str::trim).filter(|s| !s.is_empty())
                        else {
                            let _ = tx.send((
                                reply_target,
                                "用法：#biliup del <UP主昵称或UID>".to_string(),
                            ));
                            return;
                        };
                        match mm.remove_preferred_up(label).await {
                            Ok(true) => format!("🗑️ 已将「{label}」从优先 MV UP 主列表中移除。"),
                            Ok(false) => format!("优先列表中未找到「{label}」。"),
                            Err(err) => format!("❌ 移除失败：{err}"),
                        }
                    }
                    _ => "用法：#biliup <list | add <UP主名> | del <UP主名>>".to_string(),
                };
                let _ = tx.send((reply_target, text));
            });
        }
        ChatCommand::Unknown(cmd_name) => {
            send_reply_text(
                con,
                reply_target,
                &format!("❓ 未知指令「#{cmd_name}」，发送 #help 查看支持的所有指令。"),
            );
        }
    }
}

fn format_voice_list_reply(snap: &crate::voice::VoiceLibrarySnapshot) -> String {
    let active_desc = snap
        .active_alias
        .as_deref()
        .map(|a| format!("「{a}」"))
        .unwrap_or_else(|| format!("系统原声 ({})", snap.default_voice));

    let mut lines = vec![format!("🎵 当前音色：{active_desc}")];
    if snap.voices.is_empty() {
        lines.push("已保存音色：暂无（让频道里的人说满 3 秒后发 #clone 即可复刻）".to_string());
    } else {
        let items: Vec<String> = snap
            .voices
            .iter()
            .map(|v| {
                if snap.active_alias.as_deref() == Some(v.alias.as_str()) {
                    format!("*{}({})", v.alias, v.source_nickname)
                } else {
                    format!("{}({})", v.alias, v.source_nickname)
                }
            })
            .collect();
        lines.push(format!(
            "已保存音色（{}）：{}",
            items.len(),
            items.join("、")
        ));
    }

    if !snap.pending_clones.is_empty() {
        let pending: Vec<String> = snap
            .pending_clones
            .iter()
            .map(|p| format!("{}[{}s]", p.alias, p.elapsed_secs))
            .collect();
        lines.push(format!("部署中：{}", pending.join("、")));
    }

    if !snap.buffered_speakers.is_empty() {
        let bufs: Vec<String> = snap
            .buffered_speakers
            .iter()
            .map(|b| format!("{}({:.1}s)", b.nickname, b.duration_secs))
            .collect();
        lines.push(format!("可复刻语音缓存：{}", bufs.join("、")));
    }
    lines.join("\n")
}

fn spawn_voice_clone_poller(
    voice_manager: Arc<VoiceManager>,
    notify_tx: mpsc::UnboundedSender<VoiceNotification>,
    mut shutdown_rx: watch::Receiver<bool>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_secs(1));
        ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);

        loop {
            tokio::select! {
                _ = ticker.tick() => {
                    for note in voice_manager.poll_pending_clones().await {
                        if notify_tx.send(note).is_err() {
                            return;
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

fn handle_perception_event(
    ai: &Arc<AiRuntime>,
    tracker: &ClientTracker,
    playback: &Arc<PlaybackHandle>,
    active_turn: &mut Option<JoinHandle<()>>,
    event: PerceptionEvent,
) {
    match event {
        PerceptionEvent::WakeTriggered {
            client_id,
            trigger,
            keyword,
            interrupted_playback,
        } => {
            let nickname = tracker.nickname(client_id);
            tracing::info!(
                client_id = client_id.0,
                nickname = %nickname,
                ?trigger,
                keyword = ?keyword,
                barge_in = interrupted_playback,
                "event=wake_triggered voice assistant activated"
            );

            abort_active_turn(active_turn);
            ai.state.set_activity(AgentActivity::Listening);

            let should_chime = match trigger {
                WakeTrigger::Keyword => ai.state.switches.chime_on_wake.load(Ordering::Relaxed),
                WakeTrigger::Whisper => ai.state.switches.chime_on_whisper.load(Ordering::Relaxed),
            };

            if should_chime {
                playback.play_chime(&ai.wake_chime, "wake_chime");
            } else if interrupted_playback {
                playback.stop();
            }
        }
        PerceptionEvent::UtteranceCaptured {
            client_id,
            trigger,
            keyword,
            pcm_16k,
            duration_ms,
            started_at,
        } => {
            let nickname = tracker.nickname(client_id);
            tracing::info!(
                client_id = client_id.0,
                nickname = %nickname,
                ?trigger,
                keyword = ?keyword,
                samples_16k = pcm_16k.len(),
                duration_ms,
                "event=utterance_captured VAD utterance ready"
            );

            if ai.state.switches.echo_mode.load(Ordering::Relaxed) {
                ai.state.set_activity(AgentActivity::Speaking);
                playback.play_pcm_16k(pcm_16k, "echo");
                ai.state.set_activity(AgentActivity::Idle);
                return;
            }

            let data_uri = pcm16_to_wav_data_uri(&pcm_16k, DECODE_SAMPLE_RATE as u32);
            let clients = tracker.own_channel_clients();
            let members = clients.iter().map(|c| c.nickname.clone()).collect();
            let trigger_name = match trigger {
                WakeTrigger::Keyword => "kws",
                WakeTrigger::Whisper => "whisper",
            };

            abort_active_turn(active_turn);
            *active_turn = Some(spawn_ai_turn_task(
                Arc::clone(ai),
                Arc::clone(playback),
                nickname,
                Some(client_id.0),
                trigger_name.to_string(),
                members,
                clients,
                (trigger == WakeTrigger::Keyword).then_some(started_at),
                TurnInput::AudioWavDataUri(data_uri),
            ));
        }
        PerceptionEvent::RecordingCancelled { client_id, reason } => {
            let nickname = tracker.nickname(client_id);
            ai.state.set_activity(AgentActivity::Idle);
            tracing::info!(
                client_id = client_id.0,
                nickname = %nickname,
                reason,
                "recording cancelled"
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_ai_turn_task(
    ai: Arc<AiRuntime>,
    playback: Arc<PlaybackHandle>,
    speaker: String,
    speaker_id: Option<u16>,
    trigger: String,
    channel_members: Vec<String>,
    channel_clients: Vec<ChannelClientInfo>,
    history_cutoff_at: Option<Instant>,
    input: TurnInput,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let Some(llm) = &ai.llm else {
            tracing::warn!("LLM turn requested but DASHSCOPE_API_KEY is unset");
            ai.state.push_turn(
                speaker,
                &trigger,
                "(未配置 DASHSCOPE_API_KEY)".to_string(),
                String::new(),
                Vec::new(),
                Some("DASHSCOPE_API_KEY is unset".to_string()),
            );
            ai.state.set_activity(AgentActivity::Idle);
            return;
        };

        ai.state.set_activity(AgentActivity::Thinking);

        let session = ai
            .state
            .context
            .lock()
            .expect("context lock poisoned")
            .prepare_turn(Instant::now());
        let meta = TurnMetadata {
            speaker: speaker.clone(),
            speaker_id,
            channel_members,
            channel_clients,
            enable_search: ai.state.switches.llm_enable_search.load(Ordering::Relaxed),
            channel_history_enabled: ai
                .state
                .switches
                .channel_history_enabled
                .load(Ordering::Relaxed),
            music_bot_enabled: ai.state.switches.music_bot_enabled.load(Ordering::Relaxed),
            history_cutoff_at,
            bot_nickname: ai.state.nickname(),
        };

        let input_summary = match &input {
            TurnInput::Text(t) => t.clone(),
            TurnInput::AudioWavDataUri(_) => "语音输入".to_string(),
        };

        let (sentence_tx, mut sentence_rx) = mpsc::unbounded_channel::<SpokenSegment>();
        let tts_started = Arc::new(AtomicBool::new(false));
        let tts_started_tool = Arc::clone(&tts_started);
        let pb_tool = Arc::clone(&playback);
        let thinking_chime = ai.thinking_chime.clone();

        let llm_fut = llm.run_turn(input, meta, session, sentence_tx, move || {
            if !tts_started_tool.load(Ordering::SeqCst) {
                pb_tool.play_chime(&thinking_chime, "thinking_chime");
            }
        });

        let tts_opt = ai.tts.as_ref().map(Arc::clone);
        let pb_tts = Arc::clone(&playback);
        let state_tts = ai.state.clone();
        let tts_fut = async move {
            let Some(tts) = tts_opt else {
                while sentence_rx.recv().await.is_some() {}
                return Ok::<(), anyhow::Error>(());
            };

            let Some(first_seg) = sentence_rx.recv().await else {
                return Ok(());
            };
            tts_started.store(true, Ordering::SeqCst);

            let base_override = state_tts
                .voice_manager
                .resolve_tts_override(None)
                .await
                .unwrap_or(None);

            let Some(pcm_tx) = pb_tts.start_pcm_stream(tts.sample_rate(), "cosyvoice_reply") else {
                return Ok(());
            };
            state_tts.set_activity(AgentActivity::Speaking);

            synthesize_segments_to_playback(
                &tts,
                &state_tts.voice_manager,
                pcm_tx,
                first_seg,
                &mut sentence_rx,
                base_override,
            )
            .await
        };

        let (llm_res, tts_res) = tokio::join!(llm_fut, tts_fut);

        match llm_res {
            Ok(outcome) => {
                tracing::info!(
                    speaker = %speaker,
                    tools = ?outcome.tools_used,
                    response_id = ?outcome.response_id,
                    input_tokens = outcome.input_tokens,
                    cleared = outcome.cleared_context,
                    reply = %outcome.spoken_reply,
                    "completed AI turn"
                );
                ai.state
                    .context
                    .lock()
                    .expect("context lock poisoned")
                    .record_turn(
                        outcome.response_id.clone(),
                        outcome.input_tokens,
                        outcome.cleared_context,
                    );
                if !outcome.cleared_context {
                    maybe_spawn_compaction(&ai, false);
                }
                let err_str = tts_res.err().map(|e| e.to_string());
                if let Some(ref e) = err_str {
                    tracing::warn!(error = %e, "TTS synthesis failed for AI reply");
                }
                ai.state.push_turn(
                    speaker,
                    &trigger,
                    outcome.user_memo,
                    outcome.spoken_reply,
                    outcome.tools_used,
                    err_str,
                );
            }
            Err(err) => {
                tracing::error!(error = %err, "LLM turn failed");
                ai.state.push_turn(
                    speaker,
                    &trigger,
                    input_summary,
                    String::new(),
                    Vec::new(),
                    Some(err.to_string()),
                );
            }
        }

        ai.state.set_activity(AgentActivity::Idle);
    })
}

fn maybe_spawn_compaction(ai: &Arc<AiRuntime>, force: bool) {
    let Some(llm) = ai.llm.as_ref().map(Arc::clone) else {
        return;
    };
    let Some((resp_id, existing_summary)) = ai
        .state
        .context
        .lock()
        .expect("context lock poisoned")
        .try_begin_compaction(force)
    else {
        return;
    };

    let state = ai.state.clone();
    tokio::spawn(async move {
        tracing::info!(response_id = %resp_id, force, "starting background session compaction");
        match llm
            .compact_session(&resp_id, existing_summary.as_deref())
            .await
        {
            Ok(summary) => {
                let chars = summary.chars().count();
                let committed = state
                    .context
                    .lock()
                    .expect("context lock poisoned")
                    .finish_compaction(&resp_id, summary);
                tracing::info!(
                    response_id = %resp_id,
                    summary_chars = chars,
                    committed,
                    "completed background session compaction"
                );
            }
            Err(err) => {
                state
                    .context
                    .lock()
                    .expect("context lock poisoned")
                    .abort_compaction();
                tracing::warn!(error = %err, response_id = %resp_id, "background session compaction failed");
            }
        }
    });
}

fn spawn_speak_task(
    ai: Arc<AiRuntime>,
    playback: Arc<PlaybackHandle>,
    speaker: String,
    trigger: &'static str,
    text: String,
    voice_query: Option<String>,
    chat_feedback: Option<(
        ChatReplyTarget,
        mpsc::UnboundedSender<(ChatReplyTarget, String)>,
    )>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let Some(tts) = &ai.tts else {
            playback.play_chime(&ai.wake_chime, "fallback_chime");
            ai.state.push_turn(
                speaker,
                trigger,
                text.clone(),
                text,
                Vec::new(),
                Some("TTS unavailable (DASHSCOPE_API_KEY unset)".to_string()),
            );
            return;
        };

        let voice_override = if let Some(ref query) = voice_query {
            let clean = query.trim();
            if crate::voice::is_reserved_default_name(clean) {
                None
            } else {
                match ai.state.voice_manager.resolve_voice(clean).await {
                    Ok(Some(v)) => Some(TtsVoiceOverride {
                        model: Some(v.target_model),
                        voice: Some(v.voice_id),
                    }),
                    Ok(None) => {
                        let msg = format!("未找到已复刻的音色「{clean}」");
                        if let Some((target, tx)) = chat_feedback {
                            let _ = tx.send((target, format!("❌ {msg}")));
                        }
                        ai.state.push_turn(
                            speaker,
                            trigger,
                            text.clone(),
                            String::new(),
                            Vec::new(),
                            Some(msg),
                        );
                        ai.state.set_activity(AgentActivity::Idle);
                        return;
                    }
                    Err(err) => {
                        let msg = err.to_string();
                        if let Some((target, tx)) = chat_feedback {
                            let _ = tx.send((target, format!("❌ {msg}")));
                        }
                        ai.state.push_turn(
                            speaker,
                            trigger,
                            text.clone(),
                            String::new(),
                            Vec::new(),
                            Some(msg),
                        );
                        ai.state.set_activity(AgentActivity::Idle);
                        return;
                    }
                }
            }
        } else {
            ai.state
                .voice_manager
                .resolve_tts_override(None)
                .await
                .unwrap_or(None)
        };

        ai.state.set_activity(AgentActivity::Speaking);
        let Some(pcm_tx) = playback.start_pcm_stream(tts.sample_rate(), trigger) else {
            ai.state.set_activity(AgentActivity::Idle);
            return;
        };

        let has_inline_tags =
            voice_query.is_none() && (text.contains("<voice:") || text.contains("<voice："));
        let (display_text, res) = if has_inline_tags {
            let (segments, formatted) = split_spoken_segments(&text);
            let mut seg_iter = segments.into_iter();
            let res = if let Some(first_seg) = seg_iter.next() {
                let (seg_tx, mut seg_rx) = mpsc::unbounded_channel::<SpokenSegment>();
                for seg in seg_iter {
                    let _ = seg_tx.send(seg);
                }
                drop(seg_tx);
                synthesize_segments_to_playback(
                    tts,
                    &ai.state.voice_manager,
                    pcm_tx,
                    first_seg,
                    &mut seg_rx,
                    voice_override,
                )
                .await
            } else {
                Ok(())
            };
            (
                if formatted.is_empty() {
                    text.clone()
                } else {
                    formatted
                },
                res,
            )
        } else {
            let res = tts
                .synthesize_text_with_voice(&text, pcm_tx, voice_override)
                .await;
            (text.clone(), res)
        };
        let err_str = res.err().map(|e| {
            tracing::warn!(error = %e, trigger, "TTS speak failed");
            e.to_string()
        });
        ai.state
            .push_turn(speaker, trigger, text, display_text, Vec::new(), err_str);
        ai.state.set_activity(AgentActivity::Idle);
    })
}

async fn resolve_segment_voice(
    vm: &VoiceManager,
    inline_voice: Option<&str>,
    base_override: &Option<TtsVoiceOverride>,
) -> Option<TtsVoiceOverride> {
    let Some(raw) = inline_voice.map(str::trim).filter(|s| !s.is_empty()) else {
        return base_override.clone();
    };
    if crate::voice::is_reserved_default_name(raw) {
        return None;
    }
    match vm.resolve_voice(raw).await {
        Ok(Some(v)) => Some(TtsVoiceOverride {
            model: Some(v.target_model),
            voice: Some(v.voice_id),
        }),
        Ok(None) => {
            tracing::warn!(inline_voice = %raw, "inline voice alias not found; falling back to active voice");
            base_override.clone()
        }
        Err(err) => {
            tracing::warn!(inline_voice = %raw, error = %err, "failed to resolve inline voice; falling back");
            base_override.clone()
        }
    }
}

async fn synthesize_segments_to_playback(
    tts: &Arc<dyn TtsProvider>,
    vm: &Arc<VoiceManager>,
    pcm_tx: mpsc::Sender<Vec<i16>>,
    first_seg: SpokenSegment,
    sentence_rx: &mut mpsc::UnboundedReceiver<SpokenSegment>,
    base_override: Option<TtsVoiceOverride>,
) -> Result<()> {
    let pause_samples = (tts.sample_rate() as usize * SPEAKER_SWITCH_PAUSE_MS) / 1000;
    let mut current_voice =
        resolve_segment_voice(vm, first_seg.voice.as_deref(), &base_override).await;
    let mut pending_seg = Some(first_seg);
    let mut switches = 0usize;

    while let Some(seg) = pending_seg.take() {
        let (batch_tx, batch_rx) = mpsc::unbounded_channel::<String>();
        let _ = batch_tx.send(seg.text);

        let active_voice = current_voice.clone();
        let vm_ref = Arc::clone(vm);
        let base_ref = base_override.clone();
        let forward_fut = async {
            while let Some(next_seg) = sentence_rx.recv().await {
                let next_voice = if switches < MAX_VOICE_SWITCHES_PER_TURN {
                    resolve_segment_voice(&vm_ref, next_seg.voice.as_deref(), &base_ref).await
                } else {
                    active_voice.clone()
                };

                if next_voice == active_voice {
                    if batch_tx.send(next_seg.text).is_err() {
                        return None;
                    }
                } else {
                    drop(batch_tx);
                    return Some((next_voice, next_seg));
                }
            }
            drop(batch_tx);
            None
        };

        let (next_turn, synth_res) = tokio::join!(
            forward_fut,
            tts.synthesize_stream_with_voice(batch_rx, pcm_tx.clone(), active_voice.clone())
        );
        synth_res?;

        if let Some((next_voice, next_seg)) = next_turn {
            switches += 1;
            if pause_samples > 0 && pcm_tx.send(vec![0_i16; pause_samples]).await.is_err() {
                break;
            }
            current_voice = next_voice;
            pending_seg = Some(next_seg);
        } else {
            break;
        }
    }

    Ok(())
}

async fn wait_for_shutdown_signal(shutdown_tx: watch::Sender<bool>) {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut sigterm =
            signal(SignalKind::terminate()).expect("failed to register SIGTERM handler");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = sigterm.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }

    let _ = shutdown_tx.send(true);
}
