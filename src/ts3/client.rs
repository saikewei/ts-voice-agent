use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use futures::prelude::*;
use tokio::sync::{mpsc, watch};
use tokio::time::MissedTickBehavior;
use tsclientlib::{ChannelId, ClientId, Connection, DisconnectOptions, Identity, StreamItem};
use tsproto_packets::packets::{AudioData, OutPacket};

use crate::audio::chime::{build_wake_chime, PreEncodedOpus};
use crate::audio::perception::{PerceptionEvent, PerceptionHandle, WakeTrigger};
use crate::audio::playback::PlaybackHandle;
use crate::config::Config;
use crate::health;
use crate::ts3::identity as ts_identity;
use crate::ts3::tracker::ClientTracker;

const HEALTH_REFRESH_INTERVAL: Duration = Duration::from_secs(5);
const HOUSEKEEPING_INTERVAL: Duration = Duration::from_millis(500);
const DISCONNECT_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);

/// Run the resilient TS3 client loop until SIGINT / SIGTERM.
pub async fn run(cfg: Config) -> Result<()> {
    let mut identity =
        ts_identity::load_or_create(&cfg.identity_path, cfg.identity_security_level)?;
    tracing::info!(
        uid = %ts_identity::uid_string(&identity),
        level = identity.level(),
        path = %cfg.identity_path.display(),
        "loaded TS3 identity"
    );

    let wake_chime = build_wake_chime()?;
    let playback_is_playing = Arc::new(AtomicBool::new(false));
    let (perception, mut perception_rx) =
        PerceptionHandle::spawn(&cfg, Arc::clone(&playback_is_playing))?;

    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
    tokio::spawn(wait_for_shutdown_signal(shutdown_tx));

    let mut backoff_secs = cfg.reconnect_initial_secs;

    loop {
        if *shutdown_rx.borrow() {
            break;
        }

        let session_start = Instant::now();
        match run_session(
            &cfg,
            &mut identity,
            &wake_chime,
            &playback_is_playing,
            &perception,
            &mut perception_rx,
            &mut shutdown_rx,
        )
        .await
        {
            Ok(SessionExit::Shutdown) => break,
            Ok(SessionExit::Disconnected) => {
                tracing::warn!("TS3 event stream ended, scheduling reconnect");
            }
            Err(err) => {
                tracing::error!(error = %err, "TS3 session terminated with error");
            }
        }

        perception.reset_all();
        while perception_rx.try_recv().is_ok() {}
        health::mark_disconnected(&cfg.health_file);

        // Reset backoff if the previous connection stayed healthy for at least 30 seconds.
        if session_start.elapsed() >= Duration::from_secs(30) {
            backoff_secs = cfg.reconnect_initial_secs;
        }

        tracing::info!(backoff_secs, "waiting before TS3 reconnect");
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    break;
                }
            }
        }
        backoff_secs = (backoff_secs * 2).min(cfg.reconnect_max_secs);
    }

    perception.shutdown();
    health::mark_disconnected(&cfg.health_file);
    tracing::info!("ts-voice-agent exited cleanly");
    Ok(())
}

enum SessionExit {
    Shutdown,
    Disconnected,
}

async fn run_session(
    cfg: &Config,
    identity: &mut Identity,
    wake_chime: &PreEncodedOpus,
    playback_is_playing: &Arc<AtomicBool>,
    perception: &PerceptionHandle,
    perception_rx: &mut mpsc::UnboundedReceiver<PerceptionEvent>,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> Result<SessionExit> {
    let mut opts = Connection::build(cfg.server_address.clone())
        .identity(identity.clone())
        .name(cfg.nickname.clone())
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
        nickname = %cfg.nickname,
        kws_enabled = cfg.wake_kws_enabled,
        whisper_enabled = cfg.wake_whisper_enabled,
        echo_mode = cfg.echo_mode,
        "connecting to TeamSpeak 3 server"
    );

    let mut con = opts.connect()?;

    let (outbound_tx, mut outbound_rx) = mpsc::channel::<OutPacket>(64);
    let playback = PlaybackHandle::spawn(outbound_tx, Arc::clone(playback_is_playing));

    let mut tracker = ClientTracker::new();
    let mut housekeeping = tokio::time::interval(HOUSEKEEPING_INTERVAL);
    housekeeping.set_missed_tick_behavior(MissedTickBehavior::Delay);

    let mut is_connected = false;
    let mut last_health_refresh = Instant::now() - HEALTH_REFRESH_INTERVAL;

    let exit_reason = loop {
        enum Action {
            Event(Option<std::result::Result<StreamItem, tsclientlib::Error>>),
            Perception(Option<PerceptionEvent>),
            Outbound(Option<OutPacket>),
            Tick,
            Shutdown,
        }

        let action = tokio::select! {
            ev = async { con.events().next().await } => Action::Event(ev),
            pe = perception_rx.recv() => Action::Perception(pe),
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
                playback.stop();
                if let Err(err) = con.disconnect(DisconnectOptions::new()) {
                    tracing::warn!(error = %err, "failed to send TS3 disconnect packet");
                } else {
                    let _ = tokio::time::timeout(
                        DISCONNECT_DRAIN_TIMEOUT,
                        con.events().for_each(|_| future::ready(())),
                    )
                    .await;
                }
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
                handle_perception_event(cfg, &tracker, wake_chime, &playback, pe);
            }
            Action::Perception(None) => {
                tracing::error!("audio perception worker exited unexpectedly");
                break Ok(SessionExit::Disconnected);
            }
            Action::Tick => {
                if is_connected && last_health_refresh.elapsed() >= HEALTH_REFRESH_INTERVAL {
                    if let Err(err) = health::mark_connected(&cfg.health_file) {
                        tracing::warn!(error = %err, "failed to refresh health heartbeat");
                    }
                    last_health_refresh = Instant::now();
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
                    if let Ok(state) = con.get_state() {
                        let first_connect = !is_connected;
                        tracker.handle_book_events(&events, state, !first_connect);
                        if first_connect {
                            is_connected = true;
                            if let Err(err) = health::mark_connected(&cfg.health_file) {
                                tracing::warn!(error = %err, "failed to write initial health heartbeat");
                            }
                            last_health_refresh = Instant::now();

                            let server_name = state.server.name.as_str();
                            let channel_name = tracker.own_channel_name(state);
                            let members = tracker.own_channel_members();
                            tracing::info!(
                                server = %server_name,
                                channel = %channel_name,
                                own_client = ?tracker.own_client_id().map(|c| c.0),
                                members = ?members,
                                "event=ts_connected connected to TeamSpeak 3 server"
                            );
                        }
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
                    playback.stop();
                    perception.reset_all();
                    tracker.clear();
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
                StreamItem::MessageEvent(_)
                | StreamItem::MessageResult(_, _)
                | StreamItem::FileDownload(_, _)
                | StreamItem::FileUpload(_, _)
                | StreamItem::FiletransferFailed(_, _)
                | StreamItem::NetworkStatsUpdated => {}
            },
        }
    };

    playback.shutdown().await;
    exit_reason
}

fn handle_perception_event(
    cfg: &Config,
    tracker: &ClientTracker,
    wake_chime: &PreEncodedOpus,
    playback: &PlaybackHandle,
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

            let should_chime = match trigger {
                WakeTrigger::Keyword => cfg.chime_on_wake,
                WakeTrigger::Whisper => cfg.chime_on_whisper,
            };

            if should_chime {
                playback.play_chime(&wake_chime.frames, "wake_chime");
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

            if cfg.echo_mode {
                playback.play_pcm_16k(pcm_16k, "phase2_vad_echo");
            }
        }
        PerceptionEvent::RecordingCancelled { client_id, reason } => {
            let nickname = tracker.nickname(client_id);
            tracing::info!(
                client_id = client_id.0,
                nickname = %nickname,
                reason,
                "recording cancelled"
            );
        }
    }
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
