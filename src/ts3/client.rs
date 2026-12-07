use std::time::{Duration, Instant};

use anyhow::Result;
use futures::prelude::*;
use tokio::sync::{mpsc, watch};
use tokio::time::MissedTickBehavior;
use tsclientlib::{ChannelId, ClientId, Connection, DisconnectOptions, Identity, StreamItem};
use tsproto_packets::packets::{AudioData, OutPacket};

use crate::audio::playback::{spawn_playback_task, PlaybackCommand};
use crate::audio::pool::SpeakerPool;
use crate::audio::DECODE_SAMPLE_RATE;
use crate::config::Config;
use crate::health;
use crate::ts3::identity as ts_identity;
use crate::ts3::tracker::ClientTracker;

const HEALTH_REFRESH_INTERVAL: Duration = Duration::from_secs(5);
const HOUSEKEEPING_INTERVAL: Duration = Duration::from_millis(100);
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

    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
    tokio::spawn(wait_for_shutdown_signal(shutdown_tx));

    let mut backoff_secs = cfg.reconnect_initial_secs;

    loop {
        if *shutdown_rx.borrow() {
            break;
        }

        let session_start = Instant::now();
        match run_session(&cfg, &mut identity, &mut shutdown_rx).await {
            Ok(SessionExit::Shutdown) => break,
            Ok(SessionExit::Disconnected) => {
                tracing::warn!("TS3 event stream ended, scheduling reconnect");
            }
            Err(err) => {
                tracing::error!(error = %err, "TS3 session terminated with error");
            }
        }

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
        echo_mode = cfg.echo_mode,
        "connecting to TeamSpeak 3 server"
    );

    let mut con = opts.connect()?;

    let (playback_tx, playback_rx) = mpsc::channel::<PlaybackCommand>(8);
    let (outbound_tx, mut outbound_rx) = mpsc::channel::<OutPacket>(64);
    let playback_handle = spawn_playback_task(playback_rx, outbound_tx);

    let mut tracker = ClientTracker::new();
    let mut speaker_pool = SpeakerPool::new(
        cfg.decoder_idle_timeout(),
        cfg.echo_mode,
        cfg.echo_max_secs,
        cfg.echo_silence_flush(),
    );

    let mut housekeeping = tokio::time::interval(HOUSEKEEPING_INTERVAL);
    housekeeping.set_missed_tick_behavior(MissedTickBehavior::Delay);

    let mut is_connected = false;
    let mut last_health_refresh = Instant::now() - HEALTH_REFRESH_INTERVAL;

    let exit_reason = loop {
        enum Action {
            Event(Option<std::result::Result<StreamItem, tsclientlib::Error>>),
            Outbound(Option<OutPacket>),
            Tick,
            Shutdown,
        }

        let action = tokio::select! {
            ev = async { con.events().next().await } => Action::Event(ev),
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
                let _ = playback_tx.send(PlaybackCommand::Stop).await;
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
            Action::Tick => {
                let now = Instant::now();
                let utterances = speaker_pool.tick(now);
                for utt in utterances {
                    dispatch_utterance(&tracker, &playback_tx, utt);
                }

                if is_connected && last_health_refresh.elapsed() >= HEALTH_REFRESH_INTERVAL {
                    if let Err(err) = health::mark_connected(&cfg.health_file) {
                        tracing::warn!(error = %err, "failed to refresh health heartbeat");
                    }
                    last_health_refresh = now;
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
                    speaker_pool.clear();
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

                    match speaker_pool.on_packet(
                        from,
                        seq_id,
                        is_whisper,
                        codec,
                        payload,
                        Instant::now(),
                    ) {
                        Ok(Some(utt)) => dispatch_utterance(&tracker, &playback_tx, utt),
                        Ok(None) => {}
                        Err(err) => {
                            tracing::warn!(
                                client_id = from.0,
                                error = %err,
                                "failed to decode incoming Opus packet"
                            );
                        }
                    }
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

    drop(playback_tx);
    let _ = playback_handle.await;
    exit_reason
}

fn dispatch_utterance(
    tracker: &ClientTracker,
    playback_tx: &mpsc::Sender<PlaybackCommand>,
    utt: crate::audio::pool::RecordedUtterance,
) {
    let nickname = tracker.nickname(utt.client_id);
    let duration_ms = utt.pcm_16k.len() * 1_000 / DECODE_SAMPLE_RATE;
    tracing::info!(
        client_id = utt.client_id.0,
        nickname = %nickname,
        whisper = utt.is_whisper,
        samples_16k = utt.pcm_16k.len(),
        duration_ms,
        "captured utterance; scheduling 48kHz Opus echo"
    );
    if let Err(err) = playback_tx.try_send(PlaybackCommand::PlayPcm16k(utt.pcm_16k)) {
        tracing::warn!(error = %err, "dropping echo playback because playback queue is full");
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
