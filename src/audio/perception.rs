use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc as std_mpsc, Arc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::Result;
use sherpa_onnx::OnlineStream;
use tokio::sync::mpsc as tokio_mpsc;
use tsclientlib::ClientId;
use tsproto_packets::packets::CodecType;

use super::codec::OpusDecoder16k;
use super::history::ChannelAudioHistory;
use super::kws::{KwsEngine, VadEngine, KWS_TAIL_PADDING_SAMPLES};
use super::{DECODE_SAMPLE_RATE, FRAME_SAMPLES_16K};
use crate::config::Config;
use crate::state::RuntimeSwitches;
use crate::voice::RollingSpeechBank;

const MAX_PLC_FRAMES: usize = 2;
const LATE_PACKET_WINDOW: u16 = 50;
const DTX_SILENCE_CHUNK_SAMPLES: usize = 1_600; // 100ms at 16kHz
const HOT_RELOAD_CHECK_INTERVAL: Duration = Duration::from_secs(2);
const KWS_IDLE_FLUSH_DELAY: Duration = Duration::from_millis(180);
const ACTIVE_POLL_INTERVAL: Duration = Duration::from_millis(100);
const IDLE_POLL_INTERVAL: Duration = Duration::from_secs(2);

/// How a voice turn was triggered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WakeTrigger {
    Keyword,
    Whisper,
}

/// Messages sent from the TS3 network loop to the perception worker thread.
#[derive(Debug)]
pub enum PerceptionInput {
    Packet {
        client_id: ClientId,
        seq_id: u16,
        is_whisper: bool,
        codec: CodecType,
        payload: Vec<u8>,
        received_at: Instant,
    },
    SetIgnoredAudioClients(HashSet<u16>),
    ResetAll,
    Shutdown,
}

/// Events emitted by the perception worker back to the async TS3/AI coordinator.
#[derive(Debug)]
pub enum PerceptionEvent {
    WakeTriggered {
        client_id: ClientId,
        trigger: WakeTrigger,
        keyword: Option<String>,
        interrupted_playback: bool,
    },
    UtteranceCaptured {
        client_id: ClientId,
        trigger: WakeTrigger,
        keyword: Option<String>,
        pcm_16k: Vec<i16>,
        duration_ms: usize,
        started_at: Instant,
    },
    RecordingCancelled {
        client_id: ClientId,
        reason: &'static str,
    },
}

/// Handle to the dedicated local KWS + Silero VAD worker thread.
pub struct PerceptionHandle {
    tx: std_mpsc::SyncSender<PerceptionInput>,
    join: JoinHandle<()>,
}

impl PerceptionHandle {
    pub fn spawn(
        cfg: &Config,
        switches: Arc<RuntimeSwitches>,
        active_decoders: Arc<AtomicUsize>,
        playback_is_playing: Arc<AtomicBool>,
        rolling_bank: Arc<RollingSpeechBank>,
        channel_history: Arc<ChannelAudioHistory>,
    ) -> Result<(Self, tokio_mpsc::UnboundedReceiver<PerceptionEvent>)> {
        let kws = Some(KwsEngine::load(cfg)?);
        let vad = VadEngine::load(cfg)?;

        let (in_tx, in_rx) = std_mpsc::sync_channel::<PerceptionInput>(256);
        let (out_tx, out_rx) = tokio_mpsc::unbounded_channel::<PerceptionEvent>();
        let worker_cfg = WorkerConfig::from_config(cfg);

        let join = std::thread::Builder::new()
            .name("audio-perception".to_string())
            .spawn(move || {
                run_worker(
                    worker_cfg,
                    switches,
                    active_decoders,
                    kws,
                    vad,
                    playback_is_playing,
                    rolling_bank,
                    channel_history,
                    in_rx,
                    out_tx,
                );
            })?;

        Ok((Self { tx: in_tx, join }, out_rx))
    }

    pub fn send_packet(
        &self,
        client_id: ClientId,
        seq_id: u16,
        is_whisper: bool,
        codec: CodecType,
        payload: &[u8],
    ) {
        let input = PerceptionInput::Packet {
            client_id,
            seq_id,
            is_whisper,
            codec,
            payload: payload.to_vec(),
            received_at: Instant::now(),
        };
        if let Err(err) = self.tx.try_send(input) {
            tracing::warn!(error = %err, client_id = client_id.0, "perception queue full, dropping audio packet");
        }
    }

    pub fn set_ignored_audio_clients(&self, ids: HashSet<u16>) {
        let _ = self
            .tx
            .try_send(PerceptionInput::SetIgnoredAudioClients(ids));
    }

    pub fn reset_all(&self) {
        let _ = self.tx.try_send(PerceptionInput::ResetAll);
    }

    pub fn shutdown(self) {
        let _ = self.tx.send(PerceptionInput::Shutdown);
        let _ = self.join.join();
    }
}

struct WorkerConfig {
    idle_timeout: Duration,
    vad_min_silence: Duration,
    no_speech_timeout: Duration,
    whisper_eos_grace: Duration,
    max_record_samples: usize,
    min_speech_samples: usize,
}

impl WorkerConfig {
    fn from_config(cfg: &Config) -> Self {
        Self {
            idle_timeout: cfg.decoder_idle_timeout(),
            vad_min_silence: cfg.vad_min_silence_duration(),
            no_speech_timeout: cfg.wake_no_speech_timeout(),
            whisper_eos_grace: cfg.whisper_eos_grace(),
            max_record_samples: (cfg.max_record_secs as usize) * DECODE_SAMPLE_RATE,
            min_speech_samples: ((cfg.vad_min_speech_ms as usize) * DECODE_SAMPLE_RATE) / 1_000,
        }
    }
}

struct SpeakerSlot {
    decoder: OpusDecoder16k,
    kws_stream: Option<OnlineStream>,
    kws_needs_tail_flush: bool,
    last_seq_id: Option<u16>,
    last_packet_at: Instant,
}

struct RecordingSession {
    client_id: ClientId,
    trigger: WakeTrigger,
    keyword: Option<String>,
    started_at: Instant,
    last_audio_at: Instant,
    last_silence_pad_at: Instant,
    heard_speech: bool,
    silence_started_at: Option<Instant>,
    eos_received_at: Option<Instant>,
    raw_pcm_16k: Vec<i16>,
}

struct WorkerState {
    cfg: WorkerConfig,
    switches: Arc<RuntimeSwitches>,
    active_decoders: Arc<AtomicUsize>,
    kws: Option<KwsEngine>,
    vad: VadEngine,
    playback_is_playing: Arc<AtomicBool>,
    rolling_bank: Arc<RollingSpeechBank>,
    channel_history: Arc<ChannelAudioHistory>,
    slots: HashMap<ClientId, SpeakerSlot>,
    ignored_audio_clients: HashSet<u16>,
    recording: Option<RecordingSession>,
    last_reload_check: Instant,
    pcm_f32_scratch: Vec<f32>,
    silence_chunk: Vec<f32>,
    kws_tail_padding: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn run_worker(
    cfg: WorkerConfig,
    switches: Arc<RuntimeSwitches>,
    active_decoders: Arc<AtomicUsize>,
    kws: Option<KwsEngine>,
    vad: VadEngine,
    playback_is_playing: Arc<AtomicBool>,
    rolling_bank: Arc<RollingSpeechBank>,
    channel_history: Arc<ChannelAudioHistory>,
    in_rx: std_mpsc::Receiver<PerceptionInput>,
    out_tx: tokio_mpsc::UnboundedSender<PerceptionEvent>,
) {
    let mut state = WorkerState {
        cfg,
        switches,
        active_decoders,
        kws,
        vad,
        playback_is_playing,
        rolling_bank,
        channel_history,
        slots: HashMap::new(),
        ignored_audio_clients: HashSet::new(),
        recording: None,
        last_reload_check: Instant::now(),
        pcm_f32_scratch: Vec::with_capacity(1920),
        silence_chunk: vec![0.0_f32; DTX_SILENCE_CHUNK_SAMPLES],
        kws_tail_padding: vec![0.0_f32; KWS_TAIL_PADDING_SAMPLES],
    };

    loop {
        let timeout = if state.slots.is_empty() && state.recording.is_none() {
            IDLE_POLL_INTERVAL
        } else {
            ACTIVE_POLL_INTERVAL
        };

        match in_rx.recv_timeout(timeout) {
            Ok(PerceptionInput::Shutdown) => break,
            Ok(PerceptionInput::SetIgnoredAudioClients(ids)) => {
                for id in &ids {
                    state.slots.remove(&ClientId(*id));
                }
                state
                    .active_decoders
                    .store(state.slots.len(), Ordering::Relaxed);
                state.ignored_audio_clients = ids;
            }
            Ok(PerceptionInput::ResetAll) => {
                state.slots.clear();
                state.ignored_audio_clients.clear();
                state.active_decoders.store(0, Ordering::Relaxed);
                state.recording = None;
                state.vad.reset();
                state.rolling_bank.clear();
                state.channel_history.clear();
            }
            Ok(PerceptionInput::Packet {
                client_id,
                seq_id,
                is_whisper,
                codec,
                payload,
                received_at,
            }) => {
                state.handle_packet(
                    client_id,
                    seq_id,
                    is_whisper,
                    codec,
                    &payload,
                    received_at,
                    &out_tx,
                );
            }
            Err(std_mpsc::RecvTimeoutError::Timeout) => {}
            Err(std_mpsc::RecvTimeoutError::Disconnected) => break,
        }

        state.on_tick(Instant::now(), &out_tx);
    }
}

impl WorkerState {
    #[allow(clippy::too_many_arguments)]
    fn handle_packet(
        &mut self,
        client_id: ClientId,
        seq_id: u16,
        is_whisper: bool,
        codec: CodecType,
        payload: &[u8],
        now: Instant,
        out_tx: &tokio_mpsc::UnboundedSender<PerceptionEvent>,
    ) {
        if !is_whisper && self.ignored_audio_clients.contains(&client_id.0) {
            return;
        }
        if codec != CodecType::OpusVoice && codec != CodecType::OpusMusic {
            return;
        }

        // TS3 signals end-of-stream with an empty or 1-byte packet.
        if payload.len() <= 1 {
            let mut finished_kws_stream = None;
            if let Some(slot) = self.slots.get_mut(&client_id) {
                slot.last_seq_id = None;
                slot.last_packet_at = now;
                if self.recording.is_none()
                    && self.switches.wake_kws_enabled.load(Ordering::Relaxed)
                    && slot.kws_needs_tail_flush
                {
                    slot.kws_needs_tail_flush = false;
                    finished_kws_stream = slot.kws_stream.take();
                }
            }
            if let Some(rec) = self.recording.as_mut() {
                if rec.client_id == client_id && rec.trigger == WakeTrigger::Whisper && is_whisper {
                    rec.eos_received_at.get_or_insert(now);
                }
            } else if let (Some(kws), Some(stream)) =
                (self.kws.as_ref(), finished_kws_stream.as_ref())
            {
                if let Some(keyword) = kws.flush_eos(stream, &self.kws_tail_padding) {
                    self.start_recording(
                        client_id,
                        WakeTrigger::Keyword,
                        Some(keyword),
                        now,
                        out_tx,
                    );
                }
            }
            return;
        }

        if let std::collections::hash_map::Entry::Vacant(entry) = self.slots.entry(client_id) {
            let decoder = match OpusDecoder16k::new() {
                Ok(dec) => dec,
                Err(err) => {
                    tracing::warn!(client_id = client_id.0, error = %err, "failed to create 16kHz Opus decoder");
                    return;
                }
            };
            let kws_stream = self.kws.as_ref().map(|k| k.create_stream());
            entry.insert(SpeakerSlot {
                decoder,
                kws_stream,
                kws_needs_tail_flush: false,
                last_seq_id: None,
                last_packet_at: now,
            });
            self.active_decoders
                .store(self.slots.len(), Ordering::Relaxed);
            tracing::debug!(
                client_id = client_id.0,
                active_decoders = self.slots.len(),
                "created lazy 16kHz decoder + KWS stream"
            );
        }

        let mut decoded_pcm: Vec<i16> = Vec::new();
        {
            let slot = self.slots.get_mut(&client_id).expect("slot just inserted");
            if let Some(prev) = slot.last_seq_id {
                let diff = seq_id.wrapping_sub(prev);
                if diff == 0 || diff > u16::MAX - LATE_PACKET_WINDOW {
                    return;
                }
                if diff > 1 {
                    let lost = ((diff - 1) as usize).min(MAX_PLC_FRAMES);
                    for _ in 0..lost {
                        if let Ok(plc) = slot.decoder.decode_plc(FRAME_SAMPLES_16K) {
                            decoded_pcm.extend_from_slice(plc);
                        }
                    }
                }
            }

            slot.last_seq_id = Some(seq_id);
            slot.last_packet_at = now;

            match slot.decoder.decode(payload) {
                Ok(pcm) => decoded_pcm.extend_from_slice(pcm),
                Err(err) => {
                    tracing::warn!(client_id = client_id.0, error = %err, "failed to decode Opus frame");
                    return;
                }
            }
        }

        if decoded_pcm.is_empty() {
            return;
        }

        if !is_whisper
            && self
                .switches
                .channel_history_enabled
                .load(Ordering::Relaxed)
        {
            self.channel_history
                .push_pcm(client_id.0, None, &decoded_pcm, now);
        }

        if self.switches.voice_clone_enabled.load(Ordering::Relaxed) {
            self.rolling_bank.push_pcm(client_id.0, None, &decoded_pcm);
        }

        // Convert i16 PCM to normalized [-1.0, 1.0] f32 for sherpa-onnx.
        self.pcm_f32_scratch.clear();
        self.pcm_f32_scratch
            .extend(decoded_pcm.iter().map(|&s| (s as f32) / 32768.0));

        // 1. VoiceWhisper direct wake path (also preempts playback or idle KWS).
        if is_whisper && self.switches.wake_whisper_enabled.load(Ordering::Relaxed) {
            let need_new_session = match &self.recording {
                None => true,
                Some(rec) => rec.client_id != client_id || rec.trigger != WakeTrigger::Whisper,
            };

            if need_new_session {
                if let Some(prev) = self.recording.take() {
                    let _ = out_tx.send(PerceptionEvent::RecordingCancelled {
                        client_id: prev.client_id,
                        reason: "preempted_by_whisper",
                    });
                }
                self.start_recording(client_id, WakeTrigger::Whisper, None, now, out_tx);
            } else if let Some(rec) = self.recording.as_mut() {
                rec.eos_received_at = None;
            }

            self.feed_recording(&decoded_pcm, now, out_tx);
            return;
        }

        // 2. If we are already recording this speaker, feed directly to Silero VAD.
        if let Some(rec) = self.recording.as_ref() {
            if rec.client_id == client_id {
                self.feed_recording(&decoded_pcm, now, out_tx);
                return;
            }
            // Ignore unrelated channel speakers while actively capturing a command.
            return;
        }

        // 3. Standby / playback-barge-in KWS spotting.
        let kws_enabled = self.switches.wake_kws_enabled.load(Ordering::Relaxed);
        let detected_kw = if kws_enabled {
            if let (Some(kws), Some(slot)) = (self.kws.as_ref(), self.slots.get_mut(&client_id)) {
                if slot.kws_stream.is_none() {
                    slot.kws_stream = Some(kws.create_stream());
                }
                slot.kws_needs_tail_flush = true;
                let detected = slot
                    .kws_stream
                    .as_ref()
                    .and_then(|stream| kws.process_pcm(stream, &self.pcm_f32_scratch));
                if detected.is_some() {
                    slot.kws_needs_tail_flush = false;
                }
                detected
            } else {
                None
            }
        } else {
            None
        };

        if let Some(keyword) = detected_kw {
            self.start_recording(client_id, WakeTrigger::Keyword, Some(keyword), now, out_tx);
        }
    }

    fn start_recording(
        &mut self,
        client_id: ClientId,
        trigger: WakeTrigger,
        keyword: Option<String>,
        now: Instant,
        out_tx: &tokio_mpsc::UnboundedSender<PerceptionEvent>,
    ) {
        self.vad.reset();
        let interrupted_playback = self.playback_is_playing.load(Ordering::SeqCst);
        self.recording = Some(RecordingSession {
            client_id,
            trigger,
            keyword: keyword.clone(),
            started_at: now,
            last_audio_at: now,
            last_silence_pad_at: now,
            heard_speech: trigger == WakeTrigger::Whisper,
            silence_started_at: None,
            eos_received_at: None,
            raw_pcm_16k: Vec::with_capacity(DECODE_SAMPLE_RATE * 4),
        });

        let _ = out_tx.send(PerceptionEvent::WakeTriggered {
            client_id,
            trigger,
            keyword,
            interrupted_playback,
        });
    }

    fn feed_recording(
        &mut self,
        pcm_16k: &[i16],
        now: Instant,
        out_tx: &tokio_mpsc::UnboundedSender<PerceptionEvent>,
    ) {
        self.vad.accept_waveform(&self.pcm_f32_scratch);
        let vad_speaking = self.vad.detected();
        let vad_has_segment = !self.vad.is_empty();

        let mut should_finalize = false;
        if let Some(rec) = self.recording.as_mut() {
            rec.last_audio_at = now;
            rec.last_silence_pad_at = now;

            let remaining = self
                .cfg
                .max_record_samples
                .saturating_sub(rec.raw_pcm_16k.len());
            let take_len = remaining.min(pcm_16k.len());
            rec.raw_pcm_16k.extend_from_slice(&pcm_16k[..take_len]);

            if vad_speaking {
                rec.heard_speech = true;
                rec.silence_started_at = None;
            } else if rec.heard_speech {
                rec.silence_started_at.get_or_insert(now);
            }

            if rec.raw_pcm_16k.len() >= self.cfg.max_record_samples || vad_has_segment {
                should_finalize = true;
            }
        }

        if should_finalize {
            self.finalize_recording(out_tx);
        }
    }

    fn on_tick(&mut self, now: Instant, out_tx: &tokio_mpsc::UnboundedSender<PerceptionEvent>) {
        // Check active recording timeouts and feed DTX silence to Silero VAD when TS3 stops packets.
        if let Some(rec) = self.recording.as_mut() {
            if now.saturating_duration_since(rec.last_silence_pad_at) >= ACTIVE_POLL_INTERVAL {
                rec.last_silence_pad_at = now;
                self.vad.accept_waveform(&self.silence_chunk);
            }

            let vad_speaking = self.vad.detected();
            let vad_has_segment = !self.vad.is_empty();
            if vad_speaking {
                rec.heard_speech = true;
                rec.silence_started_at = None;
            } else if rec.heard_speech {
                rec.silence_started_at.get_or_insert(now);
            }

            let whisper_eos_done = rec.eos_received_at.is_some_and(|eos| {
                now.saturating_duration_since(eos) >= self.cfg.whisper_eos_grace
            });
            let silence_done = rec.heard_speech
                && (vad_has_segment
                    || rec.silence_started_at.is_some_and(|s| {
                        now.saturating_duration_since(s) >= self.cfg.vad_min_silence
                    }));
            let no_speech_timeout = !rec.heard_speech
                && now.saturating_duration_since(rec.started_at) >= self.cfg.no_speech_timeout;

            if whisper_eos_done || silence_done {
                self.finalize_recording(out_tx);
            } else if no_speech_timeout {
                let cancelled = self.recording.take().expect("recording active");
                self.vad.reset();
                let _ = out_tx.send(PerceptionEvent::RecordingCancelled {
                    client_id: cancelled.client_id,
                    reason: "no_speech_timeout",
                });
            }
        }

        // Flush Zipformer's right lookahead on brief speech pauses (DTX/push-to-talk gaps without EOS).
        if self.recording.is_none() && self.switches.wake_kws_enabled.load(Ordering::Relaxed) {
            let flush_cids: Vec<ClientId> = self
                .slots
                .iter()
                .filter(|(_, slot)| {
                    slot.kws_needs_tail_flush
                        && now.saturating_duration_since(slot.last_packet_at)
                            >= KWS_IDLE_FLUSH_DELAY
                })
                .map(|(&cid, _)| cid)
                .collect();

            for cid in flush_cids {
                let detected = if let (Some(kws), Some(slot)) =
                    (self.kws.as_ref(), self.slots.get_mut(&cid))
                {
                    slot.kws_needs_tail_flush = false;
                    slot.kws_stream
                        .as_ref()
                        .and_then(|stream| kws.pad_silence(stream, &self.kws_tail_padding))
                } else {
                    None
                };
                if let Some(keyword) = detected {
                    self.start_recording(cid, WakeTrigger::Keyword, Some(keyword), now, out_tx);
                    break;
                }
            }
        }

        // Periodically check keywords.txt for hot-reload when idle.
        if self.recording.is_none()
            && now.saturating_duration_since(self.last_reload_check) >= HOT_RELOAD_CHECK_INTERVAL
        {
            self.last_reload_check = now;
            if let Some(kws) = self.kws.as_mut() {
                if kws.maybe_reload() {
                    for slot in self.slots.values_mut() {
                        slot.kws_stream = None;
                    }
                }
            }
        }

        // Recycle inactive speaker decoders & KWS streams after 3s of silence.
        let active_client = self.recording.as_ref().map(|r| r.client_id);
        let idle_timeout = self.cfg.idle_timeout;
        let to_remove: Vec<ClientId> = self
            .slots
            .iter()
            .filter(|(&cid, slot)| {
                Some(cid) != active_client
                    && now.saturating_duration_since(slot.last_packet_at) >= idle_timeout
            })
            .map(|(&cid, _)| cid)
            .collect();

        for cid in to_remove {
            self.slots.remove(&cid);
            self.active_decoders
                .store(self.slots.len(), Ordering::Relaxed);
            tracing::debug!(
                client_id = cid.0,
                active_decoders = self.slots.len(),
                "recycled idle Opus decoder + KWS stream"
            );
        }
    }

    fn finalize_recording(&mut self, out_tx: &tokio_mpsc::UnboundedSender<PerceptionEvent>) {
        let Some(rec) = self.recording.take() else {
            return;
        };

        self.vad.flush();
        let mut pcm_16k = self.vad.drain_segments_i16();
        self.vad.reset();

        if pcm_16k.is_empty() && (rec.trigger == WakeTrigger::Whisper || rec.heard_speech) {
            pcm_16k = rec.raw_pcm_16k;
        }

        if pcm_16k.len() < self.cfg.min_speech_samples {
            let _ = out_tx.send(PerceptionEvent::RecordingCancelled {
                client_id: rec.client_id,
                reason: "too_short",
            });
            return;
        }

        if pcm_16k.len() > self.cfg.max_record_samples {
            pcm_16k.truncate(self.cfg.max_record_samples);
        }

        let duration_ms = pcm_16k.len() * 1_000 / DECODE_SAMPLE_RATE;
        let _ = out_tx.send(PerceptionEvent::UtteranceCaptured {
            client_id: rec.client_id,
            trigger: rec.trigger,
            keyword: rec.keyword,
            pcm_16k,
            duration_ms,
            started_at: rec.started_at,
        });
    }
}
