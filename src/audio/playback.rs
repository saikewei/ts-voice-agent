use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio::time::MissedTickBehavior;
use tsproto_packets::packets::{AudioData, CodecType, OutAudio, OutPacket};

use super::codec::OpusEncoder48k;
use super::{resample_to_48k, FRAME_MS, FRAME_SAMPLES_48K, MAX_OPUS_PACKET_BYTES};

/// Commands accepted by the paced 48kHz Opus playback task.
#[derive(Debug)]
pub enum PlaybackCommand {
    PlayOpusFrames {
        frames: Arc<Vec<Vec<u8>>>,
        tag: &'static str,
    },
    PlayPcm16k {
        pcm_16k: Vec<i16>,
        tag: &'static str,
    },
    StartPcmStream {
        rx: mpsc::Receiver<Vec<i16>>,
        sample_rate: u32,
        tag: &'static str,
    },
    Stop,
}

/// Handle for scheduling interruptible TS3 voice playback.
pub struct PlaybackHandle {
    cmd_tx: mpsc::Sender<PlaybackCommand>,
    join: JoinHandle<()>,
}

impl PlaybackHandle {
    pub fn spawn(outbound_tx: mpsc::Sender<OutPacket>, is_playing_speech: Arc<AtomicBool>) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel(16);
        is_playing_speech.store(false, Ordering::SeqCst);
        let join = spawn_playback_task(cmd_rx, outbound_tx, is_playing_speech);
        Self { cmd_tx, join }
    }

    pub fn play_chime(&self, frames: &Arc<Vec<Vec<u8>>>, tag: &'static str) {
        if let Err(err) = self.cmd_tx.try_send(PlaybackCommand::PlayOpusFrames {
            frames: Arc::clone(frames),
            tag,
        }) {
            tracing::warn!(error = %err, tag, "failed to enqueue pre-encoded Opus chime");
        }
    }

    pub fn play_pcm_16k(&self, pcm_16k: Vec<i16>, tag: &'static str) {
        if let Err(err) = self
            .cmd_tx
            .try_send(PlaybackCommand::PlayPcm16k { pcm_16k, tag })
        {
            tracing::warn!(error = %err, tag, "failed to enqueue 16kHz PCM playback");
        }
    }

    /// Start streaming TTS PCM chunks at `sample_rate` and return the chunk sender.
    pub fn start_pcm_stream(
        &self,
        sample_rate: u32,
        tag: &'static str,
    ) -> Option<mpsc::Sender<Vec<i16>>> {
        let (tx, rx) = mpsc::channel(64);
        match self.cmd_tx.try_send(PlaybackCommand::StartPcmStream {
            rx,
            sample_rate,
            tag,
        }) {
            Ok(()) => Some(tx),
            Err(err) => {
                tracing::warn!(error = %err, tag, "failed to enqueue streaming PCM playback");
                None
            }
        }
    }

    pub fn stop(&self) {
        let _ = self.cmd_tx.try_send(PlaybackCommand::Stop);
    }

    pub async fn shutdown(self) {
        let _ = self.cmd_tx.send(PlaybackCommand::Stop).await;
        drop(self.cmd_tx);
        let _ = self.join.await;
    }
}

/// Spawn a task that paces 48kHz Opus frames every 20ms and supports instant interruption.
fn spawn_playback_task(
    mut cmd_rx: mpsc::Receiver<PlaybackCommand>,
    outbound_tx: mpsc::Sender<OutPacket>,
    is_playing_speech: Arc<AtomicBool>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut encoder = match OpusEncoder48k::new() {
            Ok(enc) => enc,
            Err(err) => {
                tracing::error!(error = %err, "failed to create 48kHz Opus playback encoder");
                return;
            }
        };
        let mut opus_buf = [0u8; MAX_OPUS_PACKET_BYTES];
        let mut seq_id: u16 = 0;
        let mut pending: Option<PlaybackCommand> = None;

        loop {
            let cmd = match pending.take() {
                Some(cmd) => cmd,
                None => match cmd_rx.recv().await {
                    Some(cmd) => cmd,
                    None => break,
                },
            };

            match cmd {
                PlaybackCommand::Stop => {
                    is_playing_speech.store(false, Ordering::SeqCst);
                }
                PlaybackCommand::PlayOpusFrames { frames, tag } => {
                    if frames.is_empty() {
                        continue;
                    }
                    is_playing_speech.store(false, Ordering::SeqCst);
                    let interrupted = play_fixed_source(
                        OpusStreamSource::PreEncoded(frames),
                        tag,
                        &mut encoder,
                        &mut opus_buf,
                        &mut seq_id,
                        &mut cmd_rx,
                        &outbound_tx,
                        &mut pending,
                    )
                    .await;
                    if interrupted.is_none() {
                        return;
                    }
                    if !send_eos(&outbound_tx, &mut seq_id).await {
                        return;
                    }
                }
                PlaybackCommand::PlayPcm16k { pcm_16k, tag } => {
                    if pcm_16k.is_empty() {
                        continue;
                    }
                    let mut pcm_48k = resample_to_48k(&pcm_16k, 16_000);
                    let rem = pcm_48k.len() % FRAME_SAMPLES_48K;
                    if rem != 0 {
                        pcm_48k.resize(pcm_48k.len() + (FRAME_SAMPLES_48K - rem), 0);
                    }
                    is_playing_speech.store(true, Ordering::SeqCst);
                    let res = play_fixed_source(
                        OpusStreamSource::Pcm48k(pcm_48k),
                        tag,
                        &mut encoder,
                        &mut opus_buf,
                        &mut seq_id,
                        &mut cmd_rx,
                        &outbound_tx,
                        &mut pending,
                    )
                    .await;
                    is_playing_speech.store(false, Ordering::SeqCst);
                    if res.is_none() {
                        return;
                    }
                    if !send_eos(&outbound_tx, &mut seq_id).await {
                        return;
                    }
                }
                PlaybackCommand::StartPcmStream {
                    rx,
                    sample_rate,
                    tag,
                } => {
                    is_playing_speech.store(true, Ordering::SeqCst);
                    let ok = play_pcm_stream(
                        rx,
                        sample_rate,
                        tag,
                        &mut encoder,
                        &mut opus_buf,
                        &mut seq_id,
                        &mut cmd_rx,
                        &outbound_tx,
                        &mut pending,
                    )
                    .await;
                    is_playing_speech.store(false, Ordering::SeqCst);
                    if !ok {
                        return;
                    }
                    if !send_eos(&outbound_tx, &mut seq_id).await {
                        return;
                    }
                }
            }
        }
    })
}

#[allow(clippy::too_many_arguments)]
async fn play_fixed_source(
    source: OpusStreamSource,
    tag: &'static str,
    encoder: &mut OpusEncoder48k,
    opus_buf: &mut [u8; MAX_OPUS_PACKET_BYTES],
    seq_id: &mut u16,
    cmd_rx: &mut mpsc::Receiver<PlaybackCommand>,
    outbound_tx: &mpsc::Sender<OutPacket>,
    pending: &mut Option<PlaybackCommand>,
) -> Option<bool> {
    let total_frames = source.frame_count();
    tracing::info!(
        tag,
        frames = total_frames,
        duration_ms = total_frames * FRAME_MS,
        "starting 48kHz Opus playback"
    );

    let mut ticker = tokio::time::interval(Duration::from_millis(FRAME_MS as u64));
    ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);

    let mut interrupted = false;
    for idx in 0..total_frames {
        tokio::select! {
            biased;
            next_cmd = cmd_rx.recv() => {
                match next_cmd {
                    Some(PlaybackCommand::Stop) => {
                        interrupted = true;
                        break;
                    }
                    Some(replacement) => {
                        *pending = Some(replacement);
                        interrupted = true;
                        break;
                    }
                    None => return None,
                }
            }
            _ = ticker.tick() => {
                let encoded_slice = match &source {
                    OpusStreamSource::PreEncoded(pre) => Some(pre[idx].as_slice()),
                    OpusStreamSource::Pcm48k(pcm) => {
                        let start = idx * FRAME_SAMPLES_48K;
                        let frame = &pcm[start..start + FRAME_SAMPLES_48K];
                        match encoder.encode_frame(frame, opus_buf) {
                            Ok(len) => Some(&opus_buf[..len]),
                            Err(err) => {
                                tracing::warn!(error = %err, "failed to encode playback frame");
                                None
                            }
                        }
                    }
                };

                if let Some(data) = encoded_slice {
                    let pkt = OutAudio::new(&AudioData::C2S {
                        id: *seq_id,
                        codec: CodecType::OpusVoice,
                        data,
                    });
                    *seq_id = seq_id.wrapping_add(1);
                    if outbound_tx.send(pkt).await.is_err() {
                        return None;
                    }
                }
            }
        }
    }

    if interrupted {
        tracing::info!(tag, "playback interrupted");
    }
    Some(interrupted)
}

#[allow(clippy::too_many_arguments)]
async fn play_pcm_stream(
    mut rx: mpsc::Receiver<Vec<i16>>,
    sample_rate: u32,
    tag: &'static str,
    encoder: &mut OpusEncoder48k,
    opus_buf: &mut [u8; MAX_OPUS_PACKET_BYTES],
    seq_id: &mut u16,
    cmd_rx: &mut mpsc::Receiver<PlaybackCommand>,
    outbound_tx: &mpsc::Sender<OutPacket>,
    pending: &mut Option<PlaybackCommand>,
) -> bool {
    tracing::info!(tag, sample_rate, "starting streaming 48kHz Opus playback");

    let mut buffer: VecDeque<i16> = VecDeque::with_capacity(FRAME_SAMPLES_48K * 8);
    let mut frame = [0i16; FRAME_SAMPLES_48K];
    let mut stream_closed = false;
    let mut frames_sent: usize = 0;

    let mut ticker = tokio::time::interval(Duration::from_millis(FRAME_MS as u64));
    ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);

    loop {
        if stream_closed && buffer.is_empty() {
            break;
        }

        if buffer.len() < FRAME_SAMPLES_48K && !stream_closed {
            tokio::select! {
                biased;
                next_cmd = cmd_rx.recv() => {
                    match next_cmd {
                        Some(PlaybackCommand::Stop) => {
                            tracing::info!(tag, frames_sent, "streaming playback stopped");
                            return true;
                        }
                        Some(replacement) => {
                            *pending = Some(replacement);
                            tracing::info!(tag, frames_sent, "streaming playback interrupted");
                            return true;
                        }
                        None => return false,
                    }
                }
                chunk = rx.recv() => {
                    match chunk {
                        Some(pcm) if !pcm.is_empty() => {
                            let resampled = resample_to_48k(&pcm, sample_rate);
                            buffer.extend(resampled);
                            // Reset pacing ticker when resuming after an empty buffer pause.
                            ticker.reset();
                        }
                        Some(_) => {}
                        None => {
                            stream_closed = true;
                        }
                    }
                }
            }
            continue;
        }

        tokio::select! {
            biased;
            next_cmd = cmd_rx.recv() => {
                match next_cmd {
                    Some(PlaybackCommand::Stop) => {
                        tracing::info!(tag, frames_sent, "streaming playback stopped");
                        return true;
                    }
                    Some(replacement) => {
                        *pending = Some(replacement);
                        tracing::info!(tag, frames_sent, "streaming playback interrupted");
                        return true;
                    }
                    None => return false,
                }
            }
            chunk = rx.recv(), if !stream_closed => {
                match chunk {
                    Some(pcm) if !pcm.is_empty() => {
                        let resampled = resample_to_48k(&pcm, sample_rate);
                        buffer.extend(resampled);
                    }
                    Some(_) => {}
                    None => {
                        stream_closed = true;
                    }
                }
            }
            _ = ticker.tick() => {
                let take_len = buffer.len().min(FRAME_SAMPLES_48K);
                if take_len == 0 {
                    continue;
                }
                for slot in frame.iter_mut().take(take_len) {
                    *slot = buffer.pop_front().unwrap_or(0);
                }
                for slot in frame.iter_mut().skip(take_len) {
                    *slot = 0;
                }

                match encoder.encode_frame(&frame, opus_buf) {
                    Ok(len) => {
                        let pkt = OutAudio::new(&AudioData::C2S {
                            id: *seq_id,
                            codec: CodecType::OpusVoice,
                            data: &opus_buf[..len],
                        });
                        *seq_id = seq_id.wrapping_add(1);
                        frames_sent += 1;
                        if outbound_tx.send(pkt).await.is_err() {
                            return false;
                        }
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "failed to encode streaming playback frame");
                    }
                }
            }
        }
    }

    tracing::info!(
        tag,
        frames_sent,
        duration_ms = frames_sent * FRAME_MS,
        "finished streaming 48kHz Opus playback"
    );
    true
}

async fn send_eos(outbound_tx: &mpsc::Sender<OutPacket>, seq_id: &mut u16) -> bool {
    let end_pkt = OutAudio::new(&AudioData::C2S {
        id: *seq_id,
        codec: CodecType::OpusVoice,
        data: &[],
    });
    *seq_id = seq_id.wrapping_add(1);
    outbound_tx.send(end_pkt).await.is_ok()
}

enum OpusStreamSource {
    PreEncoded(Arc<Vec<Vec<u8>>>),
    Pcm48k(Vec<i16>),
}

impl OpusStreamSource {
    fn frame_count(&self) -> usize {
        match self {
            Self::PreEncoded(frames) => frames.len(),
            Self::Pcm48k(pcm) => pcm.len() / FRAME_SAMPLES_48K,
        }
    }
}
