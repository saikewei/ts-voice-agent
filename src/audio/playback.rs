use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio::time::MissedTickBehavior;
use tsproto_packets::packets::{AudioData, CodecType, OutAudio, OutPacket};

use super::chime::PreEncodedOpus;
use super::codec::OpusEncoder48k;
use super::{resample_to_48k, FRAME_MS, FRAME_SAMPLES_48K, MAX_OPUS_PACKET_BYTES};

/// Unity-gain reference volume matching CosyVoice's default `volume: 50`.
pub const REFERENCE_VOLUME: u8 = 50;

/// Scale mono `i16` PCM samples in-place for `volume` (`0..=100`, where `50` is unity 1.0x).
pub fn scale_pcm_for_volume(samples: &mut [i16], volume: u8) {
    let vol = volume.min(100);
    if vol == REFERENCE_VOLUME || samples.is_empty() {
        return;
    }
    if vol == 0 {
        samples.fill(0);
        return;
    }

    let gain = vol as f32 / REFERENCE_VOLUME as f32;
    for sample in samples {
        let norm = (*sample as f32 / 32768.0) * gain;
        let shaped = if gain > 1.0 {
            soft_limit(norm)
        } else {
            norm.clamp(-1.0, 1.0)
        };
        *sample = (shaped * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
    }
}

#[inline]
fn soft_limit(x: f32) -> f32 {
    const KNEE: f32 = 0.85;
    const HEADROOM: f32 = 1.0 - KNEE;
    let abs = x.abs();
    if abs <= KNEE {
        x
    } else {
        let excess = (abs - KNEE) / HEADROOM;
        x.signum() * (KNEE + HEADROOM * excess.tanh())
    }
}

/// Commands accepted by the paced 48kHz Opus playback task.
#[derive(Debug)]
pub enum PlaybackCommand {
    PlayOpusFrames {
        chime: PreEncodedOpus,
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
    pub fn spawn(
        outbound_tx: mpsc::Sender<OutPacket>,
        is_playing_speech: Arc<AtomicBool>,
        volume: Arc<AtomicU8>,
    ) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel(16);
        is_playing_speech.store(false, Ordering::SeqCst);
        let join = spawn_playback_task(cmd_rx, outbound_tx, is_playing_speech, volume);
        Self { cmd_tx, join }
    }

    pub fn play_chime(&self, chime: &PreEncodedOpus, tag: &'static str) {
        if let Err(err) = self.cmd_tx.try_send(PlaybackCommand::PlayOpusFrames {
            chime: chime.clone(),
            tag,
        }) {
            tracing::warn!(error = %err, tag, "failed to enqueue Opus chime");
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
    volume: Arc<AtomicU8>,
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
                PlaybackCommand::PlayOpusFrames { chime, tag } => {
                    if chime.frames.is_empty() {
                        continue;
                    }
                    is_playing_speech.store(false, Ordering::SeqCst);
                    let interrupted = play_fixed_source(
                        OpusStreamSource::Chime(chime),
                        tag,
                        &volume,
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
                        &volume,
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
                        &volume,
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
    volume: &AtomicU8,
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

    let mut frame_buf = [0i16; FRAME_SAMPLES_48K];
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
                let vol = volume.load(Ordering::Relaxed);
                let encoded_slice = match &source {
                    OpusStreamSource::Chime(chime) => {
                        if vol == 0 {
                            None
                        } else if vol == REFERENCE_VOLUME {
                            Some(chime.frames[idx].as_slice())
                        } else {
                            let start = idx * FRAME_SAMPLES_48K;
                            if start + FRAME_SAMPLES_48K <= chime.pcm_48k.len() {
                                frame_buf.copy_from_slice(&chime.pcm_48k[start..start + FRAME_SAMPLES_48K]);
                                scale_pcm_for_volume(&mut frame_buf, vol);
                                match encoder.encode_frame(&frame_buf, opus_buf) {
                                    Ok(len) => Some(&opus_buf[..len]),
                                    Err(err) => {
                                        tracing::warn!(error = %err, "failed to encode scaled chime frame");
                                        None
                                    }
                                }
                            } else {
                                Some(chime.frames[idx].as_slice())
                            }
                        }
                    }
                    OpusStreamSource::Pcm48k(pcm) => {
                        let start = idx * FRAME_SAMPLES_48K;
                        frame_buf.copy_from_slice(&pcm[start..start + FRAME_SAMPLES_48K]);
                        scale_pcm_for_volume(&mut frame_buf, vol);
                        match encoder.encode_frame(&frame_buf, opus_buf) {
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
    volume: &AtomicU8,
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
                scale_pcm_for_volume(&mut frame, volume.load(Ordering::Relaxed));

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
    Chime(PreEncodedOpus),
    Pcm48k(Vec<i16>),
}

impl OpusStreamSource {
    fn frame_count(&self) -> usize {
        match self {
            Self::Chime(chime) => chime.frames.len(),
            Self::Pcm48k(pcm) => pcm.len() / FRAME_SAMPLES_48K,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scales_pcm_for_volume_with_passthrough_mute_and_soft_limiter() {
        let base = vec![10_000_i16, -10_000, 20_000, -30_000];

        // Volume 50 -> exact bit-for-bit passthrough.
        let mut passthrough = base.clone();
        scale_pcm_for_volume(&mut passthrough, 50);
        assert_eq!(passthrough, base);

        // Volume 0 -> silence.
        let mut muted = base.clone();
        scale_pcm_for_volume(&mut muted, 0);
        assert!(muted.iter().all(|&s| s == 0));

        // Volume 25 -> ~0.5x amplitude.
        let mut half = base.clone();
        scale_pcm_for_volume(&mut half, 25);
        assert!((half[0] - 5_000).abs() <= 1);
        assert!((half[1] + 5_000).abs() <= 1);

        // Volume 100 -> 2.0x boost on normal peaks, soft-limited without wrapping on high peaks.
        let mut boosted = base.clone();
        scale_pcm_for_volume(&mut boosted, 100);
        assert!((boosted[0] - 20_000).abs() <= 2);
        assert!((boosted[1] + 20_000).abs() <= 2);
        assert!(boosted[2] > 28_000 && boosted[2] < i16::MAX);
        assert!(boosted[3] < -30_000 && boosted[3] >= -32_767);
    }
}
