use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio::time::MissedTickBehavior;
use tsproto_packets::packets::{AudioData, CodecType, OutAudio, OutPacket};

use super::codec::OpusEncoder48k;
use super::{upsample_16k_to_48k, FRAME_MS, FRAME_SAMPLES_48K, MAX_OPUS_PACKET_BYTES};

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

            let (frames, tag, track_speech) = match cmd {
                PlaybackCommand::Stop => {
                    is_playing_speech.store(false, Ordering::SeqCst);
                    continue;
                }
                PlaybackCommand::PlayOpusFrames { frames, tag } => {
                    if frames.is_empty() {
                        continue;
                    }
                    is_playing_speech.store(false, Ordering::SeqCst);
                    (OpusStreamSource::PreEncoded(frames), tag, false)
                }
                PlaybackCommand::PlayPcm16k { pcm_16k, tag } => {
                    if pcm_16k.is_empty() {
                        continue;
                    }
                    let mut pcm_48k = upsample_16k_to_48k(&pcm_16k);
                    let rem = pcm_48k.len() % FRAME_SAMPLES_48K;
                    if rem != 0 {
                        pcm_48k.resize(pcm_48k.len() + (FRAME_SAMPLES_48K - rem), 0);
                    }
                    is_playing_speech.store(true, Ordering::SeqCst);
                    (OpusStreamSource::Pcm48k(pcm_48k), tag, true)
                }
            };

            let total_frames = frames.frame_count();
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
                                pending = Some(replacement);
                                interrupted = true;
                                break;
                            }
                            None => {
                                is_playing_speech.store(false, Ordering::SeqCst);
                                return;
                            }
                        }
                    }
                    _ = ticker.tick() => {
                        let encoded_slice = match &frames {
                            OpusStreamSource::PreEncoded(pre) => Some(pre[idx].as_slice()),
                            OpusStreamSource::Pcm48k(pcm) => {
                                let start = idx * FRAME_SAMPLES_48K;
                                let frame = &pcm[start..start + FRAME_SAMPLES_48K];
                                match encoder.encode_frame(frame, &mut opus_buf) {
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
                                id: seq_id,
                                codec: CodecType::OpusVoice,
                                data,
                            });
                            seq_id = seq_id.wrapping_add(1);
                            if outbound_tx.send(pkt).await.is_err() {
                                is_playing_speech.store(false, Ordering::SeqCst);
                                return;
                            }
                        }
                    }
                }
            }

            if track_speech {
                is_playing_speech.store(false, Ordering::SeqCst);
            }

            // Send empty Opus stop packet so TS3 turns off the bot's talk indicator.
            let end_pkt = OutAudio::new(&AudioData::C2S {
                id: seq_id,
                codec: CodecType::OpusVoice,
                data: &[],
            });
            seq_id = seq_id.wrapping_add(1);
            if outbound_tx.send(end_pkt).await.is_err() {
                break;
            }

            if interrupted {
                tracing::info!(tag, "playback interrupted");
            }
        }
    })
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
