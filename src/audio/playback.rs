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
    PlayPcm16k(Vec<i16>),
    Stop,
}

/// Spawn a task that paces 16kHz mono PCM out as 48kHz Opus frames every 20ms.
pub fn spawn_playback_task(
    mut cmd_rx: mpsc::Receiver<PlaybackCommand>,
    outbound_tx: mpsc::Sender<OutPacket>,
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

        let mut pending: Option<Vec<i16>> = None;

        loop {
            let next_pcm = match pending.take() {
                Some(pcm) => pcm,
                None => match cmd_rx.recv().await {
                    Some(PlaybackCommand::PlayPcm16k(pcm)) => pcm,
                    Some(PlaybackCommand::Stop) => continue,
                    None => break,
                },
            };

            if next_pcm.is_empty() {
                continue;
            }

            let mut pcm_48k = upsample_16k_to_48k(&next_pcm);
            let rem = pcm_48k.len() % FRAME_SAMPLES_48K;
            if rem != 0 {
                pcm_48k.resize(pcm_48k.len() + (FRAME_SAMPLES_48K - rem), 0);
            }

            let total_frames = pcm_48k.len() / FRAME_SAMPLES_48K;
            tracing::info!(
                frames = total_frames,
                duration_ms = total_frames * FRAME_MS,
                "starting 48kHz Opus playback"
            );

            let mut ticker = tokio::time::interval(Duration::from_millis(FRAME_MS as u64));
            ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);

            let mut interrupted = false;
            for frame in pcm_48k.as_chunks::<FRAME_SAMPLES_48K>().0 {
                tokio::select! {
                    biased;
                    cmd = cmd_rx.recv() => {
                        match cmd {
                            Some(PlaybackCommand::PlayPcm16k(replacement)) => {
                                pending = Some(replacement);
                                interrupted = true;
                                break;
                            }
                            Some(PlaybackCommand::Stop) => {
                                interrupted = true;
                                break;
                            }
                            None => {
                                return;
                            }
                        }
                    }
                    _ = ticker.tick() => {
                        match encoder.encode_frame(frame, &mut opus_buf) {
                            Ok(len) => {
                                let pkt = OutAudio::new(&AudioData::C2S {
                                    id: seq_id,
                                    codec: CodecType::OpusVoice,
                                    data: &opus_buf[..len],
                                });
                                seq_id = seq_id.wrapping_add(1);
                                if outbound_tx.send(pkt).await.is_err() {
                                    return;
                                }
                            }
                            Err(err) => {
                                tracing::warn!(error = %err, "failed to encode playback frame");
                            }
                        }
                    }
                }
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
                tracing::debug!("playback interrupted by newer command");
            }
        }
    })
}
