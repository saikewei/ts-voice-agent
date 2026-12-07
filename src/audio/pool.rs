use std::collections::HashMap;
use std::time::{Duration, Instant};

use anyhow::Result;
use tsclientlib::ClientId;
use tsproto_packets::packets::CodecType;

use super::codec::OpusDecoder16k;
use super::{DECODE_SAMPLE_RATE, FRAME_SAMPLES_16K};

/// Ignore ultra-short mic clicks shorter than 100ms at 16kHz.
const MIN_UTTERANCE_SAMPLES_16K: usize = DECODE_SAMPLE_RATE / 10;
const MAX_PLC_FRAMES: usize = 2;
const LATE_PACKET_WINDOW: u16 = 50;

/// Captured 16kHz mono utterance ready for echo playback or downstream AI processing.
#[derive(Debug, Clone)]
pub struct RecordedUtterance {
    pub client_id: ClientId,
    pub is_whisper: bool,
    pub pcm_16k: Vec<i16>,
}

struct SpeakerSlot {
    decoder: OpusDecoder16k,
    last_seq_id: Option<u16>,
    last_packet_at: Instant,
    is_whisper: bool,
    recording: Vec<i16>,
}

/// Manages per-speaker lazy Opus decoders and Phase 1 echo capture buffers.
pub struct SpeakerPool {
    slots: HashMap<ClientId, SpeakerSlot>,
    idle_timeout: Duration,
    echo_mode: bool,
    echo_max_samples: usize,
    silence_flush: Duration,
}

impl SpeakerPool {
    pub fn new(
        idle_timeout: Duration,
        echo_mode: bool,
        echo_max_secs: u64,
        silence_flush: Duration,
    ) -> Self {
        Self {
            slots: HashMap::new(),
            idle_timeout,
            echo_mode,
            echo_max_samples: (echo_max_secs as usize) * DECODE_SAMPLE_RATE,
            silence_flush,
        }
    }

    pub fn active_decoders(&self) -> usize {
        self.slots.len()
    }

    pub fn clear(&mut self) {
        self.slots.clear();
    }

    /// Process one incoming TS3 audio packet for `client_id`.
    pub fn on_packet(
        &mut self,
        client_id: ClientId,
        seq_id: u16,
        is_whisper: bool,
        codec: CodecType,
        payload: &[u8],
        now: Instant,
    ) -> Result<Option<RecordedUtterance>> {
        if codec != CodecType::OpusVoice && codec != CodecType::OpusMusic {
            return Ok(None);
        }

        // TS3 signals end-of-stream with an empty or 1-byte packet.
        if payload.len() <= 1 {
            if let Some(slot) = self.slots.get_mut(&client_id) {
                slot.last_seq_id = None;
                slot.last_packet_at = now;
                return Ok(take_if_ready(slot, client_id));
            }
            return Ok(None);
        }

        if let std::collections::hash_map::Entry::Vacant(entry) = self.slots.entry(client_id) {
            let decoder = OpusDecoder16k::new()?;
            entry.insert(SpeakerSlot {
                decoder,
                last_seq_id: None,
                last_packet_at: now,
                is_whisper,
                recording: Vec::new(),
            });
            tracing::debug!(
                ?client_id,
                active_decoders = self.active_decoders(),
                "created lazy 16kHz Opus decoder"
            );
        }

        let slot = self.slots.get_mut(&client_id).expect("slot just inserted");

        if let Some(prev) = slot.last_seq_id {
            let diff = seq_id.wrapping_sub(prev);
            if diff == 0 || diff > u16::MAX - LATE_PACKET_WINDOW {
                // Duplicate or out-of-order late packet.
                return Ok(None);
            }
            if diff > 1 {
                let lost = ((diff - 1) as usize).min(MAX_PLC_FRAMES);
                for _ in 0..lost {
                    if let Ok(plc) = slot.decoder.decode_plc(FRAME_SAMPLES_16K) {
                        if self.echo_mode {
                            slot.recording.extend_from_slice(plc);
                        }
                    }
                }
            }
        }

        slot.last_seq_id = Some(seq_id);
        slot.last_packet_at = now;
        slot.is_whisper = is_whisper;

        let pcm = slot.decoder.decode(payload)?;
        if !self.echo_mode {
            return Ok(None);
        }

        slot.recording.extend_from_slice(pcm);
        if slot.recording.len() >= self.echo_max_samples {
            slot.recording.truncate(self.echo_max_samples);
            let pcm_16k = std::mem::take(&mut slot.recording);
            return Ok(Some(RecordedUtterance {
                client_id,
                is_whisper: slot.is_whisper,
                pcm_16k,
            }));
        }

        Ok(None)
    }

    /// Flush paused utterances and recycle idle decoders after `idle_timeout`.
    pub fn tick(&mut self, now: Instant) -> Vec<RecordedUtterance> {
        let mut flushed = Vec::new();
        let mut to_remove = Vec::new();

        for (&client_id, slot) in self.slots.iter_mut() {
            let elapsed = now.saturating_duration_since(slot.last_packet_at);
            if !slot.recording.is_empty() && elapsed >= self.silence_flush {
                slot.last_seq_id = None;
                if let Some(utt) = take_if_ready(slot, client_id) {
                    flushed.push(utt);
                }
            }
            if slot.recording.is_empty() && elapsed >= self.idle_timeout {
                to_remove.push(client_id);
            }
        }

        for client_id in to_remove {
            self.slots.remove(&client_id);
            tracing::debug!(
                ?client_id,
                active_decoders = self.active_decoders(),
                "recycled idle Opus decoder"
            );
        }

        flushed
    }
}

fn take_if_ready(slot: &mut SpeakerSlot, client_id: ClientId) -> Option<RecordedUtterance> {
    if slot.recording.len() >= MIN_UTTERANCE_SAMPLES_16K {
        let pcm_16k = std::mem::take(&mut slot.recording);
        Some(RecordedUtterance {
            client_id,
            is_whisper: slot.is_whisper,
            pcm_16k,
        })
    } else {
        slot.recording.clear();
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::codec::OpusEncoder48k;
    use crate::audio::{FRAME_SAMPLES_48K, MAX_OPUS_PACKET_BYTES};

    fn make_opus_frame(
        encoder: &mut OpusEncoder48k,
        out: &mut [u8; MAX_OPUS_PACKET_BYTES],
    ) -> Vec<u8> {
        let pcm = vec![1500i16; FRAME_SAMPLES_48K];
        let len = encoder.encode_frame(&pcm, out).unwrap();
        out[..len].to_vec()
    }

    #[test]
    fn captures_and_caps_at_echo_max_then_recycles_idle_decoder() {
        let mut encoder = OpusEncoder48k::new().unwrap();
        let mut out = [0u8; MAX_OPUS_PACKET_BYTES];
        let payload = make_opus_frame(&mut encoder, &mut out);

        let mut pool = SpeakerPool::new(
            Duration::from_secs(3),
            true,
            1, // 1 second = 16000 samples = 50 frames of 20ms
            Duration::from_millis(700),
        );

        let t0 = Instant::now();
        let cid = ClientId(7);
        let mut captured = None;
        for seq in 0..50u16 {
            let now = t0 + Duration::from_millis(seq as u64 * 20);
            if let Some(utt) = pool
                .on_packet(cid, seq, false, CodecType::OpusVoice, &payload, now)
                .unwrap()
            {
                captured = Some(utt);
                break;
            }
        }

        let utt = captured.expect("should flush when reaching max duration");
        assert_eq!(utt.client_id, cid);
        assert_eq!(utt.pcm_16k.len(), DECODE_SAMPLE_RATE);
        assert_eq!(pool.active_decoders(), 1);

        // Idle for 3s recycles the decoder.
        let flushed = pool.tick(t0 + Duration::from_secs(5));
        assert!(flushed.is_empty());
        assert_eq!(pool.active_decoders(), 0);
    }

    #[test]
    fn flushes_on_end_of_stream_packet() {
        let mut encoder = OpusEncoder48k::new().unwrap();
        let mut out = [0u8; MAX_OPUS_PACKET_BYTES];
        let payload = make_opus_frame(&mut encoder, &mut out);

        let mut pool =
            SpeakerPool::new(Duration::from_secs(3), true, 3, Duration::from_millis(700));

        let t0 = Instant::now();
        let cid = ClientId(42);
        // Send 10 frames (200ms > 100ms minimum).
        for seq in 0..10u16 {
            assert!(pool
                .on_packet(
                    cid,
                    seq,
                    true,
                    CodecType::OpusVoice,
                    &payload,
                    t0 + Duration::from_millis(seq as u64 * 20),
                )
                .unwrap()
                .is_none());
        }

        let utt = pool
            .on_packet(
                cid,
                10,
                true,
                CodecType::OpusVoice,
                &[],
                t0 + Duration::from_millis(200),
            )
            .unwrap()
            .expect("empty stop packet should flush utterance");
        assert!(utt.is_whisper);
        assert_eq!(utt.pcm_16k.len(), 10 * FRAME_SAMPLES_16K);
    }
}
