use std::sync::Arc;

use anyhow::Result;

use super::codec::OpusEncoder48k;
use super::{ENCODE_SAMPLE_RATE, FRAME_SAMPLES_48K, MAX_OPUS_PACKET_BYTES};

/// Pre-encoded 48kHz Opus frames paired with raw 48kHz PCM for dynamic volume scaling.
#[derive(Debug, Clone)]
pub struct PreEncodedOpus {
    pub frames: Arc<Vec<Vec<u8>>>,
    pub pcm_48k: Arc<Vec<i16>>,
}

/// Synthesize and pre-encode a crisp ~180ms wake chime ("ding") as 48kHz Opus frames.
pub fn build_wake_chime() -> Result<PreEncodedOpus> {
    const CHIME_FRAMES: usize = 9; // 9 * 20ms = 180ms
    let total_samples = CHIME_FRAMES * FRAME_SAMPLES_48K;
    let mut pcm = vec![0i16; total_samples];

    let attack_samples = (ENCODE_SAMPLE_RATE as f32) * 0.005;
    for (idx, sample) in pcm.iter_mut().enumerate() {
        let t = idx as f32 / ENCODE_SAMPLE_RATE as f32;
        let attack = ((idx as f32) / attack_samples).min(1.0);
        let decay = (-t * 18.0).exp();
        let env = attack * decay;
        let tone = (2.0 * std::f32::consts::PI * 880.0 * t).sin()
            + 0.35 * (2.0 * std::f32::consts::PI * 1760.0 * t).sin();
        let val = (tone * env * 0.25 * 32767.0)
            .round()
            .clamp(-32768.0, 32767.0);
        *sample = val as i16;
    }

    encode_pcm_48k(&pcm)
}

/// Synthesize a gentle ~260ms two-note thinking chime played before slow tool calls.
pub fn build_thinking_chime() -> Result<PreEncodedOpus> {
    const THINK_FRAMES: usize = 13; // 13 * 20ms = 260ms
    let total_samples = THINK_FRAMES * FRAME_SAMPLES_48K;
    let mut pcm = vec![0i16; total_samples];

    let pip_len = (ENCODE_SAMPLE_RATE as f32) * 0.09;
    let second_start = (ENCODE_SAMPLE_RATE as f32) * 0.13;
    let attack = (ENCODE_SAMPLE_RATE as f32) * 0.006;

    for (idx, sample) in pcm.iter_mut().enumerate() {
        let f = idx as f32;
        let val = if f < pip_len {
            let t = f / ENCODE_SAMPLE_RATE as f32;
            let env = (f / attack).min(1.0) * (-t * 24.0).exp();
            (2.0 * std::f32::consts::PI * 587.33 * t).sin() * env * 0.18
        } else if f >= second_start && f < second_start + pip_len {
            let local = f - second_start;
            let t = local / ENCODE_SAMPLE_RATE as f32;
            let env = (local / attack).min(1.0) * (-t * 24.0).exp();
            (2.0 * std::f32::consts::PI * 783.99 * t).sin() * env * 0.18
        } else {
            0.0
        };
        *sample = (val * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
    }

    encode_pcm_48k(&pcm)
}

fn encode_pcm_48k(pcm: &[i16]) -> Result<PreEncodedOpus> {
    let mut encoder = OpusEncoder48k::new()?;
    let mut opus_buf = [0u8; MAX_OPUS_PACKET_BYTES];
    let mut frames = Vec::with_capacity(pcm.len() / FRAME_SAMPLES_48K);
    for frame in pcm.as_chunks::<FRAME_SAMPLES_48K>().0 {
        let len = encoder.encode_frame(frame, &mut opus_buf)?;
        frames.push(opus_buf[..len].to_vec());
    }

    Ok(PreEncodedOpus {
        frames: Arc::new(frames),
        pcm_48k: Arc::new(pcm.to_vec()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::codec::OpusDecoder16k;
    use crate::audio::FRAME_SAMPLES_16K;

    #[test]
    fn wake_and_thinking_chimes_preencode_and_decode_cleanly() {
        let wake = build_wake_chime().unwrap();
        assert_eq!(wake.frames.len(), 9);
        assert_eq!(wake.pcm_48k.len(), 9 * FRAME_SAMPLES_48K);

        let think = build_thinking_chime().unwrap();
        assert_eq!(think.frames.len(), 13);
        assert_eq!(think.pcm_48k.len(), 13 * FRAME_SAMPLES_48K);

        let mut decoder = OpusDecoder16k::new().unwrap();
        for frames in [&wake.frames, &think.frames] {
            let mut energy: u64 = 0;
            for frame in frames.iter() {
                assert!(!frame.is_empty());
                let decoded = decoder.decode(frame).unwrap();
                assert_eq!(decoded.len(), FRAME_SAMPLES_16K);
                energy += decoded
                    .iter()
                    .map(|&s| (s as i32).unsigned_abs() as u64)
                    .sum::<u64>();
            }
            assert!(energy > 0);
        }
    }
}
