use std::sync::Arc;

use anyhow::Result;

use super::codec::OpusEncoder48k;
use super::{ENCODE_SAMPLE_RATE, FRAME_SAMPLES_48K, MAX_OPUS_PACKET_BYTES};

/// Pre-encoded 48kHz Opus frames ready to push at 20ms intervals with zero encode cost.
#[derive(Debug, Clone)]
pub struct PreEncodedOpus {
    pub frames: Arc<Vec<Vec<u8>>>,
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

    let mut encoder = OpusEncoder48k::new()?;
    let mut opus_buf = [0u8; MAX_OPUS_PACKET_BYTES];
    let mut frames = Vec::with_capacity(CHIME_FRAMES);
    for frame in pcm.as_chunks::<FRAME_SAMPLES_48K>().0 {
        let len = encoder.encode_frame(frame, &mut opus_buf)?;
        frames.push(opus_buf[..len].to_vec());
    }

    Ok(PreEncodedOpus {
        frames: Arc::new(frames),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::codec::OpusDecoder16k;
    use crate::audio::FRAME_SAMPLES_16K;

    #[test]
    fn wake_chime_preencodes_and_decodes_cleanly() {
        let chime = build_wake_chime().unwrap();
        assert_eq!(chime.frames.len(), 9);

        let mut decoder = OpusDecoder16k::new().unwrap();
        let mut energy: u64 = 0;
        for frame in chime.frames.iter() {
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
