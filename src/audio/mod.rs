pub mod chime;
pub mod codec;
pub mod kws;
pub mod perception;
pub mod playback;

pub const DECODE_SAMPLE_RATE: usize = 16_000;
pub const ENCODE_SAMPLE_RATE: usize = 48_000;
pub const FRAME_MS: usize = 20;
pub const FRAME_SAMPLES_16K: usize = DECODE_SAMPLE_RATE * FRAME_MS / 1_000;
pub const FRAME_SAMPLES_48K: usize = ENCODE_SAMPLE_RATE * FRAME_MS / 1_000;
pub const MAX_DECODE_SAMPLES_16K: usize = DECODE_SAMPLE_RATE * 120 / 1_000;
pub const MAX_OPUS_PACKET_BYTES: usize = 1_275;

/// Upsample 16kHz mono PCM to 48kHz mono PCM (exact 3x) via Catmull-Rom interpolation.
pub fn upsample_16k_to_48k(input: &[i16]) -> Vec<i16> {
    if input.is_empty() {
        return Vec::new();
    }

    let len = input.len();
    let mut out = Vec::with_capacity(len * 3);
    let sample_at = |idx: isize| -> f32 {
        let clamped = idx.clamp(0, (len - 1) as isize) as usize;
        input[clamped] as f32
    };

    for (i, &sample) in input.iter().enumerate() {
        let idx = i as isize;
        let p0 = sample_at(idx - 1);
        let p1 = sample as f32;
        let p2 = sample_at(idx + 1);
        let p3 = sample_at(idx + 2);

        out.push(sample);
        for step in [1.0_f32 / 3.0, 2.0_f32 / 3.0] {
            let interpolated = catmull_rom(p0, p1, p2, p3, step);
            out.push(interpolated.round().clamp(-32768.0, 32767.0) as i16);
        }
    }

    out
}

#[inline]
fn catmull_rom(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upsample_preserves_length_and_bounds() {
        let input: Vec<i16> = (0..FRAME_SAMPLES_16K)
            .map(|i| {
                let t = i as f32 / DECODE_SAMPLE_RATE as f32;
                ((2.0 * std::f32::consts::PI * 440.0 * t).sin() * 20_000.0) as i16
            })
            .collect();

        let out = upsample_16k_to_48k(&input);
        assert_eq!(out.len(), FRAME_SAMPLES_48K);
        assert_eq!(out[0], input[0]);
        assert!(out.iter().any(|&s| s.abs() > 1_000));
    }

    #[test]
    fn upsample_empty_returns_empty() {
        assert!(upsample_16k_to_48k(&[]).is_empty());
    }
}
