pub mod chime;
pub mod codec;
pub mod history;
pub mod kws;
pub mod perception;
pub mod playback;
pub mod wav;

pub const DECODE_SAMPLE_RATE: usize = 16_000;
pub const ENCODE_SAMPLE_RATE: usize = 48_000;
pub const FRAME_MS: usize = 20;
pub const FRAME_SAMPLES_16K: usize = DECODE_SAMPLE_RATE * FRAME_MS / 1_000;
pub const FRAME_SAMPLES_48K: usize = ENCODE_SAMPLE_RATE * FRAME_MS / 1_000;
pub const MAX_DECODE_SAMPLES_16K: usize = DECODE_SAMPLE_RATE * 120 / 1_000;
pub const MAX_OPUS_PACKET_BYTES: usize = 1_275;

/// Resample mono `i16` PCM from `src_rate` to 48kHz.
pub fn resample_to_48k(input: &[i16], src_rate: u32) -> Vec<i16> {
    if input.is_empty() {
        return Vec::new();
    }
    match src_rate {
        48_000 => input.to_vec(),
        16_000 => upsample_16k_to_48k(input),
        24_000 => upsample_24k_to_48k(input),
        _ => resample_linear(input, src_rate, ENCODE_SAMPLE_RATE as u32),
    }
}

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

/// Upsample 24kHz mono PCM to 48kHz mono PCM (exact 2x) via Catmull-Rom midpoint interpolation.
fn upsample_24k_to_48k(input: &[i16]) -> Vec<i16> {
    let len = input.len();
    let mut out = Vec::with_capacity(len * 2);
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
        let mid = catmull_rom(p0, p1, p2, p3, 0.5);
        out.push(mid.round().clamp(-32768.0, 32767.0) as i16);
    }
    out
}

fn resample_linear(input: &[i16], src_rate: u32, dst_rate: u32) -> Vec<i16> {
    if src_rate == 0 || input.is_empty() {
        return Vec::new();
    }
    let out_len = ((input.len() as u64 * dst_rate as u64) / src_rate as u64).max(1) as usize;
    let mut out = Vec::with_capacity(out_len);
    let ratio = src_rate as f64 / dst_rate as f64;
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = (pos.floor() as usize).min(input.len() - 1);
        let next = (idx + 1).min(input.len() - 1);
        let frac = pos - idx as f64;
        let val = input[idx] as f64 * (1.0 - frac) + input[next] as f64 * frac;
        out.push(val.round().clamp(-32768.0, 32767.0) as i16);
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
    fn resample_24k_and_48k() {
        let input = vec![100_i16; 480];
        assert_eq!(resample_to_48k(&input, 48_000).len(), 480);
        assert_eq!(resample_to_48k(&input, 24_000).len(), 960);
        assert!(upsample_16k_to_48k(&[]).is_empty());
    }
}
