use anyhow::{bail, Context, Result};

use crate::audio::codec::{OpusDecoder16k, OpusEncoder48k};
use crate::audio::{
    upsample_16k_to_48k, FRAME_SAMPLES_16K, FRAME_SAMPLES_48K, MAX_OPUS_PACKET_BYTES,
};

/// Offline self-test executed by `--smoke-test` inside CI (`--network none`).
pub fn run() -> Result<()> {
    let mut encoder = OpusEncoder48k::new()?;
    let mut decoder = OpusDecoder16k::new()?;

    let mut opus_buf = [0u8; MAX_OPUS_PACKET_BYTES];
    let mut total_energy: u64 = 0;

    // Encode 5x20ms (100ms) of a 440Hz sine wave at 48kHz, decode directly at 16kHz,
    // upsample back to 48kHz, and re-encode to confirm full Opus/PCM roundtrip.
    for frame_idx in 0..5usize {
        let mut pcm_48k = [0i16; FRAME_SAMPLES_48K];
        for (i, sample) in pcm_48k.iter_mut().enumerate() {
            let t = (frame_idx * FRAME_SAMPLES_48K + i) as f32 / 48_000.0;
            *sample = ((2.0 * std::f32::consts::PI * 440.0 * t).sin() * 12_000.0) as i16;
        }

        let encoded_len = encoder.encode_frame(&pcm_48k, &mut opus_buf)?;
        if encoded_len == 0 {
            bail!("Opus encoder produced empty frame");
        }

        let decoded_16k = decoder.decode(&opus_buf[..encoded_len])?;
        if decoded_16k.len() != FRAME_SAMPLES_16K {
            bail!(
                "expected {} samples at 16kHz, got {}",
                FRAME_SAMPLES_16K,
                decoded_16k.len()
            );
        }

        total_energy += decoded_16k
            .iter()
            .map(|&s| (s as i32).unsigned_abs() as u64)
            .sum::<u64>();

        let upsampled = upsample_16k_to_48k(decoded_16k);
        if upsampled.len() != FRAME_SAMPLES_48K {
            bail!(
                "expected {} upsampled samples, got {}",
                FRAME_SAMPLES_48K,
                upsampled.len()
            );
        }

        let reencoded_len = encoder.encode_frame(&upsampled, &mut opus_buf)?;
        if reencoded_len == 0 {
            bail!("Opus re-encoder produced empty frame");
        }
    }

    if total_energy == 0 {
        bail!("decoded audio energy was unexpectedly zero");
    }

    // Verify sherpa-onnx and ONNX Runtime shared libraries load and respond without model files.
    let sherpa_ver = sherpa_onnx::version();
    let ort_ver = sherpa_onnx::onnxruntime_version();
    if sherpa_ver.is_empty() || ort_ver.is_empty() {
        bail!("sherpa-onnx or onnxruntime version string is empty");
    }

    let cbuf = sherpa_onnx::CircularBuffer::new(1_600)
        .context("failed to allocate sherpa-onnx CircularBuffer")?;
    let zeros = vec![0.0_f32; FRAME_SAMPLES_16K];
    cbuf.push(&zeros);
    if cbuf.size() != FRAME_SAMPLES_16K as i32 {
        bail!(
            "unexpected sherpa-onnx CircularBuffer size: {}",
            cbuf.size()
        );
    }
    cbuf.pop(FRAME_SAMPLES_16K as i32);
    if cbuf.size() != 0 {
        bail!("sherpa-onnx CircularBuffer failed to pop samples");
    }

    tracing::info!(
        total_energy,
        sherpa_onnx_version = sherpa_ver,
        onnxruntime_version = ort_ver,
        "event=smoke_test_passed libopus_roundtrip=ok"
    );
    Ok(())
}
