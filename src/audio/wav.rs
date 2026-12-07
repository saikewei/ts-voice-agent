use base64::prelude::*;

/// Encode 16-bit signed PCM samples into an in-memory WAV container (44-byte RIFF header).
pub fn pcm16_to_wav(pcm: &[i16], sample_rate: u32, channels: u16) -> Vec<u8> {
    let data_bytes = (pcm.len() * 2) as u32;
    let riff_size = 36_u32.saturating_add(data_bytes);
    let byte_rate = sample_rate
        .saturating_mul(channels as u32)
        .saturating_mul(2);
    let block_align = channels.saturating_mul(2);

    let mut out = Vec::with_capacity(44 + pcm.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes()); // PCM fmt chunk size
    out.extend_from_slice(&1_u16.to_le_bytes()); // AudioFormat = 1 (PCM)
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16_u16.to_le_bytes()); // BitsPerSample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());

    for &sample in pcm {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

/// Encode mono 16-bit PCM into a DashScope-compatible `data:audio/wav;base64,...` URI.
pub fn pcm16_to_wav_data_uri(pcm: &[i16], sample_rate: u32) -> String {
    let wav = pcm16_to_wav(pcm, sample_rate, 1);
    let mut uri = String::from("data:audio/wav;base64,");
    BASE64_STANDARD.encode_string(&wav, &mut uri);
    uri
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_valid_44_byte_wav_header_and_data_uri() {
        let pcm = [0_i16, 1000, -1000, 32767];
        let wav = pcm16_to_wav(&pcm, 16_000, 1);
        assert_eq!(wav.len(), 44 + 8);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 8);
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 16_000);

        let uri = pcm16_to_wav_data_uri(&pcm, 16_000);
        assert!(uri.starts_with("data:audio/wav;base64,"));
        let decoded = BASE64_STANDARD
            .decode(uri.strip_prefix("data:audio/wav;base64,").unwrap())
            .unwrap();
        assert_eq!(decoded, wav);
    }
}
