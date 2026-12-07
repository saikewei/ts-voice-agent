use std::convert::TryFrom;

use anyhow::{bail, Context, Result};
use audiopus::coder::{Decoder, Encoder};
use audiopus::packet::Packet;
use audiopus::{Application, Channels, MutSignals, SampleRate};

use super::{FRAME_SAMPLES_48K, MAX_DECODE_SAMPLES_16K, MAX_OPUS_PACKET_BYTES};

/// Decodes incoming TS3 Opus frames directly to 16kHz mono PCM.
pub struct OpusDecoder16k {
    inner: Decoder,
    scratch: Vec<i16>,
}

impl OpusDecoder16k {
    pub fn new() -> Result<Self> {
        let inner = Decoder::new(SampleRate::Hz16000, Channels::Mono)
            .context("failed to initialize 16kHz Opus decoder")?;
        Ok(Self {
            inner,
            scratch: vec![0i16; MAX_DECODE_SAMPLES_16K],
        })
    }

    /// Decode a single Opus packet into 16kHz mono `i16` samples.
    pub fn decode(&mut self, opus_data: &[u8]) -> Result<&[i16]> {
        let packet = Packet::try_from(opus_data).context("invalid Opus packet length")?;
        let out = MutSignals::try_from(&mut self.scratch[..])
            .context("invalid Opus decode output buffer")?;
        let samples = self
            .inner
            .decode(Some(packet), out, false)
            .context("Opus 16kHz decode failed")?;
        Ok(&self.scratch[..samples])
    }

    /// Generate packet-loss concealment samples at 16kHz mono.
    pub fn decode_plc(&mut self, frame_samples: usize) -> Result<&[i16]> {
        let bounded = frame_samples.min(MAX_DECODE_SAMPLES_16K);
        let out = MutSignals::try_from(&mut self.scratch[..bounded])
            .context("invalid Opus PLC buffer")?;
        let samples = self
            .inner
            .decode(None, out, false)
            .context("Opus 16kHz PLC failed")?;
        Ok(&self.scratch[..samples])
    }
}

/// Encodes 48kHz mono PCM frames (20ms / 960 samples) into Opus packets.
pub struct OpusEncoder48k {
    inner: Encoder,
}

impl OpusEncoder48k {
    pub fn new() -> Result<Self> {
        let inner = Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Voip)
            .context("failed to initialize 48kHz Opus encoder")?;
        Ok(Self { inner })
    }

    /// Encode exactly one 20ms frame (`960` samples) into `out`, returning byte length.
    pub fn encode_frame(
        &mut self,
        pcm_960: &[i16],
        out: &mut [u8; MAX_OPUS_PACKET_BYTES],
    ) -> Result<usize> {
        if pcm_960.len() != FRAME_SAMPLES_48K {
            bail!(
                "expected {} PCM samples for 20ms 48kHz frame, got {}",
                FRAME_SAMPLES_48K,
                pcm_960.len()
            );
        }
        self.inner
            .encode(pcm_960, &mut out[..])
            .context("Opus 48kHz encode failed")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::FRAME_SAMPLES_16K;

    #[test]
    fn encoder_rejects_wrong_frame_length() {
        let mut encoder = OpusEncoder48k::new().unwrap();
        let mut out = [0u8; MAX_OPUS_PACKET_BYTES];
        let short = [0i16; 480];
        assert!(encoder.encode_frame(&short, &mut out).is_err());
    }

    #[test]
    fn decoder_handles_plc_frame() {
        let mut encoder = OpusEncoder48k::new().unwrap();
        let mut decoder = OpusDecoder16k::new().unwrap();
        let mut out = [0u8; MAX_OPUS_PACKET_BYTES];
        let pcm = [1000i16; FRAME_SAMPLES_48K];
        let len = encoder.encode_frame(&pcm, &mut out).unwrap();
        let decoded = decoder.decode(&out[..len]).unwrap();
        assert_eq!(decoded.len(), FRAME_SAMPLES_16K);

        let plc = decoder.decode_plc(FRAME_SAMPLES_16K).unwrap();
        assert_eq!(plc.len(), FRAME_SAMPLES_16K);
    }
}
