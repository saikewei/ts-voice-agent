pub mod cosyvoice;

use anyhow::Result;
use async_trait::async_trait;
use tokio::sync::mpsc;

/// Optional per-utterance model/voice override (used for cloned voices).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TtsVoiceOverride {
    pub model: Option<String>,
    pub voice: Option<String>,
}

/// Pluggable streaming text-to-speech backend.
#[async_trait]
pub trait TtsProvider: Send + Sync {
    fn sample_rate(&self) -> u32;

    /// Stream text sentences from `text_rx` and emit mono `i16` PCM chunks to `pcm_tx`.
    async fn synthesize_stream(
        &self,
        text_rx: mpsc::UnboundedReceiver<String>,
        pcm_tx: mpsc::Sender<Vec<i16>>,
    ) -> Result<()>;

    /// Stream text sentences using an optional per-utterance model/voice override.
    async fn synthesize_stream_with_voice(
        &self,
        text_rx: mpsc::UnboundedReceiver<String>,
        pcm_tx: mpsc::Sender<Vec<i16>>,
        _voice_override: Option<TtsVoiceOverride>,
    ) -> Result<()> {
        self.synthesize_stream(text_rx, pcm_tx).await
    }

    /// Convenience helper for synthesizing a single complete utterance with an optional voice override.
    async fn synthesize_text_with_voice(
        &self,
        text: &str,
        pcm_tx: mpsc::Sender<Vec<i16>>,
        voice_override: Option<TtsVoiceOverride>,
    ) -> Result<()> {
        let (tx, rx) = mpsc::unbounded_channel();
        let _ = tx.send(text.to_string());
        drop(tx);
        self.synthesize_stream_with_voice(rx, pcm_tx, voice_override)
            .await
    }
}
