pub mod cosyvoice;

use anyhow::Result;
use async_trait::async_trait;
use tokio::sync::mpsc;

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

    /// Convenience helper for synthesizing a single complete utterance.
    async fn synthesize_text(&self, text: &str, pcm_tx: mpsc::Sender<Vec<i16>>) -> Result<()> {
        let (tx, rx) = mpsc::unbounded_channel();
        let _ = tx.send(text.to_string());
        drop(tx);
        self.synthesize_stream(rx, pcm_tx).await
    }
}
