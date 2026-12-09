use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use futures::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::Message;
use uuid::Uuid;

use super::{TtsProvider, TtsVoiceOverride};
use crate::config::Config;

const COSYVOICE_NEUTRAL_VOLUME: u8 = 50;

/// DashScope CosyVoice full-duplex streaming WebSocket TTS provider.
pub struct CosyVoiceTts {
    api_key: String,
    ws_url: String,
    model: String,
    voice: String,
    sample_rate: u32,
    rate: f32,
}

impl CosyVoiceTts {
    pub fn new(cfg: &Config) -> Option<Self> {
        let Some(api_key) = cfg.dashscope_api_key.clone() else {
            tracing::warn!("DASHSCOPE_API_KEY is unset; CosyVoice TTS disabled until configured");
            return None;
        };

        Some(Self {
            api_key,
            ws_url: cfg.tts_ws_url.clone(),
            model: cfg.tts_model.clone(),
            voice: cfg.tts_voice.clone(),
            sample_rate: cfg.tts_sample_rate,
            rate: cfg.tts_rate,
        })
    }

    fn build_run_task_json(
        &self,
        task_id: &str,
        voice_override: Option<&TtsVoiceOverride>,
    ) -> Value {
        let model = voice_override
            .and_then(|o| o.model.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.model);
        let voice = voice_override
            .and_then(|o| o.voice.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.voice);
        json!({
            "header": {
                "action": "run-task",
                "task_id": task_id,
                "streaming": "duplex"
            },
            "payload": {
                "task_group": "audio",
                "task": "tts",
                "function": "SpeechSynthesizer",
                "model": model,
                "parameters": {
                    "text_type": "PlainText",
                    "voice": voice,
                    "format": "pcm",
                    "sample_rate": self.sample_rate,
                    "volume": COSYVOICE_NEUTRAL_VOLUME,
                    "rate": self.rate,
                    "pitch": 1.0,
                    "enable_ssml": false
                },
                "input": {}
            }
        })
    }

    fn build_continue_task_json(task_id: &str, text: &str) -> Value {
        json!({
            "header": {
                "action": "continue-task",
                "task_id": task_id,
                "streaming": "duplex"
            },
            "payload": {
                "input": {
                    "text": text
                }
            }
        })
    }

    fn build_finish_task_json(task_id: &str) -> Value {
        json!({
            "header": {
                "action": "finish-task",
                "task_id": task_id,
                "streaming": "duplex"
            },
            "payload": {
                "input": {}
            }
        })
    }
}

#[async_trait]
impl TtsProvider for CosyVoiceTts {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    async fn synthesize_stream(
        &self,
        text_rx: mpsc::UnboundedReceiver<String>,
        pcm_tx: mpsc::Sender<Vec<i16>>,
    ) -> Result<()> {
        self.synthesize_stream_with_voice(text_rx, pcm_tx, None)
            .await
    }

    async fn synthesize_stream_with_voice(
        &self,
        mut text_rx: mpsc::UnboundedReceiver<String>,
        pcm_tx: mpsc::Sender<Vec<i16>>,
        voice_override: Option<TtsVoiceOverride>,
    ) -> Result<()> {
        let mut request = self
            .ws_url
            .as_str()
            .into_client_request()
            .context("invalid DashScope TTS WebSocket URL")?;
        request.headers_mut().insert(
            "Authorization",
            format!("Bearer {}", self.api_key)
                .parse()
                .context("invalid Authorization header")?,
        );

        let (ws_stream, _) = tokio_tungstenite::connect_async(request)
            .await
            .context("failed to connect to DashScope CosyVoice WebSocket")?;
        let (mut write, mut read) = ws_stream.split();

        let task_id = Uuid::new_v4().to_string();
        let run_msg = self
            .build_run_task_json(&task_id, voice_override.as_ref())
            .to_string();
        write
            .send(Message::Text(run_msg.into()))
            .await
            .context("failed to send CosyVoice run-task")?;

        // Wait for task-started before pushing text chunks.
        while let Some(msg_res) = read.next().await {
            let msg = msg_res.context("WebSocket error while waiting for task-started")?;
            match msg {
                Message::Text(txt) => {
                    if let Ok(ev) = serde_json::from_str::<WsEvent>(&txt) {
                        match ev.header.event.as_deref() {
                            Some("task-started") => break,
                            Some("task-failed") => {
                                bail!(
                                    "CosyVoice task-failed on start: {}",
                                    ev.header.error_message.unwrap_or_default()
                                );
                            }
                            _ => {}
                        }
                    }
                }
                Message::Close(frame) => {
                    bail!("CosyVoice WebSocket closed before task-started: {frame:?}");
                }
                _ => {}
            }
        }

        let task_id_writer = task_id.clone();
        let writer_fut = async move {
            while let Some(sentence) = text_rx.recv().await {
                let trimmed = sentence.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let payload = Self::build_continue_task_json(&task_id_writer, trimmed).to_string();
                write
                    .send(Message::Text(payload.into()))
                    .await
                    .context("failed to send CosyVoice continue-task")?;
            }
            let finish = Self::build_finish_task_json(&task_id_writer).to_string();
            write
                .send(Message::Text(finish.into()))
                .await
                .context("failed to send CosyVoice finish-task")?;
            Ok::<(), anyhow::Error>(())
        };

        let reader_fut = async move {
            let mut leftover_byte: Option<u8> = None;
            while let Some(msg_res) = read.next().await {
                let msg = msg_res.context("CosyVoice WebSocket read error")?;
                match msg {
                    Message::Binary(bytes) => {
                        let samples = decode_le_i16_chunk(&bytes, &mut leftover_byte);
                        if !samples.is_empty() && pcm_tx.send(samples).await.is_err() {
                            break;
                        }
                    }
                    Message::Text(txt) => {
                        if let Ok(ev) = serde_json::from_str::<WsEvent>(&txt) {
                            match ev.header.event.as_deref() {
                                Some("task-finished") => break,
                                Some("task-failed") => {
                                    bail!(
                                        "CosyVoice task-failed during synthesis: {}",
                                        ev.header.error_message.unwrap_or_default()
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    Message::Close(_) => break,
                    _ => {}
                }
            }
            Ok::<(), anyhow::Error>(())
        };

        let (w_res, r_res) = tokio::join!(writer_fut, reader_fut);
        r_res?;
        w_res?;
        Ok(())
    }
}

/// Decode little-endian 16-bit PCM bytes into `i16` samples, carrying over any odd trailing byte.
pub fn decode_le_i16_chunk(bytes: &[u8], leftover: &mut Option<u8>) -> Vec<i16> {
    if bytes.is_empty() {
        return Vec::new();
    }

    let mut samples = Vec::with_capacity(bytes.len().div_ceil(2));
    let mut idx = 0usize;

    if let Some(low) = leftover.take() {
        samples.push(i16::from_le_bytes([low, bytes[0]]));
        idx = 1;
    }

    while idx + 1 < bytes.len() {
        samples.push(i16::from_le_bytes([bytes[idx], bytes[idx + 1]]));
        idx += 2;
    }

    if idx < bytes.len() {
        *leftover = Some(bytes[idx]);
    }

    samples
}

#[derive(Deserialize)]
struct WsEvent {
    header: WsHeader,
}

#[derive(Deserialize)]
struct WsHeader {
    event: Option<String>,
    error_message: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_le_i16_across_odd_byte_boundaries() {
        let mut leftover = None;
        let part1 = [0x34_u8, 0x12, 0x78];
        let part2 = [0x56_u8, 0xFF, 0x7F];

        let s1 = decode_le_i16_chunk(&part1, &mut leftover);
        assert_eq!(s1, vec![0x1234]);
        assert_eq!(leftover, Some(0x78));

        let s2 = decode_le_i16_chunk(&part2, &mut leftover);
        assert_eq!(s2, vec![0x5678, 0x7FFF]);
        assert_eq!(leftover, None);
    }

    #[test]
    fn builds_valid_cosyvoice_frames() {
        let mut cfg = Config::for_tests();
        cfg.dashscope_api_key = Some("test-key".to_string());
        cfg.tts_volume = 85;
        let tts = CosyVoiceTts::new(&cfg).unwrap();

        let run = tts.build_run_task_json("tid-1", None);
        assert_eq!(run["header"]["action"], "run-task");
        assert_eq!(run["payload"]["model"], "cosyvoice-v2");
        assert_eq!(run["payload"]["parameters"]["voice"], "longxiaochun_v2");
        assert_eq!(run["payload"]["parameters"]["format"], "pcm");
        assert_eq!(run["payload"]["parameters"]["sample_rate"], 48000);
        assert_eq!(run["payload"]["parameters"]["volume"], 50);

        let override_cfg = TtsVoiceOverride {
            model: Some("cosyvoice-v3-flash".to_string()),
            voice: Some("cosyvoice-v3-flash-alice-123".to_string()),
        };
        let run_override = tts.build_run_task_json("tid-2", Some(&override_cfg));
        assert_eq!(run_override["payload"]["model"], "cosyvoice-v3-flash");
        assert_eq!(
            run_override["payload"]["parameters"]["voice"],
            "cosyvoice-v3-flash-alice-123"
        );

        let cont = CosyVoiceTts::build_continue_task_json("tid-1", "你好");
        assert_eq!(cont["payload"]["input"]["text"], "你好");

        let fin = CosyVoiceTts::build_finish_task_json("tid-1");
        assert_eq!(fin["header"]["action"], "finish-task");
    }
}
