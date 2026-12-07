use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use anyhow::{bail, Context, Result};
use sherpa_onnx::{
    KeywordSpotter, KeywordSpotterConfig, OnlineStream, VadModelConfig, VoiceActivityDetector,
};

use super::DECODE_SAMPLE_RATE;
use crate::config::Config;

const DEFAULT_KEYWORDS_CONTENT: &str = "x iǎo ài t óng x ué @小爱同学\n";
const SILERO_WINDOW_SIZE: i32 = 512;
/// 600ms of 16kHz silence used to flush Zipformer's right lookahead context on pause/EOS.
pub const KWS_TAIL_PADDING_SAMPLES: usize = 9_600;

/// Resolved ONNX model and token paths inside a sherpa-onnx KWS model directory.
#[derive(Debug, Clone)]
pub struct KwsModelFiles {
    pub encoder: String,
    pub decoder: String,
    pub joiner: String,
    pub tokens: String,
}

/// Ensure `path` exists; if missing, initialize it with the default 4-syllable wake word.
pub fn ensure_default_keywords_file(path: &Path) -> Result<()> {
    if path.exists() {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!(
                    "failed to create keywords parent directory {}",
                    parent.display()
                )
            })?;
        }
    }
    fs::write(path, DEFAULT_KEYWORDS_CONTENT.as_bytes())
        .with_context(|| format!("failed to write default keywords file {}", path.display()))?;
    tracing::info!(path = %path.display(), "created default KWS keywords file");
    Ok(())
}

/// Locate matching encoder/decoder/joiner ONNX checkpoints and `tokens.txt` in `dir`.
pub fn resolve_kws_model_files(dir: &Path, prefer_int8: bool) -> Result<KwsModelFiles> {
    if !dir.is_dir() {
        bail!(
            "KWS model directory does not exist: {} (run scripts/fetch-models.sh first)",
            dir.display()
        );
    }

    let tokens_path = dir.join("tokens.txt");
    if !tokens_path.is_file() {
        bail!("missing KWS tokens.txt at {}", tokens_path.display());
    }

    let mut encoders: Vec<String> = fs::read_dir(dir)
        .with_context(|| format!("failed to read KWS model dir {}", dir.display()))?
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter(|name| name.starts_with("encoder") && name.ends_with(".onnx"))
        .collect();
    encoders.sort();

    if encoders.is_empty() {
        bail!("no encoder*.onnx found in {}", dir.display());
    }

    // Rank candidates so int8/epoch-12 preferences stay deterministic when multiple checkpoints exist.
    encoders.sort_by_key(|name| {
        let is_int8 = name.contains(".int8.");
        let int8_rank = if prefer_int8 {
            usize::from(!is_int8)
        } else {
            usize::from(is_int8)
        };
        let epoch_rank = usize::from(!name.contains("epoch-12"));
        (int8_rank, epoch_rank, name.clone())
    });

    for encoder_name in &encoders {
        let suffix = encoder_name.strip_prefix("encoder").unwrap_or("");
        let decoder_path = dir.join(format!("decoder{suffix}"));
        let joiner_path = dir.join(format!("joiner{suffix}"));
        if decoder_path.is_file() && joiner_path.is_file() {
            return Ok(KwsModelFiles {
                encoder: dir.join(encoder_name).to_string_lossy().into_owned(),
                decoder: decoder_path.to_string_lossy().into_owned(),
                joiner: joiner_path.to_string_lossy().into_owned(),
                tokens: tokens_path.to_string_lossy().into_owned(),
            });
        }
    }

    bail!(
        "could not find matching encoder/decoder/joiner triplet in {}",
        dir.display()
    )
}

/// Wrapper around `sherpa_onnx::KeywordSpotter` with `keywords.txt` mtime hot-reload.
pub struct KwsEngine {
    spotter: KeywordSpotter,
    model_files: KwsModelFiles,
    keywords_path: PathBuf,
    keywords_mtime: Option<SystemTime>,
    keywords_score: f32,
    keywords_threshold: f32,
    num_threads: i32,
}

impl KwsEngine {
    pub fn load(cfg: &Config) -> Result<Self> {
        ensure_default_keywords_file(&cfg.kws_keywords_path)?;
        let model_dir = cfg.resolved_kws_model_dir();
        let model_files = resolve_kws_model_files(&model_dir, cfg.kws_prefer_int8)?;
        let keywords_mtime = file_mtime(&cfg.kws_keywords_path);
        let spotter = create_spotter(
            &model_files,
            &cfg.kws_keywords_path,
            cfg.kws_score,
            cfg.kws_threshold,
            cfg.ort_num_threads,
        )?;

        tracing::info!(
            encoder = %model_files.encoder,
            keywords_file = %cfg.kws_keywords_path.display(),
            num_threads = cfg.ort_num_threads,
            "loaded sherpa-onnx KWS engine"
        );

        Ok(Self {
            spotter,
            model_files,
            keywords_path: cfg.kws_keywords_path.clone(),
            keywords_mtime,
            keywords_score: cfg.kws_score,
            keywords_threshold: cfg.kws_threshold,
            num_threads: cfg.ort_num_threads,
        })
    }

    pub fn create_stream(&self) -> OnlineStream {
        self.spotter.create_stream()
    }

    /// Feed 16kHz normalized `f32` samples and return the detected keyword if triggered.
    pub fn process_pcm(&self, stream: &OnlineStream, pcm_f32: &[f32]) -> Option<String> {
        stream.accept_waveform(DECODE_SAMPLE_RATE as i32, pcm_f32);
        while self.spotter.is_ready(stream) {
            self.spotter.decode(stream);
            if let Some(res) = self.spotter.get_result(stream) {
                let kw = res.keyword.trim();
                if !kw.is_empty() {
                    let detected = kw.to_string();
                    self.spotter.reset(stream);
                    return Some(detected);
                }
            }
        }
        None
    }

    /// Feed silence chunks to advance Zipformer's lookahead without closing the stream.
    pub fn pad_silence(&self, stream: &OnlineStream, silence: &[f32]) -> Option<String> {
        self.process_pcm(stream, silence)
    }

    /// Append tail-padding silence, mark input finished, and drain remaining KWS hypotheses.
    pub fn flush_eos(&self, stream: &OnlineStream, tail_padding: &[f32]) -> Option<String> {
        if !tail_padding.is_empty() {
            stream.accept_waveform(DECODE_SAMPLE_RATE as i32, tail_padding);
        }
        stream.input_finished();
        while self.spotter.is_ready(stream) {
            self.spotter.decode(stream);
            if let Some(res) = self.spotter.get_result(stream) {
                let kw = res.keyword.trim();
                if !kw.is_empty() {
                    let detected = kw.to_string();
                    self.spotter.reset(stream);
                    return Some(detected);
                }
            }
        }
        None
    }

    /// Reload `KeywordSpotter` if `keywords.txt` mtime changed; keeps the old spotter on error.
    pub fn maybe_reload(&mut self) -> bool {
        let current_mtime = file_mtime(&self.keywords_path);
        if current_mtime.is_none() || current_mtime == self.keywords_mtime {
            return false;
        }

        match create_spotter(
            &self.model_files,
            &self.keywords_path,
            self.keywords_score,
            self.keywords_threshold,
            self.num_threads,
        ) {
            Ok(new_spotter) => {
                self.spotter = new_spotter;
                self.keywords_mtime = current_mtime;
                tracing::info!(
                    path = %self.keywords_path.display(),
                    "hot-reloaded KWS keywords file"
                );
                true
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    path = %self.keywords_path.display(),
                    "failed to hot-reload KWS keywords; retaining previous keywords"
                );
                false
            }
        }
    }
}

fn create_spotter(
    files: &KwsModelFiles,
    keywords_path: &Path,
    keywords_score: f32,
    keywords_threshold: f32,
    num_threads: i32,
) -> Result<KeywordSpotter> {
    let mut cfg = KeywordSpotterConfig::default();
    cfg.feat_config.sample_rate = DECODE_SAMPLE_RATE as i32;
    cfg.feat_config.feature_dim = 80;
    cfg.model_config.transducer.encoder = Some(files.encoder.clone());
    cfg.model_config.transducer.decoder = Some(files.decoder.clone());
    cfg.model_config.transducer.joiner = Some(files.joiner.clone());
    cfg.model_config.tokens = Some(files.tokens.clone());
    cfg.model_config.num_threads = num_threads;
    cfg.model_config.provider = Some("cpu".to_string());
    cfg.keywords_score = keywords_score;
    cfg.keywords_threshold = keywords_threshold;
    cfg.keywords_file = Some(keywords_path.to_string_lossy().into_owned());

    KeywordSpotter::create(&cfg).with_context(|| {
        format!(
            "sherpa-onnx KeywordSpotter::create failed (encoder={}, keywords={})",
            files.encoder,
            keywords_path.display()
        )
    })
}

fn file_mtime(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).ok().and_then(|m| m.modified().ok())
}

/// Wrapper around `sherpa_onnx::VoiceActivityDetector` backed by Silero VAD.
pub struct VadEngine {
    vad: VoiceActivityDetector,
}

impl VadEngine {
    pub fn load(cfg: &Config) -> Result<Self> {
        let model_path = cfg.resolved_vad_model_path();
        if !model_path.is_file() {
            bail!(
                "Silero VAD model not found at {} (run scripts/fetch-models.sh first)",
                model_path.display()
            );
        }

        let mut vad_cfg = VadModelConfig::default();
        vad_cfg.silero_vad.model = Some(model_path.to_string_lossy().into_owned());
        vad_cfg.silero_vad.threshold = cfg.vad_threshold;
        vad_cfg.silero_vad.min_silence_duration = (cfg.vad_min_silence_ms as f32) / 1_000.0;
        vad_cfg.silero_vad.min_speech_duration = (cfg.vad_min_speech_ms as f32) / 1_000.0;
        vad_cfg.silero_vad.window_size = SILERO_WINDOW_SIZE;
        vad_cfg.silero_vad.max_speech_duration = cfg.max_record_secs as f32;
        vad_cfg.sample_rate = DECODE_SAMPLE_RATE as i32;
        vad_cfg.num_threads = cfg.ort_num_threads;
        vad_cfg.provider = Some("cpu".to_string());

        let buffer_secs = (cfg.max_record_secs as f32) + 15.0;
        let vad = VoiceActivityDetector::create(&vad_cfg, buffer_secs).with_context(|| {
            format!(
                "sherpa-onnx VoiceActivityDetector::create failed ({})",
                model_path.display()
            )
        })?;

        tracing::info!(
            model = %model_path.display(),
            threshold = cfg.vad_threshold,
            min_silence_ms = cfg.vad_min_silence_ms,
            max_record_secs = cfg.max_record_secs,
            num_threads = cfg.ort_num_threads,
            "loaded Silero VAD engine"
        );

        Ok(Self { vad })
    }

    pub fn accept_waveform(&self, pcm_f32: &[f32]) {
        self.vad.accept_waveform(pcm_f32);
    }

    pub fn detected(&self) -> bool {
        self.vad.detected()
    }

    pub fn is_empty(&self) -> bool {
        self.vad.is_empty()
    }

    pub fn flush(&self) {
        self.vad.flush();
    }

    pub fn reset(&self) {
        self.vad.reset();
    }

    /// Pop all queued speech segments and convert normalized `f32` samples to `i16`.
    pub fn drain_segments_i16(&self) -> Vec<i16> {
        let mut out = Vec::new();
        while let Some(seg) = self.vad.front() {
            for &s in seg.samples() {
                let scaled = (s * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
                out.push(scaled);
            }
            self.vad.pop();
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_matching_int8_triplet() {
        let dir =
            std::env::temp_dir().join(format!("ts_voice_kws_triplets_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        for name in [
            "tokens.txt",
            "encoder-epoch-12-avg-2.onnx",
            "decoder-epoch-12-avg-2.onnx",
            "joiner-epoch-12-avg-2.onnx",
            "encoder-epoch-12-avg-2.int8.onnx",
            "decoder-epoch-12-avg-2.int8.onnx",
            "joiner-epoch-12-avg-2.int8.onnx",
        ] {
            fs::write(dir.join(name), b"stub").unwrap();
        }

        let int8 = resolve_kws_model_files(&dir, true).unwrap();
        assert!(int8.encoder.ends_with("encoder-epoch-12-avg-2.int8.onnx"));
        assert!(int8.decoder.ends_with("decoder-epoch-12-avg-2.int8.onnx"));
        assert!(int8.joiner.ends_with("joiner-epoch-12-avg-2.int8.onnx"));

        let fp32 = resolve_kws_model_files(&dir, false).unwrap();
        assert!(fp32.encoder.ends_with("encoder-epoch-12-avg-2.onnx"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ensure_default_keywords_preserves_custom_file() {
        let path = std::env::temp_dir().join(format!(
            "ts_voice_kw_file_{}/keywords.txt",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(path.parent().unwrap());

        ensure_default_keywords_file(&path).unwrap();
        let initial = fs::read_to_string(&path).unwrap();
        assert!(initial.contains("@小爱同学"));

        fs::write(&path, "custom @自定义\n").unwrap();
        ensure_default_keywords_file(&path).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "custom @自定义\n");

        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn loads_local_models_if_present() {
        let kws_dir = Path::new("models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01");
        let vad_path = Path::new("models/silero_vad.onnx");
        if !kws_dir.is_dir() || !vad_path.is_file() {
            return;
        }

        let kw_tmp = std::env::temp_dir().join(format!(
            "ts_voice_model_load_{}/keywords.txt",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(kw_tmp.parent().unwrap());

        let mut cfg = Config::for_tests();
        cfg.kws_keywords_path = kw_tmp.clone();
        cfg.models_dir = PathBuf::from("models");
        cfg.kws_model_dir = None;
        cfg.vad_model_path = None;

        let kws = KwsEngine::load(&cfg).unwrap();
        let stream = kws.create_stream();
        let silence = vec![0.0_f32; 1600];
        assert!(kws.process_pcm(&stream, &silence).is_none());

        let vad = VadEngine::load(&cfg).unwrap();
        vad.accept_waveform(&silence);
        assert!(!vad.detected());

        let test_kw_path = kws_dir.join("test_wavs/test_keywords.txt");
        if test_kw_path.is_file() {
            let mut kw_cfg = Config::for_tests();
            kw_cfg.kws_keywords_path = test_kw_path;
            kw_cfg.models_dir = PathBuf::from("models");
            kw_cfg.kws_model_dir = None;
            kw_cfg.kws_prefer_int8 = true;
            kw_cfg.kws_score = 2.0;
            kw_cfg.kws_threshold = 0.15;

            let kw_engine = KwsEngine::load(&kw_cfg).unwrap();
            let tail = vec![0.0_f32; KWS_TAIL_PADDING_SAMPLES];

            for (wav_rel, expected_kw) in [
                ("test_wavs/3.wav", "文森特卡索"),
                ("test_wavs/4.wav", "蒋友伯"),
            ] {
                let wav_path = kws_dir.join(wav_rel);
                if !wav_path.is_file() {
                    continue;
                }
                let wave = sherpa_onnx::Wave::read(wav_path.to_str().unwrap()).unwrap();
                assert_eq!(wave.sample_rate(), 16_000);
                let kw_stream = kw_engine.create_stream();
                let mut detected = None;
                for chunk in wave.samples().chunks(320) {
                    if let Some(kw) = kw_engine.process_pcm(&kw_stream, chunk) {
                        detected = Some(kw);
                        break;
                    }
                }
                if detected.is_none() {
                    detected = kw_engine.flush_eos(&kw_stream, &tail);
                }
                assert_eq!(detected.as_deref(), Some(expected_kw));
            }

            let silent_stream = kw_engine.create_stream();
            kw_engine.process_pcm(&silent_stream, &silence);
            assert!(kw_engine.flush_eos(&silent_stream, &tail).is_none());
        }

        let _ = fs::remove_dir_all(kw_tmp.parent().unwrap());
    }
}
