use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::time::Instant;

use serde::Serialize;

use super::DECODE_SAMPLE_RATE;

pub const DEFAULT_CHANNEL_HISTORY_SECS: u64 = 60;
pub const MIN_CHANNEL_HISTORY_SECS: u64 = 10;
pub const MAX_CHANNEL_HISTORY_SECS: u64 = 120;

const MIN_READ_SECS: u64 = 5;
const SPEECH_RMS_THRESHOLD: f32 = 0.008;
const CHUNK_SAMPLES: usize = DECODE_SAMPLE_RATE / 10; // 100 ms at 16 kHz
const MAX_SILENCE_GAP_CHUNKS: usize = 10; // 1.0 s
const COLLAPSED_SILENCE_CHUNKS: usize = 4; // 0.4 s
const MIN_EXPORT_SAMPLES: usize = DECODE_SAMPLE_RATE / 2; // 0.5 s
const SPAN_MERGE_GAP_SAMPLES: u64 = (DECODE_SAMPLE_RATE as u64 * 8) / 10; // 0.8 s
const TIMELINE_MERGE_GAP_MS: u64 = 1_000;
const SPEAKER_CURSOR_JITTER_SAMPLES: u64 = (DECODE_SAMPLE_RATE as u64 * 15) / 100; // 150 ms

/// Public telemetry snapshot of the rolling channel discussion audio buffer.
#[derive(Debug, Clone, Serialize)]
pub struct ChannelHistorySnapshot {
    pub enabled: bool,
    pub max_secs: u64,
    pub buffered_speech_secs: f32,
    pub recent_speakers: Vec<String>,
}

/// Remapped speaker turn entry aligned with the silence-compressed exported WAV.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct TimelineSegment {
    pub speaker: String,
    pub start_ms: u64,
    pub end_ms: u64,
    pub range: String,
}

/// Exported 16 kHz mono PCM clip and remapped speaker timeline for LLM inspection.
#[derive(Debug, Clone)]
pub struct ExportedChannelAudio {
    pub pcm_16k: Vec<i16>,
    pub window_secs: u64,
    pub original_span_secs: f32,
    pub exported_duration_secs: f32,
    pub timeline: Vec<TimelineSegment>,
    pub speakers: Vec<String>,
}

#[derive(Debug, Clone)]
struct SpeakerSpan {
    client_id: u16,
    start_sample: u64,
    end_sample: u64,
}

#[derive(Debug, Clone)]
struct RelativeSpan {
    speaker: String,
    start_rel: usize,
    end_rel: usize,
}

struct HistoryInner {
    epoch: Instant,
    ring: Vec<i16>,
    written_up_to: u64,
    speaker_cursors: HashMap<u16, u64>,
    nicknames: HashMap<u16, String>,
    spans: VecDeque<SpeakerSpan>,
}

/// Fixed-capacity RAM-only ring buffer mixing multi-speaker TS3 channel speech on a real timeline.
pub struct ChannelAudioHistory {
    max_secs: u64,
    inner: Mutex<HistoryInner>,
}

impl Default for ChannelAudioHistory {
    fn default() -> Self {
        Self::new(DEFAULT_CHANNEL_HISTORY_SECS)
    }
}

impl ChannelAudioHistory {
    pub fn new(max_secs: u64) -> Self {
        Self::new_with_epoch(max_secs, Instant::now())
    }

    #[cfg(test)]
    pub(crate) fn with_epoch_ago(max_secs: u64, ago: std::time::Duration) -> Self {
        let epoch = Instant::now().checked_sub(ago).unwrap_or_else(Instant::now);
        Self::new_with_epoch(max_secs, epoch)
    }

    fn new_with_epoch(max_secs: u64, epoch: Instant) -> Self {
        let clamped_secs = max_secs.clamp(MIN_CHANNEL_HISTORY_SECS, MAX_CHANNEL_HISTORY_SECS);
        let cap_samples = clamped_secs as usize * DECODE_SAMPLE_RATE;
        Self {
            max_secs: clamped_secs,
            inner: Mutex::new(HistoryInner {
                epoch,
                ring: vec![0_i16; cap_samples],
                written_up_to: 0,
                speaker_cursors: HashMap::new(),
                nicknames: HashMap::new(),
                spans: VecDeque::new(),
            }),
        }
    }

    pub fn max_secs(&self) -> u64 {
        self.max_secs
    }

    /// Mix a decoded 16 kHz non-whisper speaker frame into the global timeline ring buffer.
    pub fn push_pcm(&self, client_id: u16, nickname: Option<&str>, pcm_16k: &[i16], now: Instant) {
        if pcm_16k.is_empty() {
            return;
        }

        let is_speech = frame_rms(pcm_16k) >= SPEECH_RMS_THRESHOLD;
        let mut inner = self.inner.lock().expect("channel history lock poisoned");
        let cap = inner.ring.len() as u64;
        if cap == 0 {
            return;
        }

        if let Some(name) = nickname.map(str::trim).filter(|n| !n.is_empty()) {
            inner.nicknames.insert(client_id, name.to_string());
        } else {
            inner
                .nicknames
                .entry(client_id)
                .or_insert_with(|| format!("client-{client_id}"));
        }

        let (slice, frame_len) = if pcm_16k.len() as u64 > cap {
            let skip = pcm_16k.len() - cap as usize;
            (&pcm_16k[skip..], cap)
        } else {
            (pcm_16k, pcm_16k.len() as u64)
        };

        let now_sample = instant_to_sample(now, inner.epoch);
        let ideal_start =
            if !inner.speaker_cursors.contains_key(&client_id) && now_sample < frame_len {
                now_sample
            } else {
                now_sample.saturating_sub(frame_len)
            };

        let start = match inner.speaker_cursors.get(&client_id).copied() {
            Some(cursor) if cursor.abs_diff(ideal_start) <= SPEAKER_CURSOR_JITTER_SAMPLES => cursor,
            _ => ideal_start,
        };
        let end = start + frame_len;

        let prev_oldest = inner.written_up_to.saturating_sub(cap);
        if end <= prev_oldest {
            return;
        }

        if end > inner.written_up_to {
            let advance = end - inner.written_up_to;
            if advance >= cap {
                inner.ring.fill(0);
            } else {
                let start_pos = inner.written_up_to;
                for pos in start_pos..end {
                    let idx = (pos % cap) as usize;
                    inner.ring[idx] = 0;
                }
            }
            inner.written_up_to = end;
        }

        let oldest = inner.written_up_to.saturating_sub(cap);
        let write_start = start.max(oldest);
        let slice_offset = (write_start - start) as usize;
        for (i, &sample) in slice[slice_offset..].iter().enumerate() {
            let pos = write_start + i as u64;
            let idx = (pos % cap) as usize;
            let mixed = (inner.ring[idx] as i32 + sample as i32)
                .clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            inner.ring[idx] = mixed;
        }

        inner.speaker_cursors.insert(client_id, end);
        inner
            .speaker_cursors
            .retain(|_, &mut cursor| cursor > oldest);

        if is_speech {
            let span_start = write_start;
            let mut merged = false;
            for span in inner.spans.iter_mut().rev() {
                if span.end_sample + SPAN_MERGE_GAP_SAMPLES < span_start {
                    break;
                }
                if span.client_id == client_id {
                    span.start_sample = span.start_sample.min(span_start);
                    span.end_sample = span.end_sample.max(end);
                    merged = true;
                    break;
                }
            }
            if !merged {
                inner.spans.push_back(SpeakerSpan {
                    client_id,
                    start_sample: span_start,
                    end_sample: end,
                });
            }
        }

        while inner.spans.front().is_some_and(|s| s.end_sample <= oldest) {
            inner.spans.pop_front();
        }
    }

    /// Synchronize TS3 client nicknames without creating empty buffers.
    pub fn sync_nicknames(&self, clients: &[(u16, String)]) {
        let mut inner = self.inner.lock().expect("channel history lock poisoned");
        for (client_id, nickname) in clients {
            let clean = nickname.trim();
            if !clean.is_empty() {
                inner.nicknames.insert(*client_id, clean.to_string());
            }
        }
    }

    /// Clear all buffered PCM and metadata immediately (e.g. on disconnect or toggle off).
    pub fn clear(&self) {
        let mut inner = self.inner.lock().expect("channel history lock poisoned");
        inner.epoch = Instant::now();
        inner.ring.fill(0);
        inner.written_up_to = 0;
        inner.speaker_cursors.clear();
        inner.spans.clear();
    }

    /// Return a lightweight telemetry summary without copying PCM audio.
    pub fn status_snapshot(&self, enabled: bool, now: Instant) -> ChannelHistorySnapshot {
        let inner = self.inner.lock().expect("channel history lock poisoned");
        if !enabled || inner.written_up_to == 0 {
            return ChannelHistorySnapshot {
                enabled,
                max_secs: self.max_secs,
                buffered_speech_secs: 0.0,
                recent_speakers: Vec::new(),
            };
        }

        let cap = inner.ring.len() as u64;
        let oldest = inner.written_up_to.saturating_sub(cap);
        let now_sample = instant_to_sample(now, inner.epoch);
        let effective_now = now_sample.max(inner.written_up_to);
        let win_end = inner.written_up_to;
        let win_start = effective_now.saturating_sub(cap).max(oldest);
        if win_end <= win_start {
            return ChannelHistorySnapshot {
                enabled,
                max_secs: self.max_secs,
                buffered_speech_secs: 0.0,
                recent_speakers: Vec::new(),
            };
        }

        let mut intervals: Vec<(u64, u64)> = Vec::new();
        let mut recent_speakers: Vec<String> = Vec::new();
        for span in &inner.spans {
            let s = span.start_sample.max(win_start);
            let e = span.end_sample.min(win_end);
            if e <= s {
                continue;
            }
            intervals.push((s, e));
            let name = resolve_speaker_name(&inner.nicknames, span.client_id);
            if !recent_speakers.iter().any(|existing| existing == &name) {
                recent_speakers.push(name);
            }
        }

        intervals.sort_unstable_by_key(|&(s, _)| s);
        let mut union_samples: u64 = 0;
        let mut cur: Option<(u64, u64)> = None;
        for (s, e) in intervals {
            match cur {
                None => cur = Some((s, e)),
                Some((cs, ce)) if s <= ce => cur = Some((cs, ce.max(e))),
                Some((cs, ce)) => {
                    union_samples += ce - cs;
                    cur = Some((s, e));
                }
            }
        }
        if let Some((cs, ce)) = cur {
            union_samples += ce - cs;
        }

        ChannelHistorySnapshot {
            enabled,
            max_secs: self.max_secs,
            buffered_speech_secs: ((union_samples as f32 / DECODE_SAMPLE_RATE as f32) * 10.0)
                .round()
                / 10.0,
            recent_speakers,
        }
    }

    /// Snapshot recent non-whisper channel audio up to `cutoff_at`, trim/compress long silences,
    /// and remap speaker timestamps to match the compressed output WAV.
    pub fn export_recent(
        &self,
        requested_secs: Option<u64>,
        cutoff_at: Option<Instant>,
        now: Instant,
    ) -> Option<ExportedChannelAudio> {
        let window_secs = requested_secs
            .unwrap_or(self.max_secs)
            .clamp(MIN_READ_SECS, self.max_secs);

        let (raw_pcm, rel_spans) = {
            let inner = self.inner.lock().expect("channel history lock poisoned");
            if inner.written_up_to == 0 {
                return None;
            }
            let cap = inner.ring.len() as u64;
            let oldest = inner.written_up_to.saturating_sub(cap);
            let now_sample = instant_to_sample(now, inner.epoch);
            let cutoff_sample = cutoff_at
                .map(|t| instant_to_sample(t, inner.epoch))
                .unwrap_or_else(|| now_sample.max(inner.written_up_to));

            let read_end = cutoff_sample.min(inner.written_up_to);
            let read_start = cutoff_sample
                .saturating_sub(window_secs * DECODE_SAMPLE_RATE as u64)
                .max(oldest);
            if read_end <= read_start {
                return None;
            }

            let raw_len = (read_end - read_start) as usize;
            let mut raw_pcm = Vec::with_capacity(raw_len);
            for pos in read_start..read_end {
                raw_pcm.push(inner.ring[(pos % cap) as usize]);
            }

            let mut rel_spans = Vec::new();
            for span in &inner.spans {
                let s = span.start_sample.max(read_start);
                let e = span.end_sample.min(read_end);
                if e > s {
                    rel_spans.push(RelativeSpan {
                        speaker: resolve_speaker_name(&inner.nicknames, span.client_id),
                        start_rel: (s - read_start) as usize,
                        end_rel: (e - read_start) as usize,
                    });
                }
            }

            (raw_pcm, rel_spans)
        };

        if raw_pcm.is_empty() {
            return None;
        }

        let chunks: Vec<&[i16]> = raw_pcm.chunks(CHUNK_SAMPLES).collect();
        let num_chunks = chunks.len();
        if num_chunks == 0 {
            return None;
        }

        let mut active = vec![false; num_chunks];
        for (i, chunk) in chunks.iter().enumerate() {
            if frame_rms(chunk) >= SPEECH_RMS_THRESHOLD {
                active[i] = true;
            }
        }

        let mut padded = vec![false; num_chunks];
        for (i, is_act) in active.iter().enumerate() {
            if *is_act {
                padded[i] = true;
                if i > 0 {
                    padded[i - 1] = true;
                }
                if i + 1 < num_chunks {
                    padded[i + 1] = true;
                }
            }
        }

        let first_active = padded.iter().position(|&v| v)?;
        let last_active = padded.iter().rposition(|&v| v)?;
        let original_span_samples =
            ((last_active + 1) * CHUNK_SAMPLES).min(raw_pcm.len()) - (first_active * CHUNK_SAMPLES);

        let mut chunk_out_ranges: Vec<(usize, usize)> = vec![(0, 0); num_chunks];
        let mut chunk_kept = vec![false; num_chunks];
        let mut out_pcm = Vec::with_capacity(original_span_samples);

        let mut idx = first_active;
        while idx <= last_active {
            if padded[idx] {
                let start_pos = out_pcm.len();
                out_pcm.extend_from_slice(chunks[idx]);
                let end_pos = out_pcm.len();
                chunk_out_ranges[idx] = (start_pos, end_pos);
                chunk_kept[idx] = true;
                idx += 1;
            } else {
                let run_start = idx;
                while idx <= last_active && !padded[idx] {
                    idx += 1;
                }
                let run_end = idx; // exclusive
                let run_len = run_end - run_start;
                let keep_count = if run_len > MAX_SILENCE_GAP_CHUNKS {
                    COLLAPSED_SILENCE_CHUNKS
                } else {
                    run_len
                };
                for c in run_start..run_end {
                    let pos_before = out_pcm.len();
                    if c - run_start < keep_count {
                        out_pcm.extend_from_slice(chunks[c]);
                        let pos_after = out_pcm.len();
                        chunk_out_ranges[c] = (pos_before, pos_after);
                        chunk_kept[c] = true;
                    } else {
                        chunk_out_ranges[c] = (pos_before, pos_before);
                    }
                }
            }
        }

        if out_pcm.len() < MIN_EXPORT_SAMPLES {
            return None;
        }

        let timeline = remap_timeline(
            &rel_spans,
            &chunk_out_ranges,
            &chunk_kept,
            first_active,
            last_active,
            raw_pcm.len(),
        );

        let mut speakers = Vec::new();
        for seg in &timeline {
            if !speakers.iter().any(|s| s == &seg.speaker) {
                speakers.push(seg.speaker.clone());
            }
        }
        if speakers.is_empty() {
            for span in &rel_spans {
                if !speakers.iter().any(|s| s == &span.speaker) {
                    speakers.push(span.speaker.clone());
                }
            }
        }

        Some(ExportedChannelAudio {
            exported_duration_secs: round_tenths(out_pcm.len() as f32 / DECODE_SAMPLE_RATE as f32),
            original_span_secs: round_tenths(
                original_span_samples as f32 / DECODE_SAMPLE_RATE as f32,
            ),
            pcm_16k: out_pcm,
            window_secs,
            timeline,
            speakers,
        })
    }
}

fn instant_to_sample(instant: Instant, epoch: Instant) -> u64 {
    let dur = instant.saturating_duration_since(epoch);
    ((dur.as_millis() * DECODE_SAMPLE_RATE as u128) / 1_000) as u64
}

fn resolve_speaker_name(nicknames: &HashMap<u16, String>, client_id: u16) -> String {
    nicknames
        .get(&client_id)
        .cloned()
        .unwrap_or_else(|| format!("client-{client_id}"))
}

fn round_tenths(val: f32) -> f32 {
    (val * 10.0).round() / 10.0
}

fn format_mm_ss(ms: u64) -> String {
    let total_secs = ms / 1_000;
    let mins = total_secs / 60;
    let secs = total_secs % 60;
    format!("{mins:02}:{secs:02}")
}

fn remap_timeline(
    rel_spans: &[RelativeSpan],
    chunk_out_ranges: &[(usize, usize)],
    chunk_kept: &[bool],
    first_active: usize,
    last_active: usize,
    raw_len: usize,
) -> Vec<TimelineSegment> {
    let mut mapped: Vec<(String, u64, u64)> = Vec::new();
    for span in rel_spans {
        let clamped_start = span.start_rel.min(raw_len);
        let clamped_end = span.end_rel.min(raw_len);
        if clamped_end <= clamped_start {
            continue;
        }
        let c_start = (clamped_start / CHUNK_SAMPLES).clamp(first_active, last_active);
        let c_end = (clamped_end.saturating_sub(1) / CHUNK_SAMPLES).clamp(c_start, last_active);

        let mut out_min = usize::MAX;
        let mut out_max = 0_usize;
        for c in c_start..=c_end {
            if chunk_kept[c] {
                let (s, e) = chunk_out_ranges[c];
                if e > s {
                    out_min = out_min.min(s);
                    out_max = out_max.max(e);
                }
            }
        }
        if out_min == usize::MAX || out_max <= out_min {
            continue;
        }
        let start_ms = (out_min as u64 * 1_000) / DECODE_SAMPLE_RATE as u64;
        let end_ms = (out_max as u64 * 1_000) / DECODE_SAMPLE_RATE as u64;
        if end_ms > start_ms {
            mapped.push((span.speaker.clone(), start_ms, end_ms));
        }
    }

    mapped.sort_unstable_by_key(|item| (item.1, item.2));

    let mut merged: Vec<(String, u64, u64)> = Vec::new();
    for (speaker, start_ms, end_ms) in mapped {
        if let Some(last) = merged.last_mut() {
            if last.0 == speaker && start_ms <= last.2 + TIMELINE_MERGE_GAP_MS {
                last.2 = last.2.max(end_ms);
                continue;
            }
        }
        merged.push((speaker, start_ms, end_ms));
    }

    merged
        .into_iter()
        .map(|(speaker, start_ms, end_ms)| TimelineSegment {
            speaker,
            start_ms,
            end_ms,
            range: format!("{}-{}", format_mm_ss(start_ms), format_mm_ss(end_ms)),
        })
        .collect()
}

fn frame_rms(pcm: &[i16]) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = pcm
        .iter()
        .map(|&s| {
            let norm = s as f64 / 32768.0;
            norm * norm
        })
        .sum();
    (sum_sq / pcm.len() as f64).sqrt() as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn voiced_samples(len: usize, amp: i16) -> Vec<i16> {
        (0..len)
            .map(|i| {
                let phase = (i as f32 / DECODE_SAMPLE_RATE as f32) * 440.0 * std::f32::consts::TAU;
                (phase.sin() * amp as f32) as i16
            })
            .collect()
    }

    #[test]
    fn mixes_overlapping_speakers_and_syncs_nicknames() {
        let hist = ChannelAudioHistory::new(30);
        let t0 = Instant::now();

        // Push 1s of overlapping speech for client 1 and client 2 in 20ms steps.
        let frame_a = vec![10_000_i16; 320];
        let frame_b = vec![25_000_i16; 320];
        for step in 0..50 {
            let now = t0 + Duration::from_millis((step + 1) * 20);
            hist.push_pcm(1, None, &frame_a, now);
            hist.push_pcm(2, None, &frame_b, now);
        }

        hist.sync_nicknames(&[(1, "张三".to_string()), (2, "李四".to_string())]);

        let end = t0 + Duration::from_millis(1_050);
        let exported = hist.export_recent(Some(10), None, end).unwrap();
        let saturated_count = exported.pcm_16k.iter().filter(|&&s| s == i16::MAX).count();
        assert!(
            saturated_count >= DECODE_SAMPLE_RATE - 320,
            "expected ~1s of saturated mixed speech, got {saturated_count} samples"
        );
        assert!(exported.speakers.contains(&"张三".to_string()));
        assert!(exported.speakers.contains(&"李四".to_string()));
    }

    #[test]
    fn compresses_long_silence_and_remaps_timeline() {
        let hist = ChannelAudioHistory::new(60);
        let t0 = Instant::now();
        let speech = voiced_samples(320, 6_000);

        // Speaker 1 speaks from 1.0s to 2.0s.
        for step in 0..50 {
            let now = t0 + Duration::from_millis(1_000 + (step + 1) * 20);
            hist.push_pcm(1, Some("张三"), &speech, now);
        }

        // 5.0 seconds of silence gap (from 2.0s to 7.0s), then Speaker 2 speaks 7.0s to 8.0s.
        for step in 0..50 {
            let now = t0 + Duration::from_millis(7_000 + (step + 1) * 20);
            hist.push_pcm(2, Some("李四"), &speech, now);
        }

        let end = t0 + Duration::from_millis(8_500);
        let exported = hist.export_recent(Some(30), None, end).unwrap();

        // 1s speech + ~0.6s padded/collapsed silence + 1s speech -> well under 4.0s!
        assert!(
            exported.exported_duration_secs <= 3.5,
            "expected compressed audio <= 3.5s, got {}s",
            exported.exported_duration_secs
        );
        assert!(exported.original_span_secs >= 6.5);
        assert_eq!(exported.timeline.len(), 2);
        assert_eq!(exported.timeline[0].speaker, "张三");
        assert_eq!(exported.timeline[1].speaker, "李四");
        assert!(exported.timeline[1].start_ms >= exported.timeline[0].end_ms);
        assert!(exported.timeline[1].start_ms < 2_500);
    }

    #[test]
    fn respects_cutoff_at_and_clears_cleanly() {
        let hist = ChannelAudioHistory::new(30);
        let t0 = Instant::now();
        let speech = voiced_samples(320, 6_000);

        // Old discussion 1.0s..2.0s by 张三
        for step in 0..50 {
            let now = t0 + Duration::from_millis(1_000 + (step + 1) * 20);
            hist.push_pcm(1, Some("张三"), &speech, now);
        }

        let wake_cutoff = t0 + Duration::from_millis(3_000);

        // Current wake utterance 3.2s..4.2s by 李四 (must be excluded when cutoff is 3.0s)
        for step in 0..50 {
            let now = t0 + Duration::from_millis(3_200 + (step + 1) * 20);
            hist.push_pcm(2, Some("李四"), &speech, now);
        }

        let end = t0 + Duration::from_millis(4_500);
        let exported = hist
            .export_recent(Some(30), Some(wake_cutoff), end)
            .unwrap();
        assert_eq!(exported.speakers, vec!["张三".to_string()]);

        hist.clear();
        assert!(hist.export_recent(Some(30), None, end).is_none());
        let snap = hist.status_snapshot(true, end);
        assert_eq!(snap.buffered_speech_secs, 0.0);
        assert!(snap.recent_speakers.is_empty());
    }

    #[test]
    fn status_snapshot_computes_union_duration_across_overlap() {
        let hist = ChannelAudioHistory::new(30);
        let t0 = Instant::now();
        let speech = voiced_samples(320, 5_000);

        // Speaker 1 speaks 1.0s..2.0s, Speaker 2 speaks 1.5s..2.5s (union = 1.5s).
        for step in 0..50 {
            let now = t0 + Duration::from_millis(1_000 + (step + 1) * 20);
            hist.push_pcm(1, Some("A"), &speech, now);
        }
        for step in 0..50 {
            let now = t0 + Duration::from_millis(1_500 + (step + 1) * 20);
            hist.push_pcm(2, Some("B"), &speech, now);
        }

        let snap = hist.status_snapshot(true, t0 + Duration::from_millis(2_600));
        assert!((snap.buffered_speech_secs - 1.5).abs() <= 0.15);
        assert_eq!(snap.recent_speakers, vec!["A".to_string(), "B".to_string()]);

        let disabled = hist.status_snapshot(false, t0 + Duration::from_millis(2_600));
        assert!(!disabled.enabled);
        assert_eq!(disabled.buffered_speech_secs, 0.0);
    }
}
