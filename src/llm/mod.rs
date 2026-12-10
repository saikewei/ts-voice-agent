use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use futures::StreamExt;
use reqwest::Client;
use serde::Serialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::audio::history::ChannelAudioHistory;
use crate::audio::wav::pcm16_to_wav_data_uri;
use crate::audio::DECODE_SAMPLE_RATE;
use crate::config::Config;
use crate::music::{candidate_to_json, MusicControlAction, MusicManager, MusicSearchOptions};
use crate::reminder::{beijing_now, parse_due_time_cst, ReminderStore};
use crate::state::ChannelClientInfo;
use crate::voice::{resolve_channel_client, VoiceManager};

const MAX_TOOL_ROUNDS: usize = 4;
const SOFT_COMMA_SPLIT_CHARS: usize = 18;

/// Input payload for a single LLM turn.
#[derive(Debug, Clone)]
pub enum TurnInput {
    AudioWavDataUri(String),
    Text(String),
}

/// Dynamic context injected into the user input per turn (keeps instructions cache-friendly).
#[derive(Debug, Clone)]
pub struct TurnMetadata {
    pub speaker: String,
    pub speaker_id: Option<u16>,
    pub channel_members: Vec<String>,
    pub channel_clients: Vec<ChannelClientInfo>,
    pub bot_nickname: String,
    pub enable_search: bool,
    pub channel_history_enabled: bool,
    pub music_bot_enabled: bool,
    pub history_cutoff_at: Option<Instant>,
}

/// Completed LLM turn summary.
#[derive(Debug, Clone)]
pub struct TurnOutcome {
    pub spoken_reply: String,
    pub user_memo: String,
    pub tools_used: Vec<String>,
    pub response_id: Option<String>,
    pub input_tokens: u64,
    pub cleared_context: bool,
}

/// Session state passed into a turn.
#[derive(Debug, Clone, Default)]
pub struct SessionHandle {
    pub previous_response_id: Option<String>,
    pub compacted_summary: Option<String>,
}

/// Read-only snapshot exposed to the Web console status API.
#[derive(Debug, Clone, Serialize)]
pub struct ContextSnapshot {
    pub active: bool,
    pub turn_count: usize,
    pub max_turns: usize,
    pub last_input_tokens: u64,
    pub max_tokens: u64,
    pub idle_timeout_secs: u64,
    pub idle_remaining_secs: Option<u64>,
    pub compaction_count: u64,
    pub compacting: bool,
    pub compacted_summary: Option<String>,
}

/// Stateful Responses API session tracker with idle timeout, manual clear, and CAS compaction.
#[derive(Debug)]
pub struct SessionContext {
    idle_timeout: Duration,
    max_turns: usize,
    max_tokens: u64,
    last_response_id: Option<String>,
    turn_count: usize,
    last_input_tokens: u64,
    last_active_at: Option<Instant>,
    compacted_summary: Option<String>,
    compaction_count: u64,
    compacting: bool,
}

impl SessionContext {
    pub fn new(idle_timeout_secs: u64, max_turns: usize, max_tokens: u64) -> Self {
        Self {
            idle_timeout: Duration::from_secs(idle_timeout_secs),
            max_turns,
            max_tokens,
            last_response_id: None,
            turn_count: 0,
            last_input_tokens: 0,
            last_active_at: None,
            compacted_summary: None,
            compaction_count: 0,
            compacting: false,
        }
    }

    pub fn prune_if_idle(&mut self, now: Instant) -> bool {
        if self.idle_timeout.is_zero() {
            return false;
        }
        if let Some(last) = self.last_active_at {
            if now.saturating_duration_since(last) >= self.idle_timeout {
                self.clear();
                return true;
            }
        }
        false
    }

    pub fn prepare_turn(&mut self, now: Instant) -> SessionHandle {
        self.prune_if_idle(now);
        SessionHandle {
            previous_response_id: self.last_response_id.clone(),
            compacted_summary: self.compacted_summary.clone(),
        }
    }

    pub fn record_turn(
        &mut self,
        response_id: Option<String>,
        input_tokens: u64,
        cleared_by_tool: bool,
    ) {
        if cleared_by_tool {
            self.clear();
            return;
        }
        self.last_active_at = Some(Instant::now());
        self.turn_count += 1;
        self.last_input_tokens = input_tokens;
        if let Some(id) = response_id {
            self.last_response_id = Some(id);
        }
    }

    pub fn clear(&mut self) {
        self.last_response_id = None;
        self.turn_count = 0;
        self.last_input_tokens = 0;
        self.last_active_at = None;
        self.compacted_summary = None;
        self.compacting = false;
    }

    /// Begin background compaction if limits are reached (or `force == true`).
    pub fn try_begin_compaction(&mut self, force: bool) -> Option<(String, Option<String>)> {
        self.prune_if_idle(Instant::now());
        if self.compacting {
            return None;
        }
        let resp_id = self.last_response_id.clone()?;
        let hit_turns = self.max_turns > 0 && self.turn_count >= self.max_turns;
        let hit_tokens = self.max_tokens > 0 && self.last_input_tokens >= self.max_tokens;
        if !force && !hit_turns && !hit_tokens {
            return None;
        }
        self.compacting = true;
        Some((resp_id, self.compacted_summary.clone()))
    }

    /// Commit compacted summary only if no newer turn or clear modified `last_response_id`.
    pub fn finish_compaction(&mut self, expected_response_id: &str, summary: String) -> bool {
        self.compacting = false;
        if self.last_response_id.as_deref() != Some(expected_response_id) {
            return false;
        }
        self.last_response_id = None;
        self.turn_count = 0;
        self.last_input_tokens = 0;
        self.compacted_summary = Some(summary);
        self.compaction_count += 1;
        self.last_active_at = Some(Instant::now());
        true
    }

    pub fn abort_compaction(&mut self) {
        self.compacting = false;
    }

    pub fn snapshot(&mut self) -> ContextSnapshot {
        let now = Instant::now();
        self.prune_if_idle(now);
        let idle_remaining_secs = if self.idle_timeout.is_zero() {
            None
        } else {
            self.last_active_at.map(|last| {
                self.idle_timeout
                    .saturating_sub(now.saturating_duration_since(last))
                    .as_secs()
            })
        };
        ContextSnapshot {
            active: self.last_response_id.is_some() || self.compacted_summary.is_some(),
            turn_count: self.turn_count,
            max_turns: self.max_turns,
            last_input_tokens: self.last_input_tokens,
            max_tokens: self.max_tokens,
            idle_timeout_secs: self.idle_timeout.as_secs(),
            idle_remaining_secs,
            compaction_count: self.compaction_count,
            compacting: self.compacting,
            compacted_summary: self.compacted_summary.clone(),
        }
    }
}

/// Incrementally splits streamed LLM text by punctuation while stripping `<memo>...</memo>`
/// and parsing inline `<voice:ALIAS>...</voice>` speaker switches.
#[derive(Debug, Default)]
pub struct SentenceSplitter {
    in_memo: bool,
    pending_tag: String,
    pending_speech: String,
    memo_buf: String,
    spoken_full: String,
    current_voice: Option<String>,
    trim_leading_colon: bool,
    has_voice_tag: bool,
    last_logged_voice: Option<Option<String>>,
}

/// One TTS sentence paired with an optional inline voice override alias.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpokenSegment {
    pub voice: Option<String>,
    pub text: String,
}

impl SentenceSplitter {
    pub fn push_chunk(&mut self, chunk: &str) -> Vec<SpokenSegment> {
        let mut emitted = Vec::new();
        for ch in chunk.chars() {
            if self.in_memo {
                self.memo_buf.push(ch);
                if self.memo_buf.ends_with("</memo>") {
                    let new_len = self.memo_buf.len() - "</memo>".len();
                    self.memo_buf.truncate(new_len);
                    self.in_memo = false;
                }
                continue;
            }

            if !self.pending_tag.is_empty() {
                if ch == '<' {
                    let buffered = std::mem::take(&mut self.pending_tag);
                    for bch in buffered.chars() {
                        self.push_speech_char(bch, &mut emitted);
                    }
                    self.pending_tag.push('<');
                    continue;
                }

                self.pending_tag.push(ch);

                if self.pending_tag == "<memo>" {
                    self.pending_tag.clear();
                    self.in_memo = true;
                    continue;
                }

                if self.pending_tag == "</voice>" {
                    self.pending_tag.clear();
                    if let Some(seg) = self.take_clean_sentence() {
                        emitted.push(seg);
                    }
                    self.current_voice = None;
                    self.trim_leading_colon = false;
                    self.has_voice_tag = true;
                    continue;
                }

                if ch == '>'
                    && (self.pending_tag.starts_with("<voice:")
                        || self.pending_tag.starts_with("<voice："))
                {
                    let tag = std::mem::take(&mut self.pending_tag);
                    let raw_alias = tag
                        .strip_prefix("<voice:")
                        .or_else(|| tag.strip_prefix("<voice："))
                        .and_then(|s| s.strip_suffix('>'))
                        .unwrap_or("")
                        .trim();

                    if let Some(seg) = self.take_clean_sentence() {
                        emitted.push(seg);
                    }
                    self.current_voice = if raw_alias.is_empty() {
                        None
                    } else {
                        Some(raw_alias.to_string())
                    };
                    self.trim_leading_colon = true;
                    self.has_voice_tag = true;
                    continue;
                }

                let valid_prefix = !matches!(ch, '\n' | '\r')
                    && self.pending_tag.chars().count() <= 48
                    && ("<memo>".starts_with(&self.pending_tag)
                        || "</voice>".starts_with(&self.pending_tag)
                        || "<voice:".starts_with(&self.pending_tag)
                        || "<voice：".starts_with(&self.pending_tag)
                        || self.pending_tag.starts_with("<voice:")
                        || self.pending_tag.starts_with("<voice："));

                if !valid_prefix {
                    let buffered = std::mem::take(&mut self.pending_tag);
                    for bch in buffered.chars() {
                        self.push_speech_char(bch, &mut emitted);
                    }
                }
                continue;
            }

            if ch == '<' {
                self.pending_tag.push('<');
                continue;
            }

            self.push_speech_char(ch, &mut emitted);
        }
        emitted
    }

    fn push_speech_char(&mut self, ch: char, emitted: &mut Vec<SpokenSegment>) {
        self.pending_speech.push(ch);
        let is_hard = matches!(ch, '。' | '！' | '？' | '；' | '\n' | '!' | '?');
        let is_soft = matches!(ch, '，' | ',')
            && self.pending_speech.chars().count() >= SOFT_COMMA_SPLIT_CHARS;
        if is_hard || is_soft {
            if let Some(clean) = self.take_clean_sentence() {
                emitted.push(clean);
            }
        }
    }

    pub fn finish(mut self) -> (Option<SpokenSegment>, String, String) {
        if !self.pending_tag.is_empty() && !self.in_memo {
            self.pending_speech.push_str(&self.pending_tag);
            self.pending_tag.clear();
        }
        let trailing = self.take_clean_sentence();
        (
            trailing,
            self.spoken_full.trim().to_string(),
            self.memo_buf.trim().to_string(),
        )
    }

    fn take_clean_sentence(&mut self) -> Option<SpokenSegment> {
        let raw = std::mem::take(&mut self.pending_speech);
        let mut clean = sanitize_spoken_text(&raw);
        if self.trim_leading_colon {
            clean = clean
                .trim_start_matches(|c: char| c.is_whitespace() || c == ':' || c == '：')
                .to_string();
        }
        if clean.is_empty() {
            None
        } else {
            self.trim_leading_colon = false;
            if self.has_voice_tag {
                let voice_changed = self.last_logged_voice.as_ref() != Some(&self.current_voice);
                if voice_changed {
                    if !self.spoken_full.is_empty() {
                        self.spoken_full.push('\n');
                    }
                    let label = self.current_voice.as_deref().unwrap_or("默认");
                    self.spoken_full.push('[');
                    self.spoken_full.push_str(label);
                    self.spoken_full.push_str("] ");
                    self.last_logged_voice = Some(self.current_voice.clone());
                } else if !self.spoken_full.is_empty() {
                    self.spoken_full.push(' ');
                }
            } else if !self.spoken_full.is_empty() {
                self.spoken_full.push(' ');
            }
            self.spoken_full.push_str(&clean);
            Some(SpokenSegment {
                voice: self.current_voice.clone(),
                text: clean,
            })
        }
    }
}

/// Split a complete script containing optional `<voice:ALIAS>` tags into ordered speech segments.
pub fn split_spoken_segments(raw: &str) -> (Vec<SpokenSegment>, String) {
    let mut splitter = SentenceSplitter::default();
    let mut segments = splitter.push_chunk(raw);
    let (trailing, spoken_full, _) = splitter.finish();
    if let Some(last) = trailing {
        segments.push(last);
    }
    (segments, spoken_full)
}

/// Remove markdown markers and raw URLs so TTS only reads clean natural speech.
pub fn sanitize_spoken_text(input: &str) -> String {
    let mut cleaned = String::with_capacity(input.len());
    for word in input.split_whitespace() {
        if word.starts_with("http://") || word.starts_with("https://") {
            continue;
        }
        if !cleaned.is_empty() {
            cleaned.push(' ');
        }
        cleaned.push_str(word);
    }

    cleaned
        .replace("**", "")
        .replace("__", "")
        .replace(['`', '*', '#', '~'], "")
        .trim()
        .to_string()
}

/// DashScope OpenAI-compatible Responses API client for `qwen3.8-omni-flash`.
pub struct LlmClient {
    http: Client,
    api_key: String,
    responses_url: String,
    model: String,
    enable_thinking: bool,
    reminders: Arc<dyn ReminderStore>,
    voice_manager: Arc<VoiceManager>,
    music_manager: Arc<MusicManager>,
    channel_history: Arc<ChannelAudioHistory>,
}

impl LlmClient {
    pub fn new(
        cfg: &Config,
        reminders: Arc<dyn ReminderStore>,
        voice_manager: Arc<VoiceManager>,
        music_manager: Arc<MusicManager>,
        channel_history: Arc<ChannelAudioHistory>,
    ) -> Result<Option<Self>> {
        let Some(api_key) = cfg.dashscope_api_key.clone() else {
            tracing::warn!("DASHSCOPE_API_KEY is unset; LLM brain disabled until configured");
            return Ok(None);
        };

        let http = Client::builder()
            .timeout(Duration::from_secs(cfg.llm_timeout_secs))
            .build()
            .context("failed to initialize HTTP client for DashScope")?;

        Ok(Some(Self {
            http,
            api_key,
            responses_url: cfg.dashscope_responses_url.clone(),
            model: cfg.dashscope_chat_model.clone(),
            enable_thinking: cfg.llm_enable_thinking,
            reminders,
            voice_manager,
            music_manager,
            channel_history,
        }))
    }

    pub async fn run_turn(
        &self,
        input: TurnInput,
        meta: TurnMetadata,
        session: SessionHandle,
        sentence_tx: mpsc::UnboundedSender<SpokenSegment>,
        mut on_tool_start: impl FnMut(),
    ) -> Result<TurnOutcome> {
        let now_cst = beijing_now();
        let now_cst_str = now_cst.format("%Y-%m-%d %H:%M:%S").to_string();
        let members_str = if meta.channel_members.is_empty() {
            "暂无其他成员".to_string()
        } else {
            meta.channel_members.join("、")
        };

        let (active_voice_str, available_voices_str) =
            match self.voice_manager.list_snapshot().await {
                Ok(snap) => {
                    let active = snap
                        .active_alias
                        .as_deref()
                        .unwrap_or("default")
                        .to_string();
                    let mut names = vec!["default".to_string()];
                    for v in snap.voices {
                        if v.alias == v.source_nickname {
                            names.push(v.alias);
                        } else {
                            names.push(format!("{}[来自{}]", v.alias, v.source_nickname));
                        }
                    }
                    (active, names.join("、"))
                }
                Err(_) => ("default".to_string(), "default".to_string()),
            };

        // Keep instructions prefix stable across turns so DashScope Session Cache hits consistently.
        let music_cap = if meta.music_bot_enabled {
            "B站搜歌点歌/音响控制或"
        } else {
            ""
        };
        let music_rule = if meta.music_bot_enabled {
            "当用户想点歌或放歌（如“放一首周杰伦的晴天”“搜某某UP主的MV”）时，必须先调用 search_bilibili_music 检索，优先挑选 preferred_up 为 true 或干净高分 MV 候选，再调用 play_bilibili_video 传入搜索结果中的精确 bvid 发送给频道音响机器人（若用户说“加进队列/下一首再放/排进歌单”，则传 enqueue=true；严禁凭记忆编造 BV 号；若用户紧接着说“换一个版本 / 放第二个”，直接从刚才搜到的候选中选另一个 bvid 调用 play_bilibili_video）；点播成功后只需一句话极简确认以免盖过前奏；当用户要求控制频道音响机器人（暂停音乐、继续播放、停止放歌、切歌/下一首、上一首、清空歌单）时，必须调用 control_music_bot；当用户想收藏/移除/查看优先推荐的 MV UP 主时，调用 manage_preferred_music_up；"
        } else {
            ""
        };
        let mut instructions = format!(
            "你是语音频道里的语音AI助手“{}”。\n\
             严格遵守：\n\
             1. 你本身没有内置闹钟、提醒存储、音色切换/复刻、频道最近录音、{music_cap}实时信息能力。只要用户要求设置、查询或取消提醒，必须调用 create_reminder / list_reminders / cancel_reminder 工具；只要用户要求复刻声音、查看已有音色、永久切换默认音色（包括切回默认原声）或删除音色，必须调用 clone_voice / list_voices / switch_voice / delete_voice 工具（复刻说话人自己的声音可传 target_speaker=\"self\" 或省略）；当用户询问或提及频道里刚才聊的内容（如“我们刚刚在聊什么”“刚才谁说了什么”“你怎么看刚才的讨论”“接着刚才的话题聊聊”等需要了解近期频道对话的场景）时，必须调用 read_recent_channel_audio 工具听取近期录音后再回答；{music_rule}严禁未调用工具就口头假装操作成功或凭空猜测大家聊过什么；涉及天气、新闻、股价、赛事、最新动态等实时信息时请使用联网搜索；当且仅当用户明确要求忘记之前聊的、清空上下文或开启新话题时，调用 clear_conversation 工具。\n\
             2. 单轮临时用某个音色说话与自由多音色切换：日常普通问答不要输出任何 <voice:...> 标签，保持 1 到 3 句简洁口语；当用户要求仅在本轮用某人声音说话（如“用张三的声音夸我一句”），或要求表演双人对口相声、频道小剧场、多角色演绎、旁白加角色模仿时，不要调用工具，直接在口语台词前插入 <voice:音色名>（如 <voice:张三>你这把操作有点下饭。<voice:李四>那必须的！<voice:default>我来当裁判）。标签内必须填“可用音色”里的精确名字（不要写 [来自...]）或 default，且 > 后不要加冒号，一般 1 到 8 句对白即可。\n\
             3. 最终回复将直接送入TTS朗读，必须纯口语、简短精炼，除 <voice:...> 和末尾 <memo>...</memo> 标签外，禁止输出Markdown、星号、项目符号、代码块或URL链接。\n\
             4. 在最终回复末尾可附带极简标签 <memo>用户问了什么</memo>（例如 <memo>问明天北京天气</memo>），该标签不会朗读，仅用于日志展示。",
            meta.bot_nickname
        );
        if let Some(summary) = session
            .compacted_summary
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            instructions.push_str("\n\n【此前对话压缩摘要，请自然衔接】\n");
            instructions.push_str(summary.trim());
        }

        let meta_prefix = format!(
            "[当前北京时间: {} (+08:00) | 说话人: {} | 频道成员: {} | 当前音色: {} | 可用音色: {}]",
            now_cst_str, meta.speaker, members_str, active_voice_str, available_voices_str
        );
        let user_item = match &input {
            TurnInput::AudioWavDataUri(data_uri) => json!({
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": meta_prefix
                    },
                    {
                        "type": "input_audio",
                        "audio_url": data_uri,
                        "format": "wav"
                    }
                ]
            }),
            TurnInput::Text(text) => json!({
                "role": "user",
                "content": format!("{meta_prefix} {text}")
            }),
        };

        let tools = build_responses_tools(
            meta.enable_search,
            meta.music_bot_enabled,
            self.channel_history.max_secs(),
        );
        let mut current_prev_id = session.previous_response_id;
        let mut current_input = vec![user_item];
        let mut tools_used = Vec::new();
        let mut tool_notified = false;
        let mut cleared_context = false;
        let mut last_response_id: Option<String> = None;
        let mut last_input_tokens: u64 = 0;
        let mut splitter = SentenceSplitter::default();

        let mut notify_tool = || {
            if !tool_notified {
                on_tool_start();
                tool_notified = true;
            }
        };

        for round in 0..=MAX_TOOL_ROUNDS {
            let mut body = build_responses_request_body(
                &self.model,
                &instructions,
                &current_input,
                &tools,
                current_prev_id.as_deref(),
                true,
                self.enable_thinking,
            );

            let round_res = match self
                .stream_responses_round(&body, true, &mut splitter, &sentence_tx, &mut notify_tool)
                .await
            {
                Ok(res) => res,
                Err(RoundFailure::StalePreviousResponseId(_err))
                    if round == 0 && current_prev_id.is_some() =>
                {
                    tracing::warn!(
                        stale_id = ?current_prev_id,
                        "previous_response_id rejected by DashScope; retrying turn cleanly"
                    );
                    current_prev_id = None;
                    body = build_responses_request_body(
                        &self.model,
                        &instructions,
                        &current_input,
                        &tools,
                        None,
                        true,
                        self.enable_thinking,
                    );
                    self.stream_responses_round(
                        &body,
                        true,
                        &mut splitter,
                        &sentence_tx,
                        &mut notify_tool,
                    )
                    .await
                    .map_err(|f| f.into_anyhow())?
                }
                Err(other) => return Err(other.into_anyhow()),
            };

            if round_res.response_id.is_some() {
                last_response_id = round_res.response_id.clone();
            }
            if round_res.input_tokens > 0 {
                last_input_tokens = round_res.input_tokens;
            }

            tracing::debug!(
                response_id = ?last_response_id,
                input_tokens = last_input_tokens,
                used_web_search = round_res.used_web_search,
                function_calls = round_res.function_calls.len(),
                raw_len = round_res.raw_text.len(),
                "completed DashScope Responses SSE round"
            );

            if round_res.used_web_search && !tools_used.iter().any(|t| t == "web_search") {
                tools_used.push("web_search".to_string());
            }

            if round_res.function_calls.is_empty() {
                let (trailing, spoken_reply, memo) = splitter.finish();
                if let Some(last) = trailing {
                    let _ = sentence_tx.send(last);
                }
                let user_memo = if !memo.is_empty() {
                    memo
                } else {
                    match &input {
                        TurnInput::Text(t) => t.clone(),
                        TurnInput::AudioWavDataUri(_) => "语音提问".to_string(),
                    }
                };
                return Ok(TurnOutcome {
                    spoken_reply,
                    user_memo,
                    tools_used,
                    response_id: if cleared_context {
                        None
                    } else {
                        last_response_id
                    },
                    input_tokens: if cleared_context {
                        0
                    } else {
                        last_input_tokens
                    },
                    cleared_context,
                });
            }

            notify_tool();

            let mut next_outputs = Vec::with_capacity(round_res.function_calls.len() * 2 + 1);
            let mut extra_user_items = Vec::new();
            let can_chain_prev = round_res.response_id.is_some();
            for fc in round_res.function_calls {
                tools_used.push(fc.name.clone());
                let (result_json, attached_item) = match fc.name.as_str() {
                    "clear_conversation" => {
                        cleared_context = true;
                        (json!({ "ok": true, "cleared": true }).to_string(), None)
                    }
                    "create_reminder" | "list_reminders" | "cancel_reminder" => (
                        execute_reminder_tool(
                            &self.reminders,
                            &meta.speaker,
                            &fc.name,
                            &fc.arguments,
                        )
                        .await,
                        None,
                    ),
                    "read_recent_channel_audio" => {
                        let out =
                            execute_channel_audio_tool(&self.channel_history, &meta, &fc.arguments);
                        (out.output_json, out.attached_user_item)
                    }
                    "search_bilibili_music"
                    | "play_bilibili_video"
                    | "control_music_bot"
                    | "manage_preferred_music_up" => {
                        if !meta.music_bot_enabled {
                            (
                                json!({
                                    "error": "频道 B 站音响联动当前未开启，可在 Web 控制台开启或设置 TS_MUSIC_BOT_ENABLED=true"
                                })
                                .to_string(),
                                None,
                            )
                        } else {
                            (
                                execute_music_tool(
                                    &self.music_manager,
                                    &meta.speaker,
                                    &fc.name,
                                    &fc.arguments,
                                )
                                .await,
                                None,
                            )
                        }
                    }
                    _ => (
                        execute_voice_tool(&self.voice_manager, &meta, &fc.name, &fc.arguments)
                            .await,
                        None,
                    ),
                };
                tracing::info!(tool = %fc.name, result = %result_json, "executed LLM function tool");
                if !can_chain_prev {
                    next_outputs.push(json!({
                        "type": "function_call",
                        "call_id": fc.call_id,
                        "name": fc.name,
                        "arguments": fc.arguments
                    }));
                }
                next_outputs.push(json!({
                    "type": "function_call_output",
                    "call_id": fc.call_id,
                    "output": result_json
                }));
                if let Some(item) = attached_item {
                    extra_user_items.push(item);
                }
            }
            next_outputs.extend(extra_user_items);

            if let Some(prev) = round_res.response_id {
                current_prev_id = Some(prev);
                current_input = next_outputs;
            } else {
                current_input.extend(next_outputs);
            }
        }

        let (trailing, spoken_reply, memo) = splitter.finish();
        if let Some(last) = trailing {
            let _ = sentence_tx.send(last);
        }
        Ok(TurnOutcome {
            spoken_reply,
            user_memo: memo,
            tools_used,
            response_id: if cleared_context {
                None
            } else {
                last_response_id
            },
            input_tokens: if cleared_context {
                0
            } else {
                last_input_tokens
            },
            cleared_context,
        })
    }

    /// Summarize a long stateful Responses session into a compact plain-text memory string.
    pub async fn compact_session(
        &self,
        previous_response_id: &str,
        existing_summary: Option<&str>,
    ) -> Result<String> {
        let mut instructions = "你是对话记忆压缩器。请将此前所有对话提炼为不超过300字的纯中文事实摘要，必须保留关键人名、数字、事件细节、已设提醒、用户偏好及未完话题。禁止输出Markdown或多余寒暄。".to_string();
        if let Some(prev) = existing_summary.filter(|s| !s.trim().is_empty()) {
            instructions.push_str("\n\n【更早阶段已压缩摘要，请合并保留】\n");
            instructions.push_str(prev.trim());
        }

        let input = vec![json!({
            "role": "user",
            "content": "请把截止目前为止的全部对话上下文压缩为一条高密度中文记忆摘要。"
        })];
        let empty_tools = json!([]);
        let body = build_responses_request_body(
            &self.model,
            &instructions,
            &input,
            &empty_tools,
            Some(previous_response_id),
            false,
            false,
        );

        let mut splitter = SentenceSplitter::default();
        let (dummy_tx, mut dummy_rx) = mpsc::unbounded_channel();
        let _ = self
            .stream_responses_round(&body, false, &mut splitter, &dummy_tx, &mut || {})
            .await
            .map_err(|e| e.into_anyhow())?;
        drop(dummy_tx);
        while dummy_rx.recv().await.is_some() {}

        let (trailing, mut full, _) = splitter.finish();
        if let Some(last) = trailing {
            if !full.is_empty() {
                full.push(' ');
            }
            full.push_str(&last.text);
        }
        let summary = sanitize_spoken_text(&full);
        if summary.is_empty() {
            bail!("DashScope session compaction produced empty summary");
        }
        Ok(summary)
    }

    async fn stream_responses_round(
        &self,
        body: &Value,
        use_session_cache: bool,
        splitter: &mut SentenceSplitter,
        sentence_tx: &mpsc::UnboundedSender<SpokenSegment>,
        on_tool_activity: &mut impl FnMut(),
    ) -> std::result::Result<RoundOutput, RoundFailure> {
        let mut req = self
            .http
            .post(&self.responses_url)
            .bearer_auth(&self.api_key);
        if use_session_cache {
            req = req.header("x-dashscope-session-cache", "enable");
        }
        let resp = req
            .json(body)
            .send()
            .await
            .context("failed to send request to DashScope Responses API")
            .map_err(RoundFailure::Other)?;

        let status = resp.status();
        if !status.is_success() {
            let err_body = resp.text().await.unwrap_or_default();
            let err = anyhow::anyhow!("DashScope Responses API returned HTTP {status}: {err_body}");
            if (status.as_u16() == 400 || status.as_u16() == 404)
                && err_body.contains("previous_response_id")
            {
                return Err(RoundFailure::StalePreviousResponseId(err));
            }
            return Err(RoundFailure::Other(err));
        }

        let mut raw_text = String::new();
        let mut function_calls = Vec::new();
        let mut used_web_search = false;
        let mut response_id = None;
        let mut input_tokens = 0;
        let mut byte_buf: Vec<u8> = Vec::new();
        let mut stream = resp.bytes_stream();

        while let Some(chunk_res) = stream.next().await {
            let chunk = chunk_res
                .context("error reading DashScope Responses SSE stream")
                .map_err(RoundFailure::Other)?;
            byte_buf.extend_from_slice(&chunk);

            while let Some(pos) = byte_buf.iter().position(|&b| b == b'\n') {
                let mut line_bytes: Vec<u8> = byte_buf.drain(..=pos).collect();
                line_bytes.pop(); // strip '\n'
                if line_bytes.last() == Some(&b'\r') {
                    line_bytes.pop();
                }
                let line = String::from_utf8_lossy(&line_bytes);
                process_responses_sse_line(
                    &line,
                    &mut raw_text,
                    &mut function_calls,
                    &mut used_web_search,
                    &mut response_id,
                    &mut input_tokens,
                    splitter,
                    sentence_tx,
                    on_tool_activity,
                )
                .map_err(RoundFailure::Other)?;
            }
        }

        if !byte_buf.is_empty() {
            if byte_buf.last() == Some(&b'\r') {
                byte_buf.pop();
            }
            let trailing = String::from_utf8_lossy(&byte_buf);
            if !trailing.trim().is_empty() {
                process_responses_sse_line(
                    trailing.trim(),
                    &mut raw_text,
                    &mut function_calls,
                    &mut used_web_search,
                    &mut response_id,
                    &mut input_tokens,
                    splitter,
                    sentence_tx,
                    on_tool_activity,
                )
                .map_err(RoundFailure::Other)?;
            }
        }

        Ok(RoundOutput {
            raw_text,
            function_calls,
            used_web_search,
            response_id,
            input_tokens,
        })
    }
}

enum RoundFailure {
    StalePreviousResponseId(anyhow::Error),
    Other(anyhow::Error),
}

impl RoundFailure {
    fn into_anyhow(self) -> anyhow::Error {
        match self {
            Self::StalePreviousResponseId(err) | Self::Other(err) => err,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn process_responses_sse_line(
    line: &str,
    raw_text: &mut String,
    function_calls: &mut Vec<FunctionCallItem>,
    used_web_search: &mut bool,
    response_id: &mut Option<String>,
    input_tokens: &mut u64,
    splitter: &mut SentenceSplitter,
    sentence_tx: &mpsc::UnboundedSender<SpokenSegment>,
    on_tool_activity: &mut impl FnMut(),
) -> Result<()> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with(':') || trimmed.starts_with("event:") {
        return Ok(());
    }
    let Some(data) = trimmed.strip_prefix("data:") else {
        return Ok(());
    };
    let payload = data.trim();
    if payload == "[DONE]" {
        return Ok(());
    }

    let parsed: Value = match serde_json::from_str(payload) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, payload, "ignoring malformed Responses SSE JSON chunk");
            return Ok(());
        }
    };

    let ev_type = parsed.get("type").and_then(Value::as_str).unwrap_or("");
    match ev_type {
        "response.output_text.delta" => {
            if let Some(delta) = parsed
                .get("delta")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                raw_text.push_str(delta);
                for sentence in splitter.push_chunk(delta) {
                    let _ = sentence_tx.send(sentence);
                }
            }
        }
        "response.output_text.done" => {
            if raw_text.is_empty() {
                if let Some(full) = parsed
                    .get("text")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    raw_text.push_str(full);
                    for sentence in splitter.push_chunk(full) {
                        let _ = sentence_tx.send(sentence);
                    }
                }
            }
        }
        "response.web_search_call.in_progress" | "response.web_search_call.searching" => {
            *used_web_search = true;
            on_tool_activity();
        }
        "response.output_item.added" => {
            if parsed
                .get("item")
                .and_then(|item| item.get("type"))
                .and_then(Value::as_str)
                == Some("web_search_call")
            {
                *used_web_search = true;
                on_tool_activity();
            }
        }
        "response.output_item.done" => {
            if let Some(item) = parsed.get("item") {
                match item.get("type").and_then(Value::as_str) {
                    Some("web_search_call") => {
                        *used_web_search = true;
                    }
                    Some("function_call") => {
                        let call_id = item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let arguments = match item.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) if !other.is_null() => other.to_string(),
                            _ => "{}".to_string(),
                        };
                        if !name.is_empty() {
                            function_calls.push(FunctionCallItem {
                                call_id,
                                name,
                                arguments,
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
        "response.completed" => {
            if let Some(resp_obj) = parsed.get("response") {
                if let Some(id) = resp_obj.get("id").and_then(Value::as_str) {
                    *response_id = Some(id.to_string());
                }
                if raw_text.is_empty() && function_calls.is_empty() {
                    if let Some(items) = resp_obj.get("output").and_then(Value::as_array) {
                        for item in items {
                            match item.get("type").and_then(Value::as_str) {
                                Some("message") => {
                                    if let Some(contents) =
                                        item.get("content").and_then(Value::as_array)
                                    {
                                        for part in contents {
                                            if let Some(txt) = part
                                                .get("text")
                                                .and_then(Value::as_str)
                                                .filter(|s| !s.is_empty())
                                            {
                                                raw_text.push_str(txt);
                                                for sentence in splitter.push_chunk(txt) {
                                                    let _ = sentence_tx.send(sentence);
                                                }
                                            }
                                        }
                                    }
                                }
                                Some("function_call") => {
                                    let call_id = item
                                        .get("call_id")
                                        .and_then(Value::as_str)
                                        .unwrap_or("")
                                        .to_string();
                                    let name = item
                                        .get("name")
                                        .and_then(Value::as_str)
                                        .unwrap_or("")
                                        .to_string();
                                    let arguments = match item.get("arguments") {
                                        Some(Value::String(s)) => s.clone(),
                                        Some(other) if !other.is_null() => other.to_string(),
                                        _ => "{}".to_string(),
                                    };
                                    if !name.is_empty() {
                                        function_calls.push(FunctionCallItem {
                                            call_id,
                                            name,
                                            arguments,
                                        });
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    if raw_text.is_empty() && function_calls.is_empty() {
                        tracing::warn!(
                            status = ?resp_obj.get("status"),
                            incomplete = ?resp_obj.get("incomplete_details"),
                            output = ?resp_obj.get("output"),
                            "DashScope completed response with empty output"
                        );
                    }
                }
                if let Some(usage) = resp_obj.get("usage") {
                    if let Some(toks) = usage.get("input_tokens").and_then(Value::as_u64) {
                        *input_tokens = toks;
                    }
                    if let Some(cached) = usage
                        .get("input_tokens_details")
                        .and_then(|d| d.get("cached_tokens"))
                        .and_then(Value::as_u64)
                    {
                        tracing::debug!(
                            input_tokens = *input_tokens,
                            cached_tokens = cached,
                            "DashScope session usage"
                        );
                    }
                }
            }
        }
        "response.failed" | "error" => {
            bail!("DashScope Responses API stream error: {payload}");
        }
        _ => {}
    }

    Ok(())
}

struct RoundOutput {
    raw_text: String,
    function_calls: Vec<FunctionCallItem>,
    used_web_search: bool,
    response_id: Option<String>,
    input_tokens: u64,
}

struct FunctionCallItem {
    call_id: String,
    name: String,
    arguments: String,
}

fn build_responses_tools(
    include_web_search: bool,
    include_music_bot: bool,
    max_history_secs: u64,
) -> Value {
    let mut tools = Vec::with_capacity(14);
    if include_web_search {
        tools.push(json!({ "type": "web_search" }));
    }
    tools.push(json!({
        "type": "function",
        "name": "create_reminder",
        "description": "创建一个定时提醒，到点后会在TS语音频道主动语音播报并发送频道文字消息。可使用 delay_seconds（几秒后）或 due_at（北京时间 YYYY-MM-DD HH:MM:SS）。",
        "parameters": {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "提醒事项内容，简短口语化"
                },
                "delay_seconds": {
                    "type": "integer",
                    "description": "多少秒后提醒，例如1分钟后为60"
                },
                "due_at": {
                    "type": "string",
                    "description": "北京时间目标时刻，格式 YYYY-MM-DD HH:MM 或 YYYY-MM-DD HH:MM:SS"
                }
            },
            "required": ["content"]
        }
    }));
    tools.push(json!({
        "type": "function",
        "name": "list_reminders",
        "description": "列出当前所有未到期的待办提醒事项。",
        "parameters": {
            "type": "object",
            "properties": {}
        }
    }));
    tools.push(json!({
        "type": "function",
        "name": "cancel_reminder",
        "description": "根据提醒编号取消一条待办提醒。",
        "parameters": {
            "type": "object",
            "properties": {
                "id": {
                    "type": "integer",
                    "description": "提醒编号"
                }
            },
            "required": ["id"]
        }
    }));
    tools.push(json!({
        "type": "function",
        "name": "clear_conversation",
        "description": "清空当前对话上下文、遗忘之前的聊天记录并开启全新话题。仅当用户明确要求忘记之前聊的、清空上下文或开启新话题时调用。",
        "parameters": {
            "type": "object",
            "properties": {}
        }
    }));
    tools.push(json!({
        "type": "function",
        "name": "clone_voice",
        "description": "从当前语音频道最近几秒的滚动录音缓存中提取目标成员的声音并用 cosyvoice-v3-flash 进行异步复刻。目标成员需要先在频道里说满3秒。复刻提交后约5~15秒完成并自动切换。",
        "parameters": {
            "type": "object",
            "properties": {
                "target_speaker": {
                    "type": "string",
                    "description": "要复刻声音的成员昵称；若复刻当前说话人自己，传 self 或留空"
                },
                "alias": {
                    "type": "string",
                    "description": "可选，给新音色起的别名（留空则默认使用目标成员昵称）"
                }
            }
        }
    }));
    tools.push(json!({
        "type": "function",
        "name": "list_voices",
        "description": "查询当前已复刻保存的所有音色列表、正在生效的音色、部署中的任务以及频道内已缓存够录音的成员。",
        "parameters": {
            "type": "object",
            "properties": {}
        }
    }));
    tools.push(json!({
        "type": "function",
        "name": "switch_voice",
        "description": "永久切换后续所有回复使用的默认音色，传入已保存的音色名称/来源昵称，或传 default / 默认 恢复系统原声。",
        "parameters": {
            "type": "object",
            "properties": {
                "voice_name": {
                    "type": "string",
                    "description": "目标音色名称，或传 default 恢复默认原声"
                }
            },
            "required": ["voice_name"]
        }
    }));
    tools.push(json!({
        "type": "function",
        "name": "delete_voice",
        "description": "删除一个不再需要的已复刻音色。",
        "parameters": {
            "type": "object",
            "properties": {
                "voice_name": {
                    "type": "string",
                    "description": "要删除的音色名称"
                }
            },
            "required": ["voice_name"]
        }
    }));
    tools.push(json!({
        "type": "function",
        "name": "read_recent_channel_audio",
        "description": format!(
            "读取语音频道最近10到{max_history_secs}秒的多人讨论录音及发言人时间轴。每当用户询问“我们刚刚在聊什么”“刚才谁说了啥”，或者要求你对刚才的讨论发表看法、总结、评价或接着刚才聊的话题继续对话时使用。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "seconds": {
                    "type": "integer",
                    "description": format!("要读取最近多少秒的频道录音（默认 {max_history_secs}，范围 10~{max_history_secs}）")
                }
            }
        }
    }));
    if include_music_bot {
        tools.push(json!({
            "type": "function",
            "name": "search_bilibili_music",
            "description": "在B站检索音乐MV或歌曲视频，自动过滤过短切片和杂音并按用户收藏的MV UP主及MV分区加权排序，返回前5个带有真实bvid的候选结果。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "歌曲搜索词，建议包含歌手与歌名（如“周杰伦 晴天”或“陈奕迅 富士山下”）"
                    },
                    "prefer_mv": {
                        "type": "boolean",
                        "description": "是否优先搜索官方MV/音乐区MV（默认 true；若用户明确要现场/钢琴/翻唱则传 false）"
                    },
                    "up_name": {
                        "type": "string",
                        "description": "可选，用户指定的B站UP主昵称或UID"
                    },
                    "allow_cover_or_live": {
                        "type": "boolean",
                        "description": "当用户明确想听翻唱/Live现场版时设为 true（默认 false）"
                    },
                    "allow_long_mix": {
                        "type": "boolean",
                        "description": "当用户明确要求串烧、歌单合集或完整演唱会时设为 true（默认 false）"
                    }
                },
                "required": ["query"]
            }
        }));
        tools.push(json!({
            "type": "function",
            "name": "play_bilibili_video",
            "description": "将经过检索验证的B站BV号发送给频道音响机器人（立即播放 !b v BV号，或加入队列 !b add BV号）。bvid必须来自 search_bilibili_music 返回的真实候选，严禁编造。",
            "parameters": {
                "type": "object",
                "properties": {
                    "bvid": {
                        "type": "string",
                        "description": "目标视频的精确BV号（形如 BV1xx411c7mD，必须出自搜索候选或最近播放）"
                    },
                    "enqueue": {
                        "type": "boolean",
                        "description": "是否仅加入播放队列而不立即打断当前歌曲（false/省略=立即播放 !b v，true=加入队列 !b add）"
                    },
                    "reason": {
                        "type": "string",
                        "description": "可选，简短说明选择该版本的原因"
                    }
                },
                "required": ["bvid"]
            }
        }));
        tools.push(json!({
            "type": "function",
            "name": "control_music_bot",
            "description": "向频道里的音响机器人发送播放控制指令：暂停(!pause)、继续播放(!play)、停止(!stop)、切下一首(!b next)、回放上一首(!b pre)或停止并清空队列(!b clear)。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["pause", "resume", "stop", "next", "previous", "clear"],
                        "description": "控制动作：pause 暂停，resume 继续/恢复播放，stop 停止，next 下一首，previous 上一首，clear 清空歌单队列"
                    }
                },
                "required": ["action"]
            }
        }));
        tools.push(json!({
            "type": "function",
            "name": "manage_preferred_music_up",
            "description": "管理优先推荐的B站MV UP主收藏列表：添加（可留空以收藏最近刚点播那首歌的UP主）、移除或查看列表。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["add", "remove", "list"],
                        "description": "操作类型：add 添加，remove 移除，list 查看"
                    },
                    "up_name": {
                        "type": "string",
                        "description": "UP主昵称或UID；当 action 为 add 且留空时默认添加上一首点播歌曲的UP主"
                    }
                },
                "required": ["action"]
            }
        }));
    }

    Value::Array(tools)
}

struct ChannelAudioToolOutcome {
    output_json: String,
    attached_user_item: Option<Value>,
}

fn execute_channel_audio_tool(
    history: &Arc<ChannelAudioHistory>,
    meta: &TurnMetadata,
    raw_args: &str,
) -> ChannelAudioToolOutcome {
    if !meta.channel_history_enabled {
        return ChannelAudioToolOutcome {
            output_json: json!({
                "ok": false,
                "disabled": true,
                "message": "频道讨论回溯缓存当前已关闭，可在控制台实时开关中开启。"
            })
            .to_string(),
            attached_user_item: None,
        };
    }

    let args: Value = serde_json::from_str(raw_args).unwrap_or_else(|_| json!({}));
    let requested_secs = args.get("seconds").and_then(Value::as_u64);
    let Some(exported) =
        history.export_recent(requested_secs, meta.history_cutoff_at, Instant::now())
    else {
        return ChannelAudioToolOutcome {
            output_json: json!({
                "ok": false,
                "empty": true,
                "message": "最近这段时间频道里没有录到有效发言。"
            })
            .to_string(),
            attached_user_item: None,
        };
    };

    let data_uri = pcm16_to_wav_data_uri(&exported.pcm_16k, DECODE_SAMPLE_RATE as u32);
    let timeline_summary = if exported.timeline.is_empty() {
        "暂无精确发言人分段".to_string()
    } else {
        exported
            .timeline
            .iter()
            .map(|seg| format!("{} {}", seg.range, seg.speaker))
            .collect::<Vec<_>>()
            .join("；")
    };
    let header_text = format!(
        "[频道近期讨论录音回放：窗口{}秒，压缩后实际有效音频{}秒 | 发言人时间轴：{}]",
        exported.window_secs, exported.exported_duration_secs, timeline_summary
    );

    ChannelAudioToolOutcome {
        output_json: json!({
            "ok": true,
            "window_secs": exported.window_secs,
            "original_span_secs": exported.original_span_secs,
            "exported_duration_secs": exported.exported_duration_secs,
            "speakers": exported.speakers,
            "timeline": exported.timeline,
            "note": "近期频道录音已作为紧随其后的 input_audio 提供，请直接聆听并结合发言人时间轴回答用户。"
        })
        .to_string(),
        attached_user_item: Some(json!({
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": header_text
                },
                {
                    "type": "input_audio",
                    "audio_url": data_uri,
                    "format": "wav"
                }
            ]
        })),
    }
}

async fn execute_reminder_tool(
    store: &Arc<dyn ReminderStore>,
    speaker: &str,
    name: &str,
    raw_args: &str,
) -> String {
    let args: Value = serde_json::from_str(raw_args).unwrap_or_else(|_| json!({}));
    match name {
        "create_reminder" => {
            let content = args
                .get("content")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let Some(content) = content else {
                return json!({ "error": "content is required" }).to_string();
            };
            let delay_seconds = args.get("delay_seconds").and_then(Value::as_i64);
            let due_at = args.get("due_at").and_then(Value::as_str);
            let now = beijing_now();
            let due_unix = match parse_due_time_cst(delay_seconds, due_at, now) {
                Ok(ts) => ts,
                Err(err) => return json!({ "error": err.to_string() }).to_string(),
            };
            match store.create(speaker, content, due_unix).await {
                Ok(rem) => json!({ "ok": true, "reminder": rem }).to_string(),
                Err(err) => json!({ "error": err.to_string() }).to_string(),
            }
        }
        "list_reminders" => match store.list_pending().await {
            Ok(list) => json!({ "ok": true, "reminders": list }).to_string(),
            Err(err) => json!({ "error": err.to_string() }).to_string(),
        },
        "cancel_reminder" => {
            let Some(id) = args.get("id").and_then(Value::as_u64) else {
                return json!({ "error": "numeric id is required" }).to_string();
            };
            match store.cancel(id).await {
                Ok(removed) => json!({ "ok": true, "cancelled": removed, "id": id }).to_string(),
                Err(err) => json!({ "error": err.to_string() }).to_string(),
            }
        }
        other => json!({ "error": format!("unknown tool: {other}") }).to_string(),
    }
}

async fn execute_music_tool(
    mm: &Arc<MusicManager>,
    speaker: &str,
    name: &str,
    raw_args: &str,
) -> String {
    let args: Value = serde_json::from_str(raw_args).unwrap_or_else(|_| json!({}));
    match name {
        "search_bilibili_music" => {
            let Some(query) = args
                .get("query")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return json!({ "error": "query is required" }).to_string();
            };
            let opts = MusicSearchOptions {
                query: query.to_string(),
                prefer_mv: args
                    .get("prefer_mv")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                up_name: args
                    .get("up_name")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string),
                allow_cover_or_live: args
                    .get("allow_cover_or_live")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                allow_long_mix: args
                    .get("allow_long_mix")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            };
            match mm.search_music(opts).await {
                Ok(cands) => {
                    let items: Vec<Value> = cands.iter().map(candidate_to_json).collect();
                    json!({
                        "ok": true,
                        "count": items.len(),
                        "candidates": items,
                        "note": "请从 candidates 中挑选最合适的一条调用 play_bilibili_video(bvid)；其余候选可在用户要求换版本时直接使用。"
                    })
                    .to_string()
                }
                Err(err) => json!({ "error": err.to_string() }).to_string(),
            }
        }
        "play_bilibili_video" => {
            let Some(bvid) = args
                .get("bvid")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return json!({ "error": "bvid is required" }).to_string();
            };
            let enqueue = args
                .get("enqueue")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            match mm.play_bvid(bvid, speaker, true, enqueue).await {
                Ok(rec) => json!({
                    "ok": true,
                    "enqueue": enqueue,
                    "played": rec,
                    "reason": args.get("reason").and_then(Value::as_str)
                })
                .to_string(),
                Err(err) => json!({ "error": err.to_string() }).to_string(),
            }
        }
        "control_music_bot" => {
            let Some(raw_action) = args
                .get("action")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return json!({ "error": "action is required" }).to_string();
            };
            let Some(action) = MusicControlAction::parse_action(raw_action) else {
                return json!({ "error": format!("unsupported action: {raw_action}") }).to_string();
            };
            match mm.control_playback(action).await {
                Ok(sent_cmd) => json!({
                    "ok": true,
                    "action": action.label_zh(),
                    "sent_command": sent_cmd
                })
                .to_string(),
                Err(err) => json!({ "error": err.to_string() }).to_string(),
            }
        }
        "manage_preferred_music_up" => {
            let action = args
                .get("action")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("list")
                .to_ascii_lowercase();
            let up_name = args
                .get("up_name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            match action.as_str() {
                "list" => json!({
                    "ok": true,
                    "preferred_ups": mm.preferred_ups()
                })
                .to_string(),
                "add" => {
                    let target = up_name.or_else(|| {
                        mm.last_played()
                            .map(|p| p.author)
                            .filter(|a| !a.is_empty() && a != "-")
                    });
                    let Some(label) = target else {
                        return json!({ "error": "请指定要收藏的UP主名称，或先点播一首歌后再收藏。" })
                            .to_string();
                    };
                    match mm.add_preferred_up(&label).await {
                        Ok(added) => json!({
                            "ok": true,
                            "added": added,
                            "label": label,
                            "preferred_ups": mm.preferred_ups()
                        })
                        .to_string(),
                        Err(err) => json!({ "error": err.to_string() }).to_string(),
                    }
                }
                "remove" => {
                    let Some(label) = up_name else {
                        return json!({ "error": "up_name is required for remove" }).to_string();
                    };
                    match mm.remove_preferred_up(&label).await {
                        Ok(removed) => json!({
                            "ok": true,
                            "removed": removed,
                            "label": label,
                            "preferred_ups": mm.preferred_ups()
                        })
                        .to_string(),
                        Err(err) => json!({ "error": err.to_string() }).to_string(),
                    }
                }
                other => json!({ "error": format!("unsupported action: {other}") }).to_string(),
            }
        }
        other => json!({ "error": format!("unknown music tool: {other}") }).to_string(),
    }
}

async fn execute_voice_tool(
    vm: &Arc<VoiceManager>,
    meta: &TurnMetadata,
    name: &str,
    raw_args: &str,
) -> String {
    let args: Value = serde_json::from_str(raw_args).unwrap_or_else(|_| json!({}));
    match name {
        "clone_voice" => {
            let target_raw = args
                .get("target_speaker")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let alias = args
                .get("alias")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());

            let target_is_self = match target_raw {
                None => true,
                Some(t) => {
                    let lower = t.to_ascii_lowercase();
                    t == "我" || t == "自己" || lower == "me" || lower == "self"
                }
            };

            let resolved = if target_is_self {
                if let Some(id) = meta.speaker_id {
                    Ok((id, meta.speaker.clone()))
                } else {
                    resolve_channel_client(&meta.channel_clients, &meta.speaker)
                        .map(|c| (c.client_id, c.nickname.clone()))
                }
            } else {
                resolve_channel_client(&meta.channel_clients, target_raw.unwrap_or_default())
                    .map(|c| (c.client_id, c.nickname.clone()))
            };

            let (source_id, source_name) = match resolved {
                Ok(pair) => pair,
                Err(err) => return json!({ "error": err.to_string() }).to_string(),
            };

            match vm
                .start_clone_from_buffer(
                    source_id,
                    Some(&source_name),
                    alias,
                    &meta.speaker,
                    true,
                    None,
                )
                .await
            {
                Ok(res) => json!({
                    "ok": true,
                    "status": "deploying",
                    "alias": res.alias,
                    "source_speaker": res.source_nickname,
                    "duration_secs": (res.duration_secs * 10.0).round() / 10.0,
                    "target_model": vm.clone_model,
                    "message": "声音复刻任务已提交，大约5到15秒部署完成后会自动切换并在频道文字通知。"
                })
                .to_string(),
                Err(err) => json!({ "error": err.to_string() }).to_string(),
            }
        }
        "list_voices" => match vm.list_snapshot().await {
            Ok(snap) => json!({ "ok": true, "snapshot": snap }).to_string(),
            Err(err) => json!({ "error": err.to_string() }).to_string(),
        },
        "switch_voice" => {
            let Some(voice_name) = args
                .get("voice_name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return json!({ "error": "voice_name is required" }).to_string();
            };
            match vm.switch_active(voice_name).await {
                Ok(Some(v)) => json!({
                    "ok": true,
                    "active_alias": v.alias,
                    "source_nickname": v.source_nickname,
                    "target_model": v.target_model
                })
                .to_string(),
                Ok(None) => json!({
                    "ok": true,
                    "active_alias": Value::Null,
                    "default_voice": vm.default_voice
                })
                .to_string(),
                Err(err) => json!({ "error": err.to_string() }).to_string(),
            }
        }
        "delete_voice" => {
            let Some(voice_name) = args
                .get("voice_name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return json!({ "error": "voice_name is required" }).to_string();
            };
            match vm.delete_voice(voice_name).await {
                Ok(deleted) => json!({
                    "ok": true,
                    "deleted_alias": deleted.alias,
                    "source_nickname": deleted.source_nickname
                })
                .to_string(),
                Err(err) => json!({ "error": err.to_string() }).to_string(),
            }
        }
        other => json!({ "error": format!("unknown tool: {other}") }).to_string(),
    }
}

fn build_responses_request_body(
    model: &str,
    instructions: &str,
    input: &[Value],
    tools: &Value,
    previous_response_id: Option<&str>,
    store: bool,
    enable_thinking: bool,
) -> Value {
    let mut body = json!({
        "model": model,
        "instructions": instructions,
        "input": input,
        "tools": tools,
        "tool_choice": "auto",
        "store": store,
        "stream": true
    });
    if let Some(prev) = previous_response_id {
        body["previous_response_id"] = json!(prev);
    }
    if !enable_thinking {
        body["reasoning"] = json!({ "effort": "none" });
    }
    body
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reminder::MemoryReminderStore;

    #[test]
    fn sentence_splitter_strips_memo_across_chunks_and_splits_sentences() {
        let mut splitter = SentenceSplitter::default();
        let mut out = Vec::new();

        out.extend(splitter.push_chunk("今天天气**不错**！"));
        out.extend(splitter.push_chunk("适合出门散步 https://example.com 。"));
        out.extend(splitter.push_chunk("<me"));
        out.extend(splitter.push_chunk("mo>询问天气"));
        out.extend(splitter.push_chunk("</memo>"));

        let (trailing, full, memo) = splitter.finish();
        if let Some(t) = trailing {
            out.push(t);
        }

        let texts: Vec<&str> = out.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(texts, vec!["今天天气不错！", "适合出门散步 。"]);
        assert!(out.iter().all(|s| s.voice.is_none()));
        assert!(!full.contains("memo"));
        assert!(!full.contains("https://"));
        assert_eq!(memo, "询问天气");
    }

    #[test]
    fn sentence_splitter_parses_chunked_inline_voice_tags_and_preserves_angle_math() {
        let mut splitter = SentenceSplitter::default();
        let mut out = Vec::new();

        out.extend(splitter.push_chunk("<vo"));
        out.extend(splitter.push_chunk("ice:老王>：今天开黑吗？"));
        out.extend(splitter.push_chunk("<voice：张三> 必须安排上！"));
        out.extend(splitter.push_chunk("</voice>裁判宣布：1 < 2 成立，"));
        out.extend(splitter.push_chunk("<voice:default>大家准备发车。<memo>相声开黑</memo>"));

        let (trailing, full, memo) = splitter.finish();
        if let Some(t) = trailing {
            out.push(t);
        }

        assert_eq!(
            out,
            vec![
                SpokenSegment {
                    voice: Some("老王".to_string()),
                    text: "今天开黑吗？".to_string(),
                },
                SpokenSegment {
                    voice: Some("张三".to_string()),
                    text: "必须安排上！".to_string(),
                },
                SpokenSegment {
                    voice: None,
                    text: "裁判宣布：1 < 2 成立，".to_string(),
                },
                SpokenSegment {
                    voice: Some("default".to_string()),
                    text: "大家准备发车。".to_string(),
                },
            ]
        );
        assert!(full.contains("[老王] 今天开黑吗？"));
        assert!(full.contains("[张三] 必须安排上！"));
        assert!(full.contains("[默认] 裁判宣布：1 < 2 成立，"));
        assert_eq!(memo, "相声开黑");
    }

    #[test]
    fn session_context_idle_timeout_clear_and_compaction_cas() {
        let now = Instant::now();
        let mut ctx = SessionContext::new(300, 3, 1000);
        let h0 = ctx.prepare_turn(now);
        assert!(h0.previous_response_id.is_none());

        ctx.record_turn(Some("resp_1".into()), 200, false);
        ctx.record_turn(Some("resp_2".into()), 400, false);
        assert!(ctx.try_begin_compaction(false).is_none());

        // Turn 3 hits max_turns (3), triggering compaction.
        ctx.record_turn(Some("resp_3".into()), 600, false);
        let (cid, prev_sum) = ctx.try_begin_compaction(false).expect("compaction starts");
        assert_eq!(cid, "resp_3");
        assert!(prev_sum.is_none());
        // Duplicate begin is rejected while compacting == true.
        assert!(ctx.try_begin_compaction(true).is_none());

        // Stale CAS fails if a newer turn happened before compaction finished.
        ctx.record_turn(Some("resp_4".into()), 800, false);
        assert!(!ctx.finish_compaction("resp_3", "stale".into()));

        // Token limit also triggers compaction.
        ctx.record_turn(Some("resp_5".into()), 1200, false);
        let (cid2, _) = ctx.try_begin_compaction(false).expect("token limit hit");
        assert_eq!(cid2, "resp_5");
        assert!(ctx.finish_compaction("resp_5", "用户喜欢打羽毛球".into()));

        let snap = ctx.snapshot();
        assert!(snap.active);
        assert_eq!(snap.turn_count, 0);
        assert_eq!(snap.compaction_count, 1);
        assert_eq!(snap.compacted_summary.as_deref(), Some("用户喜欢打羽毛球"));

        // Idle timeout clears both response_id and compacted_summary.
        assert!(ctx.prune_if_idle(Instant::now() + Duration::from_secs(301)));
        assert!(!ctx.snapshot().active);
    }

    #[tokio::test]
    async fn reminder_tools_work_against_store() {
        let store: Arc<dyn ReminderStore> = Arc::new(MemoryReminderStore::default());
        let created = execute_reminder_tool(
            &store,
            "Tester",
            "create_reminder",
            r#"{"content":"喝水","delay_seconds":60}"#,
        )
        .await;
        assert!(created.contains("\"ok\":true"));

        let listed = execute_reminder_tool(&store, "Tester", "list_reminders", "{}").await;
        assert!(listed.contains("喝水"));

        let cancelled =
            execute_reminder_tool(&store, "Tester", "cancel_reminder", r#"{"id":1}"#).await;
        assert!(cancelled.contains("\"cancelled\":true"));
    }

    #[test]
    fn responses_request_body_includes_previous_id_and_store() {
        let input = vec![json!({ "role": "user", "content": "hi" })];
        let tools_with_search = build_responses_tools(true, true, 60);
        let arr = tools_with_search.as_array().expect("tools array");
        assert_eq!(arr.len(), 14);
        assert_eq!(arr[0]["type"], "web_search");
        assert_eq!(arr[1]["type"], "function");
        assert_eq!(arr[1]["name"], "create_reminder");
        assert_eq!(arr[4]["name"], "clear_conversation");
        assert_eq!(arr[5]["name"], "clone_voice");
        assert_eq!(arr[8]["name"], "delete_voice");
        assert_eq!(arr[9]["name"], "read_recent_channel_audio");
        assert_eq!(arr[10]["name"], "search_bilibili_music");
        assert_eq!(arr[11]["name"], "play_bilibili_video");
        assert_eq!(arr[12]["name"], "control_music_bot");
        assert_eq!(arr[13]["name"], "manage_preferred_music_up");

        let tools_without_search = build_responses_tools(false, true, 60);
        assert_eq!(tools_without_search.as_array().map(Vec::len), Some(13));

        let tools_without_music = build_responses_tools(true, false, 60);
        let no_music_arr = tools_without_music.as_array().expect("tools array");
        assert_eq!(no_music_arr.len(), 10);
        assert!(!no_music_arr.iter().any(|t| {
            matches!(
                t["name"].as_str(),
                Some(
                    "search_bilibili_music"
                        | "play_bilibili_video"
                        | "control_music_bot"
                        | "manage_preferred_music_up"
                )
            )
        }));

        let stateful = build_responses_request_body(
            "qwen3.8-omni-flash",
            "system prompt",
            &input,
            &tools_with_search,
            Some("resp_prev_123"),
            true,
            false,
        );
        assert_eq!(stateful["reasoning"]["effort"], "none");
        assert_eq!(stateful["store"], true);
        assert_eq!(stateful["previous_response_id"], "resp_prev_123");
        assert_eq!(stateful["stream"], true);
        assert_eq!(stateful["tool_choice"], "auto");

        let stateless = build_responses_request_body(
            "qwen3.8-omni-flash",
            "system prompt",
            &input,
            &tools_with_search,
            None,
            false,
            true,
        );
        assert_eq!(stateless["store"], false);
        assert!(stateless.get("previous_response_id").is_none());
        assert!(stateless.get("reasoning").is_none());
    }

    #[test]
    fn responses_sse_parser_handles_web_search_text_function_and_usage() {
        let mut raw_text = String::new();
        let mut function_calls = Vec::new();
        let mut used_web_search = false;
        let mut response_id = None;
        let mut input_tokens = 0;
        let mut splitter = SentenceSplitter::default();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut activity_count = 0usize;
        let mut on_activity = || activity_count += 1;

        let l1 = r#"data: {"type":"response.web_search_call.in_progress"}"#;
        let l2 = r#"data: {"type":"response.output_text.delta","delta":"北京今天晴转多云。"}"#;
        let l3 = r#"data: {"type":"response.output_item.done","item":{"type":"function_call","call_id":"call_1","name":"create_reminder","arguments":{"content":"喝水","delay_seconds":60}}}"#;
        let l4 = r#"data: {"type":"response.completed","response":{"id":"resp_abc","usage":{"input_tokens":512,"input_tokens_details":{"cached_tokens":256}}}}"#;

        for line in [l1, l2, l3, l4] {
            process_responses_sse_line(
                line,
                &mut raw_text,
                &mut function_calls,
                &mut used_web_search,
                &mut response_id,
                &mut input_tokens,
                &mut splitter,
                &tx,
                &mut on_activity,
            )
            .unwrap();
        }

        assert!(used_web_search);
        assert_eq!(activity_count, 1);
        assert_eq!(response_id.as_deref(), Some("resp_abc"));
        assert_eq!(input_tokens, 512);
        assert_eq!(raw_text, "北京今天晴转多云。");
        assert_eq!(
            rx.try_recv().ok(),
            Some(SpokenSegment {
                voice: None,
                text: "北京今天晴转多云。".to_string(),
            })
        );
        assert_eq!(function_calls.len(), 1);
        assert_eq!(function_calls[0].call_id, "call_1");
        assert_eq!(function_calls[0].name, "create_reminder");
        assert!(function_calls[0].arguments.contains("喝水"));
    }

    #[tokio::test]
    #[ignore = "hits live DashScope Responses & TTS APIs; run manually with --ignored"]
    async fn live_dashscope_e2e_text_search_reminder_audio_and_tts() {
        use crate::audio::wav::pcm16_to_wav_data_uri;
        use crate::config::Config;
        use crate::state::RuntimeSwitches;
        use crate::tts::cosyvoice::CosyVoiceTts;
        use crate::tts::TtsProvider;
        use crate::voice::{MemoryVoiceStore, RollingSpeechBank};
        use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let cfg = Config::load(None).expect("Config::load should succeed");
        let store: Arc<dyn ReminderStore> = Arc::new(MemoryReminderStore::default());
        let voice_manager = Arc::new(
            VoiceManager::from_config(
                &cfg,
                Arc::new(MemoryVoiceStore::default()),
                Arc::new(RollingSpeechBank::default()),
                Arc::new(RuntimeSwitches::from_config(&cfg)),
            )
            .expect("VoiceManager::from_config"),
        );
        let (music_ctrl_tx, _music_ctrl_rx) = mpsc::channel(4);
        let music_manager = Arc::new(
            MusicManager::new(
                &cfg,
                Arc::new(crate::music::MemoryMusicStore::default()),
                music_ctrl_tx,
            )
            .await
            .expect("MusicManager::new"),
        );
        let llm = LlmClient::new(
            &cfg,
            Arc::clone(&store),
            voice_manager,
            music_manager,
            Arc::new(ChannelAudioHistory::default()),
        )
        .expect("LlmClient::new")
        .expect("DASHSCOPE_API_KEY must be set in .env for live test");
        let tts = CosyVoiceTts::new(&cfg).expect("CosyVoiceTts must be configured");

        let meta = TurnMetadata {
            speaker: "Tester".to_string(),
            speaker_id: None,
            channel_members: vec!["Tester".to_string()],
            channel_clients: Vec::new(),
            bot_nickname: cfg.nickname.clone(),
            enable_search: true,
            channel_history_enabled: true,
            music_bot_enabled: true,
            history_cutoff_at: None,
        };
        let mut session = SessionContext::new(900, 20, 16_000);
        let mut failures: Vec<String> = Vec::new();

        // 1. Turn 1: introduce name & sport (store: true + session cache).
        let (tx1, mut rx1) = mpsc::unbounded_channel();
        let h1 = session.prepare_turn(Instant::now());
        match llm
            .run_turn(
                TurnInput::Text("记住我叫阿星，我喜欢打羽毛球".to_string()),
                meta.clone(),
                h1,
                tx1,
                || {},
            )
            .await
        {
            Ok(out1) => {
                while rx1.recv().await.is_some() {}
                println!(
                    "[1/6 session_t1] id={:?} tokens={} reply={}",
                    out1.response_id, out1.input_tokens, out1.spoken_reply
                );
                if out1.response_id.is_none() || out1.spoken_reply.is_empty() {
                    failures.push("1. expected response_id and non-empty reply".to_string());
                }
                session.record_turn(out1.response_id, out1.input_tokens, out1.cleared_context);
            }
            Err(err) => failures.push(format!("1. session turn 1 failed: {err}")),
        }

        // 2. Turn 2: stateful previous_response_id recall without sending client history.
        let (tx2, mut rx2) = mpsc::unbounded_channel();
        let h2 = session.prepare_turn(Instant::now());
        match llm
            .run_turn(
                TurnInput::Text("我刚才说我叫什么、喜欢什么运动？".to_string()),
                meta.clone(),
                h2,
                tx2,
                || {},
            )
            .await
        {
            Ok(out2) => {
                while rx2.recv().await.is_some() {}
                println!(
                    "[2/6 previous_id_recall] id={:?} tokens={} reply={}",
                    out2.response_id, out2.input_tokens, out2.spoken_reply
                );
                if !out2.spoken_reply.contains("阿星") || !out2.spoken_reply.contains("羽毛球")
                {
                    failures.push(format!(
                        "2. previous_response_id recall missed facts: {}",
                        out2.spoken_reply
                    ));
                }
                session.record_turn(out2.response_id, out2.input_tokens, out2.cleared_context);
            }
            Err(err) => failures.push(format!("2. previous_response_id recall failed: {err}")),
        }

        // 3. Turn 3: built-in web_search inside stateful session + chime callback.
        let (tx3, mut rx3) = mpsc::unbounded_channel();
        let called_search_chime = Arc::new(AtomicBool::new(false));
        let called_clone = Arc::clone(&called_search_chime);
        let h3 = session.prepare_turn(Instant::now());
        match llm
            .run_turn(
                TurnInput::Text("今天北京天气怎么样？一句话回答".to_string()),
                meta.clone(),
                h3,
                tx3,
                move || called_clone.store(true, AtomicOrdering::SeqCst),
            )
            .await
        {
            Ok(out3) => {
                while rx3.recv().await.is_some() {}
                println!(
                    "[3/6 search] id={:?} tools={:?} chime={} reply={}",
                    out3.response_id,
                    out3.tools_used,
                    called_search_chime.load(AtomicOrdering::SeqCst),
                    out3.spoken_reply
                );
                if !out3.tools_used.iter().any(|t| t == "web_search") {
                    failures.push(format!("3. expected web_search, got {:?}", out3.tools_used));
                }
                if !called_search_chime.load(AtomicOrdering::SeqCst) {
                    failures.push("3. expected thinking chime callback on web_search".to_string());
                }
                session.record_turn(out3.response_id, out3.input_tokens, out3.cleared_context);
            }
            Err(err) => failures.push(format!("3. native web_search turn failed: {err}")),
        }

        // 4. Turn 4: reminder function call + round-2 previous_response_id function_call_output.
        let (tx4, mut rx4) = mpsc::unbounded_channel();
        let h4 = session.prepare_turn(Instant::now());
        match llm
            .run_turn(
                TurnInput::Text("请帮我设置一个5分钟后的喝水提醒".to_string()),
                meta.clone(),
                h4,
                tx4,
                || {},
            )
            .await
        {
            Ok(out4) => {
                while rx4.recv().await.is_some() {}
                println!(
                    "[4/6 reminder] id={:?} tools={:?} reply={}",
                    out4.response_id, out4.tools_used, out4.spoken_reply
                );
                if !out4.tools_used.iter().any(|t| t == "create_reminder") {
                    failures.push(format!(
                        "4. expected create_reminder, got {:?}, reply={}",
                        out4.tools_used, out4.spoken_reply
                    ));
                }
                let pending = store.list_pending().await.expect("list_pending");
                if pending.len() != 1 {
                    failures.push(format!(
                        "4. expected 1 reminder in store, got {}",
                        pending.len()
                    ));
                }
                session.record_turn(out4.response_id, out4.input_tokens, out4.cleared_context);
            }
            Err(err) => failures.push(format!("4. reminder turn failed: {err}")),
        }

        // 5. Compaction + cross-compaction memory recall.
        if let Some((comp_id, prev_sum)) = session.try_begin_compaction(true) {
            match llm.compact_session(&comp_id, prev_sum.as_deref()).await {
                Ok(summary) => {
                    println!("[5a/6 compact_summary] {summary}");
                    assert!(session.finish_compaction(&comp_id, summary));
                    let (tx5, mut rx5) = mpsc::unbounded_channel();
                    let h5 = session.prepare_turn(Instant::now());
                    match llm
                        .run_turn(
                            TurnInput::Text("我还记得我喜欢什么运动吗？".to_string()),
                            meta.clone(),
                            h5,
                            tx5,
                            || {},
                        )
                        .await
                    {
                        Ok(out5) => {
                            while rx5.recv().await.is_some() {}
                            println!("[5b/6 post_compact_recall] reply={}", out5.spoken_reply);
                            if !out5.spoken_reply.contains("羽毛球") {
                                failures.push(format!(
                                    "5b. post-compaction recall missed sport: {}",
                                    out5.spoken_reply
                                ));
                            }
                            session.record_turn(
                                out5.response_id,
                                out5.input_tokens,
                                out5.cleared_context,
                            );
                        }
                        Err(err) => {
                            failures.push(format!("5b. post-compaction turn failed: {err}"))
                        }
                    }
                }
                Err(err) => failures.push(format!("5a. compact_session failed: {err}")),
            }
        } else {
            failures.push("5a. expected active session to compact".to_string());
        }

        // 6. Native audio WAV Data URI + CosyVoice streaming TTS.
        let pcm_16k: Vec<i16> = (0..8000)
            .map(|i| if i % 40 < 20 { 400 } else { -400 })
            .collect();
        let wav_uri = pcm16_to_wav_data_uri(&pcm_16k, 16_000);
        let (tx6, mut rx6) = mpsc::unbounded_channel();
        let h6 = session.prepare_turn(Instant::now());
        match llm
            .run_turn(TurnInput::AudioWavDataUri(wav_uri), meta, h6, tx6, || {})
            .await
        {
            Ok(out6) => {
                while rx6.recv().await.is_some() {}
                println!("[6a/6 audio] reply={}", out6.spoken_reply);
                if out6.spoken_reply.is_empty() {
                    failures.push("6a. empty audio reply".to_string());
                }
            }
            Err(err) => failures.push(format!("6a. audio WAV Data URI turn failed: {err}")),
        }

        let (pcm_tx, mut pcm_rx) = mpsc::channel::<Vec<i16>>(64);
        let collector = tokio::spawn(async move {
            let mut total_samples = 0usize;
            while let Some(chunk) = pcm_rx.recv().await {
                total_samples += chunk.len();
            }
            total_samples
        });
        match tts
            .synthesize_text_with_voice("你好，语音测试正常。", pcm_tx, None)
            .await
        {
            Ok(()) => {
                let samples = collector.await.expect("collector join");
                println!(
                    "[6b/6 tts] sample_rate={} samples={}",
                    tts.sample_rate(),
                    samples
                );
                if samples == 0 {
                    failures.push("6b. expected > 0 CosyVoice PCM samples".to_string());
                }
            }
            Err(err) => failures.push(format!("6b. CosyVoice TTS synthesize_text failed: {err}")),
        }

        assert!(
            failures.is_empty(),
            "live E2E failures:\n{}",
            failures.join("\n")
        );
    }

    #[tokio::test]
    #[ignore = "hits live DashScope Responses API to verify inline <voice:...> tag stability"]
    async fn live_dashscope_multi_voice_tag_stability() {
        use std::collections::HashSet;

        use crate::config::Config;
        use crate::state::RuntimeSwitches;
        use crate::voice::{
            is_reserved_default_name, ClonedVoice, MemoryVoiceStore, RollingSpeechBank, VoiceStore,
        };

        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let cfg = Config::load(None).expect("Config::load should succeed");
        let reminder_store: Arc<dyn ReminderStore> = Arc::new(MemoryReminderStore::default());
        let voice_store = Arc::new(MemoryVoiceStore::default());
        for (idx, (alias, nick)) in [
            ("老王", "LaoWang"),
            ("张三", "ZhangSan"),
            ("小美", "XiaoMei"),
        ]
        .into_iter()
        .enumerate()
        {
            voice_store
                .upsert(ClonedVoice {
                    alias: alias.to_string(),
                    voice_id: format!("cosyvoice-v3-flash-test-{idx}"),
                    target_model: "cosyvoice-v3-flash".to_string(),
                    source_nickname: nick.to_string(),
                    created_by: "Tester".to_string(),
                    created_at_unix: 1_700_000_000 + idx as i64,
                    created_at_cst: "2023-11-15 06:13:20".to_string(),
                })
                .await
                .unwrap();
        }

        let voice_manager = Arc::new(
            VoiceManager::from_config(
                &cfg,
                voice_store,
                Arc::new(RollingSpeechBank::default()),
                Arc::new(RuntimeSwitches::from_config(&cfg)),
            )
            .expect("VoiceManager::from_config"),
        );
        let vm_handle = Arc::clone(&voice_manager);
        let (music_ctrl_tx, _music_ctrl_rx) = mpsc::channel(4);
        let music_manager = Arc::new(
            MusicManager::new(
                &cfg,
                Arc::new(crate::music::MemoryMusicStore::default()),
                music_ctrl_tx,
            )
            .await
            .expect("MusicManager::new"),
        );
        let llm = LlmClient::new(
            &cfg,
            reminder_store,
            voice_manager,
            music_manager,
            Arc::new(ChannelAudioHistory::default()),
        )
        .expect("LlmClient::new")
        .expect("DASHSCOPE_API_KEY must be set in .env for live test");

        let cases = [
            "让老王和张三说一段吐槽打游戏连跪的对口相声",
            "你先用自己的原声讲个冷笑话开头，最后用老王的声音把反转包袱抖出来",
            "用老王、张三和小美三个人演一段商量今晚吃什么的小剧场",
            "请用当前可用音色（在每句前加 <voice:音色名> 自由切换，必要时可穿插 <voice:default> 原声）即兴表演一段简短搞笑的 4 到 6 句频道对口相声或小剧场。",
            "简单跟我打个招呼，一句话就行",
            "用张三的声音夸我一句",
        ];

        let mut failures: Vec<String> = Vec::new();
        for pass in 1..=2 {
            for (idx, prompt) in cases.iter().enumerate() {
                let case_num = idx + 1;
                let meta = TurnMetadata {
                    speaker: "Tester".to_string(),
                    speaker_id: None,
                    channel_members: vec![
                        "LaoWang".to_string(),
                        "ZhangSan".to_string(),
                        "XiaoMei".to_string(),
                    ],
                    channel_clients: Vec::new(),
                    bot_nickname: cfg.nickname.clone(),
                    enable_search: false,
                    channel_history_enabled: true,
                    music_bot_enabled: true,
                    history_cutoff_at: None,
                };

                let (tx, mut rx) = mpsc::unbounded_channel();
                match llm
                    .run_turn(
                        TurnInput::Text((*prompt).to_string()),
                        meta,
                        SessionHandle::default(),
                        tx,
                        || {},
                    )
                    .await
                {
                    Ok(out) => {
                        let mut segments = Vec::new();
                        while let Some(seg) = rx.recv().await {
                            segments.push(seg);
                        }

                        let mut resolved_ids: HashSet<String> = HashSet::new();
                        let mut resolved_aliases: HashSet<String> = HashSet::new();
                        let mut has_default_seg = false;
                        for seg in &segments {
                            if seg.text.contains("<voice") || seg.text.contains("</voice") {
                                failures.push(format!(
                                    "pass {pass} case {case_num}: raw voice tag leaked into segment text: {:?}",
                                    seg
                                ));
                            }
                            match seg.voice.as_deref() {
                                None => has_default_seg = true,
                                Some(name) if is_reserved_default_name(name) => {
                                    has_default_seg = true;
                                }
                                Some(name) => match vm_handle.resolve_voice(name).await {
                                    Ok(Some(v)) => {
                                        resolved_ids.insert(v.voice_id);
                                        resolved_aliases.insert(v.alias);
                                    }
                                    Ok(None) => {
                                        failures.push(format!(
                                            "pass {pass} case {case_num}: unresolved inline voice name {name:?}"
                                        ));
                                    }
                                    Err(err) => {
                                        failures.push(format!(
                                            "pass {pass} case {case_num}: resolve_voice({name:?}) error: {err}"
                                        ));
                                    }
                                },
                            }
                        }

                        println!(
                            "[pass {pass} case {case_num}/6] tools={:?} aliases={:?} default={has_default_seg} segments_len={} reply={:?}",
                            out.tools_used,
                            resolved_aliases,
                            segments.len(),
                            out.spoken_reply
                        );

                        match case_num {
                            1 => {
                                if segments.len() < 4 {
                                    failures.push(format!(
                                        "pass {pass} case 1: expected >= 4 segments, got {}",
                                        segments.len()
                                    ));
                                }
                                if !resolved_ids.contains("cosyvoice-v3-flash-test-0")
                                    || !resolved_ids.contains("cosyvoice-v3-flash-test-1")
                                {
                                    failures.push(format!(
                                        "pass {pass} case 1: expected 老王 & 张三 resolved, got {:?}",
                                        resolved_aliases
                                    ));
                                }
                                if out.tools_used.iter().any(|t| t == "switch_voice") {
                                    failures.push(format!(
                                        "pass {pass} case 1: unexpected switch_voice call {:?}",
                                        out.tools_used
                                    ));
                                }
                            }
                            2 => {
                                if !resolved_ids.contains("cosyvoice-v3-flash-test-0")
                                    || !has_default_seg
                                {
                                    failures.push(format!(
                                        "pass {pass} case 2: expected default + 老王, got aliases={:?} default={has_default_seg}",
                                        resolved_aliases
                                    ));
                                }
                                if out.tools_used.iter().any(|t| t == "switch_voice") {
                                    failures.push(format!(
                                        "pass {pass} case 2: unexpected switch_voice call {:?}",
                                        out.tools_used
                                    ));
                                }
                            }
                            3 => {
                                if !resolved_ids.contains("cosyvoice-v3-flash-test-0")
                                    || !resolved_ids.contains("cosyvoice-v3-flash-test-1")
                                    || !resolved_ids.contains("cosyvoice-v3-flash-test-2")
                                {
                                    failures.push(format!(
                                        "pass {pass} case 3: expected all 3 voices, got {:?}",
                                        resolved_aliases
                                    ));
                                }
                            }
                            4 => {
                                if segments.len() < 4 || resolved_ids.len() < 2 {
                                    failures.push(format!(
                                        "pass {pass} case 4: expected >= 4 segments and >= 2 cloned voices, got len={} aliases={:?}",
                                        segments.len(),
                                        resolved_aliases
                                    ));
                                }
                            }
                            5 => {
                                if segments.iter().any(|s| s.voice.is_some()) || segments.is_empty()
                                {
                                    failures.push(format!(
                                        "pass {pass} case 5: ordinary Q&A misfired or empty: {:?}",
                                        segments
                                    ));
                                }
                            }
                            6 => {
                                if !resolved_ids.contains("cosyvoice-v3-flash-test-1")
                                    || segments.is_empty()
                                {
                                    failures.push(format!(
                                        "pass {pass} case 6: expected non-empty 张三 inline voice, got aliases={:?} segments={:?}",
                                        resolved_aliases, segments
                                    ));
                                }
                                if out.tools_used.iter().any(|t| t == "switch_voice") {
                                    failures.push(format!(
                                        "pass {pass} case 6: unexpected switch_voice call {:?}",
                                        out.tools_used
                                    ));
                                }
                            }
                            _ => {}
                        }
                    }
                    Err(err) => {
                        failures.push(format!(
                            "pass {pass} case {case_num}: run_turn failed: {err}"
                        ));
                    }
                }
            }
        }

        assert!(
            failures.is_empty(),
            "live multi-voice probe failures:\n{}",
            failures.join("\n")
        );
    }

    #[test]
    fn channel_audio_tool_handles_disabled_empty_and_populated_history() {
        let hist = Arc::new(ChannelAudioHistory::with_epoch_ago(
            60,
            Duration::from_secs(10),
        ));
        let mut meta = TurnMetadata {
            speaker: "Tester".to_string(),
            speaker_id: None,
            channel_members: vec!["张三".to_string(), "李四".to_string()],
            channel_clients: Vec::new(),
            bot_nickname: "小爱同学".to_string(),
            enable_search: false,
            channel_history_enabled: false,
            music_bot_enabled: false,
            history_cutoff_at: None,
        };

        // 1. Disabled switch -> graceful message, no audio item
        let disabled_out = execute_channel_audio_tool(&hist, &meta, "{}");
        assert!(disabled_out.output_json.contains("\"disabled\":true"));
        assert!(disabled_out.attached_user_item.is_none());

        // 2. Enabled but empty -> empty notice
        meta.channel_history_enabled = true;
        let empty_out = execute_channel_audio_tool(&hist, &meta, r#"{"seconds":30}"#);
        assert!(empty_out.output_json.contains("\"empty\":true"));
        assert!(empty_out.attached_user_item.is_none());

        // 3. Populated history -> WAV user item + timeline JSON
        let t0 = Instant::now() - Duration::from_secs(4);
        let speech: Vec<i16> = (0..320)
            .map(|i| ((i as f32 / 16_000.0 * 440.0 * std::f32::consts::TAU).sin() * 5_000.0) as i16)
            .collect();
        for step in 0..50 {
            hist.push_pcm(
                1,
                Some("张三"),
                &speech,
                t0 + Duration::from_millis((step + 1) * 20),
            );
        }
        let populated = execute_channel_audio_tool(&hist, &meta, r#"{"seconds":30}"#);
        assert!(populated.output_json.contains("\"ok\":true"));
        assert!(populated.output_json.contains("张三"));
        let attached = populated.attached_user_item.expect("attached audio item");
        assert_eq!(attached["role"], "user");
        assert_eq!(attached["content"][1]["type"], "input_audio");
        assert!(attached["content"][1]["audio_url"]
            .as_str()
            .is_some_and(|u| u.starts_with("data:audio/wav;base64,")));
    }

    #[tokio::test]
    #[ignore = "hits live DashScope Responses & CosyVoice APIs to verify read_recent_channel_audio tool"]
    async fn live_dashscope_channel_audio_tool_roundtrip() {
        use crate::config::Config;
        use crate::state::RuntimeSwitches;
        use crate::tts::cosyvoice::CosyVoiceTts;
        use crate::tts::TtsProvider;
        use crate::voice::{MemoryVoiceStore, RollingSpeechBank};

        fn resample_to_16k(input: &[i16], src_rate: u32) -> Vec<i16> {
            if src_rate == 16_000 || input.is_empty() {
                return input.to_vec();
            }
            let out_len = ((input.len() as u64 * 16_000) / src_rate as u64).max(1) as usize;
            let ratio = src_rate as f64 / 16_000.0;
            (0..out_len)
                .map(|i| {
                    let pos = i as f64 * ratio;
                    let idx = (pos.floor() as usize).min(input.len() - 1);
                    let next = (idx + 1).min(input.len() - 1);
                    let frac = pos - idx as f64;
                    let v = input[idx] as f64 * (1.0 - frac) + input[next] as f64 * frac;
                    v.round().clamp(-32768.0, 32767.0) as i16
                })
                .collect()
        }

        async fn synth_16k(tts: &CosyVoiceTts, text: &str) -> Vec<i16> {
            let (tx, mut rx) = mpsc::channel::<Vec<i16>>(128);
            let collector = tokio::spawn(async move {
                let mut pcm = Vec::new();
                while let Some(chunk) = rx.recv().await {
                    pcm.extend_from_slice(&chunk);
                }
                pcm
            });
            tts.synthesize_text_with_voice(text, tx, None)
                .await
                .expect("CosyVoice synthesize");
            let raw = collector.await.expect("collector join");
            resample_to_16k(&raw, tts.sample_rate())
        }

        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let cfg = Config::load(None).expect("Config::load should succeed");
        let tts = CosyVoiceTts::new(&cfg).expect("CosyVoiceTts must be configured");

        let clip_zs = synth_16k(&tts, "我今晚特别想吃海底捞火锅，毛肚和虾滑必须点。").await;
        let clip_ls = synth_16k(&tts, "我觉得去吃炭火烤肉更划算，上次那家牛五花太香了。").await;
        assert!(clip_zs.len() >= 16_000 && clip_ls.len() >= 16_000);

        let total_secs = (clip_zs.len() + clip_ls.len()) as u64 / 16_000 + 6;
        let history = Arc::new(ChannelAudioHistory::with_epoch_ago(
            60,
            Duration::from_secs(total_secs),
        ));
        let t_base = Instant::now() - Duration::from_secs(total_secs - 1);
        let mut cursor_ms = 0_u64;
        for frame in clip_zs.chunks(320) {
            cursor_ms += 20;
            history.push_pcm(
                1,
                Some("张三"),
                frame,
                t_base + Duration::from_millis(cursor_ms),
            );
        }
        cursor_ms += 2_500;
        for frame in clip_ls.chunks(320) {
            cursor_ms += 20;
            history.push_pcm(
                2,
                Some("李四"),
                frame,
                t_base + Duration::from_millis(cursor_ms),
            );
        }

        let reminder_store: Arc<dyn ReminderStore> = Arc::new(MemoryReminderStore::default());
        let voice_manager = Arc::new(
            VoiceManager::from_config(
                &cfg,
                Arc::new(MemoryVoiceStore::default()),
                Arc::new(RollingSpeechBank::default()),
                Arc::new(RuntimeSwitches::from_config(&cfg)),
            )
            .expect("VoiceManager::from_config"),
        );
        let (music_ctrl_tx, _music_ctrl_rx) = mpsc::channel(4);
        let music_manager = Arc::new(
            MusicManager::new(
                &cfg,
                Arc::new(crate::music::MemoryMusicStore::default()),
                music_ctrl_tx,
            )
            .await
            .expect("MusicManager::new"),
        );
        let llm = LlmClient::new(&cfg, reminder_store, voice_manager, music_manager, history)
            .expect("LlmClient::new")
            .expect("DASHSCOPE_API_KEY must be set in .env");

        let meta = TurnMetadata {
            speaker: "王五".to_string(),
            speaker_id: None,
            channel_members: vec!["张三".to_string(), "李四".to_string(), "王五".to_string()],
            channel_clients: Vec::new(),
            bot_nickname: cfg.nickname.clone(),
            enable_search: false,
            channel_history_enabled: true,
            music_bot_enabled: false,
            history_cutoff_at: None,
        };

        let mut failures = Vec::new();

        // Case 1: Open recall question ("我们刚刚在聊什么？")
        let (tx1, mut rx1) = mpsc::unbounded_channel();
        match llm
            .run_turn(
                TurnInput::Text("我们刚刚在聊什么？".to_string()),
                meta.clone(),
                SessionHandle::default(),
                tx1,
                || {},
            )
            .await
        {
            Ok(out1) => {
                while rx1.recv().await.is_some() {}
                println!(
                    "[case 1] tools={:?} reply={}",
                    out1.tools_used, out1.spoken_reply
                );
                if !out1
                    .tools_used
                    .iter()
                    .any(|t| t == "read_recent_channel_audio")
                {
                    failures.push(format!("case 1 missed tool call: {:?}", out1.tools_used));
                }
                if !(out1.spoken_reply.contains("火锅") || out1.spoken_reply.contains("海底捞"))
                    || !out1.spoken_reply.contains("烤肉")
                {
                    failures.push(format!("case 1 missed audio topic: {}", out1.spoken_reply));
                }
            }
            Err(err) => failures.push(format!("case 1 failed: {err}")),
        }

        // Case 2 + Case 3: Discussion commentary + stateful follow-up
        let mut session = SessionContext::new(900, 20, 16_000);
        let (tx2, mut rx2) = mpsc::unbounded_channel();
        let h2 = session.prepare_turn(Instant::now());
        match llm
            .run_turn(
                TurnInput::Text("你怎么看刚才张三和李四聊的，给个建议".to_string()),
                meta.clone(),
                h2,
                tx2,
                || {},
            )
            .await
        {
            Ok(out2) => {
                while rx2.recv().await.is_some() {}
                println!(
                    "[case 2] tools={:?} reply={}",
                    out2.tools_used, out2.spoken_reply
                );
                if !out2
                    .tools_used
                    .iter()
                    .any(|t| t == "read_recent_channel_audio")
                {
                    failures.push(format!("case 2 missed tool call: {:?}", out2.tools_used));
                }
                if !(out2.spoken_reply.contains("火锅")
                    || out2.spoken_reply.contains("海底捞")
                    || out2.spoken_reply.contains("烤肉"))
                {
                    failures.push(format!(
                        "case 2 missed audio content: {}",
                        out2.spoken_reply
                    ));
                }
                session.record_turn(out2.response_id, out2.input_tokens, out2.cleared_context);

                let (tx3, mut rx3) = mpsc::unbounded_channel();
                let h3 = session.prepare_turn(Instant::now());
                match llm
                    .run_turn(
                        TurnInput::Text("那张三刚才说想吃什么来着？".to_string()),
                        meta.clone(),
                        h3,
                        tx3,
                        || {},
                    )
                    .await
                {
                    Ok(out3) => {
                        while rx3.recv().await.is_some() {}
                        println!(
                            "[case 3] tools={:?} reply={}",
                            out3.tools_used, out3.spoken_reply
                        );
                        if !(out3.spoken_reply.contains("火锅")
                            || out3.spoken_reply.contains("海底捞"))
                        {
                            failures.push(format!(
                                "case 3 missed stateful audio recall: {}",
                                out3.spoken_reply
                            ));
                        }
                    }
                    Err(err) => failures.push(format!("case 3 failed: {err}")),
                }
            }
            Err(err) => failures.push(format!("case 2 failed: {err}")),
        }

        // Case 4: Unrelated standalone question must NOT trigger read_recent_channel_audio
        let (tx4, mut rx4) = mpsc::unbounded_channel();
        match llm
            .run_turn(
                TurnInput::Text("1加1等于几，直接说答案".to_string()),
                meta,
                SessionHandle::default(),
                tx4,
                || {},
            )
            .await
        {
            Ok(out4) => {
                while rx4.recv().await.is_some() {}
                println!(
                    "[case 4] tools={:?} reply={}",
                    out4.tools_used, out4.spoken_reply
                );
                if out4
                    .tools_used
                    .iter()
                    .any(|t| t == "read_recent_channel_audio")
                {
                    failures.push(format!(
                        "case 4 false-positive tool call: {:?}",
                        out4.tools_used
                    ));
                }
            }
            Err(err) => failures.push(format!("case 4 failed: {err}")),
        }

        assert!(
            failures.is_empty(),
            "live channel audio tool probe failures:\n{}",
            failures.join("\n")
        );
    }

    #[tokio::test]
    #[ignore = "hits live Bilibili search + DashScope Responses API; run with cargo test -- --ignored live_dashscope_music_request_and_control_roundtrip --nocapture"]
    async fn live_dashscope_music_request_and_control_roundtrip() {
        use crate::config::Config;
        use crate::music::{is_valid_bvid, MemoryMusicStore, MusicManager};
        use crate::state::{ControlCommand, RuntimeSwitches};
        use crate::voice::{MemoryVoiceStore, RollingSpeechBank};

        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let cfg = Config::load(None).expect("Config::load should succeed");
        let reminder_store: Arc<dyn ReminderStore> = Arc::new(MemoryReminderStore::default());
        let voice_manager = Arc::new(
            VoiceManager::from_config(
                &cfg,
                Arc::new(MemoryVoiceStore::default()),
                Arc::new(RollingSpeechBank::default()),
                Arc::new(RuntimeSwitches::from_config(&cfg)),
            )
            .expect("VoiceManager::from_config"),
        );

        let (ctrl_tx, mut ctrl_rx) = mpsc::channel::<ControlCommand>(32);
        let sent_cmds = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let sent_cmds_bg = Arc::clone(&sent_cmds);
        tokio::spawn(async move {
            while let Some(cmd) = ctrl_rx.recv().await {
                if let ControlCommand::SendChannelText { text, reply } = cmd {
                    sent_cmds_bg.lock().unwrap().push(text);
                    let _ = reply.send(Ok(()));
                }
            }
        });

        let music_manager = Arc::new(
            MusicManager::new(&cfg, Arc::new(MemoryMusicStore::default()), ctrl_tx)
                .await
                .expect("MusicManager::new"),
        );
        let llm = LlmClient::new(
            &cfg,
            reminder_store,
            voice_manager,
            Arc::clone(&music_manager),
            Arc::new(ChannelAudioHistory::default()),
        )
        .expect("LlmClient::new")
        .expect("DASHSCOPE_API_KEY must be set in .env");

        let meta = TurnMetadata {
            speaker: "Tester".to_string(),
            speaker_id: None,
            channel_members: vec!["Tester".to_string(), "音响".to_string()],
            channel_clients: Vec::new(),
            bot_nickname: cfg.nickname.clone(),
            enable_search: false,
            channel_history_enabled: true,
            music_bot_enabled: true,
            history_cutoff_at: None,
        };

        let mut session = SessionContext::new(900, 20, 16_000);
        let mut failures = Vec::new();

        // Case 1: Request song ("点一首周杰伦的晴天")
        let h1 = session.prepare_turn(Instant::now());
        let (tx1, mut rx1) = mpsc::unbounded_channel();
        let out1 = llm
            .run_turn(
                TurnInput::Text("点一首周杰伦的晴天".to_string()),
                meta.clone(),
                h1,
                tx1,
                || {},
            )
            .await
            .expect("case 1 run_turn");
        while rx1.recv().await.is_some() {}
        session.record_turn(
            out1.response_id.clone(),
            out1.input_tokens,
            out1.cleared_context,
        );
        let cmds_1 = sent_cmds.lock().unwrap().clone();
        println!(
            "[case 1] tools={:?} cmds={:?} reply={}",
            out1.tools_used, cmds_1, out1.spoken_reply
        );
        if !out1.tools_used.iter().any(|t| t == "search_bilibili_music")
            || !out1.tools_used.iter().any(|t| t == "play_bilibili_video")
        {
            failures.push(format!("case 1 missing music tools: {:?}", out1.tools_used));
        }
        let bv1 = cmds_1
            .iter()
            .find_map(|c| c.strip_prefix("!b v ").map(str::to_string))
            .filter(|b| is_valid_bvid(b));
        if bv1.is_none() {
            failures.push(format!("case 1 missing valid !b v <bvid>: {:?}", cmds_1));
        }

        // Case 2: Switch version ("换一个版本") reusing search candidates in session
        let prev_len = cmds_1.len();
        let h2 = session.prepare_turn(Instant::now());
        let (tx2, mut rx2) = mpsc::unbounded_channel();
        let out2 = llm
            .run_turn(
                TurnInput::Text("这首不对，换一个版本放".to_string()),
                meta.clone(),
                h2,
                tx2,
                || {},
            )
            .await
            .expect("case 2 run_turn");
        while rx2.recv().await.is_some() {}
        session.record_turn(
            out2.response_id.clone(),
            out2.input_tokens,
            out2.cleared_context,
        );
        let cmds_2: Vec<String> = sent_cmds.lock().unwrap()[prev_len..].to_vec();
        println!(
            "[case 2] tools={:?} cmds={:?} reply={}",
            out2.tools_used, cmds_2, out2.spoken_reply
        );
        let bv2 = cmds_2
            .iter()
            .find_map(|c| c.strip_prefix("!b v ").map(str::to_string))
            .filter(|b| is_valid_bvid(b));
        if bv2.is_none() || bv2 == bv1 {
            failures.push(format!(
                "case 2 expected different valid !b v <bvid>, bv1={bv1:?}, cmds_2={cmds_2:?}"
            ));
        }

        // Case 3..8: Pause, Resume, Next, Previous, Stop, Clear playback controls
        for (idx, (prompt, expected_cmd)) in [
            ("把音乐暂停一下", "!pause"),
            ("继续播放音乐", "!play"),
            ("切下一首歌", "!b next"),
            ("放上一首歌", "!b pre"),
            ("把音乐停了", "!stop"),
            ("清空歌单", "!b clear"),
        ]
        .into_iter()
        .enumerate()
        {
            let before = sent_cmds.lock().unwrap().len();
            let h = session.prepare_turn(Instant::now());
            let (tx, mut rx) = mpsc::unbounded_channel();
            let out = llm
                .run_turn(
                    TurnInput::Text(prompt.to_string()),
                    meta.clone(),
                    h,
                    tx,
                    || {},
                )
                .await
                .expect("control run_turn");
            while rx.recv().await.is_some() {}
            session.record_turn(out.response_id, out.input_tokens, out.cleared_context);
            let emitted: Vec<String> = sent_cmds.lock().unwrap()[before..].to_vec();
            println!(
                "[case {}] prompt={prompt} tools={:?} cmds={:?} reply={}",
                idx + 3,
                out.tools_used,
                emitted,
                out.spoken_reply
            );
            if !emitted.iter().any(|c| c == expected_cmd) {
                failures.push(format!(
                    "case {} ({prompt}) expected {expected_cmd}, got {emitted:?}",
                    idx + 3
                ));
            }
        }

        assert!(
            failures.is_empty(),
            "live music request & control probe failures:\n{}",
            failures.join("\n")
        );
    }
}
