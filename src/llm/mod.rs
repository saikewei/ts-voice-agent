use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use futures::StreamExt;
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::config::Config;
use crate::reminder::{beijing_now, parse_due_time_cst, ReminderStore};

const MAX_TOOL_ROUNDS: usize = 3;
const SOFT_COMMA_SPLIT_CHARS: usize = 18;

/// Input payload for a single LLM turn.
#[derive(Debug, Clone)]
pub enum TurnInput {
    AudioWavDataUri(String),
    Text(String),
}

/// Dynamic context injected into the system prompt per turn.
#[derive(Debug, Clone)]
pub struct TurnMetadata {
    pub speaker: String,
    pub channel_members: Vec<String>,
    pub bot_nickname: String,
    pub enable_search: bool,
}

/// Completed LLM turn summary.
#[derive(Debug, Clone)]
pub struct TurnOutcome {
    pub spoken_reply: String,
    pub user_memo: String,
    pub tools_used: Vec<String>,
}

#[derive(Debug, Clone)]
struct ContextTurn {
    created_at: Instant,
    speaker: String,
    user_summary: String,
    assistant_reply: String,
}

/// Rolling short-term plain-text context window (never resends heavy audio).
#[derive(Debug)]
pub struct ConversationContext {
    window: Duration,
    max_turns: usize,
    turns: VecDeque<ContextTurn>,
}

impl ConversationContext {
    pub fn new(window_secs: u64, max_turns: usize) -> Self {
        Self {
            window: Duration::from_secs(window_secs),
            max_turns,
            turns: VecDeque::new(),
        }
    }

    pub fn prune(&mut self, now: Instant) {
        while let Some(front) = self.turns.front() {
            if now.saturating_duration_since(front.created_at) > self.window {
                self.turns.pop_front();
            } else {
                break;
            }
        }
    }

    pub fn push(&mut self, speaker: String, user_summary: String, assistant_reply: String) {
        let now = Instant::now();
        self.prune(now);
        if self.max_turns == 0 {
            return;
        }
        while self.turns.len() >= self.max_turns {
            self.turns.pop_front();
        }
        self.turns.push_back(ContextTurn {
            created_at: now,
            speaker,
            user_summary,
            assistant_reply,
        });
    }

    pub fn build_messages(&mut self) -> Vec<Value> {
        self.prune(Instant::now());
        let mut msgs = Vec::with_capacity(self.turns.len() * 2);
        for t in &self.turns {
            msgs.push(json!({
                "role": "user",
                "content": format!("[{}] {}", t.speaker, t.user_summary)
            }));
            msgs.push(json!({
                "role": "assistant",
                "content": t.assistant_reply
            }));
        }
        msgs
    }
}

/// Incrementally splits streamed LLM text by punctuation while stripping `<memo>...</memo>`.
#[derive(Debug, Default)]
pub struct SentenceSplitter {
    in_memo: bool,
    pending_tag: String,
    pending_speech: String,
    memo_buf: String,
    spoken_full: String,
}

impl SentenceSplitter {
    pub fn push_chunk(&mut self, chunk: &str) -> Vec<String> {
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
                self.pending_tag.push(ch);
                if "<memo>".starts_with(&self.pending_tag) {
                    if self.pending_tag == "<memo>" {
                        self.pending_tag.clear();
                        self.in_memo = true;
                    }
                    continue;
                } else {
                    let buffered = std::mem::take(&mut self.pending_tag);
                    for bch in buffered.chars() {
                        self.push_speech_char(bch, &mut emitted);
                    }
                    continue;
                }
            }

            if ch == '<' {
                self.pending_tag.push('<');
                continue;
            }

            self.push_speech_char(ch, &mut emitted);
        }
        emitted
    }

    fn push_speech_char(&mut self, ch: char, emitted: &mut Vec<String>) {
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

    pub fn finish(mut self) -> (Option<String>, String, String) {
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

    fn take_clean_sentence(&mut self) -> Option<String> {
        let raw = std::mem::take(&mut self.pending_speech);
        let clean = sanitize_spoken_text(&raw);
        if clean.is_empty() {
            None
        } else {
            if !self.spoken_full.is_empty() {
                self.spoken_full.push(' ');
            }
            self.spoken_full.push_str(&clean);
            Some(clean)
        }
    }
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

/// DashScope OpenAI-compatible client for `qwen3.8-omni-flash`.
pub struct LlmClient {
    http: Client,
    api_key: String,
    chat_url: String,
    model: String,
    enable_thinking: bool,
    reminders: Arc<dyn ReminderStore>,
}

impl LlmClient {
    pub fn new(cfg: &Config, reminders: Arc<dyn ReminderStore>) -> Result<Option<Self>> {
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
            chat_url: cfg.dashscope_chat_url.clone(),
            model: cfg.dashscope_chat_model.clone(),
            enable_thinking: cfg.llm_enable_thinking,
            reminders,
        }))
    }

    pub async fn run_turn(
        &self,
        input: TurnInput,
        meta: TurnMetadata,
        history: Vec<Value>,
        sentence_tx: mpsc::UnboundedSender<String>,
        mut on_tool_start: impl FnMut(),
    ) -> Result<TurnOutcome> {
        let now_cst = beijing_now();
        let members_str = if meta.channel_members.is_empty() {
            "暂无其他成员".to_string()
        } else {
            meta.channel_members.join("、")
        };

        let system_prompt = format!(
            "你是语音频道里的语音AI助手“{}”。当前北京时间：{}（+08:00）。\n\
             当前对你说话的用户：{}\n\
             当前频道成员：{}\n\
             严格遵守：\n\
             1. 回复将直接送入TTS朗读，必须纯口语、简短精炼（一般1到3句话），禁止输出Markdown、星号、项目符号、代码块或URL链接。\n\
             2. 若用户要求设置、查询或取消提醒事项，必须调用对应的提醒工具；时间均以当前北京时间为准。\n\
             3. 在最终回复末尾可附带极简历史备忘标签 <memo>用户问了什么</memo>（例如 <memo>问明天北京天气</memo>），该标签不会朗读，仅用于短期记忆。",
            meta.bot_nickname,
            now_cst.format("%Y-%m-%d %H:%M:%S"),
            meta.speaker,
            members_str
        );

        let user_msg = match &input {
            TurnInput::AudioWavDataUri(data_uri) => json!({
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": data_uri,
                            "format": "wav"
                        }
                    }
                ]
            }),
            TurnInput::Text(text) => json!({
                "role": "user",
                "content": format!("[{}] {}", meta.speaker, text)
            }),
        };

        let mut messages = Vec::with_capacity(2 + history.len());
        messages.push(json!({ "role": "system", "content": system_prompt }));
        messages.extend(history);
        messages.push(user_msg);

        let tools = reminder_tools_schema();
        let mut tools_used = Vec::new();
        let mut tool_notified = false;
        let mut splitter = SentenceSplitter::default();

        for _round in 0..=MAX_TOOL_ROUNDS {
            let body = build_chat_request_body(
                &self.model,
                &messages,
                &tools,
                meta.enable_search,
                self.enable_thinking,
            );

            let round_res = self
                .stream_completion_round(&body, &mut splitter, &sentence_tx)
                .await?;

            if round_res.tool_calls.is_empty() {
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
                });
            }

            if !tool_notified {
                on_tool_start();
                tool_notified = true;
            }

            let assistant_tool_calls: Vec<Value> = round_res
                .tool_calls
                .iter()
                .map(|tc| {
                    json!({
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments
                        }
                    })
                })
                .collect();

            messages.push(json!({
                "role": "assistant",
                "content": if round_res.raw_text.is_empty() { Value::Null } else { Value::String(round_res.raw_text) },
                "tool_calls": assistant_tool_calls
            }));

            for tc in round_res.tool_calls {
                tools_used.push(tc.name.clone());
                let result_json =
                    execute_reminder_tool(&self.reminders, &meta.speaker, &tc.name, &tc.arguments)
                        .await;
                tracing::info!(tool = %tc.name, result = %result_json, "executed LLM tool call");
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result_json
                }));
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
        })
    }

    async fn stream_completion_round(
        &self,
        body: &Value,
        splitter: &mut SentenceSplitter,
        sentence_tx: &mpsc::UnboundedSender<String>,
    ) -> Result<RoundOutput> {
        let resp = self
            .http
            .post(&self.chat_url)
            .bearer_auth(&self.api_key)
            .json(body)
            .send()
            .await
            .context("failed to send request to DashScope chat completions")?;

        let status = resp.status();
        if !status.is_success() {
            let err_body = resp.text().await.unwrap_or_default();
            bail!("DashScope API returned HTTP {status}: {err_body}");
        }

        let mut raw_text = String::new();
        let mut tool_calls: BTreeMap<usize, AccumulatedToolCall> = BTreeMap::new();
        let mut line_buf = String::new();
        let mut stream = resp.bytes_stream();

        while let Some(chunk_res) = stream.next().await {
            let chunk = chunk_res.context("error reading DashScope SSE stream")?;
            let text = String::from_utf8_lossy(&chunk);
            line_buf.push_str(&text);

            while let Some(pos) = line_buf.find('\n') {
                let line = line_buf[..pos].trim_end_matches('\r').to_string();
                line_buf.drain(..=pos);
                process_sse_line(&line, &mut raw_text, &mut tool_calls, splitter, sentence_tx)?;
            }
        }

        if !line_buf.trim().is_empty() {
            process_sse_line(
                line_buf.trim(),
                &mut raw_text,
                &mut tool_calls,
                splitter,
                sentence_tx,
            )?;
        }

        Ok(RoundOutput {
            raw_text,
            tool_calls: tool_calls.into_values().collect(),
        })
    }
}

fn process_sse_line(
    line: &str,
    raw_text: &mut String,
    tool_calls: &mut BTreeMap<usize, AccumulatedToolCall>,
    splitter: &mut SentenceSplitter,
    sentence_tx: &mpsc::UnboundedSender<String>,
) -> Result<()> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with(':') {
        return Ok(());
    }
    let Some(data) = trimmed.strip_prefix("data:") else {
        return Ok(());
    };
    let payload = data.trim();
    if payload == "[DONE]" {
        return Ok(());
    }

    let parsed: SseChunk = match serde_json::from_str(payload) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, payload, "ignoring non-standard SSE JSON chunk");
            return Ok(());
        }
    };

    for choice in parsed.choices {
        if let Some(content) = choice.delta.content {
            if !content.is_empty() {
                raw_text.push_str(&content);
                for sentence in splitter.push_chunk(&content) {
                    let _ = sentence_tx.send(sentence);
                }
            }
        }
        if let Some(calls) = choice.delta.tool_calls {
            for call in calls {
                let entry = tool_calls.entry(call.index).or_default();
                if let Some(id) = call.id {
                    entry.id.push_str(&id);
                }
                if let Some(func) = call.function {
                    if let Some(name) = func.name {
                        entry.name.push_str(&name);
                    }
                    if let Some(args) = func.arguments {
                        entry.arguments.push_str(&args);
                    }
                }
            }
        }
    }

    Ok(())
}

struct RoundOutput {
    raw_text: String,
    tool_calls: Vec<AccumulatedToolCall>,
}

#[derive(Default)]
struct AccumulatedToolCall {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Deserialize)]
struct SseChunk {
    #[serde(default)]
    choices: Vec<SseChoice>,
}

#[derive(Deserialize)]
struct SseChoice {
    delta: SseDelta,
}

#[derive(Deserialize)]
struct SseDelta {
    content: Option<String>,
    tool_calls: Option<Vec<SseToolCall>>,
}

#[derive(Deserialize)]
struct SseToolCall {
    #[serde(default)]
    index: usize,
    id: Option<String>,
    function: Option<SseFunctionCall>,
}

#[derive(Deserialize)]
struct SseFunctionCall {
    name: Option<String>,
    arguments: Option<String>,
}

fn reminder_tools_schema() -> Value {
    json!([
        {
            "type": "function",
            "function": {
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
            }
        },
        {
            "type": "function",
            "function": {
                "name": "list_reminders",
                "description": "列出当前所有未到期的待办提醒事项。",
                "parameters": {
                    "type": "object",
                    "properties": {}
                }
            }
        },
        {
            "type": "function",
            "function": {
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
            }
        }
    ])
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

fn build_chat_request_body(
    model: &str,
    messages: &[Value],
    tools: &Value,
    enable_search: bool,
    enable_thinking: bool,
) -> Value {
    let mut body = json!({
        "model": model,
        "modalities": ["text"],
        "messages": messages,
        "tools": tools,
        "stream": true,
        "enable_search": enable_search,
        "enable_thinking": enable_thinking
    });
    if enable_search {
        body["search_options"] = json!({
            "search_strategy": "agent"
        });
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

        assert_eq!(out, vec!["今天天气不错！", "适合出门散步 。"]);
        assert!(!full.contains("memo"));
        assert!(!full.contains("https://"));
        assert_eq!(memo, "询问天气");
    }

    #[test]
    fn conversation_context_caps_turns() {
        let mut ctx = ConversationContext::new(60, 2);
        ctx.push("A".into(), "q1".into(), "a1".into());
        ctx.push("A".into(), "q2".into(), "a2".into());
        ctx.push("B".into(), "q3".into(), "a3".into());
        let msgs = ctx.build_messages();
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0]["content"], "[A] q2");
        assert_eq!(msgs[2]["content"], "[B] q3");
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
    fn chat_request_sets_agent_search_strategy_when_search_enabled() {
        let msgs = vec![json!({ "role": "user", "content": "hi" })];
        let tools = json!([]);

        let with_search = build_chat_request_body("qwen3.8-omni-flash", &msgs, &tools, true, false);
        assert_eq!(with_search["enable_search"], true);
        assert_eq!(with_search["search_options"]["search_strategy"], "agent");

        let without_search =
            build_chat_request_body("qwen3.8-omni-flash", &msgs, &tools, false, false);
        assert_eq!(without_search["enable_search"], false);
        assert!(without_search.get("search_options").is_none());
    }
}
