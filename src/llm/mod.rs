use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use futures::StreamExt;
use reqwest::Client;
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
    search_model: String,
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
            search_model: cfg.dashscope_search_model.clone(),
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
        let now_cst_str = now_cst.format("%Y-%m-%d %H:%M:%S").to_string();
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
             1. 你本身没有内置闹钟、提醒存储或联网能力。只要用户要求设置、查询或取消提醒，必须直接调用 create_reminder / list_reminders / cancel_reminder 工具（时间以当前北京时间为准）；只要涉及天气、新闻、股价、赛事、最新动态等实时信息且可用工具包含 web_search，必须先调用 web_search 工具。需要调用工具时直接发起工具调用，不要先输出文字，更严禁未调用工具就假装“已经设置好”。\n\
             2. 最终回复将直接送入TTS朗读，必须纯口语、简短精炼（一般1到3句话），禁止输出Markdown、星号、项目符号、代码块或URL链接。\n\
             3. 在最终回复末尾可附带极简历史备忘标签 <memo>用户问了什么</memo>（例如 <memo>问明天北京天气</memo>），该标签不会朗读，仅用于短期记忆。",
            meta.bot_nickname,
            now_cst_str,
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

        let tools = build_tools_schema(meta.enable_search);
        let mut tools_used = Vec::new();
        let mut tool_notified = false;
        let mut splitter = SentenceSplitter::default();

        for _round in 0..=MAX_TOOL_ROUNDS {
            let body =
                build_chat_request_body(&self.model, &messages, &tools, self.enable_thinking);

            let round_res = self
                .stream_completion_round(&body, Some(&mut splitter), Some(&sentence_tx))
                .await?;
            tracing::debug!(
                finish_reason = ?round_res.finish_reason,
                tool_calls = round_res.tool_calls.len(),
                raw_len = round_res.raw_text.len(),
                "completed LLM SSE round"
            );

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
                let result_json = if tc.name == "web_search" {
                    let query = serde_json::from_str::<Value>(&tc.arguments)
                        .ok()
                        .and_then(|v| {
                            v.get("query")
                                .and_then(Value::as_str)
                                .map(|s| s.trim().to_string())
                        })
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| tc.arguments.trim().to_string());
                    self.execute_web_search(&query, &now_cst_str).await
                } else {
                    execute_reminder_tool(&self.reminders, &meta.speaker, &tc.name, &tc.arguments)
                        .await
                };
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

    async fn execute_web_search(&self, query: &str, now_cst_str: &str) -> String {
        let query = query.trim();
        if query.is_empty() {
            return json!({ "error": "query is required" }).to_string();
        }
        let body = build_web_search_request_body(&self.search_model, query, now_cst_str);
        match self.stream_completion_round(&body, None, None).await {
            Ok(out) => json!({
                "ok": true,
                "query": query,
                "summary": sanitize_spoken_text(&out.raw_text)
            })
            .to_string(),
            Err(err) => {
                tracing::warn!(error = %err, query, "web_search sub-request failed");
                json!({ "error": err.to_string() }).to_string()
            }
        }
    }

    async fn stream_completion_round(
        &self,
        body: &Value,
        mut splitter: Option<&mut SentenceSplitter>,
        sentence_tx: Option<&mpsc::UnboundedSender<String>>,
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
        let mut finish_reason: Option<String> = None;
        let mut byte_buf: Vec<u8> = Vec::new();
        let mut stream = resp.bytes_stream();

        while let Some(chunk_res) = stream.next().await {
            let chunk = chunk_res.context("error reading DashScope SSE stream")?;
            byte_buf.extend_from_slice(&chunk);

            while let Some(pos) = byte_buf.iter().position(|&b| b == b'\n') {
                let mut line_bytes: Vec<u8> = byte_buf.drain(..=pos).collect();
                line_bytes.pop(); // strip '\n'
                if line_bytes.last() == Some(&b'\r') {
                    line_bytes.pop();
                }
                let line = String::from_utf8_lossy(&line_bytes);
                process_sse_line(
                    &line,
                    &mut raw_text,
                    &mut tool_calls,
                    &mut finish_reason,
                    splitter.as_deref_mut(),
                    sentence_tx,
                )?;
            }
        }

        if !byte_buf.is_empty() {
            if byte_buf.last() == Some(&b'\r') {
                byte_buf.pop();
            }
            let trailing = String::from_utf8_lossy(&byte_buf);
            if !trailing.trim().is_empty() {
                process_sse_line(
                    trailing.trim(),
                    &mut raw_text,
                    &mut tool_calls,
                    &mut finish_reason,
                    splitter,
                    sentence_tx,
                )?;
            }
        }

        Ok(RoundOutput {
            raw_text,
            tool_calls: tool_calls.into_values().collect(),
            finish_reason,
        })
    }
}

fn process_sse_line(
    line: &str,
    raw_text: &mut String,
    tool_calls: &mut BTreeMap<usize, AccumulatedToolCall>,
    finish_reason: &mut Option<String>,
    mut splitter: Option<&mut SentenceSplitter>,
    sentence_tx: Option<&mpsc::UnboundedSender<String>>,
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

    let parsed: Value = match serde_json::from_str(payload) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, payload, "ignoring malformed SSE JSON chunk");
            return Ok(());
        }
    };

    let Some(choices) = parsed.get("choices").and_then(Value::as_array) else {
        return Ok(());
    };

    for choice in choices {
        if let Some(fr) = choice
            .get("finish_reason")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            *finish_reason = Some(fr.to_string());
        }

        let Some(container) = choice.get("delta").or_else(|| choice.get("message")) else {
            continue;
        };

        if let Some(content) = container
            .get("content")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            raw_text.push_str(content);
            if let Some(sp) = splitter.as_deref_mut() {
                for sentence in sp.push_chunk(content) {
                    if let Some(tx) = sentence_tx {
                        let _ = tx.send(sentence);
                    }
                }
            }
        }

        if let Some(calls) = container.get("tool_calls").and_then(Value::as_array) {
            for call in calls {
                let idx = call.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let entry = tool_calls.entry(idx).or_default();
                if let Some(id) = call.get("id").and_then(Value::as_str) {
                    entry.id.push_str(id);
                }
                if let Some(func) = call.get("function") {
                    if let Some(name) = func.get("name").and_then(Value::as_str) {
                        entry.name.push_str(name);
                    }
                    if let Some(args) = func.get("arguments") {
                        if let Some(s) = args.as_str() {
                            entry.arguments.push_str(s);
                        } else if !args.is_null() {
                            entry.arguments.push_str(&args.to_string());
                        }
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
    finish_reason: Option<String>,
}

#[derive(Default)]
struct AccumulatedToolCall {
    id: String,
    name: String,
    arguments: String,
}

fn build_tools_schema(include_web_search: bool) -> Value {
    let mut tools = vec![
        json!({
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
        }),
        json!({
            "type": "function",
            "function": {
                "name": "list_reminders",
                "description": "列出当前所有未到期的待办提醒事项。",
                "parameters": {
                    "type": "object",
                    "properties": {}
                }
            }
        }),
        json!({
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
        }),
    ];

    if include_web_search {
        tools.push(json!({
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "联网搜索实时信息（如天气、新闻、股价、比赛结果、最新事实等）。凡涉及最新或不确定信息必须先调用此工具。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "要搜索的简洁中文或英文问题/关键词"
                        }
                    },
                    "required": ["query"]
                }
            }
        }));
    }

    Value::Array(tools)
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
    enable_thinking: bool,
) -> Value {
    json!({
        "model": model,
        "modalities": ["text"],
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0.3,
        "stream": true,
        "enable_thinking": enable_thinking
    })
}

fn build_web_search_request_body(model: &str, query: &str, now_cst_str: &str) -> Value {
    let sys = format!(
        "当前北京时间：{}（+08:00）。请基于联网搜索结果用不超过200字的纯文本给出准确、客观的实时事实摘要，不要输出Markdown或URL。",
        now_cst_str
    );
    json!({
        "model": model,
        "messages": [
            { "role": "system", "content": sys },
            { "role": "user", "content": query }
        ],
        "stream": true,
        "enable_search": true,
        "search_options": {
            "search_strategy": "turbo",
            "forced_search": true
        },
        "enable_thinking": false
    })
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
    fn chat_and_web_search_request_bodies_respect_dashscope_constraints() {
        let msgs = vec![json!({ "role": "user", "content": "hi" })];
        let tools_with_search = build_tools_schema(true);
        assert_eq!(tools_with_search.as_array().map(Vec::len), Some(4));
        let tools_without_search = build_tools_schema(false);
        assert_eq!(tools_without_search.as_array().map(Vec::len), Some(3));

        let chat_body =
            build_chat_request_body("qwen3.8-omni-flash", &msgs, &tools_with_search, false);
        assert!(chat_body.get("tools").is_some());
        assert_eq!(chat_body["tool_choice"], "auto");
        assert!(chat_body.get("enable_search").is_none());
        assert!(chat_body.get("search_options").is_none());

        let search_body =
            build_web_search_request_body("qwen-flash", "北京今天天气", "2026-12-07 16:30:00");
        assert!(search_body.get("tools").is_none());
        assert_eq!(search_body["model"], "qwen-flash");
        assert_eq!(search_body["enable_search"], true);
        assert_eq!(search_body["search_options"]["search_strategy"], "turbo");
        assert_eq!(search_body["search_options"]["forced_search"], true);
        assert_eq!(search_body["enable_thinking"], false);
    }

    #[test]
    fn sse_parser_handles_null_fields_and_split_tool_calls() {
        let mut raw_text = String::new();
        let mut tool_calls = BTreeMap::new();
        let mut finish_reason = None;

        let line1 = r#"data: {"choices":[{"delta":{"content":null,"tool_calls":[{"index":null,"id":"call_1","function":{"name":"create_reminder","arguments":"{\"content\":"}}]}}]}"#;
        let line2 = r#"data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"\"喝水\",\"delay_seconds\":60}"}}]},"finish_reason":"tool_calls"}]}"#;
        process_sse_line(
            line1,
            &mut raw_text,
            &mut tool_calls,
            &mut finish_reason,
            None,
            None,
        )
        .unwrap();
        process_sse_line(
            line2,
            &mut raw_text,
            &mut tool_calls,
            &mut finish_reason,
            None,
            None,
        )
        .unwrap();

        assert!(raw_text.is_empty());
        assert_eq!(finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(tool_calls.len(), 1);
        let tc = &tool_calls[&0];
        assert_eq!(tc.id, "call_1");
        assert_eq!(tc.name, "create_reminder");
        assert_eq!(tc.arguments, r#"{"content":"喝水","delay_seconds":60}"#);
    }

    #[tokio::test]
    #[ignore = "hits live DashScope APIs; run manually with --ignored"]
    async fn live_dashscope_e2e_text_search_reminder_audio_and_tts() {
        use crate::audio::wav::pcm16_to_wav_data_uri;
        use crate::config::Config;
        use crate::tts::cosyvoice::CosyVoiceTts;
        use crate::tts::TtsProvider;
        use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let cfg = Config::load(None).expect("Config::load should succeed");
        let store: Arc<dyn ReminderStore> = Arc::new(MemoryReminderStore::default());
        let llm = LlmClient::new(&cfg, Arc::clone(&store))
            .expect("LlmClient::new")
            .expect("DASHSCOPE_API_KEY must be set in .env for live test");
        let tts = CosyVoiceTts::new(&cfg).expect("CosyVoiceTts must be configured");

        let meta = TurnMetadata {
            speaker: "Tester".to_string(),
            channel_members: vec!["Tester".to_string()],
            bot_nickname: cfg.nickname.clone(),
            enable_search: true,
        };
        let mut failures: Vec<String> = Vec::new();

        // 0. Direct execute_web_search verification.
        let now_str = beijing_now().format("%Y-%m-%d %H:%M:%S").to_string();
        let raw_search = llm.execute_web_search("今天北京天气简况", &now_str).await;
        println!("[0/5 web_search_raw] {raw_search}");
        match serde_json::from_str::<Value>(&raw_search) {
            Ok(parsed) => {
                if parsed["ok"] != true || parsed["summary"].as_str().unwrap_or("").is_empty() {
                    failures.push(format!(
                        "0. execute_web_search returned non-ok: {raw_search}"
                    ));
                }
            }
            Err(err) => failures.push(format!("0. invalid JSON from execute_web_search: {err}")),
        }

        // 1. Plain text greeting.
        let (tx1, mut rx1) = mpsc::unbounded_channel();
        match llm
            .run_turn(
                TurnInput::Text("你好，请用一句话简短打个招呼".to_string()),
                meta.clone(),
                Vec::new(),
                tx1,
                || {},
            )
            .await
        {
            Ok(out1) => {
                while rx1.recv().await.is_some() {}
                println!("[1/5 text] reply={}", out1.spoken_reply);
                if out1.spoken_reply.is_empty() {
                    failures.push("1. empty text reply".to_string());
                }
            }
            Err(err) => failures.push(format!("1. text greeting failed: {err}")),
        }

        // 2. Reminder tool call against in-memory store.
        let (tx2, mut rx2) = mpsc::unbounded_channel();
        match llm
            .run_turn(
                TurnInput::Text("请帮我设置一个5分钟后的提醒，内容是测试喝水".to_string()),
                meta.clone(),
                Vec::new(),
                tx2,
                || {},
            )
            .await
        {
            Ok(out2) => {
                while rx2.recv().await.is_some() {}
                println!(
                    "[2/5 reminder] tools={:?} reply={}",
                    out2.tools_used, out2.spoken_reply
                );
                if !out2.tools_used.iter().any(|t| t == "create_reminder") {
                    failures.push(format!(
                        "2. expected create_reminder tool call, got {:?}, reply={}",
                        out2.tools_used, out2.spoken_reply
                    ));
                }
                let pending = store.list_pending().await.expect("list_pending");
                if pending.is_empty() {
                    failures.push("2. expected >= 1 created reminder in store".to_string());
                }
            }
            Err(err) => failures.push(format!("2. reminder turn failed: {err}")),
        }

        // 3. Web search tool call routing to qwen-flash turbo search sub-request.
        let (tx3, mut rx3) = mpsc::unbounded_channel();
        let called_tool_chime = Arc::new(AtomicBool::new(false));
        let called_clone = Arc::clone(&called_tool_chime);
        match llm
            .run_turn(
                TurnInput::Text(
                    "请调用web_search联网查一下今天北京的天气简况，用一句话回答".to_string(),
                ),
                meta.clone(),
                Vec::new(),
                tx3,
                move || called_clone.store(true, AtomicOrdering::SeqCst),
            )
            .await
        {
            Ok(out3) => {
                while rx3.recv().await.is_some() {}
                println!(
                    "[3/5 search] tools={:?} reply={}",
                    out3.tools_used, out3.spoken_reply
                );
                if !out3.tools_used.iter().any(|t| t == "web_search") {
                    failures.push(format!(
                        "3. expected web_search tool call, got {:?}, reply={}",
                        out3.tools_used, out3.spoken_reply
                    ));
                }
                if !called_tool_chime.load(AtomicOrdering::SeqCst) {
                    failures.push("3. expected on_tool_start callback".to_string());
                }
                if out3.spoken_reply.is_empty() || out3.spoken_reply.contains("报错") {
                    failures.push(format!("3. invalid search reply: {}", out3.spoken_reply));
                }
            }
            Err(err) => failures.push(format!("3. web_search turn failed: {err}")),
        }

        // 4. Native audio WAV Data URI input turn.
        let pcm_16k: Vec<i16> = (0..8000)
            .map(|i| if i % 40 < 20 { 400 } else { -400 })
            .collect();
        let wav_uri = pcm16_to_wav_data_uri(&pcm_16k, 16_000);
        let (tx4, mut rx4) = mpsc::unbounded_channel();
        match llm
            .run_turn(
                TurnInput::AudioWavDataUri(wav_uri),
                meta,
                Vec::new(),
                tx4,
                || {},
            )
            .await
        {
            Ok(out4) => {
                while rx4.recv().await.is_some() {}
                println!("[4/5 audio] reply={}", out4.spoken_reply);
                if out4.spoken_reply.is_empty() {
                    failures.push("4. empty audio reply".to_string());
                }
            }
            Err(err) => failures.push(format!("4. audio WAV Data URI turn failed: {err}")),
        }

        // 5. CosyVoice WebSocket streaming TTS.
        let (pcm_tx, mut pcm_rx) = mpsc::channel::<Vec<i16>>(64);
        let collector = tokio::spawn(async move {
            let mut total_samples = 0usize;
            while let Some(chunk) = pcm_rx.recv().await {
                total_samples += chunk.len();
            }
            total_samples
        });
        match tts.synthesize_text("你好，语音测试正常。", pcm_tx).await {
            Ok(()) => {
                let samples = collector.await.expect("collector join");
                println!(
                    "[5/5 tts] sample_rate={} samples={}",
                    tts.sample_rate(),
                    samples
                );
                if samples == 0 {
                    failures.push("5. expected > 0 CosyVoice PCM samples".to_string());
                }
            }
            Err(err) => failures.push(format!("5. CosyVoice TTS synthesize_text failed: {err}")),
        }

        assert!(
            failures.is_empty(),
            "live E2E failures:\n{}",
            failures.join("\n")
        );
    }
}
