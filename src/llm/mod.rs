use std::collections::VecDeque;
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

/// DashScope OpenAI-compatible Responses API client for `qwen3.8-omni-flash`.
pub struct LlmClient {
    http: Client,
    api_key: String,
    responses_url: String,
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
            responses_url: cfg.dashscope_responses_url.clone(),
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
        let now_cst_str = now_cst.format("%Y-%m-%d %H:%M:%S").to_string();
        let members_str = if meta.channel_members.is_empty() {
            "暂无其他成员".to_string()
        } else {
            meta.channel_members.join("、")
        };

        let instructions = format!(
            "你是语音频道里的语音AI助手“{}”。当前北京时间：{}（+08:00）。\n\
             当前对你说话的用户：{}\n\
             当前频道成员：{}\n\
             严格遵守：\n\
             1. 你本身没有内置闹钟、提醒存储或实时信息能力。只要用户要求设置、查询或取消提醒，必须直接调用 create_reminder / list_reminders / cancel_reminder 工具（时间以当前北京时间为准），严禁未调用工具就口头假装“已经设置好”；涉及天气、新闻、股价、赛事、最新动态等实时信息时请使用联网搜索。\n\
             2. 最终回复将直接送入TTS朗读，必须纯口语、简短精炼（一般1到3句话），禁止输出Markdown、星号、项目符号、代码块或URL链接。\n\
             3. 在最终回复末尾可附带极简历史备忘标签 <memo>用户问了什么</memo>（例如 <memo>问明天北京天气</memo>），该标签不会朗读，仅用于短期记忆。",
            meta.bot_nickname,
            now_cst_str,
            meta.speaker,
            members_str
        );

        let user_item = match &input {
            TurnInput::AudioWavDataUri(data_uri) => json!({
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "audio_url": data_uri,
                        "format": "wav"
                    }
                ]
            }),
            TurnInput::Text(text) => json!({
                "role": "user",
                "content": format!("[{}] {}", meta.speaker, text)
            }),
        };

        let mut response_input = Vec::with_capacity(history.len() + 1);
        response_input.extend(history);
        response_input.push(user_item);

        let tools = build_responses_tools(meta.enable_search);
        let mut tools_used = Vec::new();
        let mut tool_notified = false;
        let mut splitter = SentenceSplitter::default();

        let mut notify_tool = || {
            if !tool_notified {
                on_tool_start();
                tool_notified = true;
            }
        };

        for _round in 0..=MAX_TOOL_ROUNDS {
            let body = build_responses_request_body(
                &self.model,
                &instructions,
                &response_input,
                &tools,
                self.enable_thinking,
            );

            let round_res = self
                .stream_responses_round(&body, &mut splitter, &sentence_tx, &mut notify_tool)
                .await?;
            tracing::debug!(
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
                });
            }

            notify_tool();

            for fc in round_res.function_calls {
                tools_used.push(fc.name.clone());
                let result_json =
                    execute_reminder_tool(&self.reminders, &meta.speaker, &fc.name, &fc.arguments)
                        .await;
                tracing::info!(tool = %fc.name, result = %result_json, "executed LLM function tool");
                response_input.push(json!({
                    "type": "function_call",
                    "call_id": fc.call_id,
                    "name": fc.name,
                    "arguments": fc.arguments
                }));
                response_input.push(json!({
                    "type": "function_call_output",
                    "call_id": fc.call_id,
                    "output": result_json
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

    async fn stream_responses_round(
        &self,
        body: &Value,
        splitter: &mut SentenceSplitter,
        sentence_tx: &mpsc::UnboundedSender<String>,
        on_tool_activity: &mut impl FnMut(),
    ) -> Result<RoundOutput> {
        let resp = self
            .http
            .post(&self.responses_url)
            .bearer_auth(&self.api_key)
            .json(body)
            .send()
            .await
            .context("failed to send request to DashScope Responses API")?;

        let status = resp.status();
        if !status.is_success() {
            let err_body = resp.text().await.unwrap_or_default();
            bail!("DashScope Responses API returned HTTP {status}: {err_body}");
        }

        let mut raw_text = String::new();
        let mut function_calls = Vec::new();
        let mut used_web_search = false;
        let mut byte_buf: Vec<u8> = Vec::new();
        let mut stream = resp.bytes_stream();

        while let Some(chunk_res) = stream.next().await {
            let chunk = chunk_res.context("error reading DashScope Responses SSE stream")?;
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
                    splitter,
                    sentence_tx,
                    on_tool_activity,
                )?;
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
                    splitter,
                    sentence_tx,
                    on_tool_activity,
                )?;
            }
        }

        Ok(RoundOutput {
            raw_text,
            function_calls,
            used_web_search,
        })
    }
}

fn process_responses_sse_line(
    line: &str,
    raw_text: &mut String,
    function_calls: &mut Vec<FunctionCallItem>,
    used_web_search: &mut bool,
    splitter: &mut SentenceSplitter,
    sentence_tx: &mpsc::UnboundedSender<String>,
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
}

struct FunctionCallItem {
    call_id: String,
    name: String,
    arguments: String,
}

fn build_responses_tools(include_web_search: bool) -> Value {
    let mut tools = Vec::with_capacity(4);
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

fn build_responses_request_body(
    model: &str,
    instructions: &str,
    input: &[Value],
    tools: &Value,
    enable_thinking: bool,
) -> Value {
    let mut body = json!({
        "model": model,
        "instructions": instructions,
        "input": input,
        "tools": tools,
        "tool_choice": "auto",
        "store": false,
        "stream": true
    });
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
    fn responses_request_body_combines_web_search_and_function_tools() {
        let input = vec![json!({ "role": "user", "content": "hi" })];
        let tools_with_search = build_responses_tools(true);
        let arr = tools_with_search.as_array().expect("tools array");
        assert_eq!(arr.len(), 4);
        assert_eq!(arr[0]["type"], "web_search");
        assert_eq!(arr[1]["type"], "function");
        assert_eq!(arr[1]["name"], "create_reminder");

        let tools_without_search = build_responses_tools(false);
        assert_eq!(tools_without_search.as_array().map(Vec::len), Some(3));

        let no_think = build_responses_request_body(
            "qwen3.8-omni-flash",
            "system prompt",
            &input,
            &tools_with_search,
            false,
        );
        assert_eq!(no_think["reasoning"]["effort"], "none");
        assert_eq!(no_think["store"], false);
        assert_eq!(no_think["stream"], true);
        assert_eq!(no_think["tool_choice"], "auto");

        let with_think = build_responses_request_body(
            "qwen3.8-omni-flash",
            "system prompt",
            &input,
            &tools_with_search,
            true,
        );
        assert!(with_think.get("reasoning").is_none());
    }

    #[test]
    fn responses_sse_parser_handles_web_search_text_and_function_call() {
        let mut raw_text = String::new();
        let mut function_calls = Vec::new();
        let mut used_web_search = false;
        let mut splitter = SentenceSplitter::default();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut activity_count = 0usize;
        let mut on_activity = || activity_count += 1;

        let l1 = r#"data: {"type":"response.web_search_call.in_progress"}"#;
        let l2 = r#"data: {"type":"response.output_text.delta","delta":"北京今天晴转多云。"}"#;
        let l3 = r#"data: {"type":"response.output_item.done","item":{"type":"function_call","call_id":"call_1","name":"create_reminder","arguments":{"content":"喝水","delay_seconds":60}}}"#;

        for line in [l1, l2, l3] {
            process_responses_sse_line(
                line,
                &mut raw_text,
                &mut function_calls,
                &mut used_web_search,
                &mut splitter,
                &tx,
                &mut on_activity,
            )
            .unwrap();
        }

        assert!(used_web_search);
        assert_eq!(activity_count, 1);
        assert_eq!(raw_text, "北京今天晴转多云。");
        assert_eq!(rx.try_recv().ok().as_deref(), Some("北京今天晴转多云。"));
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

        // 1. Plain text greeting (combined web_search + reminder tools enabled).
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
                println!("[1/6 text] reply={}", out1.spoken_reply);
                if out1.spoken_reply.is_empty() {
                    failures.push("1. empty text reply".to_string());
                }
            }
            Err(err) => failures.push(format!("1. text greeting failed: {err}")),
        }

        // 2. Multi-turn context verification via Responses API input array.
        let mut ctx = ConversationContext::new(60, 4);
        ctx.push(
            "Tester".to_string(),
            "记住我叫阿星，我喜欢打羽毛球".to_string(),
            "好呀阿星，我记住了。".to_string(),
        );
        let history = ctx.build_messages();
        let (tx2, mut rx2) = mpsc::unbounded_channel();
        match llm
            .run_turn(
                TurnInput::Text("我刚才说我叫什么？".to_string()),
                meta.clone(),
                history,
                tx2,
                || {},
            )
            .await
        {
            Ok(out2) => {
                while rx2.recv().await.is_some() {}
                println!("[2/6 context] reply={}", out2.spoken_reply);
                if !out2.spoken_reply.contains("阿星") {
                    failures.push(format!(
                        "2. multi-turn context forgot name: {}",
                        out2.spoken_reply
                    ));
                }
            }
            Err(err) => failures.push(format!("2. multi-turn context failed: {err}")),
        }

        // 3. Built-in web_search in the same request + chime callback.
        let (tx3, mut rx3) = mpsc::unbounded_channel();
        let called_search_chime = Arc::new(AtomicBool::new(false));
        let called_clone = Arc::clone(&called_search_chime);
        match llm
            .run_turn(
                TurnInput::Text("今天北京天气怎么样？一句话回答".to_string()),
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
                    "[3/6 search] tools={:?} chime={} reply={}",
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
                if out3.spoken_reply.is_empty() {
                    failures.push("3. empty search reply".to_string());
                }
            }
            Err(err) => failures.push(format!("3. native web_search turn failed: {err}")),
        }

        // 4. Reminder function call round-trip.
        let (tx4, mut rx4) = mpsc::unbounded_channel();
        match llm
            .run_turn(
                TurnInput::Text("请帮我设置一个5分钟后的喝水提醒".to_string()),
                meta.clone(),
                Vec::new(),
                tx4,
                || {},
            )
            .await
        {
            Ok(out4) => {
                while rx4.recv().await.is_some() {}
                println!(
                    "[4/6 reminder] tools={:?} reply={}",
                    out4.tools_used, out4.spoken_reply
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
            }
            Err(err) => failures.push(format!("4. reminder turn failed: {err}")),
        }

        // 5. Native audio WAV Data URI input via Responses API.
        let pcm_16k: Vec<i16> = (0..8000)
            .map(|i| if i % 40 < 20 { 400 } else { -400 })
            .collect();
        let wav_uri = pcm16_to_wav_data_uri(&pcm_16k, 16_000);
        let (tx5, mut rx5) = mpsc::unbounded_channel();
        match llm
            .run_turn(
                TurnInput::AudioWavDataUri(wav_uri),
                meta,
                Vec::new(),
                tx5,
                || {},
            )
            .await
        {
            Ok(out5) => {
                while rx5.recv().await.is_some() {}
                println!("[5/6 audio] reply={}", out5.spoken_reply);
                if out5.spoken_reply.is_empty() {
                    failures.push("5. empty audio reply".to_string());
                }
            }
            Err(err) => failures.push(format!("5. audio WAV Data URI turn failed: {err}")),
        }

        // 6. CosyVoice WebSocket streaming TTS.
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
                    "[6/6 tts] sample_rate={} samples={}",
                    tts.sample_rate(),
                    samples
                );
                if samples == 0 {
                    failures.push("6. expected > 0 CosyVoice PCM samples".to_string());
                }
            }
            Err(err) => failures.push(format!("6. CosyVoice TTS synthesize_text failed: {err}")),
        }

        assert!(
            failures.is_empty(),
            "live E2E failures:\n{}",
            failures.join("\n")
        );
    }
}
