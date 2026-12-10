use tsclientlib::{ClientId, MessageTarget};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatCommand {
    Clone {
        target: Option<String>,
        alias: Option<String>,
    },
    ListVoices,
    UseVoice {
        target: Option<String>,
    },
    Say {
        voice: Option<String>,
        text: String,
    },
    SayAs {
        voice: Option<String>,
        text: Option<String>,
    },
    DeleteVoice {
        target: Option<String>,
    },
    SetNickname {
        nickname: Option<String>,
    },
    SetVolume {
        arg: Option<String>,
    },
    Theater {
        prompt: Option<String>,
    },
    PlaySong {
        query: Option<String>,
        enqueue: bool,
    },
    MusicControl {
        action: Option<String>,
    },
    BiliUp {
        subcommand: Option<String>,
        target: Option<String>,
    },
    StopPlayback,
    ClearContext,
    Help,
    Unknown(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatReplyTarget {
    Channel,
    Private(ClientId),
}

impl ChatReplyTarget {
    pub fn from_message_target(target: MessageTarget, invoker_id: ClientId) -> Option<Self> {
        match target {
            MessageTarget::Channel => Some(Self::Channel),
            MessageTarget::Client(_) => Some(Self::Private(invoker_id)),
            MessageTarget::Server | MessageTarget::Poke(_) => None,
        }
    }
}

/// Parse TS3 chat messages prefixed with `#` (ignoring markdown double-hash headers `##...`).
pub fn parse_chat_command(raw: &str) -> Option<ChatCommand> {
    let trimmed = raw.trim();
    let rest = trimmed.strip_prefix('#')?;
    if rest.starts_with('#') {
        return None;
    }

    let rest = rest.trim_start();
    if rest.is_empty() {
        return None;
    }

    let (cmd_raw, tail) = split_first_token(rest);
    if cmd_raw.is_empty() {
        return None;
    }
    let cmd_lower = cmd_raw.to_ascii_lowercase();

    match cmd_lower.as_str() {
        "clone" | "复刻" | "克隆" => {
            let args = split_args(tail);
            let target = args.first().cloned();
            let alias = args.get(1).cloned();
            Some(ChatCommand::Clone { target, alias })
        }
        "voices" | "voice" | "音色" | "声音" => Some(ChatCommand::ListVoices),
        "use" | "switch" | "切换" => {
            let args = split_args(tail);
            Some(ChatCommand::UseVoice {
                target: args.into_iter().next(),
            })
        }
        "say" | "说话" => {
            let text_trimmed = tail.trim();
            if text_trimmed.is_empty() {
                return Some(ChatCommand::Say {
                    voice: None,
                    text: String::new(),
                });
            }
            if let Some(after_at) = text_trimmed.strip_prefix('@') {
                let (voice_tok, msg_tail) = split_first_token(after_at);
                let msg = msg_tail.trim();
                if !voice_tok.is_empty() && !msg.is_empty() {
                    return Some(ChatCommand::Say {
                        voice: Some(voice_tok.to_string()),
                        text: msg.to_string(),
                    });
                }
            }
            Some(ChatCommand::Say {
                voice: None,
                text: text_trimmed.to_string(),
            })
        }
        "sayas" | "用说" => {
            let (voice_raw, msg_tail) = split_first_quoted_or_token(tail.trim());
            let voice = if voice_raw.is_empty() {
                None
            } else {
                Some(voice_raw)
            };
            let msg = msg_tail.trim();
            let text = if msg.is_empty() {
                None
            } else {
                Some(msg.to_string())
            };
            Some(ChatCommand::SayAs { voice, text })
        }
        "delvoice" | "deletevoice" | "删除音色" => {
            let args = split_args(tail);
            Some(ChatCommand::DeleteVoice {
                target: args.into_iter().next(),
            })
        }
        "nick" | "nickname" | "rename" | "改名" | "昵称" => {
            let clean = unwrap_matching_quotes(tail.trim());
            let nickname = if clean.is_empty() {
                None
            } else {
                Some(clean.to_string())
            };
            Some(ChatCommand::SetNickname { nickname })
        }
        "vol" | "volume" | "音量" => {
            let clean = tail.trim();
            let arg = if clean.is_empty() {
                None
            } else {
                Some(clean.to_string())
            };
            Some(ChatCommand::SetVolume { arg })
        }
        "theater" | "skit" | "crosstalk" | "剧场" | "小剧场" | "相声" | "演" => {
            let clean = tail.trim();
            let prompt = if clean.is_empty() {
                None
            } else {
                Some(clean.to_string())
            };
            Some(ChatCommand::Theater { prompt })
        }
        "song" | "music" | "点歌" => {
            let clean = tail.trim();
            let query = if clean.is_empty() {
                None
            } else {
                Some(clean.to_string())
            };
            Some(ChatCommand::PlaySong {
                query,
                enqueue: false,
            })
        }
        "addsong" | "加歌" | "加入队列" => {
            let clean = tail.trim();
            let query = if clean.is_empty() {
                None
            } else {
                Some(clean.to_string())
            };
            Some(ChatCommand::PlaySong {
                query,
                enqueue: true,
            })
        }
        "mctrl" | "音响" => {
            let clean = tail.trim();
            let action = if clean.is_empty() {
                None
            } else {
                Some(clean.to_string())
            };
            Some(ChatCommand::MusicControl { action })
        }
        "切歌" | "下一首" => Some(ChatCommand::MusicControl {
            action: Some("next".to_string()),
        }),
        "上一首" => Some(ChatCommand::MusicControl {
            action: Some("previous".to_string()),
        }),
        "暂停音乐" => Some(ChatCommand::MusicControl {
            action: Some("pause".to_string()),
        }),
        "继续播放" => Some(ChatCommand::MusicControl {
            action: Some("resume".to_string()),
        }),
        "停止音乐" => Some(ChatCommand::MusicControl {
            action: Some("stop".to_string()),
        }),
        "biliup" | "mvup" => {
            let args = split_args(tail);
            let subcommand = args.first().cloned();
            let target = if args.len() > 1 {
                Some(args[1..].join(" "))
            } else {
                None
            };
            Some(ChatCommand::BiliUp { subcommand, target })
        }
        "stop" | "闭嘴" | "停止" => Some(ChatCommand::StopPlayback),
        "clear" | "清空" | "重置" => Some(ChatCommand::ClearContext),
        "help" | "帮助" | "指令" => Some(ChatCommand::Help),
        _ => {
            // Only emit Unknown for short ASCII alphabetic `#` commands to avoid noise.
            if cmd_raw.chars().all(|c| c.is_ascii_alphabetic()) && cmd_raw.len() <= 16 {
                Some(ChatCommand::Unknown(cmd_raw.to_string()))
            } else {
                None
            }
        }
    }
}

pub fn help_text() -> &'static str {
    "🤖 语音助手聊天指令：\n\
     • #clone [成员昵称] [音色别名]  — 复刻自己或指定成员最近说的话（至少 3 秒，示例：#clone 或 #clone 张三 老张）\n\
     • #voices  — 查看已保存的音色和当前缓存语音\n\
     • #use <音色名|default>  — 切换默认回复音色（#use default 恢复小爱同学原声）\n\
     • #say <文本>  — 用当前音色朗读文本（支持 #say @音色名 文本 或穿插 <voice:音色名> 多人对话脚本）\n\
     • #sayas <音色名> <文本>  — 用指定音色朗读一句\n\
     • #theater [主题或角色]  — 让 AI 自由切换已有音色表演对口相声 / 频道小剧场\n\
     • #delvoice <音色名>  — 删除已复刻的音色\n\
     • #nick <新昵称|reset>  — 临时修改机器人 TS 昵称（3~30 字符，重启恢复默认）\n\
     • #vol [0~100|+10|-10|mute|reset]  — 查看或实时调整机器人播报音量（默认 50，实时生效）\n\
     • #song <歌名/歌手>  — 在 B 站搜索最佳 MV 并立即播放 (!b v <BV号>)（用 #addsong / #加歌 改为加入播放队列 !b add）\n\
     • #mctrl <pause|play|next|prev|stop|clear>  — 控制频道音响（也可用 #暂停音乐 / #继续播放 / #切歌 / #上一首 / #停止音乐）\n\
     • #biliup [list|add <UP主>|del <UP主>]  — 管理优先推荐的 MV UP 主列表\n\
     • #stop  — 立即打断当前说话\n\
     • #clear — 清空对话上下文"
}

/// Parse a `#vol` argument into a target `0..=100` volume using `current` and `default_volume`.
pub fn parse_volume_arg(raw: &str, current: u8, default_volume: u8) -> Result<u8, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("音量参数不能为空".to_string());
    }

    match trimmed.to_ascii_lowercase().as_str() {
        "reset" | "default" | "默认" => return Ok(default_volume.min(100)),
        "mute" | "静音" => return Ok(0),
        "up" | "+" | "大点" | "调大" | "加大" => {
            return Ok(current.saturating_add(10).min(100));
        }
        "down" | "-" | "小点" | "调小" | "减小" => {
            return Ok(current.saturating_sub(10));
        }
        _ => {}
    }

    let num_str = trimmed.strip_suffix('%').unwrap_or(trimmed).trim();
    if num_str.starts_with('+') || num_str.starts_with('-') {
        if let Ok(delta) = num_str.parse::<i32>() {
            return Ok((current as i32 + delta).clamp(0, 100) as u8);
        }
        return Err(format!(
            "无效的音量参数「{trimmed}」，请输入 0~100、+10/-10、up/down、mute 或 reset"
        ));
    }

    match num_str.parse::<i32>() {
        Ok(val) if (0..=100).contains(&val) => Ok(val as u8),
        Ok(_) => Err(format!("音量须为 0~100 之间的整数（当前 {current}）")),
        Err(_) => Err(format!(
            "无效的音量参数「{trimmed}」，请输入 0~100、+10/-10、up/down、mute 或 reset"
        )),
    }
}

fn unwrap_matching_quotes(input: &str) -> &str {
    if let Some(inner) = input
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| input.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
    {
        inner.trim()
    } else {
        input
    }
}

fn split_first_token(input: &str) -> (&str, &str) {
    let s = input.trim_start();
    match s.find(char::is_whitespace) {
        Some(idx) => (&s[..idx], s[idx..].trim_start()),
        None => (s, ""),
    }
}

fn split_first_quoted_or_token(input: &str) -> (String, &str) {
    let s = input.trim_start();
    if let Some(first) = s.chars().next() {
        if first == '"' || first == '\'' {
            let rest = &s[first.len_utf8()..];
            if let Some(end_idx) = rest.find(first) {
                return (
                    rest[..end_idx].to_string(),
                    rest[end_idx + first.len_utf8()..].trim_start(),
                );
            }
        }
    }
    let (tok, tail) = split_first_token(s);
    (tok.to_string(), tail)
}

fn split_args(input: &str) -> Vec<String> {
    let mut args = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;

    for ch in input.trim().chars() {
        if let Some(q) = quote {
            if ch == q {
                quote = None;
                if !cur.is_empty() {
                    args.push(std::mem::take(&mut cur));
                }
            } else {
                cur.push(ch);
            }
        } else if ch == '"' || ch == '\'' {
            quote = Some(ch);
        } else if ch.is_whitespace() {
            if !cur.is_empty() {
                args.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        args.push(cur);
    }
    args
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_voice_clone_and_control_commands() {
        assert_eq!(parse_chat_command("hello everyone"), None);
        assert_eq!(parse_chat_command("/clone"), None);
        assert_eq!(parse_chat_command("/help"), None);
        assert_eq!(parse_chat_command("!clone"), None);
        assert_eq!(parse_chat_command("!play music"), None);
        assert_eq!(parse_chat_command("！help"), None);
        assert_eq!(parse_chat_command("##header"), None);
        assert_eq!(parse_chat_command("#123"), None);

        assert_eq!(
            parse_chat_command("#clone"),
            Some(ChatCommand::Clone {
                target: None,
                alias: None
            })
        );
        assert_eq!(
            parse_chat_command("#clone 张三 老张"),
            Some(ChatCommand::Clone {
                target: Some("张三".to_string()),
                alias: Some("老张".to_string()),
            })
        );
        assert_eq!(
            parse_chat_command(r#"#clone "User One" 机器人一号"#),
            Some(ChatCommand::Clone {
                target: Some("User One".to_string()),
                alias: Some("机器人一号".to_string()),
            })
        );
        assert_eq!(parse_chat_command("#voices"), Some(ChatCommand::ListVoices));
        assert_eq!(
            parse_chat_command("#use default"),
            Some(ChatCommand::UseVoice {
                target: Some("default".to_string()),
            })
        );
        assert_eq!(
            parse_chat_command("#say 你好 世界"),
            Some(ChatCommand::Say {
                voice: None,
                text: "你好 世界".to_string(),
            })
        );
        assert_eq!(
            parse_chat_command("#say @张三 大家晚上好"),
            Some(ChatCommand::Say {
                voice: Some("张三".to_string()),
                text: "大家晚上好".to_string(),
            })
        );
        assert_eq!(
            parse_chat_command(r#"#sayas "User One" 测试一下"#),
            Some(ChatCommand::SayAs {
                voice: Some("User One".to_string()),
                text: Some("测试一下".to_string()),
            })
        );
        assert_eq!(
            parse_chat_command("#delvoice 老张"),
            Some(ChatCommand::DeleteVoice {
                target: Some("老张".to_string()),
            })
        );
        assert_eq!(
            parse_chat_command("#nick"),
            Some(ChatCommand::SetNickname { nickname: None })
        );
        assert_eq!(
            parse_chat_command("#nick 小爱 2.0"),
            Some(ChatCommand::SetNickname {
                nickname: Some("小爱 2.0".to_string()),
            })
        );
        assert_eq!(
            parse_chat_command(r#"#nick "小爱 2.0""#),
            Some(ChatCommand::SetNickname {
                nickname: Some("小爱 2.0".to_string()),
            })
        );
        assert_eq!(
            parse_chat_command("#nick reset"),
            Some(ChatCommand::SetNickname {
                nickname: Some("reset".to_string()),
            })
        );
        assert_eq!(
            parse_chat_command("#改名 新名字"),
            Some(ChatCommand::SetNickname {
                nickname: Some("新名字".to_string()),
            })
        );
        assert_eq!(
            parse_chat_command("#theater"),
            Some(ChatCommand::Theater { prompt: None })
        );
        assert_eq!(
            parse_chat_command("#相声 老王和张三吐槽连跪"),
            Some(ChatCommand::Theater {
                prompt: Some("老王和张三吐槽连跪".to_string()),
            })
        );
        assert_eq!(
            parse_chat_command("#小剧场"),
            Some(ChatCommand::Theater { prompt: None })
        );
        assert_eq!(parse_chat_command("#stop"), Some(ChatCommand::StopPlayback));
        assert_eq!(
            parse_chat_command("#clear"),
            Some(ChatCommand::ClearContext)
        );
        assert_eq!(parse_chat_command("#help"), Some(ChatCommand::Help));
        assert_eq!(
            parse_chat_command("#bogus"),
            Some(ChatCommand::Unknown("bogus".to_string()))
        );

        assert_eq!(
            parse_chat_command("#vol"),
            Some(ChatCommand::SetVolume { arg: None })
        );
        assert_eq!(
            parse_chat_command("#volume 75"),
            Some(ChatCommand::SetVolume {
                arg: Some("75".to_string())
            })
        );
        assert_eq!(
            parse_chat_command("#音量 +10"),
            Some(ChatCommand::SetVolume {
                arg: Some("+10".to_string())
            })
        );

        assert_eq!(parse_volume_arg("80", 50, 50), Ok(80));
        assert_eq!(parse_volume_arg("35%", 50, 50), Ok(35));
        assert_eq!(parse_volume_arg("+15", 90, 50), Ok(100));
        assert_eq!(parse_volume_arg("-20%", 10, 50), Ok(0));
        assert_eq!(parse_volume_arg("up", 45, 50), Ok(55));
        assert_eq!(parse_volume_arg("调小", 8, 50), Ok(0));
        assert_eq!(parse_volume_arg("mute", 50, 50), Ok(0));
        assert_eq!(parse_volume_arg("reset", 10, 50), Ok(50));
        assert!(parse_volume_arg("150", 50, 50).is_err());
        assert!(parse_volume_arg("abc", 50, 50).is_err());

        assert_eq!(
            parse_chat_command("#song 周杰伦 晴天"),
            Some(ChatCommand::PlaySong {
                query: Some("周杰伦 晴天".to_string()),
                enqueue: false,
            })
        );
        assert_eq!(
            parse_chat_command("#addsong 晴天"),
            Some(ChatCommand::PlaySong {
                query: Some("晴天".to_string()),
                enqueue: true,
            })
        );
        assert_eq!(
            parse_chat_command("#点歌"),
            Some(ChatCommand::PlaySong {
                query: None,
                enqueue: false,
            })
        );
        assert_eq!(
            parse_chat_command("#mctrl pause"),
            Some(ChatCommand::MusicControl {
                action: Some("pause".to_string())
            })
        );
        assert_eq!(
            parse_chat_command("#切歌"),
            Some(ChatCommand::MusicControl {
                action: Some("next".to_string())
            })
        );
        assert_eq!(
            parse_chat_command("#上一首"),
            Some(ChatCommand::MusicControl {
                action: Some("previous".to_string())
            })
        );
        assert_eq!(
            parse_chat_command("#biliup add 音乐私藏馆"),
            Some(ChatCommand::BiliUp {
                subcommand: Some("add".to_string()),
                target: Some("音乐私藏馆".to_string())
            })
        );
    }
}
