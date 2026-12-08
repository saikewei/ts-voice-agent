use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use tsclientlib::Identity;

/// Upper bound on hashcash security level configurable via Web Console to protect low-power CPUs.
pub const MAX_WEB_IDENTITY_SECURITY_LEVEL: u8 = 20;

const INVALID_IDENTITY_MSG: &str =
    "无法解析 TS3 身份密钥，请提供有效的 TS3 导出 .ini 内容、counterV... 密钥串或 identity.key JSON";

fn strip_matching_quotes(s: &str) -> &str {
    let trimmed = s.trim();
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
    {
        trimmed[1..trimmed.len() - 1].trim()
    } else {
        trimmed
    }
}

fn extract_ini_identity_value(raw: &str) -> Option<&str> {
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.starts_with(';')
            || trimmed.starts_with('[')
        {
            continue;
        }
        let Some((key, value)) = trimmed.split_once('=') else {
            continue;
        };
        if key.trim().eq_ignore_ascii_case("identity") {
            let unquoted = strip_matching_quotes(value);
            if !unquoted.is_empty() {
                return Some(unquoted);
            }
        }
    }
    None
}

/// Generate a fresh TS3 identity upgraded to at least `min_security_level`.
pub fn generate_identity(min_security_level: u8) -> Identity {
    let mut id = Identity::create();
    if id.level() < min_security_level {
        id.upgrade_level(min_security_level);
    }
    id
}

/// Parse a TS3 identity from JSON, TS3 .ini export, or raw TS3 key string without leaking key data in errors.
pub fn parse_identity_input(raw: &str, min_security_level: u8) -> Result<Identity> {
    let trimmed = raw.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() {
        bail!("TS3 身份密钥内容不能为空");
    }

    let mut identity = match serde_json::from_str::<Identity>(trimmed) {
        Ok(id) => id,
        Err(_) => {
            let candidate = extract_ini_identity_value(trimmed)
                .unwrap_or_else(|| strip_matching_quotes(trimmed));
            match Identity::new_from_str(candidate) {
                Ok(id) => id,
                Err(_) => bail!("{INVALID_IDENTITY_MSG}"),
            }
        }
    };

    if identity.level() < min_security_level {
        identity.upgrade_level(min_security_level);
    }

    Ok(identity)
}

/// Load a persistent TS3 identity from `path`, or create and save a new one.
pub fn load_or_create(path: &Path, min_security_level: u8) -> Result<Identity> {
    let mut identity = if path.exists() {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read TS3 identity file {}", path.display()))?;
        parse_identity_input(&raw, 0)
            .with_context(|| format!("failed to parse TS3 identity file {}", path.display()))?
    } else {
        tracing::info!(
            path = %path.display(),
            "generating new TS3 identity (this may take a moment)"
        );
        Identity::create()
    };

    let mut changed = !path.exists();
    if identity.level() < min_security_level {
        tracing::info!(
            current_level = identity.level(),
            target_level = min_security_level,
            "upgrading TS3 identity security level"
        );
        identity.upgrade_level(min_security_level);
        changed = true;
    }

    if changed {
        save(path, &identity)?;
    }

    Ok(identity)
}

/// Persist `identity` atomically with `0600` permissions on Unix.
pub fn save(path: &Path, identity: &Identity) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!(
                    "failed to create identity parent directory {}",
                    parent.display()
                )
            })?;
        }
    }

    let serialized =
        serde_json::to_string_pretty(identity).context("failed to serialize TS3 identity")?;
    let tmp_path = path.with_extension("key.tmp");
    fs::write(&tmp_path, serialized.as_bytes())
        .with_context(|| format!("failed to write temporary identity {}", tmp_path.display()))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600))
            .with_context(|| format!("failed to set 0600 permissions on {}", tmp_path.display()))?;
    }

    fs::rename(&tmp_path, path).with_context(|| {
        format!(
            "failed to rename {} to {}",
            tmp_path.display(),
            path.display()
        )
    })?;
    Ok(())
}

/// Return the public TeamSpeak UID string for logging (contains no secret key material).
pub fn uid_string(identity: &Identity) -> String {
    identity.key().to_pub().get_uid()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_save_and_reload_identity() {
        let path =
            std::env::temp_dir().join(format!("ts_voice_agent_id_test_{}.key", std::process::id()));
        let _ = fs::remove_file(&path);

        let id1 = load_or_create(&path, 8).unwrap();
        assert!(id1.level() >= 8);
        assert!(path.exists());

        let id2 = load_or_create(&path, 8).unwrap();
        assert_eq!(uid_string(&id1), uid_string(&id2));
        assert_eq!(id1.counter(), id2.counter());

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn generate_identity_meets_target_level() {
        let id8 = generate_identity(8);
        assert!(id8.level() >= 8);
        assert!(!uid_string(&id8).is_empty());

        let id10 = generate_identity(10);
        assert!(id10.level() >= 10);
        assert!(!uid_string(&id10).is_empty());
        assert_ne!(uid_string(&id8), uid_string(&id10));
    }

    #[test]
    fn parse_identity_supports_json_ts_string_and_ini() {
        const KNOWN_TS_KEY: &str = "2792354VMG8DAgeAAgEgAiEA6rtKxDn/o/Bo50rNtAE5Ph3h2RKLHQ0gbFkvm2yA79kCIQCrfzAZts/vHP+3MOetKLjNnpZXt4c6U3UB4gWLKR4H9AIgYTyJofmztcTBjq3KZcDdxu+G4RPVwE5vg8VaN2jbQao=";
        const KNOWN_UID: &str = "test/9PZ9vww/Bpf5vJxtJhpz80=";

        // JSON roundtrip
        let generated = generate_identity(8);
        let json = serde_json::to_string(&generated).unwrap();
        let parsed_json = parse_identity_input(&json, 8).unwrap();
        assert_eq!(uid_string(&generated), uid_string(&parsed_json));
        assert_eq!(generated.counter(), parsed_json.counter());

        // Raw TS3 key string (counterV<base64>)
        let parsed_raw = parse_identity_input(KNOWN_TS_KEY, 8).unwrap();
        assert_eq!(uid_string(&parsed_raw), KNOWN_UID);
        assert_eq!(parsed_raw.level(), 21);

        // Full TS3 exported .ini block with UTF-8 BOM, CRLF, id=, quoted identity=
        let ini = format!(
            "\u{feff}[Identity]\r\nid=default\r\nidentity=\"{KNOWN_TS_KEY}\"\r\nnickname=Bot\r\n"
        );
        let parsed_ini = parse_identity_input(&ini, 8).unwrap();
        assert_eq!(uid_string(&parsed_ini), KNOWN_UID);
        assert_eq!(parsed_ini.level(), 21);

        // Invalid input must fail without echoing the raw secret material
        let err = parse_identity_input("TOP_SECRET_INPUT_DO_NOT_LEAK", 8).unwrap_err();
        assert!(!err.to_string().contains("TOP_SECRET_INPUT"));
        assert!(parse_identity_input("   ", 8).is_err());
    }
}
