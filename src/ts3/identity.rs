use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use tsclientlib::Identity;

/// Load a persistent TS3 identity from `path`, or create and save a new one.
pub fn load_or_create(path: &Path, min_security_level: u8) -> Result<Identity> {
    let mut identity = if path.exists() {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read TS3 identity file {}", path.display()))?;
        let trimmed = raw.trim();
        match serde_json::from_str::<Identity>(trimmed) {
            Ok(id) => id,
            Err(_) => Identity::new_from_str(trimmed).with_context(|| {
                format!(
                    "failed to parse TS3 identity file {} as JSON or TS key string",
                    path.display()
                )
            })?,
        }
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
}
