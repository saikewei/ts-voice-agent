use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// Write or refresh the local health heartbeat file while connected to TS3.
pub fn mark_connected(path: &Path) -> Result<()> {
    mark_connected_at(path, unix_now_secs())
}

fn mark_connected_at(path: &Path, now_secs: u64) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create health directory {}", parent.display())
            })?;
        }
    }

    let tmp_path = path.with_extension("tmp");
    let payload = format!("connected {now_secs}\n");
    fs::write(&tmp_path, payload.as_bytes())
        .with_context(|| format!("failed to write health file {}", tmp_path.display()))?;
    fs::rename(&tmp_path, path).with_context(|| {
        format!(
            "failed to rename {} to {}",
            tmp_path.display(),
            path.display()
        )
    })?;
    Ok(())
}

/// Remove the health heartbeat file on disconnect or shutdown.
pub fn mark_disconnected(path: &Path) {
    if let Err(err) = fs::remove_file(path) {
        if err.kind() != std::io::ErrorKind::NotFound {
            tracing::warn!(error = %err, path = %path.display(), "failed to remove health file");
        }
    }
}

/// Verify that the health heartbeat file exists and is fresher than `max_age_secs`.
pub fn check(path: &Path, max_age_secs: u64) -> Result<()> {
    check_at(path, max_age_secs, unix_now_secs())
}

fn check_at(path: &Path, max_age_secs: u64, now_secs: u64) -> Result<()> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("healthcheck failed reading {}", path.display()))?;
    let trimmed = raw.trim();
    let Some(ts_str) = trimmed.strip_prefix("connected ") else {
        bail!("invalid healthcheck status in {}", path.display());
    };
    let ts: u64 = ts_str
        .parse()
        .with_context(|| format!("invalid timestamp in {}", path.display()))?;
    let age = now_secs.saturating_sub(ts);
    if age > max_age_secs {
        bail!("healthcheck stale: age={age}s exceeds max_age={max_age_secs}s");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_health_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "ts_voice_agent_health_test_{}_{name}",
            std::process::id()
        ))
    }

    #[test]
    fn lifecycle_and_staleness_checks() {
        let path = temp_health_path("lifecycle");
        mark_disconnected(&path);

        assert!(check_at(&path, 30, 1000).is_err());

        mark_connected_at(&path, 1000).unwrap();
        assert!(check_at(&path, 30, 1020).is_ok());
        assert!(check_at(&path, 30, 1031).is_err());

        mark_disconnected(&path);
        assert!(check_at(&path, 30, 1020).is_err());
    }
}
