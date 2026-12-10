//! Atomic local JSON persistence helpers for standalone deployments.

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::de::DeserializeOwned;
use serde::Serialize;
use tokio::fs;

/// Reads and deserializes a JSON file, returning `None` when the file does not exist.
pub async fn read_json_file<T: DeserializeOwned>(path: &Path) -> Result<Option<T>> {
    match fs::read(path).await {
        Ok(bytes) => {
            if bytes.iter().all(|b| b.is_ascii_whitespace()) {
                return Ok(None);
            }
            let parsed = serde_json::from_slice(&bytes)
                .with_context(|| format!("failed to parse JSON store file {}", path.display()))?;
            Ok(Some(parsed))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err).with_context(|| format!("failed to read {}", path.display())),
    }
}

/// Serializes `value` as pretty JSON and atomically replaces `path`.
pub async fn write_json_atomic<T: Serialize + ?Sized>(path: &Path, value: &T) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)
        .await
        .with_context(|| format!("failed to create store directory {}", parent.display()))?;

    let payload =
        serde_json::to_vec_pretty(value).context("failed to serialize JSON store payload")?;

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("store.json");
    let tmp_path = parent.join(format!(".{file_name}.{}.{nanos}.tmp", std::process::id()));

    fs::write(&tmp_path, &payload)
        .await
        .with_context(|| format!("failed to write temp store file {}", tmp_path.display()))?;

    if let Err(err) = fs::rename(&tmp_path, path).await {
        let _ = fs::remove_file(&tmp_path).await;
        return Err(err).with_context(|| {
            format!(
                "failed to replace store file {} from {}",
                path.display(),
                tmp_path.display()
            )
        });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::{Deserialize, Serialize};

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    struct SamplePayload {
        name: String,
        count: u32,
    }

    fn fresh_test_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "ts_voice_storage_{tag}_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create test dir");
        dir
    }

    #[tokio::test]
    async fn read_missing_file_returns_none() {
        let dir = fresh_test_dir("missing");
        let path = dir.join("missing.json");
        let loaded: Option<SamplePayload> = read_json_file(&path).await.expect("read missing");
        assert_eq!(loaded, None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn write_json_atomic_roundtrip_and_overwrite() {
        let dir = fresh_test_dir("roundtrip");
        let path = dir.join("nested").join("sample.json");

        let first = SamplePayload {
            name: "alpha".to_string(),
            count: 1,
        };
        write_json_atomic(&path, &first).await.expect("write first");
        let loaded_first: Option<SamplePayload> = read_json_file(&path).await.expect("read first");
        assert_eq!(loaded_first, Some(first));

        let second = SamplePayload {
            name: "beta".to_string(),
            count: 2,
        };
        write_json_atomic(&path, &second)
            .await
            .expect("write second");
        let loaded_second: Option<SamplePayload> =
            read_json_file(&path).await.expect("read second");
        assert_eq!(loaded_second, Some(second));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
