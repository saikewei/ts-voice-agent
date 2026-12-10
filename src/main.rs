mod audio;
mod config;
mod health;
mod llm;
mod music;
mod reminder;
mod smoke;
mod state;
mod storage;
mod ts3;
mod tts;
mod voice;
mod web;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "ts-voice-agent",
    version,
    about = "Ultra-low-memory resident TeamSpeak 3 voice AI assistant"
)]
struct Cli {
    /// Run offline self-check (libopus roundtrip, no network or model files required)
    #[arg(long)]
    smoke_test: bool,

    /// Check local TS3 connection heartbeat file for container healthcheck
    #[arg(long)]
    healthcheck: bool,

    /// Path to optional TOML config file (overrides TS_CONFIG_FILE / ./config.toml)
    #[arg(long, value_name = "PATH")]
    config: Option<PathBuf>,
}

fn init_logging() {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("ts_voice_agent=info,tsclientlib=warn,tsproto=warn"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .init();
}

#[tokio::main(worker_threads = 2)]
async fn main() -> ExitCode {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    init_logging();
    let cli = Cli::parse();

    if cli.smoke_test {
        return match smoke::run() {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                tracing::error!(error = %err, "smoke test failed");
                ExitCode::FAILURE
            }
        };
    }

    if cli.healthcheck {
        return match config::health_config_from_env()
            .and_then(|(path, max_age)| health::check(&path, max_age))
        {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                tracing::error!(error = %err, "healthcheck failed");
                ExitCode::FAILURE
            }
        };
    }

    let cfg = match config::Config::load(cli.config.as_deref()) {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::error!(error = %err, "configuration error");
            return ExitCode::FAILURE;
        }
    };

    tracing::info!(?cfg, "starting ts-voice-agent");
    match ts3::run(cfg).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            tracing::error!(error = %err, "fatal runtime error");
            ExitCode::FAILURE
        }
    }
}
