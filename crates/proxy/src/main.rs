use clap::Parser;
use llmproxy_core::config::{BackendConfig, BackendKind, Config, ServerConfig};
use llmproxy_core::server::{AppState, build_router};
use std::path::PathBuf;
use std::sync::Arc;

/// llmproxy: Proxy OpenAI-format LLM API requests to multiple backends.
#[derive(Parser, Debug)]
#[command(version, about)]
struct Cli {
    /// Path to configuration file.
    #[arg(short, long)]
    config: Option<PathBuf>,

    /// Override listen address (takes precedence over config file).
    #[arg(short, long)]
    listen: Option<String>,

    /// Backend kind for single-backend mode (skips config file).
    /// Valid values: openai, openresponses, gcp-vertex
    #[arg(long, env = "LLMPROXY_BACKEND")]
    backend: Option<String>,

    /// GCP project ID (for gcp-vertex backend).
    #[arg(long, env = "GOOGLE_CLOUD_PROJECT")]
    project: Option<String>,

    /// GCP region (for gcp-vertex backend).
    #[arg(long, env = "VERTEX_LOCATION")]
    location: Option<String>,

    /// Base URL for the backend API (for openai/openresponses backends).
    #[arg(long, env = "LLMPROXY_BASE_URL")]
    base_url: Option<String>,

    /// Name of env var containing the API key (for openai/openresponses).
    #[arg(long)]
    api_key_env: Option<String>,
}

/// Build a Config from CLI/env args when --backend is specified.
fn synthesize_config(cli: &Cli) -> anyhow::Result<Config> {
    let kind: BackendKind = cli
        .backend
        .as_deref()
        .expect("caller verified --backend is set")
        .parse()
        .map_err(|e: String| anyhow::anyhow!("{e}"))?;
    let name = kind.to_string();
    Ok(Config {
        server: ServerConfig {
            listen: cli
                .listen
                .clone()
                .unwrap_or_else(|| "0.0.0.0:8080".to_string()),
        },
        backends: vec![BackendConfig {
            name,
            kind,
            models: vec!["*".to_string()],
            project: cli.project.clone(),
            location: cli.location.clone(),
            base_url: cli.base_url.clone(),
            api_key_env: cli.api_key_env.clone(),
            service_account_key: None,
        }],
    })
}

/// Resolve the config using the priority order:
/// 1. Explicit --config flag
/// 2. --backend / LLMPROXY_BACKEND (synthesize from CLI/env)
/// 3. llmproxy.toml in current directory (convenience fallback)
/// 4. Error with help message
async fn resolve_config(cli: &Cli) -> anyhow::Result<Config> {
    // 1. Explicit --config flag: load that file, error if missing.
    if let Some(path) = &cli.config {
        tracing::info!(path = %path.display(), "loading config from file (--config)");
        return Config::from_file(path)
            .await
            .map_err(|e| anyhow::anyhow!("Failed to load config from {}: {e}", path.display()));
    }

    // 2. --backend or LLMPROXY_BACKEND: synthesize config from CLI/env.
    if cli.backend.is_some() {
        tracing::info!("using single-backend config from CLI/environment");
        return synthesize_config(cli);
    }

    // 3. Try llmproxy.toml in the current directory.
    let default_path = PathBuf::from("llmproxy.toml");
    if default_path.exists() {
        tracing::info!("loading config from llmproxy.toml (default fallback)");
        return Config::from_file(&default_path)
            .await
            .map_err(|e| anyhow::anyhow!("Failed to load config from llmproxy.toml: {e}"));
    }

    // 4. Nothing worked.
    anyhow::bail!(
        "No configuration found. Options:\n  \
         --config <path>           Load a TOML config file\n  \
         --backend <kind>          Single-backend mode (openai, openresponses, gcp-vertex)\n  \
         LLMPROXY_BACKEND=<kind>   Same, via environment variable\n  \
         llmproxy.toml             Place a config file in the current directory"
    );
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Initialize tracing from RUST_LOG env var, defaulting to info.
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    let cli = Cli::parse();

    let config = resolve_config(&cli).await?;

    let listen_addr = cli
        .listen
        .as_deref()
        .unwrap_or(&config.server.listen)
        .to_string();

    let mut state = AppState::from_config(config).await?;

    if let Ok(key) = std::env::var("LLMPROXY_API_KEY") {
        if key.is_empty() {
            anyhow::bail!("LLMPROXY_API_KEY is set but empty");
        }
        state.api_key = Some(key);
    }

    let auth_enabled = state.api_key.is_some();
    let n_backends = state.backends.len();
    let state = Arc::new(state);

    tracing::info!(
        listen = %listen_addr,
        backends = n_backends,
        auth = auth_enabled,
        "starting llmproxy",
    );

    for backend in state.backends.values() {
        let meta = backend.metadata();
        tracing::info!(name = %meta.name, kind = %meta.kind, "backend ready");
    }

    let app = build_router(state);

    let listener = tokio::net::TcpListener::bind(&listen_addr)
        .await
        .map_err(|e| anyhow::anyhow!("Failed to bind to {listen_addr}: {e}"))?;

    tracing::info!("listening on {listen_addr}");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    Ok(())
}

/// Wait for SIGTERM or ctrl-C, whichever comes first.
async fn shutdown_signal() {
    let ctrl_c = tokio::signal::ctrl_c();
    let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .expect("failed to install SIGTERM handler");
    tokio::select! {
        _ = ctrl_c => tracing::info!("received SIGINT, shutting down"),
        _ = sigterm.recv() => tracing::info!("received SIGTERM, shutting down"),
    }
}
