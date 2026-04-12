//! TOML configuration parsing and model-to-backend routing.

use crate::error::Error;
use serde::Deserialize;
use std::path::Path;

/// Top-level proxy configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    /// Server settings.
    #[serde(default)]
    pub server: ServerConfig,

    /// Backend definitions, evaluated in order for model matching.
    #[serde(default)]
    pub backends: Vec<BackendConfig>,
}

/// Server listen configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct ServerConfig {
    /// Address to listen on.
    #[serde(default = "default_listen")]
    pub listen: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            listen: default_listen(),
        }
    }
}

fn default_listen() -> String {
    "0.0.0.0:8080".to_string()
}

/// Configuration for a single backend.
#[derive(Debug, Clone, Deserialize)]
pub struct BackendConfig {
    /// Human-readable name for this backend.
    pub name: String,

    /// Backend type.
    pub kind: BackendKind,

    /// Glob patterns for model names this backend handles.
    /// First matching backend wins.
    pub models: Vec<String>,

    // -- OpenAI / OpenResponses fields --
    /// Environment variable containing the API key.
    #[serde(default)]
    pub api_key_env: Option<String>,

    /// Base URL for the backend API.
    #[serde(default)]
    pub base_url: Option<String>,

    // -- GCP Vertex AI fields --
    /// GCP project ID.
    #[serde(default)]
    pub project: Option<String>,

    /// GCP region (e.g. "us-central1").
    #[serde(default)]
    pub location: Option<String>,

    /// Explicit path to a service account key file.
    #[serde(default)]
    pub service_account_key: Option<String>,
}

/// Supported backend types.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BackendKind {
    /// Direct OpenAI API.
    Openai,
    /// OpenResponses-compatible API.
    Openresponses,
    /// GCP Vertex AI.
    GcpVertex,
}

impl std::fmt::Display for BackendKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Keep in sync with FromStr below.
        match self {
            BackendKind::Openai => write!(f, "openai"),
            BackendKind::Openresponses => write!(f, "openresponses"),
            BackendKind::GcpVertex => write!(f, "gcp-vertex"),
        }
    }
}

impl std::str::FromStr for BackendKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "openai" => Ok(Self::Openai),
            "openresponses" => Ok(Self::Openresponses),
            "gcp-vertex" => Ok(Self::GcpVertex),
            other => Err(format!(
                "unknown backend kind: {other}. Valid: openai, openresponses, gcp-vertex"
            )),
        }
    }
}

impl Config {
    /// Load configuration from a TOML file.
    pub async fn from_file(path: &Path) -> Result<Self, Error> {
        let content = tokio::fs::read_to_string(path).await.map_err(|e| {
            Error::Configuration(format!(
                "Failed to read config file {}: {e}",
                path.display()
            ))
        })?;
        Self::parse(&content)
    }

    /// Parse configuration from a TOML string.
    pub fn parse(s: &str) -> Result<Self, Error> {
        toml::from_str(s).map_err(|e| Error::Configuration(format!("Invalid config: {e}")))
    }

    /// Find the backend config that matches the given model name.
    /// Uses glob pattern matching; first match wins.
    pub fn route_model(&self, model: &str) -> Result<&BackendConfig, Error> {
        for backend in &self.backends {
            for pattern in &backend.models {
                if glob_match::glob_match(pattern, model) {
                    tracing::debug!(
                        model,
                        pattern,
                        backend = %backend.name,
                        "model matched routing pattern",
                    );
                    return Ok(backend);
                }
            }
        }
        tracing::debug!(model, "no routing pattern matched");
        Err(Error::NoBackendForModel(model.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXAMPLE_CONFIG: &str = r#"
[server]
listen = "127.0.0.1:9090"

[[backends]]
name = "vertex"
kind = "gcp-vertex"
project = "my-project"
location = "us-central1"
models = ["gemini-*", "claude-*"]

[[backends]]
name = "openai"
kind = "openai"
api_key_env = "OPENAI_API_KEY"
models = ["gpt-*", "o1-*", "o3-*", "o4-*"]

[[backends]]
name = "responses"
kind = "openresponses"
base_url = "https://my-responses.example.com"
models = ["*"]
"#;

    #[test]
    fn parse_full_config() {
        let config = Config::parse(EXAMPLE_CONFIG).unwrap();
        assert_eq!(config.server.listen, "127.0.0.1:9090");
        assert_eq!(config.backends.len(), 3);

        assert_eq!(config.backends[0].name, "vertex");
        assert_eq!(config.backends[0].kind, BackendKind::GcpVertex);
        assert_eq!(config.backends[0].project.as_deref(), Some("my-project"));

        assert_eq!(config.backends[1].name, "openai");
        assert_eq!(config.backends[1].kind, BackendKind::Openai);
        assert_eq!(
            config.backends[1].api_key_env.as_deref(),
            Some("OPENAI_API_KEY")
        );

        assert_eq!(config.backends[2].name, "responses");
        assert_eq!(config.backends[2].kind, BackendKind::Openresponses);
    }

    #[test]
    fn route_model_gemini() {
        let config = Config::parse(EXAMPLE_CONFIG).unwrap();
        let backend = config.route_model("gemini-2.5-pro").unwrap();
        assert_eq!(backend.name, "vertex");
    }

    #[test]
    fn route_model_claude() {
        let config = Config::parse(EXAMPLE_CONFIG).unwrap();
        let backend = config.route_model("claude-sonnet-4-20250514").unwrap();
        assert_eq!(backend.name, "vertex");
    }

    #[test]
    fn route_model_gpt() {
        let config = Config::parse(EXAMPLE_CONFIG).unwrap();
        let backend = config.route_model("gpt-4o").unwrap();
        assert_eq!(backend.name, "openai");
    }

    #[test]
    fn route_model_o_series() {
        let config = Config::parse(EXAMPLE_CONFIG).unwrap();
        let backend = config.route_model("o3-mini").unwrap();
        assert_eq!(backend.name, "openai");
    }

    #[test]
    fn route_model_catch_all() {
        let config = Config::parse(EXAMPLE_CONFIG).unwrap();
        let backend = config.route_model("some-random-model").unwrap();
        assert_eq!(backend.name, "responses");
    }

    #[test]
    fn route_model_first_match_wins() {
        // "claude-*" matches vertex before the catch-all "*"
        let config = Config::parse(EXAMPLE_CONFIG).unwrap();
        let backend = config.route_model("claude-opus-4-20250514").unwrap();
        assert_eq!(backend.name, "vertex");
    }

    #[test]
    fn route_model_no_match_without_catch_all() {
        let config = Config::parse(
            r#"
            [[backends]]
            name = "openai"
            kind = "openai"
            models = ["gpt-*"]
        "#,
        )
        .unwrap();
        let result = config.route_model("llama-3");
        assert!(matches!(result, Err(Error::NoBackendForModel(_))));
    }

    #[test]
    fn default_server_config() {
        let config = Config::parse(
            r#"
            [[backends]]
            name = "test"
            kind = "openai"
            models = ["*"]
        "#,
        )
        .unwrap();
        assert_eq!(config.server.listen, "0.0.0.0:8080");
    }

    #[test]
    fn invalid_config_rejected() {
        let result = Config::parse("this is not valid toml {{{");
        assert!(matches!(result, Err(Error::Configuration(_))));
    }

    #[test]
    fn unknown_backend_kind_rejected() {
        let result = Config::parse(
            r#"
            [[backends]]
            name = "test"
            kind = "azure"
            models = ["*"]
        "#,
        );
        assert!(matches!(result, Err(Error::Configuration(_))));
    }

    #[test]
    fn backend_kind_display_fromstr_roundtrip() {
        for kind in [
            BackendKind::Openai,
            BackendKind::Openresponses,
            BackendKind::GcpVertex,
        ] {
            let s = kind.to_string();
            let parsed: BackendKind = s.parse().unwrap_or_else(|_| panic!("{s} should parse"));
            assert_eq!(parsed, kind, "roundtrip failed for {s}");
        }
    }

    #[test]
    fn backend_kind_fromstr_rejects_unknown() {
        assert!("azure".parse::<BackendKind>().is_err());
    }

    #[test]
    fn service_account_key_field() {
        let config = Config::parse(
            r#"
            [[backends]]
            name = "vertex"
            kind = "gcp-vertex"
            project = "proj"
            location = "us-east1"
            service_account_key = "/path/to/key.json"
            models = ["gemini-*"]
        "#,
        )
        .unwrap();
        assert_eq!(
            config.backends[0].service_account_key.as_deref(),
            Some("/path/to/key.json")
        );
    }
}
