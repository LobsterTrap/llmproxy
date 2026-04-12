//! HTTP server setup and shared application state.

pub(crate) mod routes;

use crate::backend::Backend;
use crate::backend::openai::OpenAiBackend;
use crate::backend::openresponses::OpenResponsesBackend;
use crate::backend::vertex::VertexBackend;
use crate::config::{BackendKind, Config};
use crate::error::Error;
use std::collections::HashMap;
use std::sync::Arc;

/// Shared application state available to all route handlers.
pub struct AppState {
    /// Configuration (for model routing).
    pub config: Config,
    /// Instantiated backends, keyed by backend name.
    pub backends: HashMap<String, Arc<dyn Backend>>,
    /// If set, inbound requests must present this as a Bearer token.
    pub api_key: Option<String>,
}

impl AppState {
    /// Build application state from config, instantiating all backends.
    pub async fn from_config(config: Config) -> Result<Self, Error> {
        let mut backends: HashMap<String, Arc<dyn Backend>> = HashMap::new();

        for backend_config in &config.backends {
            let backend: Arc<dyn Backend> = match backend_config.kind {
                BackendKind::Openai => Arc::new(OpenAiBackend::new(
                    backend_config.name.clone(),
                    backend_config.api_key_env.as_deref(),
                    backend_config.base_url.as_deref(),
                )?),
                BackendKind::Openresponses => {
                    let base_url = backend_config.base_url.as_deref().ok_or_else(|| {
                        Error::Configuration(format!(
                            "Backend '{}': openresponses requires base_url",
                            backend_config.name
                        ))
                    })?;
                    Arc::new(OpenResponsesBackend::new(
                        backend_config.name.clone(),
                        base_url,
                        backend_config.api_key_env.as_deref(),
                    )?)
                }
                BackendKind::GcpVertex => {
                    let project = backend_config
                        .project
                        .as_deref()
                        .ok_or_else(|| {
                            Error::Configuration(format!(
                                "Backend '{}': gcp-vertex requires project",
                                backend_config.name
                            ))
                        })?
                        .to_string();
                    let location = backend_config
                        .location
                        .as_deref()
                        .ok_or_else(|| {
                            Error::Configuration(format!(
                                "Backend '{}': gcp-vertex requires location",
                                backend_config.name
                            ))
                        })?
                        .to_string();
                    Arc::new(
                        VertexBackend::new(
                            backend_config.name.clone(),
                            project,
                            location,
                            backend_config.service_account_key.as_deref(),
                        )
                        .await?,
                    )
                }
            };

            backends.insert(backend_config.name.clone(), backend);
        }

        Ok(Self {
            config,
            backends,
            api_key: None,
        })
    }

    /// Resolve a model name to its backend.
    pub fn resolve_backend(&self, model: &str) -> Result<Arc<dyn Backend>, Error> {
        let backend_config = self.config.route_model(model)?;
        self.backends
            .get(&backend_config.name)
            .cloned()
            .ok_or_else(|| {
                Error::Configuration(format!(
                    "Backend '{}' not found (this is a bug)",
                    backend_config.name
                ))
            })
    }
}

/// Build the axum router with all routes.
///
/// If `AppState::api_key` is set, the `/v1/*` routes require a
/// matching `Authorization: Bearer <key>` header. `/healthz` is
/// always unauthenticated.
pub fn build_router(state: Arc<AppState>) -> axum::Router {
    use axum::routing::{get, post};

    let api_routes = axum::Router::new()
        .route("/v1/responses", post(routes::handle_responses))
        .route(
            "/v1/chat/completions",
            post(routes::handle_chat_completions),
        )
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            routes::require_api_key,
        ));

    axum::Router::new()
        .merge(api_routes)
        .route("/healthz", get(routes::handle_health))
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_router_compiles() {
        // Verify the router can be constructed with a minimal state.
        // We can't fully test without real backends, but we can verify
        // the route setup doesn't panic.
        let state = Arc::new(AppState {
            config: Config::parse(
                r#"
                [[backends]]
                name = "test"
                kind = "openresponses"
                base_url = "http://localhost:1234"
                models = ["*"]
            "#,
            )
            .unwrap(),
            backends: {
                let mut m = HashMap::new();
                m.insert(
                    "test".to_string(),
                    Arc::new(
                        OpenResponsesBackend::new(
                            "test".to_string(),
                            "http://localhost:1234",
                            None,
                        )
                        .unwrap(),
                    ) as Arc<dyn Backend>,
                );
                m
            },
            api_key: None,
        });

        let _router = build_router(state);
    }
}
