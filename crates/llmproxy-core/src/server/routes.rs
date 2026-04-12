//! HTTP route handlers for the proxy endpoints.

use crate::backend::{BackendMetadata, StreamFormat};
use crate::error::Error;
use crate::format::stream::{
    anthropic_to_chat_completions_stream, anthropic_to_responses_stream,
    chat_completions_to_responses_stream, responses_to_chat_completions_stream,
};
use crate::server::AppState;
use crate::types::{ChatCompletionsRequest, ChatCompletionsResponse, Input, ResponsesRequest};
use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use std::sync::Arc;

/// Typed error response envelope matching OpenAI's error format.
#[derive(Serialize)]
pub(crate) struct ErrorResponse {
    error: ErrorDetail,
}

/// Error details within the response envelope.
#[derive(Serialize)]
struct ErrorDetail {
    message: String,
    #[serde(rename = "type")]
    error_type: &'static str,
    code: u16,
}

/// Typed health check response.
#[derive(Serialize)]
pub(crate) struct HealthResponse {
    status: &'static str,
    backends: Vec<BackendMetadata>,
}

/// Map our error type to an HTTP response.
impl IntoResponse for Error {
    fn into_response(self) -> Response {
        let (status, message) = match &self {
            Error::Authentication(msg) => (StatusCode::UNAUTHORIZED, msg.clone()),
            Error::ContextLengthExceeded(msg) => (StatusCode::BAD_REQUEST, msg.clone()),
            Error::RateLimitExceeded { details, .. } => {
                (StatusCode::TOO_MANY_REQUESTS, details.clone())
            }
            Error::ServerError(msg) => (StatusCode::BAD_GATEWAY, msg.clone()),
            Error::NetworkError(msg) => (StatusCode::BAD_GATEWAY, msg.clone()),
            Error::RequestFailed(msg) => (StatusCode::BAD_REQUEST, msg.clone()),
            Error::Configuration(msg) => (StatusCode::INTERNAL_SERVER_ERROR, msg.clone()),
            Error::NotImplemented(msg) => (StatusCode::NOT_IMPLEMENTED, msg.clone()),
            Error::NoBackendForModel(model) => (
                StatusCode::BAD_REQUEST,
                format!("No backend configured for model: {model}"),
            ),
        };

        let body = ErrorResponse {
            error: ErrorDetail {
                message,
                error_type: self.error_type(),
                code: status.as_u16(),
            },
        };

        (status, Json(body)).into_response()
    }
}

/// Middleware that enforces Bearer token auth when `AppState::api_key` is set.
///
/// Extracts the `Authorization: Bearer <token>` header and compares it
/// against the configured key. Passes through unconditionally when no
/// key is configured.
pub(crate) async fn require_api_key(
    State(state): State<Arc<AppState>>,
    request: axum::extract::Request,
    next: Next,
) -> Result<Response, Error> {
    let Some(expected) = state.api_key.as_deref() else {
        // No key configured -- open access.
        tracing::debug!("auth disabled, allowing request");
        return Ok(next.run(request).await);
    };

    let auth_header = request
        .headers()
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok());

    tracing::debug!(
        auth_enabled = true,
        key_provided = auth_header.is_some(),
        "checking auth",
    );

    match auth_header {
        Some(value) if value.strip_prefix("Bearer ").is_some_and(|t| t == expected) => {
            Ok(next.run(request).await)
        }
        Some(_) => Err(Error::Authentication("invalid API key".to_string())),
        None => Err(Error::Authentication(
            "missing Authorization header".to_string(),
        )),
    }
}

/// `POST /v1/responses` -- Responses API endpoint.
pub(crate) async fn handle_responses(
    State(state): State<Arc<AppState>>,
    Json(request): Json<ResponsesRequest>,
) -> Result<Response, Error> {
    tracing::info!(model = %request.model, stream = request.stream, "responses request");

    let input_desc = match &request.input {
        Input::Text(_) => "string".to_string(),
        Input::Items(items) => format!("array({})", items.len()),
    };
    tracing::debug!(
        model = %request.model,
        stream = request.stream,
        input = %input_desc,
        "request summary",
    );

    let backend = state.resolve_backend(&request.model)?;
    let meta = backend.metadata();

    tracing::debug!(
        backend = %meta.name,
        kind = %meta.kind,
        "routed to backend",
    );

    if request.stream {
        let raw_stream = backend.complete_stream(&request).await?;

        // Translate the stream to Responses API SSE format if needed.
        let body = match backend.stream_format(&request.model) {
            StreamFormat::ResponsesApi => Body::from_stream(raw_stream),
            StreamFormat::Anthropic => Body::from_stream(anthropic_to_responses_stream(raw_stream)),
            StreamFormat::ChatCompletions => {
                Body::from_stream(chat_completions_to_responses_stream(raw_stream))
            }
        };

        Ok(Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "text/event-stream")
            .header("cache-control", "no-cache")
            .header("connection", "keep-alive")
            .body(body)
            .expect("valid response"))
    } else {
        let resp = backend.complete(&request).await?;
        tracing::debug!(
            output_count = resp.output.len(),
            status = %resp.status,
            "responses completed",
        );
        Ok(Json(resp).into_response())
    }
}

/// `POST /v1/chat/completions` -- Chat Completions API endpoint.
///
/// For now, this extracts the model name for routing and forwards
/// the raw JSON body to the backend. Full Chat Completions <->
/// Responses API translation will be added later.
pub(crate) async fn handle_chat_completions(
    State(state): State<Arc<AppState>>,
    Json(request): Json<ChatCompletionsRequest>,
) -> Result<Response, Error> {
    tracing::info!(model = %request.model, stream = request.stream, "chat completions request");

    tracing::debug!(
        model = %request.model,
        stream = request.stream,
        message_count = request.messages.len(),
        "chat completions request summary",
    );

    let backend = state.resolve_backend(&request.model)?;
    let meta = backend.metadata();

    tracing::debug!(
        backend = %meta.name,
        kind = %meta.kind,
        "routed to backend",
    );

    // Convert Chat Completions messages into our internal request format.
    let proxy_request = ResponsesRequest {
        model: request.model.clone(),
        input: Input::Items(request.messages),
        stream: request.stream,
        extra: request.extra,
    };

    if proxy_request.stream {
        let raw_stream = backend.complete_stream(&proxy_request).await?;

        // Translate the stream to Chat Completions SSE format if needed.
        let body = match backend.stream_format(&request.model) {
            StreamFormat::ChatCompletions => Body::from_stream(raw_stream),
            StreamFormat::Anthropic => {
                Body::from_stream(anthropic_to_chat_completions_stream(raw_stream))
            }
            StreamFormat::ResponsesApi => {
                Body::from_stream(responses_to_chat_completions_stream(raw_stream))
            }
        };

        Ok(Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "text/event-stream")
            .header("cache-control", "no-cache")
            .header("connection", "keep-alive")
            .body(body)
            .expect("valid response"))
    } else {
        let resp = backend.complete(&proxy_request).await?;
        let chat_resp = ChatCompletionsResponse::from(&resp);
        Ok(Json(chat_resp).into_response())
    }
}

/// `GET /healthz` -- Health check endpoint.
pub(crate) async fn handle_health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let backends = state.backends.values().map(|b| b.metadata()).collect();
    Json(HealthResponse {
        status: "ok",
        backends,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Backend;
    use crate::backend::openresponses::OpenResponsesBackend;
    use crate::config::Config;
    use crate::server::build_router;
    use axum::body::Body;
    use axum::http::Request;
    use std::collections::HashMap;
    use tower::ServiceExt;

    fn test_state() -> Arc<AppState> {
        test_state_with_key(None)
    }

    fn test_state_with_key(api_key: Option<&str>) -> Arc<AppState> {
        Arc::new(AppState {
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
            api_key: api_key.map(String::from),
        })
    }

    #[tokio::test]
    async fn health_endpoint_returns_ok() {
        let app = build_router(test_state());

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/healthz")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);

        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["status"], "ok");
        assert!(json["backends"].is_array());
    }

    #[tokio::test]
    async fn responses_endpoint_requires_json() {
        let app = build_router(test_state());

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("content-type", "text/plain")
                    .body(Body::from("not json"))
                    .unwrap(),
            )
            .await
            .unwrap();

        // Should get a 4xx error for non-JSON content
        assert!(response.status().is_client_error());
    }

    #[tokio::test]
    async fn responses_endpoint_requires_model_field() {
        let app = build_router(test_state());

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"input": "hello"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        // Missing model field should fail deserialization
        assert!(response.status().is_client_error());
    }

    #[tokio::test]
    async fn chat_completions_endpoint_requires_model() {
        let app = build_router(test_state());

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"messages": []}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert!(response.status().is_client_error());
    }

    #[tokio::test]
    async fn unknown_route_returns_404() {
        let app = build_router(test_state());

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/nonexistent")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn auth_required_rejects_missing_header() {
        let app = build_router(test_state_with_key(Some("secret-key")));

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"model":"test","input":"hi"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn auth_required_rejects_wrong_key() {
        let app = build_router(test_state_with_key(Some("secret-key")));

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .header("authorization", "Bearer wrong-key")
                    .body(Body::from(
                        r#"{"model":"test","messages":[{"role":"user","content":"hi"}]}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn auth_required_accepts_correct_key() {
        let app = build_router(test_state_with_key(Some("secret-key")));

        // The request will fail at the backend (it's a mock URL), but
        // it should get past auth -- i.e. NOT return 401.
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("content-type", "application/json")
                    .header("authorization", "Bearer secret-key")
                    .body(Body::from(r#"{"model":"test","input":"hi"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_ne!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn healthz_unauthenticated_when_key_set() {
        let app = build_router(test_state_with_key(Some("secret-key")));

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/healthz")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn no_auth_when_key_unset() {
        let app = build_router(test_state_with_key(None));

        // Should not require auth -- will fail at backend, but not 401.
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"model":"test","input":"hi"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_ne!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[test]
    fn error_into_response_status_codes() {
        let cases = vec![
            (
                Error::Authentication("bad".into()),
                StatusCode::UNAUTHORIZED,
            ),
            (
                Error::NoBackendForModel("x".into()),
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::RateLimitExceeded {
                    details: "slow down".into(),
                    retry_delay: None,
                },
                StatusCode::TOO_MANY_REQUESTS,
            ),
            (Error::ServerError("500".into()), StatusCode::BAD_GATEWAY),
            (
                Error::NotImplemented("nope".into()),
                StatusCode::NOT_IMPLEMENTED,
            ),
        ];

        for (error, expected_status) in cases {
            let response = error.into_response();
            assert_eq!(
                response.status(),
                expected_status,
                "Wrong status for error variant"
            );
        }
    }
}
