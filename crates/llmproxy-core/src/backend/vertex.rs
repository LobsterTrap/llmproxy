//! GCP Vertex AI backend.
//!
//! Authenticates via GCP ADC and routes requests to the Vertex AI
//! endpoints. Claude models use the Anthropic Messages API format via
//! `rawPredict` / `streamRawPredict`. Gemini models are routed through
//! Vertex AI's OpenAI-compatible Chat Completions endpoint, which
//! accepts standard Chat Completions format and avoids the need for
//! native Gemini format translation.

use super::{Backend, BackendMetadata, ResponseStream, StreamFormat};
use crate::auth::gcp::{AuthToken, GcpAuth};
use crate::error::Error;
use crate::format::vertex as fmt;
use crate::retry::{RetryConfig, retry_operation};
use crate::types::{
    ChatCompletionsRequest, Field, Input, Param, ResponsesRequest, ResponsesResponse, Role,
};
use async_trait::async_trait;
use futures::StreamExt;
use reqwest::header;
use serde::Serialize;
use serde_json::{Value, json};
use std::sync::Arc;

/// A backend request body ready for serialization.
///
/// This avoids building untyped `serde_json::Value` objects — each
/// variant holds a typed struct that implements `Serialize`.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
enum RequestBody {
    Anthropic(crate::types::anthropic::Request),
    ChatCompletions(ChatCompletionsRequest),
}

/// Provides auth tokens for Vertex AI requests.
///
/// This trait allows substituting real GCP auth with a test
/// implementation that returns a fixed token.
#[async_trait]
pub trait TokenProvider: Send + Sync + std::fmt::Debug {
    async fn get_token(&self) -> Result<AuthToken, Error>;
}

#[async_trait]
impl TokenProvider for GcpAuth {
    async fn get_token(&self) -> Result<AuthToken, Error> {
        GcpAuth::get_token(self)
            .await
            .map_err(|e| Error::Authentication(format!("GCP token error: {e}")))
    }
}

/// GCP Vertex AI backend.
pub struct VertexBackend {
    client: reqwest::Client,
    auth: Arc<dyn TokenProvider>,
    project: String,
    location: String,
    name: String,
    retry_config: RetryConfig,
    /// Override for the API base URL (for testing).
    base_url_override: Option<String>,
}

impl VertexBackend {
    /// Create a new Vertex AI backend.
    pub async fn new(
        name: String,
        project: String,
        location: String,
        service_account_key: Option<&str>,
    ) -> Result<Self, Error> {
        let auth = GcpAuth::new(service_account_key)
            .await
            .map_err(|e| Error::Authentication(format!("Failed to initialize GCP auth: {e}")))?;

        Ok(Self {
            client: reqwest::Client::new(),
            auth: Arc::new(auth),
            project,
            location,
            name,
            retry_config: RetryConfig::default().transient_only(),
            base_url_override: None,
        })
    }

    /// Create a Vertex backend with a custom token provider and optional
    /// base URL override. Intended for testing.
    #[cfg(test)]
    pub(crate) fn new_with_token_provider(
        name: String,
        project: String,
        location: String,
        auth: Arc<dyn TokenProvider>,
        base_url_override: Option<String>,
    ) -> Self {
        Self {
            client: reqwest::Client::new(),
            auth,
            project,
            location,
            name,
            retry_config: RetryConfig {
                max_retries: 0, // No retries in tests
                ..RetryConfig::default()
            }
            .transient_only(),
            base_url_override,
        }
    }

    /// Build the Vertex AI endpoint URL for a given model.
    ///
    /// The raw model string from the request is parsed to strip any
    /// provider prefix or deployment suffix before constructing the URL.
    ///
    /// - Claude models: `rawPredict` / `streamRawPredict` via `/v1/` path
    /// - Gemini models: OpenAI-compatible Chat Completions via `/v1beta1/` path
    fn endpoint_url(&self, raw_model: &str, stream: bool) -> String {
        let model = fmt::parse_model_name(raw_model);
        let host = if let Some(ref override_url) = self.base_url_override {
            override_url.clone()
        } else if self.location == "global" {
            "https://aiplatform.googleapis.com".to_string()
        } else {
            format!(
                "https://{location}-aiplatform.googleapis.com",
                location = self.location,
            )
        };

        if model.starts_with("claude") {
            let method = if stream {
                "streamRawPredict"
            } else {
                "rawPredict"
            };
            format!(
                "{host}/v1/projects/{project}/locations/{location}/publishers/anthropic/models/{model}:{method}",
                project = self.project,
                location = self.location,
            )
        } else {
            format!(
                "{host}/v1beta1/projects/{project}/locations/{location}/endpoints/openapi/chat/completions",
                project = self.project,
                location = self.location,
            )
        }
    }

    /// Whether the model is a Claude model (uses Anthropic format).
    fn is_claude(raw_model: &str) -> bool {
        fmt::parse_model_name(raw_model).starts_with("claude")
    }

    /// Build the request body for the backend, applying format
    /// translation as appropriate.
    ///
    /// - Claude models: Anthropic Messages API format
    /// - Gemini models: Chat Completions format (for the OpenAI-compat endpoint)
    fn build_body(request: &ResponsesRequest) -> Result<RequestBody, Error> {
        if Self::is_claude(&request.model) {
            let anthropic_req = crate::types::anthropic::Request::try_from(request)?;
            Ok(RequestBody::Anthropic(anthropic_req))
        } else {
            // Build a Chat Completions request for the OpenAI-compat endpoint.
            let model = fmt::parse_model_name(&request.model);

            // Convert input to a "messages" value.
            let messages: Vec<Value> = match &request.input {
                Input::Text(s) => {
                    vec![json!({Field::ROLE: Role::USER, Field::CONTENT: s})]
                }
                Input::Items(items) => items.clone(),
            };

            // Map extra fields, renaming Responses API params to Chat
            // Completions equivalents. The Vertex AI OpenAI-compat endpoint
            // silently ignores unsupported fields, so it's safe to forward
            // everything (reasoning_effort, thinking_config, etc.).
            let mut extra = serde_json::Map::new();
            for (key, value) in &request.extra {
                match key.as_str() {
                    Param::MAX_OUTPUT_TOKENS => {
                        extra.insert(Param::MAX_TOKENS.to_string(), value.clone());
                    }
                    _ => {
                        extra.insert(key.clone(), value.clone());
                    }
                }
            }

            Ok(RequestBody::ChatCompletions(ChatCompletionsRequest {
                model: format!("google/{}", model),
                messages,
                stream: request.stream,
                extra,
            }))
        }
    }

    /// Convert upstream response bytes to a typed `ResponsesResponse`.
    ///
    /// - Claude: Anthropic Messages → Responses API
    /// - Gemini: Chat Completions → Responses API
    fn convert_response(
        raw_model: &str,
        bytes: &[u8],
    ) -> Result<crate::types::ResponsesResponse, Error> {
        if Self::is_claude(raw_model) {
            let resp: crate::types::anthropic::Response = serde_json::from_slice(bytes)
                .map_err(|e| Error::RequestFailed(format!("Invalid Anthropic response: {e}")))?;
            ResponsesResponse::try_from(&resp)
        } else {
            let resp: crate::types::ChatCompletionsResponse = serde_json::from_slice(bytes)
                .map_err(|e| {
                    Error::RequestFailed(format!("Invalid Chat Completions response: {e}"))
                })?;
            Ok(ResponsesResponse::from(&resp))
        }
    }
}

#[async_trait]
impl Backend for VertexBackend {
    async fn complete(&self, request: &ResponsesRequest) -> Result<ResponsesResponse, Error> {
        let url = self.endpoint_url(&request.model, false);
        let is_claude = Self::is_claude(&request.model);
        tracing::debug!(
            %url,
            is_claude,
            model = %request.model,
            "vertex complete request",
        );
        let auth = self.auth.clone();
        let client = self.client.clone();
        let body = Self::build_body(request)?;
        let raw_model = request.model.clone();

        let config = self.retry_config.clone();
        let body_clone = body.clone();

        let bytes = retry_operation(&config, || {
            let client = client.clone();
            let url = url.clone();
            let auth = auth.clone();
            let body = body_clone.clone();
            async move {
                let token = auth.get_token().await?;

                let response = client
                    .post(&url)
                    .header(header::AUTHORIZATION, token.to_string())
                    .header(header::CONTENT_TYPE, "application/json")
                    .json(&body)
                    .send()
                    .await?;

                let status = response.status();
                if !status.is_success() {
                    let text = response.text().await.unwrap_or_default();
                    return Err(Error::from_http_status(status.as_u16(), &text));
                }

                response.bytes().await.map_err(Error::from)
            }
        })
        .await?;

        tracing::debug!(bytes = bytes.len(), "vertex response received");
        Self::convert_response(&raw_model, &bytes)
    }

    async fn complete_stream(&self, request: &ResponsesRequest) -> Result<ResponseStream, Error> {
        let url = self.endpoint_url(&request.model, true);
        tracing::debug!(%url, model = %request.model, "vertex streaming request");

        let token = self.auth.get_token().await?;

        let body = Self::build_body(request)?;

        let response = self
            .client
            .post(&url)
            .header(header::AUTHORIZATION, token.to_string())
            .header(header::CONTENT_TYPE, "application/json")
            .json(&body)
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            return Err(Error::from_http_status(status.as_u16(), &text));
        }

        let stream = response
            .bytes_stream()
            .map(|result| result.map_err(Error::from));

        Ok(Box::pin(stream))
    }

    fn metadata(&self) -> BackendMetadata {
        BackendMetadata {
            name: self.name.clone(),
            kind: "gcp-vertex".to_string(),
        }
    }

    fn stream_format(&self, model: &str) -> StreamFormat {
        if Self::is_claude(model) {
            StreamFormat::Anthropic
        } else {
            StreamFormat::ChatCompletions
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::gcp::AuthToken;
    use serde_json::json;
    use wiremock::Match;
    use wiremock::matchers::{body_partial_json, header, method};

    /// Custom wiremock matcher that checks the request path contains a substring.
    struct PathContains(String);

    impl Match for PathContains {
        fn matches(&self, request: &wiremock::Request) -> bool {
            request.url.path().contains(&self.0)
        }
    }
    use wiremock::{Mock, MockServer, ResponseTemplate};

    /// Test token provider that returns a fixed Bearer token.
    #[derive(Debug)]
    struct FixedTokenProvider(String);

    #[async_trait]
    impl TokenProvider for FixedTokenProvider {
        async fn get_token(&self) -> Result<AuthToken, Error> {
            Ok(AuthToken {
                token_type: "Bearer".to_string(),
                token_value: self.0.clone(),
            })
        }
    }

    fn test_request(model: &str) -> ResponsesRequest {
        ResponsesRequest {
            model: model.to_string(),
            input: crate::types::Input::Text("Tell me a joke".to_string()),
            stream: false,
            extra: serde_json::Map::new(),
        }
    }

    fn test_backend(mock_uri: &str) -> VertexBackend {
        VertexBackend::new_with_token_provider(
            "test-vertex".to_string(),
            "test-project".to_string(),
            "us-central1".to_string(),
            Arc::new(FixedTokenProvider("test-gcp-token".to_string())),
            Some(mock_uri.to_string()),
        )
    }

    // -- Endpoint URL tests (no network) --

    #[test]
    fn endpoint_url_gemini_non_streaming() {
        let backend = test_backend("https://fake");
        let url = backend.endpoint_url("gemini-2.5-pro", false);
        assert!(url.contains("/endpoints/openapi/chat/completions"));
        assert!(url.contains("/v1beta1/"));
        assert!(url.contains("/projects/test-project/"));
        assert!(url.contains("/locations/us-central1/"));
        // Model is NOT in the URL for the OpenAI-compat endpoint
        assert!(!url.contains("gemini-2.5-pro"));
    }

    #[test]
    fn endpoint_url_gemini_streaming() {
        let backend = test_backend("https://fake");
        let url = backend.endpoint_url("gemini-2.5-pro", true);
        // Streaming and non-streaming use the same URL
        assert!(url.contains("/endpoints/openapi/chat/completions"));
        assert!(url.contains("/v1beta1/"));
    }

    #[test]
    fn endpoint_url_claude_raw_predict() {
        let backend = test_backend("https://fake");
        let url = backend.endpoint_url("claude-sonnet-4-20250514", false);
        assert!(url.contains("/anthropic/models/claude-sonnet-4-20250514:rawPredict"));
    }

    #[test]
    fn endpoint_url_claude_streaming() {
        let backend = test_backend("https://fake");
        let url = backend.endpoint_url("claude-sonnet-4-20250514", true);
        assert!(url.contains(":streamRawPredict"));
    }

    #[test]
    fn endpoint_url_strips_model_prefix() {
        let backend = test_backend("https://fake");
        let url = backend.endpoint_url("google-vertex-anthropic/claude-opus-4-6@default", false);
        assert!(url.contains("/anthropic/models/claude-opus-4-6:rawPredict"));
        // Should NOT contain the prefix or suffix
        assert!(!url.contains("google-vertex-anthropic"));
        assert!(!url.contains("@default"));
    }

    // -- Mock server tests --

    #[tokio::test]
    async fn complete_gemini_success() {
        let mock_server = MockServer::start().await;

        // The OpenAI-compat endpoint returns Chat Completions format
        let response_body = json!({
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "model": "google/gemini-2.5-pro",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Why did the chicken cross the road?"
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 12,
                "total_tokens": 22
            }
        });

        Mock::given(method("POST"))
            .and(PathContains("endpoints/openapi/chat/completions".into()))
            .and(header("authorization", "Bearer test-gcp-token"))
            .and(header("content-type", "application/json"))
            .respond_with(ResponseTemplate::new(200).set_body_json(&response_body))
            .mount(&mock_server)
            .await;

        let backend = test_backend(&mock_server.uri());
        let resp = backend
            .complete(&test_request("gemini-2.5-pro"))
            .await
            .unwrap();

        // Response is converted to Responses API format
        assert_eq!(resp.object, "response");
        assert_eq!(resp.status, "completed");
        match &resp.output[0] {
            crate::types::ResponseOutputItem::Message { content, .. } => match &content[0] {
                crate::types::ContentBlock::OutputText { text, .. } => {
                    assert_eq!(text, "Why did the chicken cross the road?");
                }
                other => panic!("Expected OutputText, got {other:?}"),
            },
            other => panic!("Expected Message, got {other:?}"),
        }
        let usage = resp.usage.as_ref().unwrap();
        assert_eq!(usage.input_tokens, 10);
        assert_eq!(usage.output_tokens, 12);
        assert_eq!(usage.total_tokens, 22);
    }

    #[tokio::test]
    async fn complete_claude_success() {
        let mock_server = MockServer::start().await;

        // Vertex rawPredict returns Anthropic Messages format
        let anthropic_response = json!({
            "id": "msg_123",
            "type": "message",
            "content": [{"type": "text", "text": "Hello from Claude"}],
            "model": "claude-sonnet-4-20250514",
            "role": "assistant",
            "usage": {"input_tokens": 10, "output_tokens": 5}
        });

        Mock::given(method("POST"))
            .and(PathContains(
                "anthropic/models/claude-sonnet-4-20250514:rawPredict".into(),
            ))
            .and(header("authorization", "Bearer test-gcp-token"))
            // Verify the request body uses Anthropic format
            .and(body_partial_json(
                json!({"anthropic_version": "vertex-2023-10-16"}),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(&anthropic_response))
            .mount(&mock_server)
            .await;

        let backend = test_backend(&mock_server.uri());
        let resp = backend
            .complete(&test_request("claude-sonnet-4-20250514"))
            .await
            .unwrap();

        // Response should be translated to Responses API format
        assert_eq!(resp.object, "response");
        assert_eq!(resp.status, "completed");
        match &resp.output[0] {
            crate::types::ResponseOutputItem::Message { content, .. } => match &content[0] {
                crate::types::ContentBlock::OutputText { text, .. } => {
                    assert_eq!(text, "Hello from Claude");
                }
                other => panic!("Expected OutputText, got {other:?}"),
            },
            other => panic!("Expected Message, got {other:?}"),
        }
        assert_eq!(resp.usage.as_ref().unwrap().total_tokens, 15);
    }

    #[tokio::test]
    async fn complete_gemini_forwards_request_body() {
        let mock_server = MockServer::start().await;

        // Verify the request body uses Chat Completions format with google/ prefix
        Mock::given(method("POST"))
            .and(PathContains("endpoints/openapi/chat/completions".into()))
            .and(body_partial_json(json!({
                "model": "google/gemini-2.5-pro",
                "messages": [{"role": "user", "content": "Tell me a joke"}],
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-1",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            })))
            .mount(&mock_server)
            .await;

        let backend = test_backend(&mock_server.uri());
        let result = backend.complete(&test_request("gemini-2.5-pro")).await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn complete_claude_sends_anthropic_format() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(PathContains("rawPredict".into()))
            .and(body_partial_json(json!({
                "anthropic_version": "vertex-2023-10-16",
                "messages": [{"role": "user", "content": "Tell me a joke"}],
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_1", "model": "claude-opus-4-6",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&mock_server)
            .await;

        let backend = test_backend(&mock_server.uri());
        let result = backend.complete(&test_request("claude-opus-4-6")).await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn complete_handles_401() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(PathContains("chat/completions".into()))
            .respond_with(ResponseTemplate::new(401).set_body_string("Invalid credentials"))
            .mount(&mock_server)
            .await;

        let backend = test_backend(&mock_server.uri());
        let result = backend.complete(&test_request("gemini-2.5-pro")).await;

        assert!(matches!(result, Err(Error::Authentication(_))));
    }

    #[tokio::test]
    async fn complete_handles_429() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(PathContains("chat/completions".into()))
            .respond_with(ResponseTemplate::new(429).set_body_string("Rate limit exceeded"))
            .mount(&mock_server)
            .await;

        let backend = test_backend(&mock_server.uri());
        let result = backend.complete(&test_request("gemini-2.5-pro")).await;

        assert!(matches!(result, Err(Error::RateLimitExceeded { .. })));
    }

    #[tokio::test]
    async fn complete_handles_500() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(PathContains("chat/completions".into()))
            .respond_with(ResponseTemplate::new(500).set_body_string("Internal error"))
            .mount(&mock_server)
            .await;

        let backend = test_backend(&mock_server.uri());
        let result = backend.complete(&test_request("gemini-2.5-pro")).await;

        assert!(matches!(result, Err(Error::ServerError(_))));
    }

    #[tokio::test]
    async fn complete_stream_gemini_success() {
        let mock_server = MockServer::start().await;

        // The OpenAI-compat endpoint returns Chat Completions SSE format
        let sse_body = concat!(
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hello\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\" world\"},\"finish_reason\":null}]}\n\n",
            "data: [DONE]\n\n",
        );

        Mock::given(method("POST"))
            .and(PathContains("endpoints/openapi/chat/completions".into()))
            .and(header("authorization", "Bearer test-gcp-token"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse_body, "text/event-stream"))
            .mount(&mock_server)
            .await;

        let backend = test_backend(&mock_server.uri());
        let mut req = test_request("gemini-2.5-pro");
        req.stream = true;

        let stream = backend.complete_stream(&req).await.unwrap();

        // Collect all bytes from the stream — should pass through unchanged
        let chunks: Vec<_> = stream
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();

        let all_bytes: Vec<u8> = chunks.into_iter().flat_map(|b| b.to_vec()).collect();
        let body = String::from_utf8(all_bytes).unwrap();
        assert!(body.contains("Hello"));
        assert!(body.contains("[DONE]"));
    }

    #[tokio::test]
    async fn complete_stream_handles_error() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(PathContains("chat/completions".into()))
            .respond_with(ResponseTemplate::new(503).set_body_string("Service unavailable"))
            .mount(&mock_server)
            .await;

        let backend = test_backend(&mock_server.uri());
        let mut req = test_request("gemini-2.5-pro");
        req.stream = true;

        let result = backend.complete_stream(&req).await;
        assert!(matches!(result, Err(Error::ServerError(_))));
    }

    #[tokio::test]
    async fn metadata_correct() {
        let backend = test_backend("https://fake");
        let meta = backend.metadata();
        assert_eq!(meta.name, "test-vertex");
        assert_eq!(meta.kind, "gcp-vertex");
    }

    /// Extract the `ChatCompletionsRequest` from a `RequestBody`, panicking
    /// if the body is the wrong variant.
    fn unwrap_chat(body: RequestBody) -> ChatCompletionsRequest {
        match body {
            RequestBody::ChatCompletions(req) => req,
            other => panic!("expected ChatCompletions, got {other:?}"),
        }
    }

    #[test]
    fn gemini_body_has_google_prefix_model() {
        let req = test_request("gemini-2.5-pro");
        let chat = unwrap_chat(VertexBackend::build_body(&req).unwrap());
        assert_eq!(chat.model, "google/gemini-2.5-pro");
    }

    #[test]
    fn gemini_body_converts_string_input_to_messages() {
        let req = test_request("gemini-2.5-pro");
        let chat = unwrap_chat(VertexBackend::build_body(&req).unwrap());
        assert_eq!(chat.messages[0]["role"], "user");
        assert_eq!(chat.messages[0]["content"], "Tell me a joke");
    }

    #[test]
    fn gemini_body_passes_array_input_as_messages() {
        let mut req = test_request("gemini-2.5-pro");
        req.input = crate::types::Input::Items(vec![
            json!({"role": "user", "content": "Hi"}),
            json!({"role": "assistant", "content": "Hello!"}),
        ]);
        let chat = unwrap_chat(VertexBackend::build_body(&req).unwrap());
        assert_eq!(chat.messages.len(), 2);
        assert_eq!(chat.messages[0]["role"], "user");
    }

    #[test]
    fn gemini_body_maps_max_output_tokens() {
        let mut req = test_request("gemini-2.5-pro");
        req.extra
            .insert("max_output_tokens".to_string(), json!(2048));
        let chat = unwrap_chat(VertexBackend::build_body(&req).unwrap());
        assert_eq!(chat.extra["max_tokens"], 2048);
        assert!(!chat.extra.contains_key("max_output_tokens"));
    }

    #[test]
    fn gemini_body_includes_stream_flag() {
        let mut req = test_request("gemini-2.5-pro");
        req.stream = true;
        let chat = unwrap_chat(VertexBackend::build_body(&req).unwrap());
        assert!(chat.stream);
    }

    #[test]
    fn endpoint_url_claude_uses_v1_path() {
        let backend = test_backend("https://fake");
        let url = backend.endpoint_url("claude-sonnet-4-20250514", false);
        assert!(url.contains("/v1/"), "Claude URL should use /v1/ path");
        assert!(!url.contains("/v1beta1/"));
    }

    #[test]
    fn endpoint_url_gemini_uses_v1beta1_path() {
        let backend = test_backend("https://fake");
        let url = backend.endpoint_url("gemini-2.5-pro", false);
        assert!(
            url.contains("/v1beta1/"),
            "Gemini URL should use /v1beta1/ path"
        );
        assert!(!url.contains("/v1/projects"));
    }

    #[test]
    fn endpoint_url_global_location_omits_region_prefix() {
        let backend = VertexBackend::new_with_token_provider(
            "test".to_string(),
            "my-project".to_string(),
            "global".to_string(),
            Arc::new(FixedTokenProvider("tok".to_string())),
            None,
        );
        let url = backend.endpoint_url("claude-opus-4-6", false);
        assert!(
            url.starts_with("https://aiplatform.googleapis.com/"),
            "global location should use aiplatform.googleapis.com without region prefix, got: {url}"
        );
        assert!(url.contains("/locations/global/"));
    }

    #[test]
    fn endpoint_url_regional_location_has_region_prefix() {
        let backend = VertexBackend::new_with_token_provider(
            "test".to_string(),
            "my-project".to_string(),
            "us-east5".to_string(),
            Arc::new(FixedTokenProvider("tok".to_string())),
            None,
        );
        let url = backend.endpoint_url("claude-opus-4-6", false);
        assert!(
            url.starts_with("https://us-east5-aiplatform.googleapis.com/"),
            "regional location should have region prefix, got: {url}"
        );
    }
}
