//! OpenAI passthrough backend.
//!
//! Forwards requests directly to the OpenAI API. Supports both
//! Chat Completions and Responses API endpoints.

use super::{Backend, BackendMetadata, ResponseStream, StreamFormat};
use crate::error::Error;
use crate::retry::{RetryConfig, retry_operation};
use crate::types::{ResponsesRequest, ResponsesResponse};
use async_trait::async_trait;
use futures::StreamExt;
use reqwest::header;

const OPENAI_BASE_URL: &str = "https://api.openai.com";

/// OpenAI passthrough backend.
pub struct OpenAiBackend {
    client: reqwest::Client,
    base_url: String,
    api_key: String,
    name: String,
    retry_config: RetryConfig,
}

impl OpenAiBackend {
    /// Create a new OpenAI backend.
    ///
    /// `api_key_env` is the name of the environment variable containing the
    /// API key. `base_url` overrides the default OpenAI endpoint.
    pub fn new(
        name: String,
        api_key_env: Option<&str>,
        base_url: Option<&str>,
    ) -> Result<Self, Error> {
        let env_var = api_key_env.unwrap_or("OPENAI_API_KEY");
        let api_key = std::env::var(env_var).map_err(|_| {
            Error::Configuration(format!(
                "Environment variable {env_var} not set for backend '{name}'"
            ))
        })?;

        let base_url = base_url
            .unwrap_or(OPENAI_BASE_URL)
            .trim_end_matches('/')
            .to_string();

        Ok(Self {
            client: reqwest::Client::new(),
            base_url,
            api_key,
            name,
            retry_config: RetryConfig::default().transient_only(),
        })
    }

    /// Create an OpenAI backend directly from an API key and base URL.
    /// Intended for testing -- bypasses env var lookup.
    #[cfg(test)]
    pub(crate) fn new_direct(name: String, api_key: String, base_url: String) -> Self {
        Self {
            client: reqwest::Client::new(),
            base_url,
            api_key,
            name,
            retry_config: RetryConfig {
                max_retries: 0, // No retries in tests
                ..RetryConfig::default()
            }
            .transient_only(),
        }
    }

    fn build_request(&self, request: &ResponsesRequest) -> Result<reqwest::RequestBuilder, Error> {
        let url = format!("{}/v1/responses", self.base_url);

        let body = serde_json::to_value(request)
            .map_err(|e| Error::RequestFailed(format!("Failed to serialize request: {e}")))?;

        Ok(self
            .client
            .post(&url)
            .header(header::AUTHORIZATION, format!("Bearer {}", self.api_key))
            .header(header::CONTENT_TYPE, "application/json")
            .json(&body))
    }
}

#[async_trait]
impl Backend for OpenAiBackend {
    async fn complete(&self, request: &ResponsesRequest) -> Result<ResponsesResponse, Error> {
        let client = &self.client;
        let url = format!("{}/v1/responses", self.base_url);
        let api_key = self.api_key.clone();
        let body = serde_json::to_value(request)
            .map_err(|e| Error::RequestFailed(format!("Failed to serialize request: {e}")))?;

        let config = self.retry_config.clone();
        let body_clone = body.clone();

        let bytes = retry_operation(&config, || {
            let client = client.clone();
            let url = url.clone();
            let api_key = api_key.clone();
            let body = body_clone.clone();
            async move {
                let response = client
                    .post(&url)
                    .header(header::AUTHORIZATION, format!("Bearer {api_key}"))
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

        serde_json::from_slice(&bytes)
            .map_err(|e| Error::RequestFailed(format!("Invalid Responses API response: {e}")))
    }

    async fn complete_stream(&self, request: &ResponsesRequest) -> Result<ResponseStream, Error> {
        let req_builder = self.build_request(request)?;

        let response = req_builder.send().await?;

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
            kind: "openai".to_string(),
        }
    }

    fn stream_format(&self, _model: &str) -> StreamFormat {
        StreamFormat::ResponsesApi
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use wiremock::matchers::{body_partial_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn test_request(model: &str) -> ResponsesRequest {
        ResponsesRequest {
            model: model.to_string(),
            input: crate::types::Input::Text("Tell me a joke".to_string()),
            stream: false,
            extra: serde_json::Map::new(),
        }
    }

    fn test_backend(mock_uri: &str) -> OpenAiBackend {
        OpenAiBackend::new_direct(
            "test-openai".to_string(),
            "test-api-key".to_string(),
            mock_uri.to_string(),
        )
    }

    // -- Error::from_http_status unit tests (no network) --

    #[test]
    fn classify_auth_errors() {
        assert!(matches!(
            Error::from_http_status(401, "Unauthorized"),
            Error::Authentication(_)
        ));
        assert!(matches!(
            Error::from_http_status(403, "Forbidden"),
            Error::Authentication(_)
        ));
    }

    #[test]
    fn classify_rate_limit() {
        assert!(matches!(
            Error::from_http_status(429, "Too Many Requests"),
            Error::RateLimitExceeded { .. }
        ));
    }

    #[test]
    fn classify_context_length_by_code() {
        let body = r#"{"error":{"type":"invalid_request_error","code":"context_length_exceeded","message":"too long"}}"#;
        assert!(matches!(
            Error::from_http_status(400, body),
            Error::ContextLengthExceeded(_)
        ));
    }

    #[test]
    fn classify_context_length_by_type() {
        // Some providers put it in the type field instead of code.
        let body = r#"{"error":{"type":"context_length_exceeded","message":"too long"}}"#;
        assert!(matches!(
            Error::from_http_status(400, body),
            Error::ContextLengthExceeded(_)
        ));
    }

    #[test]
    fn classify_400_without_json_is_request_failed() {
        // Plain text 400 body should not match context_length.
        assert!(matches!(
            Error::from_http_status(400, "context_length exceeded"),
            Error::RequestFailed(_)
        ));
    }

    #[test]
    fn classify_server_errors() {
        assert!(matches!(
            Error::from_http_status(500, "Internal Server Error"),
            Error::ServerError(_)
        ));
        assert!(matches!(
            Error::from_http_status(503, "Service Unavailable"),
            Error::ServerError(_)
        ));
    }

    #[test]
    fn classify_generic_client_error() {
        assert!(matches!(
            Error::from_http_status(400, "Bad Request"),
            Error::RequestFailed(_)
        ));
        assert!(matches!(
            Error::from_http_status(404, "Not Found"),
            Error::RequestFailed(_)
        ));
    }

    // -- Mock server tests --

    #[tokio::test]
    async fn complete_success() {
        let mock_server = MockServer::start().await;

        let response_body = json!({
            "id": "resp_abc123",
            "object": "response",
            "model": "gpt-4o",
            "status": "completed",
            "output": [{
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": "Why did the chicken cross the road?"
                }]
            }],
            "usage": {
                "input_tokens": 10,
                "output_tokens": 15,
                "total_tokens": 25
            }
        });

        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(header("authorization", "Bearer test-api-key"))
            .and(header("content-type", "application/json"))
            .respond_with(ResponseTemplate::new(200).set_body_json(&response_body))
            .expect(1)
            .mount(&mock_server)
            .await;

        let backend = test_backend(&mock_server.uri());
        let resp = backend.complete(&test_request("gpt-4o")).await.unwrap();

        assert_eq!(resp.id, "resp_abc123");
        assert_eq!(resp.status, "completed");
        let parsed = serde_json::to_value(&resp).unwrap();
        assert_eq!(
            parsed["output"][0]["content"][0]["text"],
            "Why did the chicken cross the road?"
        );
        assert_eq!(parsed["usage"]["total_tokens"], 25);
    }

    #[tokio::test]
    async fn complete_forwards_model_in_body() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(body_partial_json(json!({"model": "gpt-4o-mini"})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"ok": true})))
            .expect(1)
            .mount(&mock_server)
            .await;

        let backend = test_backend(&mock_server.uri());
        let result = backend.complete(&test_request("gpt-4o-mini")).await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn complete_preserves_extra_fields() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(body_partial_json(json!({
                "model": "gpt-4o",
                "temperature": 0.7
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"ok": true})))
            .expect(1)
            .mount(&mock_server)
            .await;

        let backend = test_backend(&mock_server.uri());
        let mut req = test_request("gpt-4o");
        req.extra.insert("temperature".to_string(), json!(0.7));
        let result = backend.complete(&req).await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn complete_handles_401() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(401)
                    .set_body_json(json!({"error": {"message": "Invalid API key"}})),
            )
            .mount(&mock_server)
            .await;

        let backend = test_backend(&mock_server.uri());
        let result = backend.complete(&test_request("gpt-4o")).await;

        match result {
            Err(Error::Authentication(msg)) => {
                assert!(msg.contains("401"));
            }
            other => panic!("Expected Authentication error, got: {other:?}"),
        }
    }

    #[tokio::test]
    async fn complete_handles_429() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(429)
                    .set_body_string("Rate limit exceeded. Please slow down."),
            )
            .mount(&mock_server)
            .await;

        let backend = test_backend(&mock_server.uri());
        let result = backend.complete(&test_request("gpt-4o")).await;

        match result {
            Err(Error::RateLimitExceeded { details, .. }) => {
                assert!(details.contains("Rate limit"));
            }
            other => panic!("Expected RateLimitExceeded, got: {other:?}"),
        }
    }

    #[tokio::test]
    async fn complete_handles_context_length() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(400).set_body_string(
                r#"{"error":{"type":"invalid_request_error","code":"context_length_exceeded","message":"This model's maximum context length is 128000 tokens"}}"#,
            ))
            .mount(&mock_server)
            .await;

        let backend = test_backend(&mock_server.uri());
        let result = backend.complete(&test_request("gpt-4o")).await;

        assert!(matches!(result, Err(Error::ContextLengthExceeded(_))));
    }

    #[tokio::test]
    async fn complete_handles_500() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(500).set_body_string("Internal server error"))
            .mount(&mock_server)
            .await;

        let backend = test_backend(&mock_server.uri());
        let result = backend.complete(&test_request("gpt-4o")).await;

        assert!(matches!(result, Err(Error::ServerError(_))));
    }

    #[tokio::test]
    async fn complete_stream_success() {
        let mock_server = MockServer::start().await;

        let sse_body = concat!(
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"content_index\":0,\"delta\":\"Hello\"}\n\n",
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"content_index\":0,\"delta\":\" world\"}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n",
        );

        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(header("authorization", "Bearer test-api-key"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse_body, "text/event-stream"))
            .expect(1)
            .mount(&mock_server)
            .await;

        let backend = test_backend(&mock_server.uri());
        let mut req = test_request("gpt-4o");
        req.stream = true;

        let stream = backend.complete_stream(&req).await.unwrap();

        let chunks: Vec<_> = stream
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();

        let all_bytes: Vec<u8> = chunks.into_iter().flat_map(|b| b.to_vec()).collect();
        let body = String::from_utf8(all_bytes).unwrap();
        assert!(body.contains("Hello"));
        assert!(body.contains("world"));
        assert!(body.contains("response.completed"));
    }

    #[tokio::test]
    async fn complete_stream_handles_error() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(503).set_body_string("Service unavailable"))
            .mount(&mock_server)
            .await;

        let backend = test_backend(&mock_server.uri());
        let mut req = test_request("gpt-4o");
        req.stream = true;

        let result = backend.complete_stream(&req).await;
        assert!(matches!(result, Err(Error::ServerError(_))));
    }

    #[tokio::test]
    async fn metadata_correct() {
        let backend = test_backend("http://fake");
        let meta = backend.metadata();
        assert_eq!(meta.name, "test-openai");
        assert_eq!(meta.kind, "openai");
    }
}
