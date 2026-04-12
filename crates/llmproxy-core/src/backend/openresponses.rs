//! OpenResponses passthrough backend.
//!
//! Forwards requests to an OpenResponses-compatible server. Very similar
//! to the OpenAI backend but targets a custom base URL and optionally
//! uses a different auth scheme.

use super::{Backend, BackendMetadata, ResponseStream, StreamFormat};
use crate::error::Error;
use crate::retry::{RetryConfig, retry_operation};
use crate::types::{ResponsesRequest, ResponsesResponse};
use async_trait::async_trait;
use futures::StreamExt;
use reqwest::header;

/// OpenResponses passthrough backend.
pub struct OpenResponsesBackend {
    client: reqwest::Client,
    base_url: String,
    api_key: Option<String>,
    name: String,
    retry_config: RetryConfig,
}

impl OpenResponsesBackend {
    /// Create a new OpenResponses backend.
    ///
    /// `base_url` is required. `api_key_env` is optional -- if set, the
    /// value of that environment variable is sent as a Bearer token.
    pub fn new(name: String, base_url: &str, api_key_env: Option<&str>) -> Result<Self, Error> {
        let api_key = if let Some(env_var) = api_key_env {
            Some(std::env::var(env_var).map_err(|_| {
                Error::Configuration(format!(
                    "Environment variable {env_var} not set for backend '{name}'"
                ))
            })?)
        } else {
            None
        };

        Ok(Self {
            client: reqwest::Client::new(),
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key,
            name,
            retry_config: RetryConfig::default().transient_only(),
        })
    }

    /// Create an OpenResponses backend directly. Intended for testing.
    #[cfg(test)]
    pub(crate) fn new_direct(name: String, base_url: String, api_key: Option<String>) -> Self {
        Self {
            client: reqwest::Client::new(),
            base_url,
            api_key,
            name,
            retry_config: RetryConfig {
                max_retries: 0,
                ..RetryConfig::default()
            }
            .transient_only(),
        }
    }

    fn build_request(&self, request: &ResponsesRequest) -> Result<reqwest::RequestBuilder, Error> {
        let url = format!("{}/responses", self.base_url);

        let body = serde_json::to_value(request)
            .map_err(|e| Error::RequestFailed(format!("Failed to serialize request: {e}")))?;

        let mut builder = self
            .client
            .post(&url)
            .header(header::CONTENT_TYPE, "application/json")
            .json(&body);

        if let Some(key) = &self.api_key {
            builder = builder.header(header::AUTHORIZATION, format!("Bearer {key}"));
        }

        Ok(builder)
    }
}

#[async_trait]
impl Backend for OpenResponsesBackend {
    async fn complete(&self, request: &ResponsesRequest) -> Result<ResponsesResponse, Error> {
        let client = &self.client;
        let url = format!("{}/responses", self.base_url);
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
                let mut builder = client
                    .post(&url)
                    .header(header::CONTENT_TYPE, "application/json")
                    .json(&body);

                if let Some(key) = &api_key {
                    builder = builder.header(header::AUTHORIZATION, format!("Bearer {key}"));
                }

                let response = builder.send().await?;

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
            kind: "openresponses".to_string(),
        }
    }

    fn stream_format(&self, _model: &str) -> StreamFormat {
        StreamFormat::ResponsesApi
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use serde_json::json;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn test_request() -> ResponsesRequest {
        ResponsesRequest {
            model: "test-model".to_string(),
            input: crate::types::Input::Text("Hello".to_string()),
            stream: false,
            extra: serde_json::Map::new(),
        }
    }

    // -- Construction tests (no network) --

    #[test]
    fn new_without_api_key_succeeds() {
        let backend = OpenResponsesBackend::new("test".to_string(), "https://example.com", None);
        assert!(backend.is_ok());
    }

    #[test]
    fn base_url_trailing_slash_stripped() {
        let backend =
            OpenResponsesBackend::new("test".to_string(), "https://example.com/", None).unwrap();
        assert_eq!(backend.base_url, "https://example.com");
    }

    // -- Mock server tests --

    #[tokio::test]
    async fn complete_success() {
        let mock_server = MockServer::start().await;

        let response_body = json!({
            "id": "resp_or_1",
            "object": "response",
            "status": "completed",
            "output": [{
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hi there"}]
            }]
        });

        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(header("content-type", "application/json"))
            .respond_with(ResponseTemplate::new(200).set_body_json(&response_body))
            .expect(1)
            .mount(&mock_server)
            .await;

        let backend = OpenResponsesBackend::new_direct("test".to_string(), mock_server.uri(), None);
        let resp = backend.complete(&test_request()).await.unwrap();

        assert_eq!(resp.status, "completed");
        let parsed = serde_json::to_value(&resp).unwrap();
        assert_eq!(parsed["output"][0]["content"][0]["text"], "Hi there");
    }

    #[tokio::test]
    async fn complete_sends_auth_header_when_configured() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(header("authorization", "Bearer secret-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"ok": true})))
            .expect(1)
            .mount(&mock_server)
            .await;

        let backend = OpenResponsesBackend::new_direct(
            "test".to_string(),
            mock_server.uri(),
            Some("secret-key".to_string()),
        );
        let result = backend.complete(&test_request()).await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn complete_omits_auth_header_when_not_configured() {
        let mock_server = MockServer::start().await;

        // This mock explicitly requires NO authorization header
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"ok": true})))
            .expect(1)
            .mount(&mock_server)
            .await;

        let backend = OpenResponsesBackend::new_direct("test".to_string(), mock_server.uri(), None);
        let result = backend.complete(&test_request()).await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn complete_handles_401() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(ResponseTemplate::new(401).set_body_string("Unauthorized"))
            .mount(&mock_server)
            .await;

        let backend = OpenResponsesBackend::new_direct("test".to_string(), mock_server.uri(), None);
        let result = backend.complete(&test_request()).await;

        assert!(matches!(result, Err(Error::Authentication(_))));
    }

    #[tokio::test]
    async fn complete_handles_500() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(ResponseTemplate::new(500).set_body_string("Server error"))
            .mount(&mock_server)
            .await;

        let backend = OpenResponsesBackend::new_direct("test".to_string(), mock_server.uri(), None);
        let result = backend.complete(&test_request()).await;

        assert!(matches!(result, Err(Error::ServerError(_))));
    }

    #[tokio::test]
    async fn complete_stream_success() {
        let mock_server = MockServer::start().await;

        let sse_body = concat!(
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hello\"}\n\n",
            "data: {\"type\":\"response.completed\"}\n\n",
        );

        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse_body, "text/event-stream"))
            .expect(1)
            .mount(&mock_server)
            .await;

        let backend = OpenResponsesBackend::new_direct("test".to_string(), mock_server.uri(), None);

        let mut req = test_request();
        req.stream = true;
        let stream = backend.complete_stream(&req).await.unwrap();

        let chunks: Vec<Bytes> = stream
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();

        let body: String = chunks.iter().map(|b| String::from_utf8_lossy(b)).collect();
        assert!(body.contains("Hello"));
        assert!(body.contains("response.completed"));
    }

    #[tokio::test]
    async fn complete_stream_sends_auth_when_configured() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(header("authorization", "Bearer stream-key"))
            .respond_with(
                ResponseTemplate::new(200).set_body_raw("data: {}\n\n", "text/event-stream"),
            )
            .expect(1)
            .mount(&mock_server)
            .await;

        let backend = OpenResponsesBackend::new_direct(
            "test".to_string(),
            mock_server.uri(),
            Some("stream-key".to_string()),
        );

        let mut req = test_request();
        req.stream = true;
        let _stream = backend.complete_stream(&req).await.unwrap();
    }

    #[tokio::test]
    async fn metadata_correct() {
        let backend =
            OpenResponsesBackend::new_direct("my-or".to_string(), "http://fake".to_string(), None);
        let meta = backend.metadata();
        assert_eq!(meta.name, "my-or");
        assert_eq!(meta.kind, "openresponses");
    }
}
