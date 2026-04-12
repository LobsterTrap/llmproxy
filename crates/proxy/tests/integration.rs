//! End-to-end integration tests for llmproxy.
//!
//! Each test starts wiremock mock servers as backends, writes a temporary
//! TOML config, starts the llmproxy binary as a child process, sends
//! HTTP requests through the proxy, and verifies the responses.

use std::io::Write;
use std::net::TcpListener;

use reqwest::Client;
use serde_json::json;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

/// Path to the llmproxy binary.
///
/// Checks in order:
/// 1. `LLMPROXY_BIN` env var (explicit override)
/// 2. The cargo-provided binary path (works when run via `cargo test`)
/// 3. `/usr/local/bin/llmproxy` (inside the integration test container)
fn proxy_binary() -> String {
    if let Ok(bin) = std::env::var("LLMPROXY_BIN") {
        return bin;
    }
    let cargo_bin = env!("CARGO_BIN_EXE_llmproxy");
    if !cargo_bin.is_empty() && std::path::Path::new(cargo_bin).exists() {
        return cargo_bin.to_string();
    }
    "/usr/local/bin/llmproxy".to_string()
}

/// Find a free port by binding to port 0.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}

/// A running proxy instance, cleaned up on drop.
///
/// The `child` field must not be renamed to `_child` — `kill_on_drop(true)`
/// only fires when the `Child` value is dropped, so we need to hold it.
#[allow(dead_code)]
struct ProxyInstance {
    child: tokio::process::Child,
    base_url: String,
    _config_file: tempfile::NamedTempFile,
}

impl Drop for ProxyInstance {
    fn drop(&mut self) {
        // kill_on_drop(true) handles child cleanup.
    }
}

/// Start the proxy binary with a temp config and return a `ProxyInstance`.
/// Waits for the proxy to be healthy before returning.
async fn start_proxy(config_toml: &str) -> ProxyInstance {
    start_proxy_with_env(config_toml, &[]).await
}

/// Start the proxy binary with a temp config and extra env vars.
async fn start_proxy_with_env(config_toml: &str, env: &[(&str, &str)]) -> ProxyInstance {
    let port = free_port();

    let mut tmp = tempfile::NamedTempFile::new().unwrap();
    tmp.write_all(config_toml.as_bytes()).unwrap();
    tmp.flush().unwrap();

    let mut cmd = tokio::process::Command::new(proxy_binary());
    cmd.arg("-c")
        .arg(tmp.path())
        .arg("-l")
        .arg(format!("127.0.0.1:{port}"))
        .env("RUST_LOG", "warn")
        .kill_on_drop(true);

    for (k, v) in env {
        cmd.env(k, v);
    }

    let child = cmd.spawn().expect("failed to start llmproxy");

    let base_url = format!("http://127.0.0.1:{port}");

    // Poll /healthz until ready (max 5 seconds).
    let client = Client::new();
    for _ in 0..50 {
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        if client
            .get(format!("{base_url}/healthz"))
            .send()
            .await
            .is_ok()
        {
            return ProxyInstance {
                child,
                base_url,
                _config_file: tmp,
            };
        }
    }
    panic!("proxy did not become healthy within 5 seconds");
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_health_endpoint() {
    let mock = MockServer::start().await;
    let config = format!(
        r#"
[[backends]]
name = "mock"
kind = "openresponses"
base_url = "{}"
models = ["*"]
"#,
        mock.uri()
    );

    let proxy = start_proxy(&config).await;
    let client = Client::new();

    let resp = client
        .get(format!("{}/healthz", proxy.base_url))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["status"], "ok");
    assert!(body["backends"].is_array());
    let backends = body["backends"].as_array().unwrap();
    assert_eq!(backends.len(), 1);
    assert_eq!(backends[0]["name"], "mock");
    assert_eq!(backends[0]["kind"], "openresponses");
}

#[tokio::test]
async fn test_chat_completions_passthrough() {
    let mock = MockServer::start().await;

    // The proxy converts chat completions -> ResponsesRequest and sends
    // to the backend's /v1/responses. The backend returns Responses API
    // format which the proxy then converts back to Chat Completions.
    let response_body = json!({
        "id": "resp_test1",
        "object": "response",
        "model": "test-model",
        "status": "completed",
        "output": [{
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Hello from the backend!"}]
        }],
        "usage": {
            "input_tokens": 5,
            "output_tokens": 10,
            "total_tokens": 15
        }
    });

    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(&response_body))
        .expect(1)
        .mount(&mock)
        .await;

    let config = format!(
        r#"
[[backends]]
name = "mock"
kind = "openresponses"
base_url = "{}"
models = ["*"]
"#,
        mock.uri()
    );

    let proxy = start_proxy(&config).await;
    let client = Client::new();

    let resp = client
        .post(format!("{}/v1/chat/completions", proxy.base_url))
        .json(&json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let body: serde_json::Value = resp.json().await.unwrap();
    // The proxy converts the Responses API response to Chat Completions format.
    assert!(body["choices"].is_array());
    let choices = body["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 1);
    assert_eq!(choices[0]["message"]["content"], "Hello from the backend!");
    assert_eq!(choices[0]["message"]["role"], "assistant");
    assert_eq!(choices[0]["finish_reason"], "stop");
}

#[tokio::test]
async fn test_responses_api_passthrough() {
    let mock = MockServer::start().await;

    let response_body = json!({
        "id": "resp_pass1",
        "object": "response",
        "model": "test-model",
        "status": "completed",
        "output": [{
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Passthrough response"}]
        }]
    });

    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(&response_body))
        .expect(1)
        .mount(&mock)
        .await;

    let config = format!(
        r#"
[[backends]]
name = "mock"
kind = "openresponses"
base_url = "{}"
models = ["*"]
"#,
        mock.uri()
    );

    let proxy = start_proxy(&config).await;
    let client = Client::new();

    let resp = client
        .post(format!("{}/v1/responses", proxy.base_url))
        .json(&json!({
            "model": "test-model",
            "input": "Hello"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let body: serde_json::Value = resp.json().await.unwrap();
    // Responses endpoint passes through the body from the backend as-is.
    assert_eq!(body["id"], "resp_pass1");
    assert_eq!(body["status"], "completed");
    assert_eq!(
        body["output"][0]["content"][0]["text"],
        "Passthrough response"
    );
}

#[tokio::test]
async fn test_model_routing() {
    let mock_a = MockServer::start().await;
    let mock_b = MockServer::start().await;

    let response_a = json!({
        "id": "resp_a",
        "object": "response",
        "model": "alpha-1",
        "status": "completed",
        "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "from A"}]}]
    });
    let response_b = json!({
        "id": "resp_b",
        "object": "response",
        "model": "beta-1",
        "status": "completed",
        "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "from B"}]}]
    });

    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(&response_a))
        .expect(1)
        .named("backend-a")
        .mount(&mock_a)
        .await;

    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(&response_b))
        .expect(1)
        .named("backend-b")
        .mount(&mock_b)
        .await;

    let config = format!(
        r#"
[[backends]]
name = "backend-a"
kind = "openresponses"
base_url = "{}"
models = ["alpha-*"]

[[backends]]
name = "backend-b"
kind = "openresponses"
base_url = "{}"
models = ["beta-*"]
"#,
        mock_a.uri(),
        mock_b.uri()
    );

    let proxy = start_proxy(&config).await;
    let client = Client::new();

    // Send a request for "alpha-1" — should hit backend-a.
    let resp = client
        .post(format!("{}/v1/responses", proxy.base_url))
        .json(&json!({"model": "alpha-1", "input": "Hi"}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["id"], "resp_a");

    // Send a request for "beta-1" — should hit backend-b.
    let resp = client
        .post(format!("{}/v1/responses", proxy.base_url))
        .json(&json!({"model": "beta-1", "input": "Hi"}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["id"], "resp_b");

    // Verify each mock received exactly 1 request (enforced by .expect(1)
    // above; wiremock asserts on drop).
}

#[tokio::test]
async fn test_streaming_passthrough() {
    let mock = MockServer::start().await;

    let sse_body = concat!(
        "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"content_index\":0,\"delta\":\"Hello\"}\n\n",
        "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"content_index\":0,\"delta\":\" world\"}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n",
    );

    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse_body, "text/event-stream"))
        .expect(1)
        .mount(&mock)
        .await;

    let config = format!(
        r#"
[[backends]]
name = "mock"
kind = "openresponses"
base_url = "{}"
models = ["*"]
"#,
        mock.uri()
    );

    let proxy = start_proxy(&config).await;
    let client = Client::new();

    let resp = client
        .post(format!("{}/v1/responses", proxy.base_url))
        .json(&json!({
            "model": "test-model",
            "input": "Hi",
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap(),
        "text/event-stream"
    );

    let body = resp.text().await.unwrap();
    assert!(body.contains("Hello"), "SSE body missing 'Hello': {body}");
    assert!(body.contains(" world"), "SSE body missing ' world': {body}");
    assert!(
        body.contains("response.completed"),
        "SSE body missing 'response.completed': {body}"
    );
}

#[tokio::test]
async fn test_api_key_auth_required() {
    let mock = MockServer::start().await;

    let response_body = json!({
        "id": "resp_auth",
        "object": "response",
        "model": "test-model",
        "status": "completed",
        "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}]
    });

    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(&response_body))
        .mount(&mock)
        .await;

    let config = format!(
        r#"
[[backends]]
name = "mock"
kind = "openresponses"
base_url = "{}"
models = ["*"]
"#,
        mock.uri()
    );

    let proxy = start_proxy_with_env(&config, &[("LLMPROXY_API_KEY", "test-secret-key")]).await;
    let client = Client::new();

    // Request without auth should get 401.
    let resp = client
        .post(format!("{}/v1/responses", proxy.base_url))
        .json(&json!({"model": "test-model", "input": "Hi"}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 401);

    // Request with wrong key should get 401.
    let resp = client
        .post(format!("{}/v1/responses", proxy.base_url))
        .header("Authorization", "Bearer wrong-key")
        .json(&json!({"model": "test-model", "input": "Hi"}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 401);

    // Request with correct key should succeed.
    let resp = client
        .post(format!("{}/v1/responses", proxy.base_url))
        .header("Authorization", "Bearer test-secret-key")
        .json(&json!({"model": "test-model", "input": "Hi"}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    // /healthz should remain unauthenticated.
    let resp = client
        .get(format!("{}/healthz", proxy.base_url))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
}

#[tokio::test]
async fn test_backend_error_propagated() {
    let mock = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(ResponseTemplate::new(500).set_body_string("Internal server error"))
        .mount(&mock)
        .await;

    let config = format!(
        r#"
[[backends]]
name = "mock"
kind = "openresponses"
base_url = "{}"
models = ["*"]
"#,
        mock.uri()
    );

    let proxy = start_proxy(&config).await;
    let client = Client::new();

    let resp = client
        .post(format!("{}/v1/responses", proxy.base_url))
        .json(&json!({"model": "test-model", "input": "Hi"}))
        .send()
        .await
        .unwrap();

    // Backend 500 → proxy should return 502 Bad Gateway.
    assert_eq!(resp.status(), 502);

    let body: serde_json::Value = resp.json().await.unwrap();
    assert!(body["error"].is_object(), "Expected error object: {body}");
}
