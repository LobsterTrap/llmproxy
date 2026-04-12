//! Integration tests that run OpenCode through the proxy against live backends.
//!
//! These tests require:
//! - `LLMPROXY_LIVE_TEST=1` env var (skipped otherwise)
//! - GCP Application Default Credentials
//! - `opencode` binary in PATH
//!
//! Run with: LLMPROXY_LIVE_TEST=1 cargo test --test opencode

use std::path::Path;
use std::time::Duration;
use xshell::{Shell, cmd};

/// Check whether live tests should run.
fn should_run() -> bool {
    std::env::var("LLMPROXY_LIVE_TEST")
        .map(|v| v == "1")
        .unwrap_or(false)
}

/// Locate the `opencode` binary, or return `None` if not found.
fn find_opencode() -> Option<String> {
    which::which("opencode")
        .ok()
        .map(|p| p.to_string_lossy().to_string())
}

/// Path to the llmproxy binary (same logic as integration.rs).
fn proxy_binary() -> String {
    if let Ok(bin) = std::env::var("LLMPROXY_BIN") {
        return bin;
    }
    let cargo_bin = env!("CARGO_BIN_EXE_llmproxy");
    if !cargo_bin.is_empty() && Path::new(cargo_bin).exists() {
        return cargo_bin.to_string();
    }
    "/usr/local/bin/llmproxy".to_string()
}

/// Find a free TCP port by binding to port 0.
fn free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}

/// A running proxy instance, cleaned up on drop.
struct ProxyInstance {
    child: std::process::Child,
    port: u16,
    _config_dir: tempfile::TempDir,
}

impl ProxyInstance {
    fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }
}

impl Drop for ProxyInstance {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Start the proxy on a random port with a GCP Vertex backend and wait
/// until it responds to health checks.
///
/// Uses `std::process::Command` directly because the proxy is a long-running
/// daemon that we spawn and later kill on drop — xshell's `cmd!()` is designed
/// for commands that run to completion.
fn start_proxy() -> ProxyInstance {
    let port = free_port();

    let config_dir = tempfile::tempdir().unwrap();
    let config_path = config_dir.path().join("llmproxy.toml");
    std::fs::write(
        &config_path,
        format!(
            r#"
[server]
listen = "127.0.0.1:{port}"

[[backends]]
name = "vertex"
kind = "gcp-vertex"
project = "itpc-gcp-core-pe-eng-claude"
location = "us-east5"
models = ["*"]
"#
        ),
    )
    .unwrap();

    let mut child = std::process::Command::new(proxy_binary())
        .arg("-c")
        .arg(&config_path)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("failed to start proxy");

    // Poll /healthz until the proxy is ready (max ~5 seconds).
    let url = format!("http://127.0.0.1:{port}/healthz");
    for _ in 0..50 {
        std::thread::sleep(Duration::from_millis(100));
        if reqwest::blocking::get(&url).is_ok() {
            return ProxyInstance {
                child,
                port,
                _config_dir: config_dir,
            };
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    panic!("proxy did not become healthy within 5 seconds");
}

/// Self-contained test environment with proxy, isolated OpenCode config, and
/// an xshell `Shell` pre-configured with the correct working directory and
/// environment variables.
struct TestEnv {
    _proxy: ProxyInstance,
    sh: Shell,
    opencode_bin: String,
    _config_dir: tempfile::TempDir,
    _data_dir: tempfile::TempDir,
    _work_dir: tempfile::TempDir,
}

impl TestEnv {
    /// Spin up a proxy, create isolated config/data dirs, init a git repo in
    /// a temp working directory, and return a ready-to-use `TestEnv`.
    fn new() -> Self {
        let opencode = find_opencode().expect("opencode binary not found in PATH");
        let proxy = start_proxy();
        let base_url = proxy.base_url();

        // --- OpenCode config ---
        let config_dir = tempfile::tempdir().unwrap();
        std::fs::write(
            config_dir.path().join("opencode.json"),
            format!(
                r#"{{
  "$schema": "https://opencode.ai/config.json",
  "autoupdate": false,
  "provider": {{
    "llmproxy": {{
      "npm": "@ai-sdk/openai-compatible",
      "name": "llmproxy",
      "options": {{
        "baseURL": "{base_url}/v1"
      }},
      "models": {{
        "claude-opus-4-6": {{
          "name": "Claude Opus 4.6"
        }}
      }}
    }}
  }}
}}"#
            ),
        )
        .unwrap();

        // --- OpenCode data/auth ---
        let data_dir = tempfile::tempdir().unwrap();
        let oc_data = data_dir.path().join("opencode");
        std::fs::create_dir_all(&oc_data).unwrap();
        std::fs::write(
            oc_data.join("auth.json"),
            r#"{"llmproxy":{"type":"api_key","token":"test"}}"#,
        )
        .unwrap();

        // --- Working directory with git repo ---
        let work_dir = tempfile::tempdir().unwrap();

        let sh = Shell::new().unwrap();
        sh.change_dir(work_dir.path());
        sh.set_var("OPENCODE_CONFIG", config_dir.path().join("opencode.json"));
        sh.set_var("XDG_DATA_HOME", data_dir.path());
        sh.set_var("XDG_STATE_HOME", data_dir.path());

        cmd!(sh, "git init").run().unwrap();

        TestEnv {
            _proxy: proxy,
            sh,
            opencode_bin: opencode,
            _config_dir: config_dir,
            _data_dir: data_dir,
            _work_dir: work_dir,
        }
    }

    /// Write a file into the test working directory.
    fn write_file(&self, name: &str, content: &str) {
        self.sh.write_file(name, content).unwrap();
    }

    /// Run `opencode run <prompt>` and return stdout.
    ///
    /// Note: `cmd!().read()` blocks until the process exits.  `opencode run`
    /// always terminates, so this is safe; CI-level timeouts provide a
    /// backstop if something goes wrong.
    fn run(&self, prompt: &str) -> String {
        let bin = &self.opencode_bin;
        cmd!(self.sh, "{bin} run {prompt} -m llmproxy/claude-opus-4-6")
            .read()
            .expect("opencode run failed")
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn opencode_simple_text() {
    if !should_run() {
        eprintln!("skipping: LLMPROXY_LIVE_TEST != 1");
        return;
    }
    let env = TestEnv::new();
    let output = env.run("What is 2+2? Reply with just the number, nothing else.");

    assert!(!output.is_empty(), "no output from opencode");
    assert!(
        output.contains('4'),
        "expected '4' somewhere in output:\n{output}"
    );
}

#[test]
fn opencode_tool_use() {
    if !should_run() {
        eprintln!("skipping: LLMPROXY_LIVE_TEST != 1");
        return;
    }
    let env = TestEnv::new();
    env.write_file("test.txt", "hello from llmproxy test");

    let output = env.run("Read the file test.txt in the current directory and tell me exactly what it says. Be brief.");

    assert!(
        output.contains("hello from llmproxy test") || output.contains("llmproxy"),
        "expected file content reference in output:\n{output}"
    );
}

#[test]
fn opencode_multi_turn_tools() {
    if !should_run() {
        eprintln!("skipping: LLMPROXY_LIVE_TEST != 1");
        return;
    }
    let env = TestEnv::new();
    env.write_file("name.txt", "llmproxy");
    env.write_file("version.txt", "0.1.0");

    let output = env.run("Read name.txt and version.txt in the current directory, then tell me the project name and version. Be brief.");

    assert!(
        output.contains("llmproxy"),
        "expected project name in output:\n{output}"
    );
    assert!(
        output.contains("0.1.0"),
        "expected version in output:\n{output}"
    );
}
