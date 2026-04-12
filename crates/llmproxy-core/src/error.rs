// Derived from the Goose project (Apache-2.0), adapted for llmproxy.

use std::time::Duration;

/// Errors that can occur when proxying requests to LLM backends.
#[derive(thiserror::Error, Debug, Clone, PartialEq)]
pub enum Error {
    #[error("Authentication error: {0}")]
    Authentication(String),

    #[error("Context length exceeded: {0}")]
    ContextLengthExceeded(String),

    #[error("Rate limit exceeded: {details}")]
    RateLimitExceeded {
        details: String,
        retry_delay: Option<Duration>,
    },

    #[error("Server error: {0}")]
    ServerError(String),

    #[error("Network error: {0}")]
    NetworkError(String),

    #[error("Request failed: {0}")]
    RequestFailed(String),

    #[error("Configuration error: {0}")]
    Configuration(String),

    #[error("Unsupported operation: {0}")]
    NotImplemented(String),

    #[error("No backend matched model: {0}")]
    NoBackendForModel(String),
}

/// Structured error response from an LLM API.
///
/// Most providers (OpenAI, Anthropic, Vertex) return errors as:
/// `{"error": {"type": "...", "code": "...", "message": "..."}}`
#[derive(serde::Deserialize)]
struct ApiErrorResponse {
    error: ApiErrorDetail,
}

#[derive(serde::Deserialize)]
struct ApiErrorDetail {
    #[serde(default)]
    r#type: Option<String>,
    #[serde(default)]
    code: Option<String>,
}

impl Error {
    /// Classify an HTTP error status into the appropriate Error variant.
    ///
    /// Tries to parse the body as a structured JSON error to detect
    /// specific error codes (e.g. context_length_exceeded) rather than
    /// relying on substring matching.
    pub(crate) fn from_http_status(status: u16, body: &str) -> Self {
        let detail = format!("HTTP {status}: {body}");

        // Try structured detection for 400s before falling through.
        if status == 400
            && let Ok(resp) = serde_json::from_str::<ApiErrorResponse>(body)
        {
            let is_context_length = resp
                .error
                .code
                .as_deref()
                .is_some_and(|c| c == "context_length_exceeded")
                || resp
                    .error
                    .r#type
                    .as_deref()
                    .is_some_and(|t| t == "context_length_exceeded");
            if is_context_length {
                return Error::ContextLengthExceeded(detail);
            }
        }

        match status {
            401 | 403 => Error::Authentication(detail),
            429 => Error::RateLimitExceeded {
                details: detail,
                retry_delay: None,
            },
            500..=599 => Error::ServerError(detail),
            _ => Error::RequestFailed(detail),
        }
    }

    /// A stable string identifying the error variant (for API responses).
    pub fn error_type(&self) -> &'static str {
        match self {
            Error::Authentication(_) => "authentication_error",
            Error::ContextLengthExceeded(_) => "context_length_exceeded",
            Error::RateLimitExceeded { .. } => "rate_limit_exceeded",
            Error::ServerError(_) => "server_error",
            Error::NetworkError(_) => "network_error",
            Error::RequestFailed(_) => "request_failed",
            Error::Configuration(_) => "configuration_error",
            Error::NotImplemented(_) => "not_implemented",
            Error::NoBackendForModel(_) => "no_backend_for_model",
        }
    }

    /// Whether this error is transient and may resolve on retry.
    pub fn is_transient(&self) -> bool {
        matches!(
            self,
            Error::RateLimitExceeded { .. } | Error::ServerError(_) | Error::NetworkError(_)
        )
    }
}

fn is_network_error(err: &reqwest::Error) -> bool {
    err.is_connect() || err.is_timeout() || (err.status().is_none() && err.is_request())
}

impl From<reqwest::Error> for Error {
    fn from(error: reqwest::Error) -> Self {
        if is_network_error(&error) {
            let msg = if error.is_timeout() {
                "Request timed out -- check your network connection and try again.".to_string()
            } else if error.is_connect() {
                if let Some(url) = error.url() {
                    if let Some(host) = url.host_str() {
                        let port_info = url.port().map(|p| format!(":{p}")).unwrap_or_default();
                        format!(
                            "Could not connect to {host}{port_info} -- check your network connection and try again.",
                        )
                    } else {
                        "Could not connect to the provider -- check your network connection and try again.".to_string()
                    }
                } else {
                    "Could not connect to the provider -- check your network connection and try again."
                        .to_string()
                }
            } else {
                "Network error -- check your network connection and try again.".to_string()
            };
            return Error::NetworkError(msg);
        }

        let mut details = vec![];
        if let Some(status) = error.status() {
            details.push(format!("status: {status}"));
        }
        let msg = if details.is_empty() {
            error.to_string()
        } else {
            format!("{error} ({details})", details = details.join(", "))
        };
        Error::RequestFailed(msg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transient_errors_identified() {
        assert!(Error::ServerError("500".into()).is_transient());
        assert!(Error::NetworkError("timeout".into()).is_transient());
        assert!(
            Error::RateLimitExceeded {
                details: "429".into(),
                retry_delay: None,
            }
            .is_transient()
        );
    }

    #[test]
    fn non_transient_errors_identified() {
        assert!(!Error::Authentication("bad key".into()).is_transient());
        assert!(!Error::Configuration("missing".into()).is_transient());
        assert!(!Error::RequestFailed("400".into()).is_transient());
        assert!(!Error::NoBackendForModel("gpt-99".into()).is_transient());
        assert!(!Error::NotImplemented("streaming".into()).is_transient());
        assert!(!Error::ContextLengthExceeded("too long".into()).is_transient());
    }

    #[test]
    fn error_display() {
        let err = Error::Authentication("invalid token".into());
        assert_eq!(err.to_string(), "Authentication error: invalid token");

        let err = Error::NoBackendForModel("unknown-model".into());
        assert_eq!(err.to_string(), "No backend matched model: unknown-model");
    }

    #[test]
    fn error_type_stable_strings() {
        assert_eq!(
            Error::Authentication("x".into()).error_type(),
            "authentication_error"
        );
        assert_eq!(Error::ServerError("x".into()).error_type(), "server_error");
        assert_eq!(
            Error::NoBackendForModel("x".into()).error_type(),
            "no_backend_for_model"
        );
        assert_eq!(
            Error::NotImplemented("x".into()).error_type(),
            "not_implemented"
        );
    }
}
