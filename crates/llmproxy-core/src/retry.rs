// Derived from the Goose project (Apache-2.0), adapted for llmproxy.

use crate::error::Error;
use std::future::Future;
use std::time::Duration;
use tokio::time::sleep;

const DEFAULT_MAX_RETRIES: usize = 3;
const DEFAULT_INITIAL_RETRY_INTERVAL_MS: u64 = 1000;
const DEFAULT_BACKOFF_MULTIPLIER: f64 = 2.0;
const DEFAULT_MAX_RETRY_INTERVAL_MS: u64 = 30_000;

/// Configuration for retry behavior with exponential backoff.
#[derive(Debug, Clone)]
pub struct RetryConfig {
    /// Maximum number of retry attempts.
    pub max_retries: usize,
    /// Initial interval between retries in milliseconds.
    pub initial_interval_ms: u64,
    /// Multiplier for exponential backoff.
    pub backoff_multiplier: f64,
    /// Maximum interval between retries in milliseconds.
    pub max_interval_ms: u64,
    /// When true, only retry on transient errors (ServerError, NetworkError,
    /// RateLimitExceeded). Non-transient errors like RequestFailed are not retried.
    pub transient_only: bool,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_retries: DEFAULT_MAX_RETRIES,
            initial_interval_ms: DEFAULT_INITIAL_RETRY_INTERVAL_MS,
            backoff_multiplier: DEFAULT_BACKOFF_MULTIPLIER,
            max_interval_ms: DEFAULT_MAX_RETRY_INTERVAL_MS,
            transient_only: false,
        }
    }
}

impl RetryConfig {
    /// Create a config that only retries transient errors.
    pub fn transient_only(mut self) -> Self {
        self.transient_only = true;
        self
    }

    /// Compute the delay for a given attempt number (0-indexed, where 0 means
    /// no delay for the initial attempt).
    pub fn delay_for_attempt(&self, attempt: usize) -> Duration {
        if attempt == 0 {
            return Duration::from_millis(0);
        }

        let exponent = (attempt - 1) as u32;
        let base_delay_ms = (self.initial_interval_ms as f64
            * self.backoff_multiplier.powi(exponent as i32)) as u64;
        let capped_delay_ms = std::cmp::min(base_delay_ms, self.max_interval_ms);

        // Add jitter to avoid thundering herd
        let jitter = 0.8 + (rand::random::<f64>() * 0.4);
        let jitter_delay_ms = (capped_delay_ms as f64 * jitter) as u64;

        Duration::from_millis(jitter_delay_ms)
    }
}

/// Whether the given error should be retried under the given config.
pub fn should_retry(error: &Error, config: &RetryConfig) -> bool {
    match error {
        Error::RateLimitExceeded { .. } | Error::ServerError(_) | Error::NetworkError(_) => true,
        Error::RequestFailed(_) => !config.transient_only,
        _ => false,
    }
}

/// Execute an async operation with retries according to the given config.
pub async fn retry_operation<F, Fut, T>(config: &RetryConfig, operation: F) -> Result<T, Error>
where
    F: Fn() -> Fut + Send,
    Fut: Future<Output = Result<T, Error>> + Send,
    T: Send,
{
    let mut attempts = 0;

    loop {
        match operation().await {
            Ok(result) => return Ok(result),
            Err(error) => {
                if should_retry(&error, config) && attempts < config.max_retries {
                    attempts += 1;
                    tracing::warn!(
                        attempts,
                        max_retries = config.max_retries,
                        error = %error,
                        "Request failed, retrying",
                    );

                    let delay = match &error {
                        Error::RateLimitExceeded {
                            retry_delay: Some(d),
                            ..
                        } => *d,
                        _ => config.delay_for_attempt(attempts),
                    };

                    sleep(delay).await;
                    continue;
                }
                return Err(error);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_retries_request_failed() {
        let config = RetryConfig::default();
        let error = Error::RequestFailed("Bad request (400): model not found".into());
        assert!(should_retry(&error, &config));
    }

    #[test]
    fn transient_only_skips_request_failed() {
        let config = RetryConfig::default().transient_only();
        let error = Error::RequestFailed("Bad request (400): model not found".into());
        assert!(!should_retry(&error, &config));
    }

    #[test]
    fn transient_only_still_retries_server_error() {
        let config = RetryConfig::default().transient_only();
        assert!(should_retry(
            &Error::ServerError("500 internal".into()),
            &config
        ));
    }

    #[test]
    fn transient_only_still_retries_network_error() {
        let config = RetryConfig::default().transient_only();
        assert!(should_retry(
            &Error::NetworkError("connection refused".into()),
            &config
        ));
    }

    #[test]
    fn transient_only_still_retries_rate_limit() {
        let config = RetryConfig::default().transient_only();
        assert!(should_retry(
            &Error::RateLimitExceeded {
                details: "too many requests".into(),
                retry_delay: None,
            },
            &config
        ));
    }

    #[test]
    fn never_retries_auth_errors() {
        let config = RetryConfig::default();
        assert!(!should_retry(
            &Error::Authentication("invalid key".into()),
            &config
        ));
    }

    #[test]
    fn never_retries_config_errors() {
        let config = RetryConfig::default();
        assert!(!should_retry(
            &Error::Configuration("bad config".into()),
            &config
        ));
    }

    #[test]
    fn delay_for_attempt_zero_is_zero() {
        let config = RetryConfig::default();
        assert_eq!(config.delay_for_attempt(0), Duration::from_millis(0));
    }

    #[test]
    fn delay_increases_with_attempts() {
        let config = RetryConfig {
            initial_interval_ms: 1000,
            backoff_multiplier: 2.0,
            max_interval_ms: 30_000,
            ..Default::default()
        };
        // Attempt 1: ~1000ms (with jitter 800-1200)
        let d1 = config.delay_for_attempt(1);
        assert!(d1.as_millis() >= 800 && d1.as_millis() <= 1200);

        // Attempt 2: ~2000ms (with jitter 1600-2400)
        let d2 = config.delay_for_attempt(2);
        assert!(d2.as_millis() >= 1600 && d2.as_millis() <= 2400);

        // Attempt 3: ~4000ms (with jitter 3200-4800)
        let d3 = config.delay_for_attempt(3);
        assert!(d3.as_millis() >= 3200 && d3.as_millis() <= 4800);
    }

    #[test]
    fn delay_capped_at_max_interval() {
        let config = RetryConfig {
            initial_interval_ms: 10_000,
            backoff_multiplier: 10.0,
            max_interval_ms: 30_000,
            ..Default::default()
        };
        // Attempt 3 would be 10000 * 10^2 = 1_000_000 uncapped
        let d = config.delay_for_attempt(3);
        // With jitter: 30000 * [0.8, 1.2] = [24000, 36000]
        assert!(d.as_millis() <= 36_000);
    }

    #[tokio::test]
    async fn retry_operation_succeeds_immediately() {
        let config = RetryConfig::default();
        let result = retry_operation(&config, || async { Ok::<_, Error>(42) }).await;
        assert_eq!(result.unwrap(), 42);
    }

    #[tokio::test]
    async fn retry_operation_fails_on_non_retryable() {
        let config = RetryConfig::default();
        let result = retry_operation(&config, || async {
            Err::<i32, _>(Error::Authentication("bad".into()))
        })
        .await;
        assert!(matches!(result, Err(Error::Authentication(_))));
    }

    #[tokio::test]
    async fn retry_operation_retries_then_succeeds() {
        let config = RetryConfig {
            max_retries: 3,
            initial_interval_ms: 10, // short for tests
            ..Default::default()
        };
        let attempt = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let attempt_clone = attempt.clone();

        let result = retry_operation(&config, move || {
            let attempt = attempt_clone.clone();
            async move {
                let n = attempt.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if n < 2 {
                    Err(Error::ServerError("503".into()))
                } else {
                    Ok(99)
                }
            }
        })
        .await;

        assert_eq!(result.unwrap(), 99);
        assert_eq!(attempt.load(std::sync::atomic::Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn retry_operation_exhausts_retries() {
        let config = RetryConfig {
            max_retries: 2,
            initial_interval_ms: 10,
            ..Default::default()
        };
        let attempt = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let attempt_clone = attempt.clone();

        let result = retry_operation(&config, move || {
            let attempt = attempt_clone.clone();
            async move {
                attempt.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Err::<i32, _>(Error::ServerError("always fails".into()))
            }
        })
        .await;

        assert!(matches!(result, Err(Error::ServerError(_))));
        // 1 initial + 2 retries = 3 total attempts
        assert_eq!(attempt.load(std::sync::atomic::Ordering::SeqCst), 3);
    }
}
