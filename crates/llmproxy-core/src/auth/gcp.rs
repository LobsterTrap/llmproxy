// Derived from the Goose project (Apache-2.0), adapted for llmproxy.
//
// GCP Application Default Credentials (ADC) authentication with JWT
// token minting for service accounts and refresh-token flow for
// authorized users.

use jsonwebtoken::{EncodingKey, Header, encode};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::RwLock;

/// Errors during GCP authentication.
#[derive(Debug, thiserror::Error)]
pub enum AuthError {
    #[error("Failed to load credentials: {0}")]
    Credentials(String),

    #[error("Token creation failed: {0}")]
    TokenCreation(String),

    #[error("Token exchange failed: {0}")]
    TokenExchange(String),
}

/// An authentication token with type (e.g. "Bearer") and value.
#[derive(Debug, Clone)]
pub struct AuthToken {
    pub token_type: String,
    pub token_value: String,
}

impl std::fmt::Display for AuthToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.token_type, self.token_value)
    }
}

/// ADC credential types supported.
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AdcCredentials {
    AuthorizedUser(AuthorizedUserCredentials),
    ServiceAccount(ServiceAccountCredentials),
    /// Token obtained directly from the GCE metadata server.
    #[serde(skip)]
    MetadataServer(TokenResponse),
}

#[derive(Debug, Deserialize)]
struct AuthorizedUserCredentials {
    client_id: String,
    client_secret: String,
    refresh_token: String,
    #[serde(default = "default_token_uri")]
    token_uri: String,
}

#[derive(Debug, Clone, Deserialize)]
struct ServiceAccountCredentials {
    client_email: String,
    private_key: String,
    token_uri: String,
}

fn default_token_uri() -> String {
    "https://oauth2.googleapis.com/token".to_string()
}

#[derive(Debug, Serialize)]
struct JwtClaims {
    iss: String,
    sub: String,
    scope: String,
    aud: String,
    iat: u64,
    exp: u64,
}

#[derive(Debug, Clone)]
struct CachedToken {
    token: AuthToken,
    expires_at: Instant,
}

#[derive(Debug, Deserialize, Clone)]
struct TokenResponse {
    access_token: String,
    expires_in: u64,
    #[serde(default)]
    token_type: String,
}

impl AdcCredentials {
    /// Load credentials from the standard ADC locations:
    /// 1. `GOOGLE_APPLICATION_CREDENTIALS` env var
    /// 2. Default gcloud path (`~/.config/gcloud/application_default_credentials.json`)
    /// 3. GCE metadata server
    async fn load(explicit_key_path: Option<&str>) -> Result<Self, AuthError> {
        // If an explicit key path was provided, try that first
        if let Some(path) = explicit_key_path {
            tracing::debug!(path, "trying explicit credential file");
            return Self::load_from_file(path).await;
        }

        // Try GOOGLE_APPLICATION_CREDENTIALS
        if let Ok(path) = std::env::var("GOOGLE_APPLICATION_CREDENTIALS") {
            tracing::debug!(path = %path, "trying GOOGLE_APPLICATION_CREDENTIALS");
            if let Ok(creds) = Self::load_from_file(&path).await {
                tracing::debug!("loaded credentials from GOOGLE_APPLICATION_CREDENTIALS");
                return Ok(creds);
            }
        }

        // Try default gcloud credentials path
        if let Some(path) = Self::default_credentials_path() {
            tracing::debug!(path = %path, "trying default gcloud credentials");
            if let Ok(creds) = Self::load_from_file(&path).await {
                tracing::debug!("loaded credentials from default gcloud path");
                return Ok(creds);
            }
        }

        // Try GCE metadata server
        tracing::debug!("trying GCE metadata server");
        if let Ok(creds) = Self::load_from_metadata_server().await {
            tracing::debug!("loaded credentials from GCE metadata server");
            return Ok(creds);
        }

        Err(AuthError::Credentials(
            "No valid GCP credentials found. Set GOOGLE_APPLICATION_CREDENTIALS, \
             run `gcloud auth application-default login`, or run on GCE."
                .to_string(),
        ))
    }

    async fn load_from_file(path: &str) -> Result<Self, AuthError> {
        let content = tokio::fs::read_to_string(path).await.map_err(|e| {
            AuthError::Credentials(format!("Failed to read credentials from {path}: {e}"))
        })?;

        serde_json::from_str(&content)
            .map_err(|e| AuthError::Credentials(format!("Invalid credentials format: {e}")))
    }

    fn default_credentials_path() -> Option<String> {
        let home = std::env::var("HOME").ok()?;
        let path = PathBuf::from(home).join(".config/gcloud/application_default_credentials.json");
        Some(path.to_string_lossy().into_owned())
    }

    async fn load_from_metadata_server() -> Result<Self, AuthError> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(2))
            .build()
            .map_err(|e| AuthError::Credentials(format!("HTTP client error: {e}")))?;

        let response = client
            .get("http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token")
            .header("Metadata-Flavor", "Google")
            .send()
            .await
            .map_err(|e| {
                AuthError::Credentials(format!("Metadata server request failed: {e}"))
            })?;

        if !response.status().is_success() {
            return Err(AuthError::Credentials(
                "Not running on GCP or metadata server unavailable".to_string(),
            ));
        }

        let token_response: TokenResponse = response
            .json()
            .await
            .map_err(|e| AuthError::Credentials(format!("Invalid metadata response: {e}")))?;

        Ok(AdcCredentials::MetadataServer(token_response))
    }
}

/// Handles GCP authentication with token caching and automatic refresh.
///
/// Supports service account credentials (via JWT), authorized user
/// credentials (via refresh token), and GCE metadata server tokens.
#[derive(Debug)]
pub struct GcpAuth {
    credentials: AdcCredentials,
    client: reqwest::Client,
    cached_token: Arc<RwLock<Option<CachedToken>>>,
}

impl GcpAuth {
    /// Create a new GCP auth handler, loading credentials from ADC locations.
    ///
    /// If `explicit_key_path` is provided, it is tried before the standard
    /// ADC credential chain.
    pub async fn new(explicit_key_path: Option<&str>) -> Result<Self, AuthError> {
        let credentials = AdcCredentials::load(explicit_key_path).await?;

        // Pre-cache the initial token for metadata server credentials,
        // since we already have it from the load step.
        let initial_cache = if let AdcCredentials::MetadataServer(ref resp) = credentials {
            let token = AuthToken {
                token_type: if resp.token_type.is_empty() {
                    "Bearer".to_string()
                } else {
                    resp.token_type.clone()
                },
                token_value: resp.access_token.clone(),
            };
            let expires_at =
                Instant::now() + Duration::from_secs(resp.expires_in.saturating_sub(30));
            Some(CachedToken { token, expires_at })
        } else {
            None
        };

        Ok(Self {
            credentials,
            client: reqwest::Client::new(),
            cached_token: Arc::new(RwLock::new(initial_cache)),
        })
    }

    /// Get a valid access token, using the cache when possible.
    ///
    /// Uses double-checked locking: reads with a shared lock first, only
    /// takes the write lock when a refresh is actually needed.
    pub async fn get_token(&self) -> Result<AuthToken, AuthError> {
        // Fast path: check cache under read lock
        if let Some(cached) = self.cached_token.read().await.as_ref()
            && cached.expires_at > Instant::now()
        {
            tracing::debug!("gcp auth token cache hit");
            return Ok(cached.token.clone());
        }

        tracing::debug!("gcp auth token cache miss, refreshing");

        // Slow path: refresh under write lock
        let mut guard = self.cached_token.write().await;

        // Double-check after acquiring write lock
        if let Some(cached) = guard.as_ref()
            && cached.expires_at > Instant::now()
        {
            return Ok(cached.token.clone());
        }

        let credential_type = match &self.credentials {
            AdcCredentials::ServiceAccount(_) => "service_account",
            AdcCredentials::AuthorizedUser(_) => "authorized_user",
            AdcCredentials::MetadataServer(_) => "metadata_server",
        };

        let token_response = match &self.credentials {
            AdcCredentials::ServiceAccount(creds) => self.get_service_account_token(creds).await?,
            AdcCredentials::AuthorizedUser(creds) => self.get_authorized_user_token(creds).await?,
            AdcCredentials::MetadataServer(_) => self.refresh_metadata_token().await?,
        };

        tracing::debug!(credential_type, "token refreshed");

        let auth_token = AuthToken {
            token_type: if token_response.token_type.is_empty() {
                "Bearer".to_string()
            } else {
                token_response.token_type
            },
            token_value: token_response.access_token,
        };

        let expires_at =
            Instant::now() + Duration::from_secs(token_response.expires_in.saturating_sub(30));

        *guard = Some(CachedToken {
            token: auth_token.clone(),
            expires_at,
        });

        Ok(auth_token)
    }

    fn create_jwt_token(&self, creds: &ServiceAccountCredentials) -> Result<String, AuthError> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| AuthError::TokenCreation(e.to_string()))?
            .as_secs();

        let claims = JwtClaims {
            iss: creds.client_email.clone(),
            sub: creds.client_email.clone(),
            scope: "https://www.googleapis.com/auth/cloud-platform".to_string(),
            aud: creds.token_uri.clone(),
            iat: now,
            exp: now + 3600,
        };

        let encoding_key = EncodingKey::from_rsa_pem(creds.private_key.as_bytes())
            .map_err(|e| AuthError::TokenCreation(format!("Invalid private key: {e}")))?;

        encode(
            &Header::new(jsonwebtoken::Algorithm::RS256),
            &claims,
            &encoding_key,
        )
        .map_err(|e| AuthError::TokenCreation(format!("Failed to create JWT: {e}")))
    }

    async fn exchange_token(
        &self,
        token_uri: &str,
        params: &[(&str, &str)],
    ) -> Result<TokenResponse, AuthError> {
        let response = self
            .client
            .post(token_uri)
            .form(params)
            .send()
            .await
            .map_err(|e| AuthError::TokenExchange(e.to_string()))?;

        let status = response.status();
        if !status.is_success() {
            let body = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            return Err(AuthError::TokenExchange(format!("Status {status}: {body}")));
        }

        response
            .json::<TokenResponse>()
            .await
            .map_err(|e| AuthError::TokenExchange(format!("Invalid response: {e}")))
    }

    async fn get_service_account_token(
        &self,
        creds: &ServiceAccountCredentials,
    ) -> Result<TokenResponse, AuthError> {
        let jwt = self.create_jwt_token(creds)?;
        let params = [
            ("grant_type", "urn:ietf:params:oauth:grant-type:jwt-bearer"),
            ("assertion", &jwt),
            ("scope", "https://www.googleapis.com/auth/cloud-platform"),
        ];
        self.exchange_token(&creds.token_uri, &params).await
    }

    async fn get_authorized_user_token(
        &self,
        creds: &AuthorizedUserCredentials,
    ) -> Result<TokenResponse, AuthError> {
        let params = [
            ("client_id", creds.client_id.as_str()),
            ("client_secret", creds.client_secret.as_str()),
            ("refresh_token", creds.refresh_token.as_str()),
            ("grant_type", "refresh_token"),
            ("scope", "https://www.googleapis.com/auth/cloud-platform"),
        ];
        self.exchange_token(&creds.token_uri, &params).await
    }

    /// Re-fetch a token from the GCE metadata server.
    async fn refresh_metadata_token(&self) -> Result<TokenResponse, AuthError> {
        let response = self
            .client
            .get("http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token")
            .header("Metadata-Flavor", "Google")
            .send()
            .await
            .map_err(|e| AuthError::TokenExchange(format!("Metadata server request failed: {e}")))?;

        if !response.status().is_success() {
            return Err(AuthError::TokenExchange(
                "Metadata server token refresh failed".to_string(),
            ));
        }

        response
            .json::<TokenResponse>()
            .await
            .map_err(|e| AuthError::TokenExchange(format!("Invalid metadata response: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_service_account_creds() -> ServiceAccountCredentials {
        ServiceAccountCredentials {
            client_email: "test@test-project.iam.gserviceaccount.com".to_string(),
            // Test-only RSA key (not a real credential)
            private_key: concat!(
                "-----BEGIN RSA PRIVATE KEY-----\n",
                "MIIJJwIBAAKCAgEA1AjOgxm0Op/DDVhMK1ifZatszNsKvuFSK12uuJ5oWkOIO+kt\n",
                "GW/bgN3E+naX9Zsq6yeVG+uJsw9XQbLGKvHAV+H1QIarIGQCsyLUTX06AUdf9Hg7\n",
                "bhMK2u6LQm2vnyF+pNu9Xu9zRRS7BIVrtn3ECNIpj+AuTXuZvI2bsfu6W2c54tIa\n",
                "KuDY68zonesmyfukbMpXiTOPWk6il7Uuj51EcgjDOT1y1fgA6UEIcUb3znq8pqQf\n",
                "ebnF22rgGH4zFHkJa2j1cCVmJcCyBi74phdupeF80Y6NxNrxcehQzSePrb6PoDwa\n",
                "VeA7I+9Voi8gCCExztydi1rhMgELvBDbWySLgKPLy3I7apHP6M2FOh8aYUoojX7+\n",
                "h7wD+ecMYLUxeZaTtgCKj4igAO14c1c6OVR5UWUlbGFTVxRCZ/+5JsfSzO6DRpql\n",
                "YcJudtqg1hqAvHEmneSA+/mtFKfRYd86jgHlHFZVIdCdo5CFRBMniYJiJj8/MIKW\n",
                "TQsmjxLTNTQfsJ92X2sMizJWvlg6d+oP6biYWEhKvkuiKG60PYf/17IMddk16pkM\n",
                "aYWfVIuDxYzduXDmaX03NV8TfeZIXA9C3SdINePju8U0V3ElK6ipQ6zcb/wSFCcj\n",
                "v1MmDZ8M7t2F8uhQk+k38BRco9tDlsgZ/yC8n9XZDGi7gUgd0IbRVRPUDt0CAwEA\n",
                "AQKCAgBRWW+h7OKw+0qifBX9K2s8XqDHl+JviZM1ACRgwKXYu8Aw/C1JbRkSQAOq\n",
                "9IUovfehcPZMV/nksSYRFr3hDA93qEGoGALf0n8Wq244rKrsgq3V5asneDbZ+FuF\n",
                "iP+wVfF43rWxDr1y65k1CttgkK/9kmRPxvr8z0cUiGAL0UCWgOw8kc9oVAvlrCAz\n",
                "Nl0TcXCMLLWY9icxxqmq+uB6SSRRe/sqouDEJvpyg3jxvQCmP4DRjnZlBVlb7Y08\n",
                "2G5QlH+Ariw8cpzWLzAeHzdWwfa5veFdpQvPUxD/WtplW6BMUKhaGbUg7X7DMrfw\n",
                "GZR4igPKEep/5MYxoSUXaoA+X68FYP753HHnQl10r6NsDymAmsAmWMxwUb/Ip6u/\n",
                "n19DI8ZXMdgb7aNwDAFdTOYmRVR+UVmJBMKyFKkVDsmqZabYB0yTECHh7Apunro/\n",
                "oJEK4E8JHjtLt/+7hhytZNS7e2Je1fw8DeRLoa6cMBraJS3CKEKaabgwmc0yY5ME\n",
                "fRvt9kqn8XnJON4zV+I80d9S77ihcTr8xlFI+9PAutlmYe5ZgTls4fKpcl8WWxsU\n",
                "kuQzL+u5I7TBvGZ3XL2uZKc2CPYLho8MGHbh4t5qF3zwjLFWZoQSPywBo7cN0kMP\n",
                "e5NhjEOY81LvPHTuAup8hnJ8JjR2qHTD7/qZ7e1tOrH7IrhyIQKCAQEA7pqIhffw\n",
                "O95e/ZshBLynFXVgvTEBzvnsBm7q9ItR2ytcGb15yJl+JNtv3Jcg5uMmfmd2tXxr\n",
                "68MaJ5/V2j2PQGLcPVlIhCW0b9NH8/c2NA15o78QClbh4x0eqz4qCfwmGsktPC6Q\n",
                "YUVaFKng+ECTWwjFTApKFUZFE/Jrg2N8RdMjYFIvLEMal8Co1AIn62eHPwC8xlW7\n",
                "69F+80KvxxEVmkDxEhG1p/BMQ+dimWdrtxyB+20LWK1N7zpg/Cmzo50gyLxvvJ6W\n",
                "ekXdJpG1LcwVZxqvUK1NMvbxpLFFUY4ZCmotlw9M8i/3W+Hfs4HSqKI3lUOYDYQd\n",
                "8xRQw6N8BSOHFwKCAQEA435dxFB46FgYN8NfCv8qUgO38maO0pETQjrUh5A4J3pS\n",
                "UyNIWqAmlkMo9tCDQZMyvhl8fV/uQoeDW9FiCijaffE7POkyRRTt+0mz/xuxjoeT\n",
                "Dc5IREE6xcLOd/nH6EsWZu3B0HWoLcK+63Dt2psGFUdqMRAuwr9XGfI3uqr8slTQ\n",
                "uqTpEc+/i80/hyWSu4+dDTwt+sU4+3dYiY719GHOXy5/j54jz0LwjiH4G7Di5teT\n",
                "yAWRX9SD06dSHy1qgqY7LZ3cxtLmQEGmFtTEPL5h/tPKx/tyX3baEiH6MmyuS1FK\n",
                "o30TYQMb16taN4wC1ztDjJ/BCOJqVOF5fU1kNYFSKwKCAQB4CgDDPXB7/izV89SR\n",
                "uINqtUm9BMm/IlcPCYBlFS5SUCcewAdj12zyB//n/5RK9F5qW40KUxVMYDRpWO1S\n",
                "xYOrRdE9gAyOhxWW6LmbUHTRjTH0Imxkdz9fbkf+qOCnc1aMRUffriFu/mAKY0jO\n",
                "PFamBuyTi92nhFm+ZkiWqldcHZP/onkfEIdxbzjAqHEC6mvNU4alVX6cbiIrKhKa\n",
                "2MqAd0mQ6J32ZltIEkG1oaU8UzhFkJ+TtmSuBTXDxwscNjHHK54fS72yuDFBdS6s\n",
                "Yq8l1vP6Z6WeDUSWsaSJGi8Y4UAcblMsyNruO926Rob/1dSW4JG/wwb6Qu867aW4\n",
                "RB5zAoIBABsXyJkBsHSTUUcK2H3Zx7N+x+BxgF7pci64DOmcLmPdOIK4N/y7B/1r\n",
                "QCysxoT/v9JN/Lp9u0VnGCjONevZ07OeEBz/9MGvbWw46dve83VzBftl7staLWKy\n",
                "AZ7eO4WZs7BMboGiEYZppA0sJNedEMtl9uqi7763xOrNIv/zLycZ3MXtr+g0Iq7G\n",
                "oeM5gVEfGGgkG6G67T9dhkjTos0Y/NfvFLgI8GDVqwpyVzcNCOjPEcWHjDmqeIyz\n",
                "Z59Y7E9k9rVHEK0JHuzWJK6hZkGJtuf/Vy4b7xIZeH0iWMa6lMNZihcQZUdvdFhq\n",
                "CtOEtC3n2/KacAXb2SgEtlBK8D1DCoMCggEAVypafwslJIId0hyNJmX0QesXSfbT\n",
                "AqNSNifeQTby0fqyJUJbslxS6AauQnPwUNEZHiFnRGVJ3FgMNnm7hdDaguVdjS6S\n",
                "tgBJmh9PW84RqJm8BNMguUBzUWId4Nh1xDJtI+Klhx8YA2Sfx7nHkabQLAkolmAW\n",
                "g/kWgQ+sZowHm8h9KJ84ojqC1LeZKjnvhINPGCXM8JhzPOABsDfl5fNFeK5+xOSG\n",
                "erYuWN1BB3Dl3Pal75Ryu7vqk/0uumdRWfqOkf4wgUIZvD+mRdngT9QmK9doT8z7\n",
                "iXVBc2YmAuU8hiOFUPxtyQfNzG5fQ0rhJSewdtyWxIadJSLj6fsK+AEsNQ==\n",
                "-----END RSA PRIVATE KEY-----"
            )
            .to_string(),
            token_uri: "https://oauth2.googleapis.com/token".to_string(),
        }
    }

    /// Construct a GcpAuth directly from credentials (bypassing file loading).
    fn test_auth_with_creds(creds: AdcCredentials) -> GcpAuth {
        GcpAuth {
            credentials: creds,
            client: reqwest::Client::new(),
            cached_token: Arc::new(RwLock::new(None)),
        }
    }

    fn test_auth_with_cached_token(
        creds: AdcCredentials,
        token_value: &str,
        expires_at: Instant,
    ) -> GcpAuth {
        GcpAuth {
            credentials: creds,
            client: reqwest::Client::new(),
            cached_token: Arc::new(RwLock::new(Some(CachedToken {
                token: AuthToken {
                    token_type: "Bearer".to_string(),
                    token_value: token_value.to_string(),
                },
                expires_at,
            }))),
        }
    }

    #[test]
    fn auth_token_display() {
        let token = AuthToken {
            token_type: "Bearer".to_string(),
            token_value: "abc123".to_string(),
        };
        assert_eq!(token.to_string(), "Bearer abc123");
    }

    #[test]
    fn jwt_creation_succeeds_with_valid_key() {
        let creds = test_service_account_creds();
        let auth = test_auth_with_creds(AdcCredentials::ServiceAccount(creds.clone()));
        let jwt = auth.create_jwt_token(&creds);
        assert!(jwt.is_ok(), "JWT creation failed: {:?}", jwt.err());
        let jwt_str = jwt.unwrap();
        // JWTs are base64-encoded and have 3 dot-separated parts
        assert!(jwt_str.starts_with("ey"));
        assert_eq!(jwt_str.matches('.').count(), 2);
    }

    #[test]
    fn jwt_creation_fails_with_invalid_key() {
        let mut creds = test_service_account_creds();
        creds.private_key = "not-a-valid-key".to_string();
        let auth = test_auth_with_creds(AdcCredentials::ServiceAccount(creds.clone()));
        let result = auth.create_jwt_token(&creds);
        assert!(matches!(result, Err(AuthError::TokenCreation(_))));
    }

    #[tokio::test]
    async fn cached_token_returned_when_valid() {
        let auth = test_auth_with_cached_token(
            AdcCredentials::ServiceAccount(test_service_account_creds()),
            "cached_token_value",
            Instant::now() + Duration::from_secs(3600),
        );

        let token = auth.get_token().await.unwrap();
        assert_eq!(token.token_value, "cached_token_value");
        assert_eq!(token.token_type, "Bearer");

        // Second call should also return cached
        let token2 = auth.get_token().await.unwrap();
        assert_eq!(token2.token_value, "cached_token_value");
    }

    #[tokio::test]
    async fn expired_token_triggers_refresh_attempt() {
        let auth = test_auth_with_cached_token(
            AdcCredentials::ServiceAccount(test_service_account_creds()),
            "expired_token",
            Instant::now() - Duration::from_secs(1),
        );

        // Should fail because the token exchange will fail (no real server)
        let result = auth.get_token().await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn concurrent_token_access_returns_cached() {
        let auth = Arc::new(test_auth_with_cached_token(
            AdcCredentials::ServiceAccount(test_service_account_creds()),
            "concurrent_token",
            Instant::now() + Duration::from_secs(3600),
        ));

        let mut handles = vec![];
        for _ in 0..10 {
            let auth = Arc::clone(&auth);
            handles.push(tokio::spawn(async move { auth.get_token().await.unwrap() }));
        }

        for handle in handles {
            let token = handle.await.unwrap();
            assert_eq!(token.token_value, "concurrent_token");
        }
    }

    #[tokio::test]
    async fn metadata_server_cached_token_returned() {
        // MetadataServer credentials with a pre-cached valid token.
        // The cached token should be returned without hitting the
        // (unreachable) metadata server.
        let auth = test_auth_with_cached_token(
            AdcCredentials::MetadataServer(TokenResponse {
                access_token: "initial_metadata_token".to_string(),
                expires_in: 3600,
                token_type: "Bearer".to_string(),
            }),
            "cached_metadata_token",
            Instant::now() + Duration::from_secs(3600),
        );

        let token = auth.get_token().await.unwrap();
        assert_eq!(token.token_value, "cached_metadata_token");
    }

    #[test]
    fn deserialize_service_account_json() {
        let json = r#"{
            "type": "service_account",
            "client_email": "sa@proj.iam.gserviceaccount.com",
            "private_key": "-----BEGIN RSA PRIVATE KEY-----\nfake\n-----END RSA PRIVATE KEY-----",
            "token_uri": "https://oauth2.googleapis.com/token"
        }"#;

        let creds: AdcCredentials = serde_json::from_str(json).unwrap();
        assert!(matches!(creds, AdcCredentials::ServiceAccount(_)));
    }

    #[test]
    fn deserialize_authorized_user_json() {
        let json = r#"{
            "type": "authorized_user",
            "client_id": "client123",
            "client_secret": "secret456",
            "refresh_token": "refresh789"
        }"#;

        let creds: AdcCredentials = serde_json::from_str(json).unwrap();
        assert!(matches!(creds, AdcCredentials::AuthorizedUser(_)));
        if let AdcCredentials::AuthorizedUser(au) = creds {
            assert_eq!(au.client_id, "client123");
            assert_eq!(au.token_uri, "https://oauth2.googleapis.com/token");
        }
    }
}
