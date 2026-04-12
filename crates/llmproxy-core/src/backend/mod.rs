//! Backend trait and implementations for LLM API providers.

pub(crate) mod openai;
pub(crate) mod openresponses;
pub(crate) mod vertex;

use crate::error::Error;
use crate::types::{ResponsesRequest, ResponsesResponse};
use async_trait::async_trait;
use bytes::Bytes;
use futures::stream::BoxStream;

/// The SSE stream format a backend produces.
///
/// The route handler uses this to decide which translator to apply
/// before sending events to the client.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamFormat {
    /// OpenAI Responses API SSE events (e.g. `response.output_text.delta`).
    /// Produced by OpenAI and OpenResponses backends.
    ResponsesApi,
    /// OpenAI Chat Completions SSE chunks (e.g. `chat.completion.chunk`).
    /// Produced by Vertex AI's OpenAI-compat endpoint for Gemini.
    ChatCompletions,
    /// Anthropic Messages SSE events (e.g. `content_block_delta`).
    /// Produced by Vertex AI's `streamRawPredict` for Claude.
    Anthropic,
}

/// Metadata about a backend instance.
#[derive(Debug, Clone, serde::Serialize)]
pub struct BackendMetadata {
    /// Human-readable name.
    pub name: String,
    /// The kind of backend (for diagnostics).
    pub kind: String,
}

/// A boxed byte stream for SSE streaming responses.
pub type ResponseStream = BoxStream<'static, Result<Bytes, Error>>;

/// Trait implemented by each LLM backend.
///
/// Backends receive requests in the canonical Responses API format
/// and return either a complete response or a byte stream (for SSE).
#[async_trait]
pub trait Backend: Send + Sync {
    /// Process a non-streaming request, returning a typed Responses API response.
    async fn complete(&self, request: &ResponsesRequest) -> Result<ResponsesResponse, Error>;

    /// Process a streaming request, returning an SSE byte stream.
    async fn complete_stream(&self, request: &ResponsesRequest) -> Result<ResponseStream, Error>;

    /// Return metadata about this backend.
    fn metadata(&self) -> BackendMetadata;

    /// The SSE stream format this backend produces for a given model.
    ///
    /// The route handler uses this to apply the correct stream translator.
    fn stream_format(&self, model: &str) -> StreamFormat;
}
