//! Canonical types based on the OpenAI Responses API.
//!
//! These types form the internal representation that all backends
//! convert to/from. For passthrough backends (OpenAI, OpenResponses),
//! the JSON is forwarded largely as-is. For translation backends
//! (Vertex AI), these types are the mid-layer.

use serde::{Deserialize, Serialize};

pub(crate) mod anthropic;

// ── Shared role constants ───────────────────────────────────────────

/// Common role values used across OpenAI and Anthropic APIs.
#[allow(dead_code)]
pub(crate) struct Role;

#[allow(dead_code)]
impl Role {
    pub(crate) const USER: &str = "user";
    pub(crate) const ASSISTANT: &str = "assistant";
    pub(crate) const SYSTEM: &str = "system";
    pub(crate) const TOOL: &str = "tool";
}

/// Well-known JSON field names used when parsing untyped input items.
///
/// These appear in `classify_input_item`, `extract_system_content`,
/// and similar code that operates on `Value` before typed deserialization.
#[allow(dead_code)]
pub(crate) struct Field;

#[allow(dead_code)]
impl Field {
    pub(crate) const ROLE: &str = "role";
    pub(crate) const TYPE: &str = "type";
    pub(crate) const CONTENT: &str = "content";
    pub(crate) const TEXT: &str = "text";
    pub(crate) const FUNCTION: &str = "function";
    pub(crate) const NAME: &str = "name";
    pub(crate) const MESSAGES: &str = "messages";
    pub(crate) const MODEL: &str = "model";
    pub(crate) const STREAM: &str = "stream";
}

// ── Well-known parameter names ──────────────────────────────────────

/// Well-known request parameter names that appear in the `extra` map
/// of both Responses and Chat Completions requests.
///
/// These are the field names clients set (e.g. `temperature`, `max_tokens`)
/// and that format translation code reads when building backend requests.
/// Using constants avoids typos in string keys.
pub(crate) struct Param;

impl Param {
    pub(crate) const TEMPERATURE: &str = "temperature";
    pub(crate) const TOP_P: &str = "top_p";
    pub(crate) const MAX_TOKENS: &str = "max_tokens";
    pub(crate) const MAX_OUTPUT_TOKENS: &str = "max_output_tokens";
    pub(crate) const STOP_SEQUENCES: &str = "stop_sequences";
    pub(crate) const SYSTEM: &str = "system";
    pub(crate) const TOOLS: &str = "tools";
    pub(crate) const TOOL_CHOICE: &str = "tool_choice";
}

// ---------------------------------------------------------------------------
// OpenAI tool types (shared between Responses and Chat Completions APIs)
// ---------------------------------------------------------------------------

/// An OpenAI-format tool definition (used in both Responses and Chat Completions APIs).
///
/// The Responses API puts `name`/`description`/`parameters` at the top level;
/// the Chat Completions API nests them under a `function` object. Both layouts
/// are accepted here so the same struct can parse either format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tool {
    #[serde(default, rename = "type")]
    pub tool_type: String,
    /// Tool name (Responses API format puts name at top level).
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    /// Parameters schema (Responses API format puts parameters at top level).
    #[serde(default)]
    pub parameters: Option<serde_json::Value>,
    /// Nested function definition (Chat Completions format).
    #[serde(default)]
    pub function: Option<ToolFunction>,
}

/// The nested `function` object inside a Chat Completions tool definition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolFunction {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<serde_json::Value>,
}

// ---------------------------------------------------------------------------
// Request types
// ---------------------------------------------------------------------------

/// The input to a Responses API request: either a text string or an
/// array of conversation items (messages, function calls, etc.).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Input {
    /// A single text prompt.
    Text(String),
    /// An array of conversation items.
    Items(Vec<serde_json::Value>),
}

/// A request in the Responses API format.
///
/// This is the canonical request type that flows through the proxy.
/// For passthrough backends, the raw JSON body is forwarded directly.
/// This struct captures the fields needed for routing and inspection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponsesRequest {
    /// The model to use (used for routing to backends).
    pub model: String,

    /// The input messages/content.
    pub input: Input,

    /// Whether to stream the response.
    #[serde(default)]
    pub stream: bool,

    /// All other fields forwarded as-is.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// A request in the Chat Completions API format.
///
/// Accepted on the `/v1/chat/completions` endpoint. The proxy can
/// either convert this to `ResponsesRequest` for backends that need
/// it, or forward the raw JSON for passthrough backends.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionsRequest {
    /// The model to use (used for routing).
    pub model: String,

    /// The conversation messages.
    pub messages: Vec<serde_json::Value>,

    /// Whether to stream the response.
    #[serde(default)]
    pub stream: bool,

    /// All other fields forwarded as-is.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

// ---------------------------------------------------------------------------
// Response types
// ---------------------------------------------------------------------------

/// A response in the Responses API format.
///
/// All fields required by the OpenResponses spec are modeled explicitly
/// so they serialize even when `None` (as JSON `null`). The `#[serde(flatten)]
/// extra` map captures any additional fields for passthrough.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponsesResponse {
    #[serde(default)]
    pub id: String,

    #[serde(default = "default_response_object")]
    pub object: String,

    #[serde(default)]
    pub created_at: i64,

    /// Always serialized (as `null` when `None`) per the spec.
    #[serde(default)]
    pub completed_at: Option<i64>,

    #[serde(default)]
    pub status: String,

    #[serde(default)]
    pub incomplete_details: Option<serde_json::Value>,

    #[serde(default)]
    pub model: String,

    #[serde(default)]
    pub previous_response_id: Option<String>,

    #[serde(default)]
    pub instructions: Option<String>,

    #[serde(default)]
    pub output: Vec<ResponseOutputItem>,

    #[serde(default)]
    pub error: Option<serde_json::Value>,

    #[serde(default)]
    pub tools: Vec<serde_json::Value>,

    #[serde(default = "default_tool_choice")]
    pub tool_choice: serde_json::Value,

    #[serde(default = "default_truncation")]
    pub truncation: String,

    #[serde(default)]
    pub parallel_tool_calls: bool,

    #[serde(default = "default_text_field")]
    pub text: serde_json::Value,

    #[serde(default = "default_top_p")]
    pub top_p: f64,

    #[serde(default)]
    pub presence_penalty: f64,

    #[serde(default)]
    pub frequency_penalty: f64,

    #[serde(default)]
    pub top_logprobs: i64,

    #[serde(default = "default_temperature")]
    pub temperature: f64,

    #[serde(default)]
    pub reasoning: Option<serde_json::Value>,

    /// Always serialized (as JSON `null` when `None`) per the OpenResponses spec.
    /// The schema requires this field to be present.
    #[serde(default)]
    pub usage: Option<Usage>,

    #[serde(default)]
    pub max_output_tokens: Option<i64>,

    #[serde(default)]
    pub max_tool_calls: Option<i64>,

    #[serde(default = "default_true")]
    pub store: bool,

    #[serde(default)]
    pub background: bool,

    #[serde(default = "default_service_tier")]
    pub service_tier: String,

    #[serde(default = "default_empty_object")]
    pub metadata: serde_json::Value,

    #[serde(default)]
    pub user: Option<String>,

    #[serde(default)]
    pub safety_identifier: Option<String>,

    #[serde(default)]
    pub prompt_cache_key: Option<String>,

    /// All other fields.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

fn default_response_object() -> String {
    "response".to_string()
}
fn default_tool_choice() -> serde_json::Value {
    serde_json::json!("auto")
}
fn default_truncation() -> String {
    "disabled".to_string()
}
fn default_text_field() -> serde_json::Value {
    serde_json::json!({"format": {"type": "text"}})
}
fn default_top_p() -> f64 {
    1.0
}
fn default_temperature() -> f64 {
    1.0
}
fn default_true() -> bool {
    true
}
fn default_service_tier() -> String {
    "default".to_string()
}
fn default_empty_object() -> serde_json::Value {
    serde_json::json!({})
}
fn default_completed() -> String {
    "completed".to_string()
}

impl ResponsesResponse {
    /// Build a completed response with all defaultable fields populated
    /// via serde defaults. This avoids repeating the 20+ default fields
    /// at every call site.
    pub fn completed(
        id: String,
        model: String,
        output: Vec<ResponseOutputItem>,
        usage: Option<Usage>,
    ) -> Self {
        // Deserialize from a minimal JSON object so all the
        // `#[serde(default = "…")]` functions run automatically.
        let skeleton = serde_json::json!({
            "id": id,
            "model": model,
            "status": "completed",
            "output": [],
        });
        let mut resp: Self =
            serde_json::from_value(skeleton).expect("skeleton should always deserialize");
        resp.output = output;
        resp.usage = usage;
        resp
    }
}

/// An output item in a Responses API response.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseOutputItem {
    /// A text message from the model.
    Message {
        #[serde(default)]
        id: String,
        #[serde(default = "default_completed")]
        status: String,
        #[serde(default)]
        role: String,
        #[serde(default)]
        content: Vec<ContentBlock>,
        #[serde(flatten)]
        extra: serde_json::Map<String, serde_json::Value>,
    },
    /// A function/tool call.
    #[serde(rename = "function_call")]
    FunctionCall {
        #[serde(default)]
        id: String,
        #[serde(default)]
        call_id: String,
        #[serde(default)]
        name: String,
        #[serde(default)]
        arguments: String,
        #[serde(default = "default_completed")]
        status: String,
        #[serde(flatten)]
        extra: serde_json::Map<String, serde_json::Value>,
    },
    /// Reasoning/thinking output.
    Reasoning {
        #[serde(default)]
        id: String,
        /// Required by the OpenAI spec — always present (possibly empty).
        #[serde(default)]
        summary: Vec<SummaryText>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        encrypted_content: Option<String>,
        #[serde(flatten)]
        extra: serde_json::Map<String, serde_json::Value>,
    },
}

/// A content block within a message output item.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    /// Text output.
    #[serde(rename = "output_text")]
    OutputText {
        #[serde(default)]
        text: String,
        #[serde(default)]
        annotations: Vec<serde_json::Value>,
        #[serde(default)]
        logprobs: Vec<serde_json::Value>,
        #[serde(flatten)]
        extra: serde_json::Map<String, serde_json::Value>,
    },
    /// A refusal from the model.
    Refusal {
        #[serde(default)]
        refusal: String,
    },
}

/// Summary text within reasoning output.
///
/// The OpenAI spec requires `type: "summary_text"` on each summary
/// content block inside a `reasoning` output item.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SummaryText {
    #[serde(default = "default_summary_text_type", rename = "type")]
    pub summary_type: String,
    #[serde(default)]
    pub text: String,
}

fn default_summary_text_type() -> String {
    "summary_text".to_string()
}

/// Details about input token usage.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct InputTokensDetails {
    #[serde(default)]
    pub cached_tokens: i64,
}

/// Details about output token usage.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OutputTokensDetails {
    #[serde(default)]
    pub reasoning_tokens: i64,
}

/// Token usage information.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    #[serde(default)]
    pub input_tokens: i64,
    #[serde(default)]
    pub output_tokens: i64,
    #[serde(default)]
    pub total_tokens: i64,
    #[serde(default)]
    pub input_tokens_details: InputTokensDetails,
    #[serde(default)]
    pub output_tokens_details: OutputTokensDetails,
}

impl Usage {
    /// Create a new `Usage` with sensible defaults for the detail fields.
    pub fn new(input_tokens: i64, output_tokens: i64, total_tokens: i64) -> Self {
        Self {
            input_tokens,
            output_tokens,
            total_tokens,
            input_tokens_details: InputTokensDetails::default(),
            output_tokens_details: OutputTokensDetails::default(),
        }
    }
}

// ---------------------------------------------------------------------------
// Streaming types
// ---------------------------------------------------------------------------

/// An SSE event in the Responses API streaming format.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponsesStreamEvent {
    /// Response object created.
    #[serde(rename = "response.created")]
    ResponseCreated { response: StreamingResponseEnvelope },
    /// Response is being processed.
    #[serde(rename = "response.in_progress")]
    ResponseInProgress { response: StreamingResponseEnvelope },
    /// A new output item was added.
    #[serde(rename = "response.output_item.added")]
    OutputItemAdded {
        output_index: usize,
        item: ResponseOutputItem,
    },
    /// A content part was added to an output item.
    #[serde(rename = "response.content_part.added")]
    ContentPartAdded {
        output_index: usize,
        content_index: usize,
        part: ContentBlock,
    },
    /// A text delta.
    #[serde(rename = "response.output_text.delta")]
    OutputTextDelta {
        output_index: usize,
        content_index: usize,
        delta: String,
    },
    /// Text output is complete.
    #[serde(rename = "response.output_text.done")]
    OutputTextDone {
        output_index: usize,
        content_index: usize,
        text: String,
    },
    /// Function call arguments delta.
    #[serde(rename = "response.function_call_arguments.delta")]
    FunctionCallArgumentsDelta { output_index: usize, delta: String },
    /// Function call arguments complete.
    #[serde(rename = "response.function_call_arguments.done")]
    FunctionCallArgumentsDone {
        output_index: usize,
        arguments: String,
    },
    /// An output item is complete.
    #[serde(rename = "response.output_item.done")]
    OutputItemDone {
        output_index: usize,
        item: ResponseOutputItem,
    },
    /// A content part is complete.
    #[serde(rename = "response.content_part.done")]
    ContentPartDone {
        output_index: usize,
        content_index: usize,
        part: ContentBlock,
    },
    /// Response is complete.
    #[serde(rename = "response.completed")]
    ResponseCompleted { response: StreamingResponseEnvelope },
    /// Response failed.
    #[serde(rename = "response.failed")]
    ResponseFailed { response: StreamingResponseEnvelope },
    /// Error event.
    #[serde(rename = "error")]
    Error {
        message: String,
        #[serde(default)]
        code: Option<String>,
    },
}

// ---------------------------------------------------------------------------
// Responses API stream payload (for serialization / outgoing events)
// ---------------------------------------------------------------------------

/// Lightweight response envelope used inside streaming events.
///
/// Unlike the full `ResponsesResponse`, this only includes the fields
/// that streaming events actually emit, keeping the wire format compact.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamingResponseEnvelope {
    pub id: String,
    pub object: String,
    #[serde(default)]
    pub created_at: i64,
    pub model: String,
    pub status: String,
    pub output: Vec<ResponseOutputItem>,
    /// Always serialized (as `null` when `None`) per the spec.
    pub usage: Option<Usage>,
}

/// A typed Responses API SSE event payload for serialization.
///
/// Each variant maps to an `event: <type>` SSE line. The `#[serde(tag = "type")]`
/// attribute embeds the event type as a `"type"` field in the serialized JSON.
#[allow(dead_code)]
#[derive(Debug, Serialize)]
#[serde(tag = "type")]
pub enum ResponsesStreamPayload {
    #[serde(rename = "response.created")]
    ResponseCreated { response: StreamingResponseEnvelope },

    #[serde(rename = "response.in_progress")]
    ResponseInProgress { response: StreamingResponseEnvelope },

    #[serde(rename = "response.completed")]
    ResponseCompleted { response: StreamingResponseEnvelope },

    #[serde(rename = "response.incomplete")]
    ResponseIncomplete { response: StreamingResponseEnvelope },

    #[serde(rename = "response.failed")]
    ResponseFailed { response: StreamingResponseEnvelope },

    #[serde(rename = "response.output_item.added")]
    OutputItemAdded {
        output_index: u32,
        item: ResponseOutputItem,
    },

    #[serde(rename = "response.output_item.done")]
    OutputItemDone {
        output_index: u32,
        item: ResponseOutputItem,
    },

    #[serde(rename = "response.content_part.added")]
    ContentPartAdded {
        sequence_number: u32,
        item_id: String,
        output_index: u32,
        content_index: u32,
        part: ContentBlock,
    },

    #[serde(rename = "response.content_part.done")]
    ContentPartDone {
        sequence_number: u32,
        item_id: String,
        output_index: u32,
        content_index: u32,
        part: ContentBlock,
    },

    #[serde(rename = "response.output_text.delta")]
    OutputTextDelta {
        sequence_number: u32,
        item_id: String,
        output_index: u32,
        content_index: u32,
        delta: String,
    },

    #[serde(rename = "response.output_text.done")]
    OutputTextDone {
        sequence_number: u32,
        item_id: String,
        output_index: u32,
        content_index: u32,
        text: String,
    },

    #[serde(rename = "response.refusal.delta")]
    RefusalDelta {
        sequence_number: u32,
        item_id: String,
        output_index: u32,
        content_index: u32,
        delta: String,
    },

    #[serde(rename = "response.refusal.done")]
    RefusalDone {
        sequence_number: u32,
        item_id: String,
        output_index: u32,
        content_index: u32,
        refusal: String,
    },

    #[serde(rename = "response.function_call_arguments.delta")]
    FunctionCallArgumentsDelta {
        sequence_number: u32,
        item_id: String,
        output_index: u32,
        delta: String,
    },

    #[serde(rename = "response.function_call_arguments.done")]
    FunctionCallArgumentsDone {
        sequence_number: u32,
        item_id: String,
        output_index: u32,
        arguments: String,
    },
}

impl ResponsesStreamPayload {
    /// The SSE `event:` line value for this payload.
    fn event_type(&self) -> &'static str {
        match self {
            Self::ResponseCreated { .. } => "response.created",
            Self::ResponseInProgress { .. } => "response.in_progress",
            Self::ResponseCompleted { .. } => "response.completed",
            Self::ResponseIncomplete { .. } => "response.incomplete",
            Self::ResponseFailed { .. } => "response.failed",
            Self::OutputItemAdded { .. } => "response.output_item.added",
            Self::OutputItemDone { .. } => "response.output_item.done",
            Self::ContentPartAdded { .. } => "response.content_part.added",
            Self::ContentPartDone { .. } => "response.content_part.done",
            Self::OutputTextDelta { .. } => "response.output_text.delta",
            Self::OutputTextDone { .. } => "response.output_text.done",
            Self::RefusalDelta { .. } => "response.refusal.delta",
            Self::RefusalDone { .. } => "response.refusal.done",
            Self::FunctionCallArgumentsDelta { .. } => "response.function_call_arguments.delta",
            Self::FunctionCallArgumentsDone { .. } => "response.function_call_arguments.done",
        }
    }

    /// Format as an SSE event with both `event:` and `data:` lines.
    pub fn to_sse(&self) -> String {
        format!(
            "event: {}\ndata: {}\n\n",
            self.event_type(),
            serde_json::to_string(self).expect("serialization should not fail")
        )
    }
}

// ---------------------------------------------------------------------------
// Chat Completions response types (for the frontend API)
// ---------------------------------------------------------------------------

/// A response in the Chat Completions API format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionsResponse {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub object: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub choices: Vec<ChatCompletionsChoice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<ChatCompletionsUsage>,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// A choice in a Chat Completions (non-streaming) response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionsChoice {
    pub index: u32,
    pub message: ChatCompletionsMessage,
    pub finish_reason: String,
}

/// A message within a Chat Completions choice.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionsMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChatCompletionsToolCall>>,
}

/// A tool call in a non-streaming Chat Completions response message.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionsToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: ChatCompletionsToolCallFunction,
}

/// Function details within a Chat Completions tool call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionsToolCallFunction {
    pub name: String,
    #[serde(default)]
    pub arguments: String,
}

/// Usage information in a Chat Completions response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionsUsage {
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub total_tokens: i64,
}

// ---------------------------------------------------------------------------
// Chat Completions streaming types
// ---------------------------------------------------------------------------

/// A single SSE chunk in the Chat Completions streaming format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ChatCompletionChunk {
    pub(crate) id: String,
    pub(crate) object: String,
    pub(crate) model: String,
    pub(crate) choices: Vec<ChunkChoice>,
}

/// A choice within a streaming chunk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ChunkChoice {
    pub(crate) index: u32,
    pub(crate) delta: ChunkDelta,
    #[serde(serialize_with = "serialize_null_as_null")]
    pub(crate) finish_reason: Option<String>,
}

/// The delta content within a streaming chunk choice.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tool_calls: Option<Vec<ChunkToolCall>>,
}

/// A tool call entry within a streaming chunk delta.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ChunkToolCall {
    pub(crate) index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "type")]
    pub(crate) call_type: Option<String>,
    pub(crate) function: ChunkToolCallFunction,
}

/// Function details within a streaming tool call chunk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ChunkToolCallFunction {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) arguments: Option<String>,
}

/// Serialize `None` as JSON `null` (serde normally skips it).
fn serialize_null_as_null<S>(value: &Option<String>, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    match value {
        Some(v) => serializer.serialize_str(v),
        None => serializer.serialize_none(),
    }
}

impl ChatCompletionChunk {
    /// Create a role-announcement chunk (the first chunk in a stream).
    pub(crate) fn role_chunk(id: &str, model: &str) -> Self {
        Self {
            id: id.to_string(),
            object: "chat.completion.chunk".to_string(),
            model: model.to_string(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChunkDelta {
                    role: Some(Role::ASSISTANT.to_string()),
                    content: Some(String::new()),
                    tool_calls: None,
                },
                finish_reason: None,
            }],
        }
    }

    /// Create a content-delta chunk.
    pub(crate) fn content_chunk(id: &str, model: &str, text: &str) -> Self {
        Self {
            id: id.to_string(),
            object: "chat.completion.chunk".to_string(),
            model: model.to_string(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChunkDelta {
                    role: None,
                    content: Some(text.to_string()),
                    tool_calls: None,
                },
                finish_reason: None,
            }],
        }
    }

    /// Create a finish chunk with a stop reason.
    pub(crate) fn finish_chunk(id: &str, model: &str, reason: &str) -> Self {
        Self {
            id: id.to_string(),
            object: "chat.completion.chunk".to_string(),
            model: model.to_string(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChunkDelta {
                    role: None,
                    content: None,
                    tool_calls: None,
                },
                finish_reason: Some(reason.to_string()),
            }],
        }
    }

    /// Create a chunk that starts a new tool call (function name + empty args).
    pub(crate) fn tool_call_start_chunk(
        id: &str,
        model: &str,
        tc_index: u32,
        tc_id: &str,
        name: &str,
    ) -> Self {
        Self {
            id: id.to_string(),
            object: "chat.completion.chunk".to_string(),
            model: model.to_string(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChunkDelta {
                    role: None,
                    content: None,
                    tool_calls: Some(vec![ChunkToolCall {
                        index: tc_index,
                        id: Some(tc_id.to_string()),
                        call_type: Some("function".to_string()),
                        function: ChunkToolCallFunction {
                            name: Some(name.to_string()),
                            arguments: Some(String::new()),
                        },
                    }]),
                },
                finish_reason: None,
            }],
        }
    }

    /// Create a chunk with a tool call argument delta.
    pub(crate) fn tool_call_delta_chunk(id: &str, model: &str, tc_index: u32, args: &str) -> Self {
        Self {
            id: id.to_string(),
            object: "chat.completion.chunk".to_string(),
            model: model.to_string(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChunkDelta {
                    role: None,
                    content: None,
                    tool_calls: Some(vec![ChunkToolCall {
                        index: tc_index,
                        id: None,
                        call_type: None,
                        function: ChunkToolCallFunction {
                            name: None,
                            arguments: Some(args.to_string()),
                        },
                    }]),
                },
                finish_reason: None,
            }],
        }
    }
}

/// The SSE terminator line for Chat Completions streaming.
pub(crate) const SSE_DONE: &str = "data: [DONE]\n\n";

/// Format a serializable value as an SSE `data:` line.
pub(crate) fn format_sse_data<T: Serialize>(data: &T) -> String {
    format!(
        "data: {}\n\n",
        serde_json::to_string(data).expect("serialization should not fail")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deserialize_responses_request() {
        let json = r#"{
            "model": "gpt-4o",
            "input": "Tell me a joke",
            "stream": false,
            "temperature": 0.7
        }"#;
        let req: ResponsesRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.model, "gpt-4o");
        assert!(!req.stream);
        assert_eq!(
            req.extra.get("temperature").unwrap(),
            &serde_json::json!(0.7)
        );
    }

    #[test]
    fn serialize_responses_request_roundtrip() {
        let req = ResponsesRequest {
            model: "claude-sonnet-4-20250514".to_string(),
            input: Input::Items(vec![
                serde_json::json!({"role": "user", "content": "Hello"}),
            ]),
            stream: true,
            extra: serde_json::Map::new(),
        };
        let json = serde_json::to_string(&req).unwrap();
        let parsed: ResponsesRequest = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.model, "claude-sonnet-4-20250514");
        assert!(parsed.stream);
    }

    #[test]
    fn deserialize_chat_completions_request() {
        let json = r#"{
            "model": "gpt-4o",
            "messages": [
                {"role": "user", "content": "Hi"}
            ],
            "stream": true,
            "max_tokens": 100
        }"#;
        let req: ChatCompletionsRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.model, "gpt-4o");
        assert!(req.stream);
        assert_eq!(
            req.extra.get("max_tokens").unwrap(),
            &serde_json::json!(100)
        );
    }

    #[test]
    fn deserialize_responses_response() {
        let json = r#"{
            "id": "resp_123",
            "object": "response",
            "model": "gpt-4o",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Hello!"
                        }
                    ]
                }
            ],
            "usage": {
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15
            }
        }"#;
        let resp: ResponsesResponse = serde_json::from_str(json).unwrap();
        assert_eq!(resp.id, "resp_123");
        assert_eq!(resp.status, "completed");
        assert_eq!(resp.output.len(), 1);
        let usage = resp.usage.unwrap();
        assert_eq!(usage.total_tokens, 15);
    }

    #[test]
    fn deserialize_function_call_output() {
        let json = r#"{
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_abc",
            "name": "get_weather",
            "arguments": "{\"location\": \"NYC\"}"
        }"#;
        let item: ResponseOutputItem = serde_json::from_str(json).unwrap();
        match item {
            ResponseOutputItem::FunctionCall {
                name, arguments, ..
            } => {
                assert_eq!(name, "get_weather");
                assert!(arguments.contains("NYC"));
            }
            _ => panic!("Expected FunctionCall"),
        }
    }

    #[test]
    fn deserialize_stream_event_text_delta() {
        let json = r#"{
            "type": "response.output_text.delta",
            "output_index": 0,
            "content_index": 0,
            "delta": "Hello"
        }"#;
        let event: ResponsesStreamEvent = serde_json::from_str(json).unwrap();
        match event {
            ResponsesStreamEvent::OutputTextDelta { delta, .. } => {
                assert_eq!(delta, "Hello");
            }
            _ => panic!("Expected OutputTextDelta"),
        }
    }

    #[test]
    fn deserialize_stream_event_error() {
        let json = r#"{
            "type": "error",
            "message": "Something went wrong",
            "code": "server_error"
        }"#;
        let event: ResponsesStreamEvent = serde_json::from_str(json).unwrap();
        match event {
            ResponsesStreamEvent::Error { message, code } => {
                assert_eq!(message, "Something went wrong");
                assert_eq!(code.unwrap(), "server_error");
            }
            _ => panic!("Expected Error"),
        }
    }

    #[test]
    fn chunk_role_factory_produces_correct_json() {
        let chunk = ChatCompletionChunk::role_chunk("msg_42", "claude-opus-4-6");
        let v = serde_json::to_value(&chunk).unwrap();
        assert_eq!(v["id"], "msg_42");
        assert_eq!(v["object"], "chat.completion.chunk");
        assert_eq!(v["model"], "claude-opus-4-6");
        assert_eq!(v["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(v["choices"][0]["delta"]["content"], "");
        assert!(v["choices"][0]["finish_reason"].is_null());
    }

    #[test]
    fn chunk_content_factory_produces_correct_json() {
        let chunk = ChatCompletionChunk::content_chunk("msg_1", "model-x", "Hello world");
        let v = serde_json::to_value(&chunk).unwrap();
        assert_eq!(v["choices"][0]["delta"]["content"], "Hello world");
        // role should not be present in content chunks
        assert!(v["choices"][0]["delta"].get("role").is_none());
        assert!(v["choices"][0]["finish_reason"].is_null());
    }

    #[test]
    fn chunk_finish_factory_produces_correct_json() {
        let chunk = ChatCompletionChunk::finish_chunk("msg_1", "model-x", "stop");
        let v = serde_json::to_value(&chunk).unwrap();
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        // delta should have no role or content fields
        let delta = v["choices"][0]["delta"].as_object().unwrap();
        assert!(delta.is_empty(), "finish delta should be empty: {delta:?}");
    }

    #[test]
    fn format_sse_data_and_done_constant() {
        let chunk = ChatCompletionChunk::content_chunk("id", "m", "hi");
        let sse = format_sse_data(&chunk);
        assert!(sse.starts_with("data: "));
        assert!(sse.ends_with("\n\n"));
        // Should be valid JSON after stripping the prefix
        let json_str = sse.strip_prefix("data: ").unwrap().trim();
        let _: serde_json::Value = serde_json::from_str(json_str).unwrap();

        assert_eq!(SSE_DONE, "data: [DONE]\n\n");
    }

    #[test]
    fn responses_request_extra_fields_preserved() {
        let json = r#"{
            "model": "gpt-4o",
            "input": "test",
            "temperature": 0.5,
            "max_output_tokens": 1000,
            "tools": [{"type": "function", "name": "f"}]
        }"#;
        let req: ResponsesRequest = serde_json::from_str(json).unwrap();
        assert!(req.extra.contains_key("temperature"));
        assert!(req.extra.contains_key("max_output_tokens"));
        assert!(req.extra.contains_key("tools"));
        // Roundtrip preserves the extra fields
        let serialized = serde_json::to_value(&req).unwrap();
        assert_eq!(serialized["temperature"], 0.5);
        assert_eq!(serialized["max_output_tokens"], 1000);
    }
}
