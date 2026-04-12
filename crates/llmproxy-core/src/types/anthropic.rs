//! Typed representations of the Anthropic Messages API.
//!
//! These structs map directly to the Anthropic wire format used by
//! Vertex AI's `rawPredict` / `streamRawPredict` endpoints for Claude.
//! Using typed deserialization eliminates the need for string-constant
//! field lookups and gives us compile-time guarantees on field names.
//!
//! Reference: <https://docs.anthropic.com/en/api/messages>

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

// ── Tool types ──────────────────────────────────────────────────────

/// An Anthropic-format tool definition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tool {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_schema: Option<Value>,
}

/// Anthropic `tool_choice` values.
///
/// Serializes with `#[serde(tag = "type")]` so `Auto` becomes
/// `{"type": "auto"}`, `Any` becomes `{"type": "any"}`, and
/// `Tool { name }` becomes `{"type": "tool", "name": "..."}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ToolChoice {
    #[serde(rename = "auto")]
    Auto,
    #[serde(rename = "any")]
    Any,
    #[serde(rename = "tool")]
    Tool { name: String },
}

// ── Request types ───────────────────────────────────────────────────

/// An Anthropic Messages API request body.
///
/// Vertex AI requires `anthropic_version` and puts the model in the URL,
/// so `model` is serialized here for construction convenience but must
/// be removed before sending to Vertex AI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Request {
    pub anthropic_version: String,
    /// Model name — included for construction, removed before sending
    /// to Vertex AI (which puts the model in the URL path).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub messages: Vec<Message>,
    pub max_tokens: u32,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Tool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,

    /// Extra fields forwarded as-is.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// The Vertex AI anthropic_version value.
pub const ANTHROPIC_VERSION_VERTEX: &str = "vertex-2023-10-16";

/// Content of an Anthropic message: either a plain text string or
/// an array of typed content blocks.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    /// Plain text content.
    Text(String),
    /// Array of content blocks (text, tool_use, tool_result, etc.).
    Blocks(Vec<MessageContentBlock>),
}

/// A message in an Anthropic request.
///
/// Content can be a plain string or an array of content blocks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: MessageContent,
}

impl Message {
    /// Create a user message with a plain text string.
    pub fn user_text(text: &str) -> Self {
        Self {
            role: "user".to_string(),
            content: MessageContent::Text(text.to_string()),
        }
    }

    /// Create a user message from a vec of typed content blocks.
    pub fn user_blocks(blocks: Vec<MessageContentBlock>) -> Self {
        Self {
            role: "user".to_string(),
            content: MessageContent::Blocks(blocks),
        }
    }

    /// Create an assistant message from a vec of typed content blocks.
    pub fn assistant_blocks(blocks: Vec<MessageContentBlock>) -> Self {
        Self {
            role: "assistant".to_string(),
            content: MessageContent::Blocks(blocks),
        }
    }
}

/// A content block within an Anthropic message (request-side).
///
/// These are the typed representations of the content blocks that appear
/// inside `Message.content` arrays when constructing Anthropic requests.
/// For response parsing, see the separate `ContentBlock` enum.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum MessageContentBlock {
    #[serde(rename = "text")]
    Text { text: String },

    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        /// Tool arguments are always a JSON object per the Anthropic API spec.
        input: Map<String, Value>,
    },

    #[serde(rename = "tool_result")]
    ToolResult { tool_use_id: String, content: Value },
}

// ── Response types ──────────────────────────────────────────────────

/// An Anthropic Messages API response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Response {
    pub id: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub content: Vec<ContentBlock>,
    #[serde(default)]
    pub stop_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,

    /// Extra fields (e.g. `type`, `role`).
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// A content block in an Anthropic response.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ContentBlock {
    #[serde(rename = "text")]
    Text { text: String },

    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        /// Tool arguments are always a JSON object per the Anthropic API spec.
        input: Map<String, Value>,
    },

    /// Extended thinking block (Claude models with extended thinking enabled).
    ///
    /// The `thinking` field contains the model's reasoning text. Claude may
    /// also return a `signature` field for verification purposes.
    #[serde(rename = "thinking")]
    Thinking {
        #[serde(default)]
        thinking: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },

    /// Catch-all for content block types we don't handle yet.
    #[serde(other)]
    Other,
}

/// Token usage in an Anthropic response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: i64,
    pub output_tokens: i64,
}

// ── Streaming event types ───────────────────────────────────────────

/// Known Anthropic SSE event type strings.
///
/// These are matched against the `event:` line in SSE streams from
/// Vertex AI's `streamRawPredict` endpoint.
pub struct EventType;

impl EventType {
    pub const MESSAGE_START: &str = "message_start";
    pub const CONTENT_BLOCK_START: &str = "content_block_start";
    pub const CONTENT_BLOCK_DELTA: &str = "content_block_delta";
    pub const CONTENT_BLOCK_STOP: &str = "content_block_stop";
    pub const MESSAGE_DELTA: &str = "message_delta";
    pub const MESSAGE_STOP: &str = "message_stop";
}

/// Payload of a `message_start` SSE event.
#[derive(Debug, Clone, Deserialize)]
pub struct MessageStartEvent {
    pub message: MessageStartBody,
}

/// The `message` field inside a `message_start` event.
#[derive(Debug, Clone, Deserialize)]
pub struct MessageStartBody {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub usage: Option<MessageStartUsage>,
}

/// Usage information within a `message_start` event.
#[derive(Debug, Clone, Deserialize)]
pub struct MessageStartUsage {
    #[serde(default)]
    pub input_tokens: i64,
}

/// Payload of a `content_block_start` SSE event.
#[derive(Debug, Clone, Deserialize)]
pub struct ContentBlockStartEvent {
    #[serde(default)]
    pub index: u32,
    pub content_block: ContentBlockStart,
}

/// The content block type within a `content_block_start` event.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type")]
pub enum ContentBlockStart {
    #[serde(rename = "text")]
    Text,
    #[serde(rename = "tool_use")]
    ToolUse { id: String, name: String },
    /// Extended thinking block start.
    #[serde(rename = "thinking")]
    Thinking,
    #[serde(other)]
    Other,
}

/// Payload of a `content_block_delta` SSE event.
#[derive(Debug, Clone, Deserialize)]
pub struct ContentBlockDeltaEvent {
    #[serde(default)]
    pub index: u32,
    pub delta: ContentDelta,
}

/// The delta within a `content_block_delta` event.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type")]
pub enum ContentDelta {
    #[serde(rename = "text_delta")]
    TextDelta { text: String },

    #[serde(rename = "input_json_delta")]
    InputJsonDelta { partial_json: String },

    /// Extended thinking delta (incremental reasoning text).
    #[serde(rename = "thinking_delta")]
    ThinkingDelta {
        #[allow(dead_code)]
        thinking: String,
    },

    /// Any other delta type we don't handle yet.
    #[serde(other)]
    Other,
}

/// Payload of a `content_block_stop` SSE event.
#[derive(Debug, Clone, Deserialize)]
pub struct ContentBlockStopEvent {
    #[serde(default)]
    pub index: u32,
}

/// Payload of a `message_delta` SSE event.
#[derive(Debug, Clone, Deserialize)]
pub struct MessageDeltaEvent {
    pub delta: MessageDeltaBody,
    #[serde(default)]
    pub usage: Option<MessageDeltaUsage>,
}

/// Usage information within a `message_delta` event.
#[derive(Debug, Clone, Deserialize)]
pub struct MessageDeltaUsage {
    #[serde(default)]
    pub output_tokens: i64,
}

/// The `delta` field inside a `message_delta` event.
#[derive(Debug, Clone, Deserialize)]
pub struct MessageDeltaBody {
    #[serde(default)]
    pub stop_reason: Option<String>,
}

// ── Stop reason / finish reason mapping ─────────────────────────────

/// Anthropic stop reason values.
pub struct StopReason;

impl StopReason {
    pub const END_TURN: &str = "end_turn";
    pub const STOP_SEQUENCE: &str = "stop_sequence";
    pub const MAX_TOKENS: &str = "max_tokens";
    pub const TOOL_USE: &str = "tool_use";

    /// Map an Anthropic stop reason to a Chat Completions finish reason.
    pub fn to_finish_reason(stop_reason: &str) -> &str {
        match stop_reason {
            Self::END_TURN | Self::STOP_SEQUENCE => "stop",
            Self::MAX_TOKENS => "length",
            Self::TOOL_USE => "tool_calls",
            other => other,
        }
    }
}
