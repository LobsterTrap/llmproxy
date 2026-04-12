//! Format translation for GCP Vertex AI.
//!
//! Claude models on Vertex AI use the Anthropic Messages API format
//! via the `rawPredict` / `streamRawPredict` endpoints. This module
//! converts between the proxy's Responses API types and the Anthropic
//! wire format used by Vertex AI.

use serde::Deserialize;
use serde_json::{Map, Value};

use crate::error::Error;
use crate::types::anthropic::{self, ContentBlock, MessageContent, MessageContentBlock};
use crate::types::{
    ChatCompletionsChoice, ChatCompletionsMessage, ChatCompletionsResponse,
    ChatCompletionsToolCall, ChatCompletionsToolCallFunction, ChatCompletionsUsage, Field, Input,
    Param, ResponseOutputItem, ResponsesRequest, ResponsesResponse, Role, SummaryText, Tool, Usage,
};

// ---------------------------------------------------------------------------
// Typed input item classification and deserialization
// ---------------------------------------------------------------------------

/// The kind of an input item, determined by examining `role` / `type` fields.
enum InputItemKind {
    System,
    User,
    Assistant,
    /// Chat Completions `role: "tool"` message carrying a tool result.
    ToolResult,
    /// Responses API `type: "function_call"` item.
    FunctionCall,
    /// Responses API `type: "function_call_output"` item.
    FunctionCallOutput,
    /// Anything else — passed through as-is.
    Other,
}

/// Classify a raw JSON input item by examining its `role` / `type` fields.
fn classify_input_item(item: &Value) -> InputItemKind {
    let obj = match item.as_object() {
        Some(o) => o,
        None => return InputItemKind::Other,
    };

    match (
        obj.get(Field::ROLE).and_then(|v| v.as_str()),
        obj.get(Field::TYPE).and_then(|v| v.as_str()),
    ) {
        (Some(Role::SYSTEM), _) => InputItemKind::System,
        (Some(Role::USER), _) => InputItemKind::User,
        (Some(Role::ASSISTANT), _) => InputItemKind::Assistant,
        (Some("tool"), _) => InputItemKind::ToolResult,
        (_, Some("function_call")) => InputItemKind::FunctionCall,
        (_, Some("function_call_output")) => InputItemKind::FunctionCallOutput,
        _ => InputItemKind::Other,
    }
}

/// A Chat Completions tool result message (`role: "tool"`).
#[derive(Deserialize)]
struct ToolResultMessage {
    tool_call_id: String,
    #[serde(default)]
    content: Value,
}

/// A Responses API function call output (`type: "function_call_output"`).
#[derive(Deserialize)]
struct FunctionCallOutputItem {
    call_id: String,
    #[serde(default)]
    output: Value,
}

/// A Responses API function call (`type: "function_call"`).
#[derive(Deserialize)]
struct FunctionCallItem {
    #[serde(default)]
    id: String,
    #[serde(default)]
    call_id: Option<String>,
    name: String,
    #[serde(default)]
    arguments: String,
}

/// A Chat Completions assistant message that may contain tool calls.
#[derive(Deserialize)]
struct AssistantMessage {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<AssistantToolCall>,
}

/// A single tool call within an assistant message.
#[derive(Deserialize)]
struct AssistantToolCall {
    #[serde(default)]
    id: String,
    #[serde(default)]
    function: AssistantToolCallFunction,
}

/// The function details within an assistant tool call.
#[derive(Default, Deserialize)]
struct AssistantToolCallFunction {
    #[serde(default)]
    name: String,
    #[serde(default)]
    arguments: String,
}

/// Convert a Responses API request into an Anthropic Messages API
/// request body suitable for Vertex AI's `rawPredict` endpoint.
///
/// The model name is removed from the body (it's in the URL instead),
/// and `anthropic_version` is injected.
impl TryFrom<&ResponsesRequest> for anthropic::Request {
    type Error = Error;

    fn try_from(req: &ResponsesRequest) -> Result<Self, Error> {
        let input = &req.input;
        let stream = req.stream;
        let extra = &req.extra;

        // Build the Anthropic messages from the input, extracting any
        // system messages into the top-level `system` parameter and
        // converting tool-related items to Anthropic format.
        let conv = AnthropicConversation::from_input(input)?;

        let mut request = anthropic::Request {
            anthropic_version: anthropic::ANTHROPIC_VERSION_VERTEX.to_string(),
            model: None,
            messages: conv.messages,
            max_tokens: 4096,
            system: conv.system,
            temperature: None,
            top_p: None,
            stop_sequences: None,
            stream: if stream { Some(true) } else { None },
            tools: None,
            tool_choice: None,
            extra: Map::new(),
        };

        // If no system was extracted from messages, check extra fields.
        if request.system.is_none() {
            if let Some(Value::String(s)) = extra.get(Param::SYSTEM) {
                request.system = Some(s.clone());
            } else if let Some(v) = extra.get(Param::SYSTEM) {
                request.system = Some(v.to_string());
            }
        }

        // Copy over supported extra fields.
        if let Some(v) = extra
            .get(Param::MAX_OUTPUT_TOKENS)
            .or(extra.get(Param::MAX_TOKENS))
            && let Some(n) = v.as_u64()
        {
            request.max_tokens = n as u32;
        }
        if let Some(v) = extra.get(Param::TEMPERATURE) {
            request.temperature = v.as_f64();
        }
        if let Some(v) = extra.get(Param::TOP_P) {
            request.top_p = v.as_f64();
        }
        if let Some(v) = extra.get(Param::STOP_SEQUENCES)
            && let Ok(seqs) = serde_json::from_value::<Vec<String>>(v.clone())
        {
            request.stop_sequences = Some(seqs);
        }

        // Convert tools from OpenAI format to Anthropic format.
        // OpenAI: {type: "function", name: "...", parameters: {...}}
        // Anthropic: {name: "...", description: "...", input_schema: {...}}
        if let Some(tools_val) = extra.get(Param::TOOLS) {
            let openai_tools: Vec<Tool> = serde_json::from_value(tools_val.clone())
                .map_err(|e| Error::RequestFailed(format!("Invalid tools array: {e}")))?;
            let anthropic_tools: Vec<anthropic::Tool> = openai_tools
                .iter()
                .filter_map(|t| {
                    // Handle both Responses API format (name at top level)
                    // and Chat Completions format (nested under function).
                    let (name, desc, params) = if let Some(f) = &t.function {
                        (
                            t.name.as_deref().unwrap_or(&f.name),
                            t.description.as_deref().or(f.description.as_deref()),
                            t.parameters.as_ref().or(f.parameters.as_ref()),
                        )
                    } else {
                        (
                            t.name.as_deref()?,
                            t.description.as_deref(),
                            t.parameters.as_ref(),
                        )
                    };
                    Some(anthropic::Tool {
                        name: name.to_string(),
                        description: desc.map(String::from),
                        input_schema: params.cloned(),
                    })
                })
                .collect();
            if !anthropic_tools.is_empty() {
                request.tools = Some(anthropic_tools);
            }
        }

        // Convert tool_choice from OpenAI format to Anthropic format.
        // OpenAI: "auto" | "required" | "none" | {type: "function", function: {name: "..."}}
        // Anthropic: {type: "auto"} | {type: "any"} | {type: "tool", name: "..."}
        if let Some(tc) = extra.get(Param::TOOL_CHOICE) {
            request.tool_choice = Some(match tc.as_str() {
                Some("auto") => anthropic::ToolChoice::Auto,
                Some("required") => anthropic::ToolChoice::Any,
                Some("none") => {
                    // Anthropic has no "none" — just omit tools instead.
                    request.tools = None;
                    anthropic::ToolChoice::Auto
                }
                _ => {
                    // Object form: {type: "function", function: {name: "..."}}
                    if let Some(name) = tc
                        .get(Field::FUNCTION)
                        .and_then(|f| f.get(Field::NAME))
                        .and_then(|n| n.as_str())
                    {
                        anthropic::ToolChoice::Tool {
                            name: name.to_string(),
                        }
                    } else {
                        anthropic::ToolChoice::Auto
                    }
                }
            });
        }

        Ok(request)
    }
}

/// The messages and system prompt extracted from an OpenAI-format input,
/// ready to be used in an Anthropic Messages API request.
///
/// The Anthropic API requires `system` as a top-level parameter rather
/// than a message role, so we separate it during conversion.
#[derive(Debug)]
struct AnthropicConversation {
    messages: Vec<anthropic::Message>,
    system: Option<String>,
}

impl AnthropicConversation {
    /// Convert OpenAI-format input (string or array of messages) into
    /// Anthropic messages and an optional system prompt.
    ///
    /// Handles Chat Completions `role: "tool"` messages, Responses API
    /// `function_call` / `function_call_output` items, and system messages.
    fn from_input(input: &Input) -> Result<Self, Error> {
        match input {
            Input::Text(s) => Ok(Self {
                messages: vec![anthropic::Message::user_text(s)],
                system: None,
            }),
            Input::Items(items) => {
                let mut conv = Self {
                    messages: Vec::new(),
                    system: None,
                };
                let mut system_parts = Vec::new();

                for item in items {
                    match classify_input_item(item) {
                        InputItemKind::System => {
                            conv.extract_system_content(item, &mut system_parts);
                        }

                        InputItemKind::ToolResult => {
                            let tr: ToolResultMessage = serde_json::from_value(item.clone())
                                .map_err(|e| {
                                    Error::RequestFailed(format!(
                                        "Invalid tool result message: {e}"
                                    ))
                                })?;
                            conv.append_to_user(MessageContentBlock::ToolResult {
                                tool_use_id: tr.tool_call_id,
                                content: tr.content,
                            });
                        }

                        InputItemKind::FunctionCallOutput => {
                            let fco: FunctionCallOutputItem = serde_json::from_value(item.clone())
                                .map_err(|e| {
                                    Error::RequestFailed(format!(
                                        "Invalid function_call_output item: {e}"
                                    ))
                                })?;
                            conv.append_to_user(MessageContentBlock::ToolResult {
                                tool_use_id: fco.call_id,
                                content: fco.output,
                            });
                        }

                        InputItemKind::FunctionCall => {
                            let fc: FunctionCallItem = serde_json::from_value(item.clone())
                                .map_err(|e| {
                                    Error::RequestFailed(format!("Invalid function_call item: {e}"))
                                })?;
                            let input: Map<String, Value> = serde_json::from_str(&fc.arguments)
                                .map_err(|e| {
                                    Error::RequestFailed(format!(
                                        "Invalid JSON in function_call arguments: {e}"
                                    ))
                                })?;
                            conv.append_to_assistant(MessageContentBlock::ToolUse {
                                id: fc.call_id.unwrap_or(fc.id),
                                name: fc.name,
                                input,
                            });
                        }

                        InputItemKind::Assistant => {
                            conv.push_assistant_item(item)?;
                        }

                        InputItemKind::User | InputItemKind::Other => {
                            let msg: anthropic::Message = serde_json::from_value(item.clone())
                                .map_err(|e| {
                                    Error::RequestFailed(format!("Invalid message: {e}"))
                                })?;
                            conv.messages.push(msg);
                        }
                    }
                }

                conv.system = if system_parts.is_empty() {
                    None
                } else {
                    Some(system_parts.join("\n"))
                };

                if conv.messages.is_empty() {
                    conv.messages.push(anthropic::Message::user_text(""));
                }

                Ok(conv)
            }
        }
    }

    /// Extract text from a system message's `content` field (string or array).
    fn extract_system_content(&self, item: &Value, system_parts: &mut Vec<String>) {
        if let Some(content) = item.get(Field::CONTENT) {
            match content {
                Value::String(s) => system_parts.push(s.clone()),
                Value::Array(parts) => {
                    for part in parts {
                        if let Some(text) = part.get(Field::TEXT).and_then(|v| v.as_str()) {
                            system_parts.push(text.to_string());
                        }
                    }
                }
                _ => system_parts.push(content.to_string()),
            }
        }
    }

    /// Convert a Chat Completions assistant message (possibly containing
    /// `tool_calls`) and append it to the messages list.
    fn push_assistant_item(&mut self, item: &Value) -> Result<(), Error> {
        if let Ok(am) = serde_json::from_value::<AssistantMessage>(item.clone())
            && !am.tool_calls.is_empty()
        {
            let mut content_blocks: Vec<MessageContentBlock> = Vec::new();
            if let Some(text) = &am.content
                && !text.is_empty()
            {
                content_blocks.push(MessageContentBlock::Text { text: text.clone() });
            }
            for tc in &am.tool_calls {
                let input: Map<String, Value> = serde_json::from_str(&tc.function.arguments)
                    .map_err(|e| {
                        Error::RequestFailed(format!(
                            "Invalid JSON in tool_call arguments for '{}': {e}",
                            tc.function.name
                        ))
                    })?;
                content_blocks.push(MessageContentBlock::ToolUse {
                    id: tc.id.clone(),
                    name: tc.function.name.clone(),
                    input,
                });
            }
            if content_blocks.is_empty() {
                return Ok(());
            }
            self.messages
                .push(anthropic::Message::assistant_blocks(content_blocks));
            return Ok(());
        }
        let msg: anthropic::Message = serde_json::from_value(item.clone())
            .map_err(|e| Error::RequestFailed(format!("Invalid assistant message: {e}")))?;
        self.messages.push(msg);
        Ok(())
    }

    /// Append a content block to the last user message, or create a new one.
    fn append_to_user(&mut self, block: MessageContentBlock) {
        if let Some(last) = self.messages.last_mut()
            && last.role == Role::USER
            && let MessageContent::Blocks(ref mut blocks) = last.content
        {
            blocks.push(block);
            return;
        }
        self.messages
            .push(anthropic::Message::user_blocks(vec![block]));
    }

    /// Append a content block to the last assistant message, or create a new one.
    fn append_to_assistant(&mut self, block: MessageContentBlock) {
        if let Some(last) = self.messages.last_mut()
            && last.role == Role::ASSISTANT
            && let MessageContent::Blocks(ref mut blocks) = last.content
        {
            blocks.push(block);
            return;
        }
        self.messages
            .push(anthropic::Message::assistant_blocks(vec![block]));
    }
}

/// Convert an Anthropic Messages API response into a Responses API
/// response body.
impl TryFrom<&anthropic::Response> for ResponsesResponse {
    type Error = Error;

    fn try_from(resp: &anthropic::Response) -> Result<Self, Error> {
        // Build output items from typed content blocks.
        let mut output = Vec::new();
        let mut text_parts = Vec::new();
        let mut thinking_summary = Vec::new();

        for block in &resp.content {
            match block {
                ContentBlock::Text { text } => {
                    text_parts.push(crate::types::ContentBlock::OutputText {
                        text: text.clone(),
                        annotations: vec![],
                        logprobs: vec![],
                        extra: Map::new(),
                    });
                }
                ContentBlock::ToolUse { id, name, input } => {
                    let arguments = serde_json::to_string(input).map_err(|e| {
                        Error::RequestFailed(format!("Failed to serialize tool input: {e}"))
                    })?;
                    output.push(ResponseOutputItem::FunctionCall {
                        id: id.clone(),
                        call_id: id.clone(),
                        name: name.clone(),
                        arguments,
                        status: "completed".to_string(),
                        extra: Map::new(),
                    });
                }
                ContentBlock::Thinking { thinking, .. } => {
                    // Map Anthropic's thinking block to a Responses API
                    // reasoning output item with a summary_text entry.
                    if !thinking.is_empty() {
                        thinking_summary.push(SummaryText {
                            summary_type: "summary_text".to_string(),
                            text: thinking.clone(),
                        });
                    }
                }
                ContentBlock::Other => {}
            }
        }

        // Emit reasoning output item before the text message if there
        // was any thinking content.
        if !thinking_summary.is_empty() {
            output.push(ResponseOutputItem::Reasoning {
                id: format!("rs_{}", resp.id.trim_start_matches("msg_")),
                summary: thinking_summary,
                encrypted_content: None,
                extra: Map::new(),
            });
        }

        if !text_parts.is_empty() {
            // Insert text message after reasoning but before tool calls.
            let insert_pos = output
                .iter()
                .position(|item| matches!(item, ResponseOutputItem::FunctionCall { .. }))
                .unwrap_or(output.len());
            output.insert(
                insert_pos,
                ResponseOutputItem::Message {
                    id: format!("msg_{}", resp.id.trim_start_matches("msg_")),
                    role: Role::ASSISTANT.to_string(),
                    status: "completed".to_string(),
                    content: text_parts,
                    extra: Map::new(),
                },
            );
        }

        let usage = resp.usage.as_ref().map(|u| {
            Usage::new(
                u.input_tokens,
                u.output_tokens,
                u.input_tokens + u.output_tokens,
            )
        });

        Ok(ResponsesResponse::completed(
            resp.id.clone(),
            resp.model.clone(),
            output,
            usage,
        ))
    }
}

/// Convert a Chat Completions response to Responses API format.
///
/// Used for Gemini models routed through Vertex AI's OpenAI-compatible
/// endpoint, which returns standard Chat Completions JSON.
impl From<&ChatCompletionsResponse> for ResponsesResponse {
    fn from(resp: &ChatCompletionsResponse) -> Self {
        let mut output = Vec::new();

        for choice in &resp.choices {
            let mut content_parts = Vec::new();
            let content_text = choice.message.content.as_deref().unwrap_or("");
            if !content_text.is_empty() {
                content_parts.push(crate::types::ContentBlock::OutputText {
                    text: content_text.to_string(),
                    annotations: vec![],
                    logprobs: vec![],
                    extra: Map::new(),
                });
            }

            // Extract tool calls from the typed struct.
            if let Some(tool_calls) = &choice.message.tool_calls {
                for tc in tool_calls {
                    output.push(ResponseOutputItem::FunctionCall {
                        id: tc.id.clone(),
                        call_id: tc.id.clone(),
                        name: tc.function.name.clone(),
                        arguments: tc.function.arguments.clone(),
                        status: "completed".to_string(),
                        extra: Map::new(),
                    });
                }
            }

            if !content_parts.is_empty() {
                output.insert(
                    0,
                    ResponseOutputItem::Message {
                        id: format!("msg_{}", resp.id),
                        role: Role::ASSISTANT.to_string(),
                        status: "completed".to_string(),
                        content: content_parts,
                        extra: Map::new(),
                    },
                );
            }
        }

        let usage = resp
            .usage
            .as_ref()
            .map(|u| Usage::new(u.prompt_tokens, u.completion_tokens, u.total_tokens));

        ResponsesResponse::completed(resp.id.clone(), resp.model.clone(), output, usage)
    }
}

/// Convert a Responses API response to Chat Completions format.
///
/// Extracts text from `Message` output items and tool calls from
/// `FunctionCall` output items, mapping them to the Chat Completions
/// response structure.
impl From<&ResponsesResponse> for ChatCompletionsResponse {
    fn from(resp: &ResponsesResponse) -> Self {
        let mut content_parts = Vec::new();
        let mut tool_calls = Vec::new();

        for item in &resp.output {
            match item {
                ResponseOutputItem::Message { content, .. } => {
                    for block in content {
                        match block {
                            crate::types::ContentBlock::OutputText { text, .. } => {
                                content_parts.push(text.as_str());
                            }
                            crate::types::ContentBlock::Refusal { refusal } => {
                                content_parts.push(refusal.as_str());
                            }
                        }
                    }
                }
                ResponseOutputItem::FunctionCall {
                    call_id,
                    name,
                    arguments,
                    ..
                } => {
                    tool_calls.push(ChatCompletionsToolCall {
                        id: call_id.clone(),
                        call_type: "function".to_string(),
                        function: ChatCompletionsToolCallFunction {
                            name: name.clone(),
                            arguments: arguments.clone(),
                        },
                    });
                }
                // Reasoning items have no Chat Completions equivalent.
                _ => {}
            }
        }

        let content_text: String = content_parts.concat();
        let id = if resp.id.is_empty() {
            "chatcmpl-unknown".to_string()
        } else {
            resp.id.clone()
        };
        let model = resp.model.clone();

        let usage = resp.usage.as_ref().map(|u| ChatCompletionsUsage {
            prompt_tokens: u.input_tokens,
            completion_tokens: u.output_tokens,
            total_tokens: u.total_tokens,
        });

        let finish_reason = if tool_calls.is_empty() {
            "stop"
        } else {
            "tool_calls"
        };

        ChatCompletionsResponse {
            id,
            object: "chat.completion".to_string(),
            model,
            choices: vec![ChatCompletionsChoice {
                index: 0,
                message: ChatCompletionsMessage {
                    role: Role::ASSISTANT.to_string(),
                    content: Some(content_text),
                    tool_calls: if tool_calls.is_empty() {
                        None
                    } else {
                        Some(tool_calls)
                    },
                },
                finish_reason: finish_reason.to_string(),
            }],
            usage,
            extra: serde_json::Map::new(),
        }
    }
}

/// Parse a model name, stripping provider prefixes and deployment suffixes.
///
/// Examples:
/// - `"google-vertex-anthropic/claude-opus-4-6@default"` -> `"claude-opus-4-6"`
/// - `"claude-sonnet-4-20250514"` -> `"claude-sonnet-4-20250514"`
/// - `"gemini-2.5-pro"` -> `"gemini-2.5-pro"`
pub(crate) fn parse_model_name(model: &str) -> &str {
    let model = model
        .rsplit_once('/')
        .map(|(_, name)| name)
        .unwrap_or(model);

    model.split_once('@').map(|(name, _)| name).unwrap_or(model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Build a `ResponsesRequest` from the given `Input` and convert it
    /// to a serialized `Value` via `TryFrom`.
    fn try_anthropic_request(
        input: Input,
        stream: bool,
        extra: &Map<String, Value>,
    ) -> Result<Value, Error> {
        let req = ResponsesRequest {
            model: "claude".to_string(),
            input,
            stream,
            extra: extra.clone(),
        };
        let anthropic_req = anthropic::Request::try_from(&req)?;
        Ok(serde_json::to_value(&anthropic_req).expect("serialization should not fail"))
    }

    #[test]
    fn parse_model_name_with_prefix_and_suffix() {
        assert_eq!(
            parse_model_name("google-vertex-anthropic/claude-opus-4-6@default"),
            "claude-opus-4-6"
        );
    }

    #[test]
    fn parse_model_name_with_prefix_only() {
        assert_eq!(
            parse_model_name("google-vertex/gemini-2.5-pro"),
            "gemini-2.5-pro"
        );
    }

    #[test]
    fn parse_model_name_plain() {
        assert_eq!(
            parse_model_name("claude-sonnet-4-20250514"),
            "claude-sonnet-4-20250514"
        );
    }

    #[test]
    fn parse_model_name_with_suffix_only() {
        assert_eq!(parse_model_name("gemini-2.5-pro@latest"), "gemini-2.5-pro");
    }

    #[test]
    fn responses_to_anthropic_string_input() {
        let body = try_anthropic_request(
            Input::Text("Hello, Claude!".to_string()),
            false,
            &Map::new(),
        )
        .unwrap();
        assert_eq!(body["anthropic_version"], "vertex-2023-10-16");
        assert!(body.get("model").is_none()); // model removed
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"], "Hello, Claude!");
        assert!(body.get("stream").is_none());
    }

    #[test]
    fn responses_to_anthropic_messages_input() {
        let input = Input::Items(vec![
            json!({"role": "user", "content": "Hi"}),
            json!({"role": "assistant", "content": "Hello!"}),
            json!({"role": "user", "content": "How are you?"}),
        ]);
        let body = try_anthropic_request(input, false, &Map::new()).unwrap();
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0]["role"], "user");
        assert_eq!(messages[2]["content"], "How are you?");
    }

    #[test]
    fn responses_to_anthropic_streaming() {
        let body =
            try_anthropic_request(Input::Text("test".to_string()), true, &Map::new()).unwrap();
        assert_eq!(body["stream"], true);
    }

    #[test]
    fn responses_to_anthropic_extra_fields() {
        let mut extra = Map::new();
        extra.insert("temperature".to_string(), json!(0.5));
        extra.insert("max_output_tokens".to_string(), json!(2048));

        let body = try_anthropic_request(Input::Text("test".to_string()), false, &extra).unwrap();
        assert_eq!(body["temperature"], 0.5);
        assert_eq!(body["max_tokens"], 2048); // max_output_tokens -> max_tokens
    }

    #[test]
    fn responses_to_anthropic_tools_converted() {
        let mut extra = Map::new();
        extra.insert(
            "tools".to_string(),
            json!([{
                "type": "function",
                "name": "get_weather",
                "description": "Get weather for a location",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"]
                }
            }]),
        );
        extra.insert("tool_choice".to_string(), json!("auto"));

        let body = try_anthropic_request(Input::Text("test".to_string()), false, &extra).unwrap();

        // Tools converted: parameters → input_schema, type stripped
        let tools = body["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["name"], "get_weather");
        assert_eq!(tools[0]["description"], "Get weather for a location");
        assert!(tools[0].get("type").is_none()); // no "function" type
        assert!(tools[0].get("parameters").is_none()); // renamed
        assert_eq!(tools[0]["input_schema"]["type"], "object");
        assert_eq!(tools[0]["input_schema"]["required"][0], "location");

        // tool_choice converted: "auto" → {type: "auto"}
        assert_eq!(body["tool_choice"]["type"], "auto");
    }

    #[test]
    fn responses_to_anthropic_tools_chat_completions_format() {
        // Chat Completions uses nested {type: "function", function: {name, ...}}
        let mut extra = Map::new();
        extra.insert(
            "tools".to_string(),
            json!([{
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search the web",
                    "parameters": {"type": "object", "properties": {}}
                }
            }]),
        );
        extra.insert(
            "tool_choice".to_string(),
            json!({"type": "function", "function": {"name": "search"}}),
        );

        let body = try_anthropic_request(Input::Text("test".to_string()), false, &extra).unwrap();
        let tools = body["tools"].as_array().unwrap();
        assert_eq!(tools[0]["name"], "search");
        assert_eq!(tools[0]["input_schema"]["type"], "object");

        // Specific tool choice: {type: "tool", name: "search"}
        assert_eq!(body["tool_choice"]["type"], "tool");
        assert_eq!(body["tool_choice"]["name"], "search");
    }

    #[test]
    fn responses_to_anthropic_tool_choice_required() {
        let mut extra = Map::new();
        extra.insert(
            "tools".to_string(),
            json!([{"name": "t", "parameters": {}}]),
        );
        extra.insert("tool_choice".to_string(), json!("required"));

        let body = try_anthropic_request(Input::Text("test".to_string()), false, &extra).unwrap();
        // "required" → {type: "any"} in Anthropic
        assert_eq!(body["tool_choice"]["type"], "any");
    }

    #[test]
    fn anthropic_to_responses_text_response() {
        let anthropic = json!({
            "id": "msg_abc123",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-4-20250514",
            "content": [
                {"type": "text", "text": "Hello! I'm Claude."}
            ],
            "usage": {
                "input_tokens": 10,
                "output_tokens": 15
            }
        });

        let parsed: anthropic::Response = serde_json::from_value(anthropic).unwrap();
        let resp = ResponsesResponse::try_from(&parsed).unwrap();
        assert_eq!(resp.id, "msg_abc123");
        assert_eq!(resp.object, "response");
        assert_eq!(resp.model, "claude-opus-4-20250514");
        assert_eq!(resp.status, "completed");

        // Check the message output item.
        match &resp.output[0] {
            crate::types::ResponseOutputItem::Message { content, role, .. } => {
                assert_eq!(role, "assistant");
                match &content[0] {
                    crate::types::ContentBlock::OutputText { text, .. } => {
                        assert_eq!(text, "Hello! I'm Claude.");
                    }
                    other => panic!("Expected OutputText, got {other:?}"),
                }
            }
            other => panic!("Expected Message, got {other:?}"),
        }

        let usage = resp.usage.unwrap();
        assert_eq!(usage.input_tokens, 10);
        assert_eq!(usage.output_tokens, 15);
        assert_eq!(usage.total_tokens, 25);
    }

    #[test]
    fn anthropic_to_responses_tool_use() {
        let anthropic = json!({
            "id": "msg_xyz",
            "model": "claude-opus-4-20250514",
            "content": [
                {"type": "text", "text": "Let me check the weather."},
                {
                    "type": "tool_use",
                    "id": "tool_1",
                    "name": "get_weather",
                    "input": {"location": "NYC"}
                }
            ],
            "usage": {"input_tokens": 20, "output_tokens": 30}
        });

        let parsed: anthropic::Response = serde_json::from_value(anthropic).unwrap();
        let resp = ResponsesResponse::try_from(&parsed).unwrap();
        assert_eq!(resp.output.len(), 2);
        assert!(matches!(
            &resp.output[0],
            crate::types::ResponseOutputItem::Message { .. }
        ));
        match &resp.output[1] {
            crate::types::ResponseOutputItem::FunctionCall { name, .. } => {
                assert_eq!(name, "get_weather");
            }
            other => panic!("Expected FunctionCall, got {other:?}"),
        }
    }

    #[test]
    fn anthropic_to_responses_parse_error() {
        // A non-object value should fail to deserialize into anthropic::Response.
        let bad = json!("just a string");
        let result: Result<anthropic::Response, _> = serde_json::from_value(bad);
        assert!(result.is_err(), "expected deserialization to fail");
    }

    #[test]
    fn chat_completions_to_responses_text() {
        let chat = json!({
            "id": "chatcmpl-abc",
            "object": "chat.completion",
            "model": "google/gemini-2.5-pro",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello from Gemini!"
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 8,
                "total_tokens": 13
            }
        });

        let parsed: ChatCompletionsResponse = serde_json::from_value(chat).unwrap();
        let resp = ResponsesResponse::from(&parsed);
        assert_eq!(resp.id, "chatcmpl-abc");
        assert_eq!(resp.object, "response");
        assert_eq!(resp.model, "google/gemini-2.5-pro");
        assert_eq!(resp.status, "completed");

        match &resp.output[0] {
            ResponseOutputItem::Message {
                id, role, content, ..
            } => {
                assert_eq!(id, "msg_chatcmpl-abc");
                assert_eq!(role, "assistant");
                match &content[0] {
                    crate::types::ContentBlock::OutputText { text, .. } => {
                        assert_eq!(text, "Hello from Gemini!");
                    }
                    other => panic!("Expected OutputText, got {other:?}"),
                }
            }
            other => panic!("Expected Message, got {other:?}"),
        }

        let usage = resp.usage.unwrap();
        assert_eq!(usage.input_tokens, 5);
        assert_eq!(usage.output_tokens, 8);
        assert_eq!(usage.total_tokens, 13);
    }

    #[test]
    fn chat_completions_to_responses_with_tool_calls() {
        let chat = json!({
            "id": "chatcmpl-tools",
            "model": "google/gemini-2.5-pro",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Let me look that up.",
                    "tool_calls": [{
                        "id": "call_123",
                        "type": "function",
                        "function": {
                            "name": "search",
                            "arguments": "{\"query\": \"weather\"}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });

        let parsed: ChatCompletionsResponse = serde_json::from_value(chat).unwrap();
        let resp = ResponsesResponse::from(&parsed);
        assert_eq!(resp.output.len(), 2);

        // First output: message with text
        match &resp.output[0] {
            ResponseOutputItem::Message { content, .. } => match &content[0] {
                crate::types::ContentBlock::OutputText { text, .. } => {
                    assert_eq!(text, "Let me look that up.");
                }
                other => panic!("Expected OutputText, got {other:?}"),
            },
            other => panic!("Expected Message, got {other:?}"),
        }

        // Second output: function call
        match &resp.output[1] {
            ResponseOutputItem::FunctionCall {
                call_id,
                name,
                arguments,
                ..
            } => {
                assert_eq!(call_id, "call_123");
                assert_eq!(name, "search");
                assert_eq!(arguments, "{\"query\": \"weather\"}");
            }
            other => panic!("Expected FunctionCall, got {other:?}"),
        }
    }

    #[test]
    fn chat_completions_to_responses_no_usage() {
        let chat = json!({
            "id": "chatcmpl-no-usage",
            "model": "google/gemini-2.5-pro",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop"
            }]
        });

        let parsed: ChatCompletionsResponse = serde_json::from_value(chat).unwrap();
        let resp = ResponsesResponse::from(&parsed);
        assert_eq!(resp.status, "completed");
        assert!(resp.usage.is_none());
    }

    #[test]
    fn chat_completions_to_responses_parse_error() {
        // A non-object value should fail to deserialize into ChatCompletionsResponse.
        let bad = json!("just a string");
        let result: Result<ChatCompletionsResponse, _> = serde_json::from_value(bad);
        assert!(result.is_err(), "expected deserialization to fail");
    }

    #[test]
    fn tool_role_converted_to_tool_result() {
        let input = Input::Items(vec![
            json!({"role": "user", "content": "check weather"}),
            json!({"role": "assistant", "content": "I'll check."}),
            json!({"role": "tool", "tool_call_id": "call_1", "content": "sunny 72F"}),
        ]);
        let conv = AnthropicConversation::from_input(&input).unwrap();
        assert_eq!(conv.messages.len(), 3);
        let last = conv.messages.last().unwrap();
        assert_eq!(last.role, "user");
        if let MessageContent::Blocks(blocks) = &last.content {
            let content = serde_json::to_value(&blocks[0]).unwrap();
            assert_eq!(content["type"], "tool_result");
            assert_eq!(content["tool_use_id"], "call_1");
            assert_eq!(content["content"], "sunny 72F");
        } else {
            panic!("Expected Blocks content");
        }
    }

    #[test]
    fn function_call_output_converted_to_tool_result() {
        let input = Input::Items(vec![
            json!({"role": "user", "content": "read /etc/hostname"}),
            json!({"type": "function_call", "call_id": "c1", "name": "read_file", "arguments": "{\"path\":\"/etc/hostname\"}"}),
            json!({"type": "function_call_output", "call_id": "c1", "output": "myhost"}),
        ]);
        let conv = AnthropicConversation::from_input(&input).unwrap();
        assert_eq!(conv.messages.len(), 3);
        // function_call → assistant message with tool_use
        assert_eq!(conv.messages[1].role, "assistant");
        if let MessageContent::Blocks(blocks) = &conv.messages[1].content {
            let content1 = serde_json::to_value(&blocks[0]).unwrap();
            assert_eq!(content1["type"], "tool_use");
            assert_eq!(content1["name"], "read_file");
            assert_eq!(content1["input"]["path"], "/etc/hostname");
        } else {
            panic!("Expected Blocks content");
        }
        // function_call_output → user message with tool_result
        assert_eq!(conv.messages[2].role, "user");
        if let MessageContent::Blocks(blocks) = &conv.messages[2].content {
            let content2 = serde_json::to_value(&blocks[0]).unwrap();
            assert_eq!(content2["type"], "tool_result");
            assert_eq!(content2["tool_use_id"], "c1");
            assert_eq!(content2["content"], "myhost");
        } else {
            panic!("Expected Blocks content");
        }
    }

    #[test]
    fn consecutive_tool_results_grouped() {
        let input = Input::Items(vec![
            json!({"role": "user", "content": "do two things"}),
            json!({"type": "function_call_output", "call_id": "c1", "output": "result1"}),
            json!({"type": "function_call_output", "call_id": "c2", "output": "result2"}),
        ]);
        let conv = AnthropicConversation::from_input(&input).unwrap();
        // user + grouped tool results (user message can't merge since
        // original user message has text content, not blocks)
        assert_eq!(conv.messages.len(), 2);
        if let MessageContent::Blocks(blocks) = &conv.messages[1].content {
            assert_eq!(blocks.len(), 2);
            match &blocks[0] {
                MessageContentBlock::ToolResult { tool_use_id, .. } => {
                    assert_eq!(tool_use_id, "c1");
                }
                other => panic!("Expected ToolResult, got {other:?}"),
            }
            match &blocks[1] {
                MessageContentBlock::ToolResult { tool_use_id, .. } => {
                    assert_eq!(tool_use_id, "c2");
                }
                other => panic!("Expected ToolResult, got {other:?}"),
            }
        } else {
            panic!("Expected Blocks content");
        }
    }

    #[test]
    fn invalid_tool_result_returns_error() {
        let input = Input::Items(vec![
            json!({"role": "tool"}), // missing tool_call_id
        ]);
        let result = AnthropicConversation::from_input(&input);
        assert!(result.is_err(), "expected error for missing tool_call_id");
        let err = result.unwrap_err();
        assert!(
            err.to_string().contains("Invalid tool result message"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn invalid_function_call_output_returns_error() {
        let input = Input::Items(vec![
            json!({"type": "function_call_output"}), // missing call_id
        ]);
        let result = AnthropicConversation::from_input(&input);
        assert!(result.is_err(), "expected error for missing call_id");
        let err = result.unwrap_err();
        assert!(
            err.to_string().contains("Invalid function_call_output"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn invalid_function_call_returns_error() {
        let input = Input::Items(vec![
            json!({"type": "function_call"}), // missing name
        ]);
        let result = AnthropicConversation::from_input(&input);
        assert!(result.is_err(), "expected error for missing name");
        let err = result.unwrap_err();
        assert!(
            err.to_string().contains("Invalid function_call item"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn anthropic_thinking_produces_reasoning_output() {
        let anthropic_resp = anthropic::Response {
            id: "msg_think123".to_string(),
            model: "claude-opus-4-20250514".to_string(),
            content: vec![
                anthropic::ContentBlock::Thinking {
                    thinking: "Let me reason about this...".to_string(),
                    signature: None,
                },
                anthropic::ContentBlock::Text {
                    text: "The answer is 42.".to_string(),
                },
            ],
            stop_reason: Some("end_turn".to_string()),
            usage: Some(anthropic::Usage {
                input_tokens: 50,
                output_tokens: 100,
            }),
            extra: Default::default(),
        };

        let resp = ResponsesResponse::try_from(&anthropic_resp).unwrap();

        // Reasoning output item comes before the message.
        assert_eq!(resp.output.len(), 2);
        match &resp.output[0] {
            ResponseOutputItem::Reasoning { summary, .. } => {
                assert_eq!(summary.len(), 1);
                assert_eq!(summary[0].summary_type, "summary_text");
                assert_eq!(summary[0].text, "Let me reason about this...");
            }
            other => panic!("Expected Reasoning, got {other:?}"),
        }
        match &resp.output[1] {
            ResponseOutputItem::Message { content, .. } => match &content[0] {
                crate::types::ContentBlock::OutputText { text, .. } => {
                    assert_eq!(text, "The answer is 42.");
                }
                other => panic!("Expected OutputText, got {other:?}"),
            },
            other => panic!("Expected Message, got {other:?}"),
        }
    }

    #[test]
    fn responses_to_chat_completions_text() {
        let resp = ResponsesResponse::completed(
            "resp_1".to_string(),
            "gpt-4o".to_string(),
            vec![ResponseOutputItem::Message {
                id: "msg_1".to_string(),
                role: "assistant".to_string(),
                status: "completed".to_string(),
                content: vec![crate::types::ContentBlock::OutputText {
                    text: "Hello!".to_string(),
                    annotations: vec![],
                    logprobs: vec![],
                    extra: Map::new(),
                }],
                extra: Map::new(),
            }],
            Some(Usage::new(10, 20, 30)),
        );
        let chat = ChatCompletionsResponse::from(&resp);
        assert_eq!(chat.id, "resp_1");
        assert_eq!(chat.object, "chat.completion");
        assert_eq!(chat.model, "gpt-4o");
        assert_eq!(chat.choices.len(), 1);
        assert_eq!(chat.choices[0].message.content.as_deref(), Some("Hello!"));
        assert_eq!(chat.choices[0].finish_reason, "stop");
        assert!(chat.choices[0].message.tool_calls.is_none());
        let usage = chat.usage.unwrap();
        assert_eq!(usage.prompt_tokens, 10);
        assert_eq!(usage.completion_tokens, 20);
    }

    #[test]
    fn responses_to_chat_completions_with_tool_calls() {
        let resp = ResponsesResponse::completed(
            "resp_2".to_string(),
            "gpt-4o".to_string(),
            vec![
                ResponseOutputItem::Message {
                    id: "msg_1".to_string(),
                    role: "assistant".to_string(),
                    status: "completed".to_string(),
                    content: vec![crate::types::ContentBlock::OutputText {
                        text: "Let me check.".to_string(),
                        annotations: vec![],
                        logprobs: vec![],
                        extra: Map::new(),
                    }],
                    extra: Map::new(),
                },
                ResponseOutputItem::FunctionCall {
                    id: "fc_1".to_string(),
                    call_id: "call_abc".to_string(),
                    name: "get_weather".to_string(),
                    arguments: r#"{"city":"NYC"}"#.to_string(),
                    status: "completed".to_string(),
                    extra: Map::new(),
                },
            ],
            None,
        );
        let chat = ChatCompletionsResponse::from(&resp);
        assert_eq!(chat.choices[0].finish_reason, "tool_calls");
        assert_eq!(
            chat.choices[0].message.content.as_deref(),
            Some("Let me check.")
        );
        let tool_calls = chat.choices[0].message.tool_calls.as_ref().unwrap();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].id, "call_abc");
        assert_eq!(tool_calls[0].function.name, "get_weather");
    }

    // =================================================================
    // Property-based tests
    // =================================================================

    mod proptest_tests {
        use super::*;
        use proptest::prelude::*;
        use proptest::strategy::Just;
        use serde_json::json;

        /// Generate a random tool name (alphanumeric, 1-30 chars).
        fn arb_tool_name() -> impl Strategy<Value = String> {
            "[a-zA-Z][a-zA-Z0-9_]{0,29}"
        }

        /// Generate a random JSON leaf value (string, number, or bool).
        fn arb_json_leaf() -> impl Strategy<Value = Value> {
            prop_oneof![
                "[a-zA-Z0-9 ]{0,50}".prop_map(Value::String),
                (0i64..10000).prop_map(|n| json!(n)),
                any::<bool>().prop_map(|b| json!(b)),
            ]
        }

        /// Generate random tool arguments as Map<String, Value>.
        /// Keys are alphanumeric strings, values are strings/numbers/bools.
        fn arb_tool_args() -> impl Strategy<Value = Map<String, Value>> {
            prop::collection::vec(("[a-z_]{1,15}", arb_json_leaf()), 0..5).prop_map(|pairs| {
                let mut map = Map::new();
                for (k, v) in pairs {
                    map.insert(k, v);
                }
                map
            })
        }

        /// Generate a user message input item.
        fn arb_user_item() -> impl Strategy<Value = Value> {
            "[a-zA-Z0-9 .,!?]{1,100}".prop_map(|text| json!({"role": "user", "content": text}))
        }

        /// Generate a system message input item.
        fn arb_system_item() -> impl Strategy<Value = Value> {
            "[a-zA-Z0-9 .,!?]{1,100}".prop_map(|text| json!({"role": "system", "content": text}))
        }

        /// Generate an assistant message input item (plain text).
        fn arb_assistant_text_item() -> impl Strategy<Value = Value> {
            "[a-zA-Z0-9 .,!?]{1,100}".prop_map(|text| json!({"role": "assistant", "content": text}))
        }

        /// Generate a function_call input item with valid JSON args,
        /// returning the item and its call_id for pairing.
        fn arb_function_call_item() -> impl Strategy<Value = (Value, String)> {
            (arb_tool_name(), arb_tool_args(), 0u32..100).prop_map(|(name, args, id)| {
                let call_id = format!("call_{id}");
                let args_str = serde_json::to_string(&args).unwrap();
                let item = json!({
                    "type": "function_call",
                    "call_id": call_id,
                    "name": name,
                    "arguments": args_str,
                });
                (item, call_id)
            })
        }

        /// Generate a function_call_output item for the given call_id.
        fn arb_function_call_output(call_id: String) -> impl Strategy<Value = Value> {
            "[a-zA-Z0-9 ]{0,50}".prop_map(move |output| {
                json!({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": output,
                })
            })
        }

        /// Generate a valid conversation that `AnthropicConversation::from_input`
        /// can process without error. System messages come first, then
        /// alternating user/assistant items with tool calls properly paired.
        fn arb_conversation() -> impl Strategy<Value = Vec<Value>> {
            let system_msgs = prop::collection::vec(arb_system_item(), 0..2);
            let turn_count = 1usize..4;

            (system_msgs, turn_count).prop_flat_map(|(systems, turns)| {
                let turn_strategies: Vec<_> = (0..turns)
                    .map(|_| {
                        let user = arb_user_item();
                        let assistant = prop::option::of(prop_oneof![
                            arb_assistant_text_item().prop_map(|v| vec![v]),
                            arb_function_call_item().prop_flat_map(|(fc_item, call_id)| {
                                arb_function_call_output(call_id)
                                    .prop_map(move |fco| vec![fc_item.clone(), fco])
                            }),
                        ]);
                        (user, assistant)
                    })
                    .collect();

                let combined = turn_strategies.into_iter().fold(
                    Just(Vec::<Value>::new()).boxed(),
                    |acc, (user_strat, asst_strat)| {
                        (acc, user_strat, asst_strat)
                            .prop_map(|(mut items, user, asst)| {
                                items.push(user);
                                if let Some(asst_items) = asst {
                                    items.extend(asst_items);
                                }
                                items
                            })
                            .boxed()
                    },
                );

                let sys = systems.clone();
                combined.prop_map(move |mut items| {
                    let mut result = sys.clone();
                    result.append(&mut items);
                    result
                })
            })
        }

        // -- Property 1: Request conversion doesn't panic --

        proptest! {
            #[test]
            fn request_conversion_no_panic(items in arb_conversation()) {
                let input = Input::Items(items);
                let req = ResponsesRequest {
                    model: "claude-test".to_string(),
                    input,
                    stream: false,
                    extra: Map::new(),
                };
                // May return Ok or Err, but must not panic.
                let _ = anthropic::Request::try_from(&req);
            }
        }

        // -- Property 2: Anthropic response round-trip preserves text --

        proptest! {
            #[test]
            fn anthropic_response_text_preserved(
                texts in prop::collection::vec("[a-zA-Z0-9 .,!?]{1,100}", 1..4),
            ) {
                let content: Vec<anthropic::ContentBlock> = texts
                    .iter()
                    .map(|t| anthropic::ContentBlock::Text { text: t.clone() })
                    .collect();

                let anthropic_resp = anthropic::Response {
                    id: "msg_proptest".to_string(),
                    model: "claude-test".to_string(),
                    content,
                    stop_reason: Some("end_turn".to_string()),
                    usage: Some(anthropic::Usage {
                        input_tokens: 10,
                        output_tokens: 20,
                    }),
                    extra: Map::new(),
                };

                let responses = ResponsesResponse::try_from(&anthropic_resp).unwrap();

                let mut found_texts = Vec::new();
                for item in &responses.output {
                    if let ResponseOutputItem::Message { content, .. } = item {
                        for block in content {
                            if let crate::types::ContentBlock::OutputText { text, .. } = block {
                                found_texts.push(text.clone());
                            }
                        }
                    }
                }

                prop_assert_eq!(found_texts.len(), texts.len());
                for (original, found) in texts.iter().zip(found_texts.iter()) {
                    prop_assert_eq!(original, found);
                }
            }
        }

        // -- Property 3: Tool call arguments survive conversion --

        proptest! {
            #[test]
            fn tool_call_args_survive_request_conversion(
                name in arb_tool_name(),
                args in arb_tool_args(),
                call_id in 0u32..100,
            ) {
                let args_str = serde_json::to_string(&args).unwrap();
                let call_id_str = format!("call_{call_id}");

                let input = Input::Items(vec![
                    json!({"role": "user", "content": "test"}),
                    json!({
                        "type": "function_call",
                        "call_id": call_id_str,
                        "name": name,
                        "arguments": args_str,
                    }),
                ]);

                let req = ResponsesRequest {
                    model: "claude-test".to_string(),
                    input,
                    stream: false,
                    extra: Map::new(),
                };

                let anthropic_req = anthropic::Request::try_from(&req).unwrap();

                let mut found = false;
                for msg in &anthropic_req.messages {
                    if msg.role == "assistant"
                        && let MessageContent::Blocks(blocks) = &msg.content
                    {
                        for block in blocks {
                            if let MessageContentBlock::ToolUse { input, name: n, .. } = block {
                                prop_assert_eq!(n, &name);
                                prop_assert_eq!(input, &args);
                                found = true;
                            }
                        }
                    }
                }
                prop_assert!(found, "should find a tool_use block in assistant message");
            }
        }

        // -- Property 4: Chat Completions <-> Responses round-trip preserves text --

        proptest! {
            #[test]
            fn cc_responses_roundtrip_preserves_text(
                text in "[a-zA-Z0-9 .,!?]{1,200}",
            ) {
                let cc_resp = ChatCompletionsResponse {
                    id: "chatcmpl-prop".to_string(),
                    object: "chat.completion".to_string(),
                    model: "test-model".to_string(),
                    choices: vec![ChatCompletionsChoice {
                        index: 0,
                        message: ChatCompletionsMessage {
                            role: "assistant".to_string(),
                            content: Some(text.clone()),
                            tool_calls: None,
                        },
                        finish_reason: "stop".to_string(),
                    }],
                    usage: None,
                    extra: Map::new(),
                };

                // CC -> Responses
                let responses = ResponsesResponse::from(&cc_resp);

                let mut found_text = String::new();
                for item in &responses.output {
                    if let ResponseOutputItem::Message { content, .. } = item {
                        for block in content {
                            if let crate::types::ContentBlock::OutputText { text: t, .. } = block {
                                found_text.push_str(t);
                            }
                        }
                    }
                }
                prop_assert_eq!(&found_text, &text);

                // Responses -> CC (round-trip)
                let cc_resp2 = ChatCompletionsResponse::from(&responses);
                let rt_text = cc_resp2.choices[0].message.content.as_deref().unwrap_or("");
                prop_assert_eq!(rt_text, &text);
            }
        }

        // -- Property 5: Usage tokens preserved through conversions --

        proptest! {
            #[test]
            fn usage_tokens_preserved(
                input_tokens in 0i64..100000,
                output_tokens in 0i64..100000,
            ) {
                let anthropic_resp = anthropic::Response {
                    id: "msg_usage".to_string(),
                    model: "claude-test".to_string(),
                    content: vec![anthropic::ContentBlock::Text {
                        text: "test".to_string(),
                    }],
                    stop_reason: Some("end_turn".to_string()),
                    usage: Some(anthropic::Usage {
                        input_tokens,
                        output_tokens,
                    }),
                    extra: Map::new(),
                };

                let responses = ResponsesResponse::try_from(&anthropic_resp).unwrap();
                let usage = responses.usage.as_ref().expect("usage should be present");
                prop_assert_eq!(usage.input_tokens, input_tokens);
                prop_assert_eq!(usage.output_tokens, output_tokens);
                prop_assert_eq!(usage.total_tokens, input_tokens + output_tokens);

                let cc = ChatCompletionsResponse::from(&responses);
                let cc_usage = cc.usage.as_ref().expect("CC usage should be present");
                prop_assert_eq!(cc_usage.prompt_tokens, input_tokens);
                prop_assert_eq!(cc_usage.completion_tokens, output_tokens);
                prop_assert_eq!(cc_usage.total_tokens, input_tokens + output_tokens);
            }
        }
    }
}
