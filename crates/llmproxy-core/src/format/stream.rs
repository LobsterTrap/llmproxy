//! Streaming SSE event translators between OpenAI API formats.
//!
//! Vertex AI's `streamRawPredict` for Claude returns Anthropic SSE events.
//! This module translates them into either Chat Completions or Responses API
//! SSE events so that OpenAI-compatible clients can consume the stream.
//!
//! It also handles translating Chat Completions SSE streams (e.g. from
//! Gemini via Vertex AI's OpenAI-compat endpoint) into Responses API events.

use bytes::Bytes;
use futures::StreamExt;
use futures::stream::BoxStream;
use serde::Deserialize;

use crate::error::Error;
use crate::types::anthropic;
use crate::types::{
    ChatCompletionChunk, ContentBlock, ResponseOutputItem, ResponsesStreamPayload, SSE_DONE,
    StreamingResponseEnvelope, Usage, format_sse_data,
};

/// A parsed Server-Sent Event with an event type and data payload.
///
/// SSE events are separated by double newlines. Each event has optional
/// `event:` and `data:` fields. This struct extracts both from a raw
/// SSE event block.
#[derive(Debug)]
struct SseEvent<'a> {
    /// The event type (from the `event:` line), if present.
    event_type: Option<&'a str>,
    /// The data payload (from the `data:` line), empty string if absent.
    data: &'a str,
}

impl<'a> SseEvent<'a> {
    /// Parse an SSE event block from raw text.
    ///
    /// Returns `None` if the block contains no `event:` or `data:` lines
    /// (e.g. a comment-only or blank block).
    fn parse(raw: &'a str) -> Option<Self> {
        let mut event_type = None;
        let mut data = None;

        for line in raw.lines() {
            if let Some(rest) = line.strip_prefix("event:") {
                event_type = Some(rest.trim());
            } else if let Some(rest) = line.strip_prefix("data:") {
                data = Some(rest.trim());
            }
        }

        // At least one of event_type or data must be present for this
        // to be a meaningful SSE event.
        if event_type.is_none() && data.is_none() {
            return None;
        }

        Some(SseEvent {
            event_type,
            data: data.unwrap_or(""),
        })
    }

    /// Return the event type, or `None` if not present.
    /// Convenience for matching on Anthropic/Responses event types.
    fn event_type(&self) -> Option<&str> {
        self.event_type
    }

    /// Deserialize the `data` payload as JSON into a typed struct.
    ///
    /// Uses the event type (if present) in the error message to help
    /// identify which event was malformed.
    fn parse_data<T: serde::de::DeserializeOwned>(&self) -> Result<T, Error> {
        serde_json::from_str(self.data).map_err(|e| {
            let label = self.event_type.unwrap_or("unknown");
            Error::RequestFailed(format!("malformed {label} event: {e}"))
        })
    }
}

/// Wrap a raw byte stream of Anthropic SSE events and translate each event
/// into one or more Chat Completions SSE chunks.
///
/// The returned stream yields `data: {json}\n\n` formatted bytes suitable
/// for direct use as an `text/event-stream` HTTP response body.
pub(crate) fn anthropic_to_chat_completions_stream(
    upstream: BoxStream<'static, Result<Bytes, crate::error::Error>>,
) -> BoxStream<'static, Result<Bytes, crate::error::Error>> {
    // Accumulated bytes that haven't yet formed a complete SSE event.
    let mut buf = Vec::<u8>::new();
    let mut state = ChatCompletionsStreamState::new();

    let stream = upstream.flat_map(move |chunk| {
        let items: Vec<Result<Bytes, crate::error::Error>> = match chunk {
            Err(e) => vec![Err(e)],
            Ok(bytes) => {
                buf.extend_from_slice(&bytes);
                let mut out = Vec::new();

                // Split on double-newline, the SSE event boundary.
                while let Some(pos) = find_double_newline(&buf) {
                    let event_bytes: Vec<u8> = buf.drain(..pos).collect();
                    // Drain the separator itself (\n\n).
                    drain_separator(&mut buf);

                    let event_str = match std::str::from_utf8(&event_bytes) {
                        Ok(s) => s,
                        Err(_) => continue,
                    };

                    match state.translate(event_str) {
                        Ok(Some(translated)) => out.push(Ok(Bytes::from(translated))),
                        Ok(None) => {}
                        Err(e) => {
                            out.push(Err(e));
                            break;
                        }
                    }
                }

                out
            }
        };

        futures::stream::iter(items)
    });

    Box::pin(stream)
}

/// Find the position of the first `\n\n` boundary in `buf`.
fn find_double_newline(buf: &[u8]) -> Option<usize> {
    buf.windows(2).position(|w| w == b"\n\n")
}

/// Drain the `\n\n` separator from the front of `buf`.
///
/// After `drain(..pos)` removed everything before the separator,
/// the buffer starts with `\n\n` (2 bytes).
fn drain_separator(buf: &mut Vec<u8>) {
    // Drain up to 2 newlines.
    let n = buf.iter().take(2).take_while(|&&b| b == b'\n').count();
    buf.drain(..n);
}

/// Mutable state for translating Anthropic SSE events to Chat Completions format.
struct ChatCompletionsStreamState {
    msg_id: String,
    msg_model: String,
    tool_index: u32,
    block_to_tool: std::collections::HashMap<u32, u32>,
}

impl ChatCompletionsStreamState {
    fn new() -> Self {
        Self {
            msg_id: String::from("chatcmpl-unknown"),
            msg_model: String::from("unknown"),
            tool_index: 0,
            block_to_tool: std::collections::HashMap::new(),
        }
    }

    /// Translate a single Anthropic SSE event block into a Chat Completions SSE line.
    fn translate(&mut self, raw: &str) -> Result<Option<String>, Error> {
        let Some(event) = SseEvent::parse(raw) else {
            return Ok(None);
        };
        let Some(event_type) = event.event_type() else {
            return Ok(None);
        };

        match event_type {
            anthropic::EventType::MESSAGE_START => {
                let parsed: anthropic::MessageStartEvent = event.parse_data()?;
                self.msg_id = parsed.message.id;
                self.msg_model = parsed.message.model;

                let chunk = ChatCompletionChunk::role_chunk(&self.msg_id, &self.msg_model);
                Ok(Some(format_sse_data(&chunk)))
            }

            anthropic::EventType::CONTENT_BLOCK_START => {
                let parsed: anthropic::ContentBlockStartEvent = event.parse_data()?;
                match parsed.content_block {
                    anthropic::ContentBlockStart::ToolUse { id, name } => {
                        let current_index = self.tool_index;
                        self.tool_index += 1;
                        self.block_to_tool.insert(parsed.index, current_index);

                        let chunk = ChatCompletionChunk::tool_call_start_chunk(
                            &self.msg_id,
                            &self.msg_model,
                            current_index,
                            &id,
                            &name,
                        );
                        Ok(Some(format_sse_data(&chunk)))
                    }
                    // Text block starts don't produce CC events.
                    _ => Ok(None),
                }
            }

            anthropic::EventType::CONTENT_BLOCK_DELTA => {
                let parsed: anthropic::ContentBlockDeltaEvent = event.parse_data()?;
                match parsed.delta {
                    anthropic::ContentDelta::TextDelta { text } => {
                        let chunk = ChatCompletionChunk::content_chunk(
                            &self.msg_id,
                            &self.msg_model,
                            &text,
                        );
                        Ok(Some(format_sse_data(&chunk)))
                    }
                    anthropic::ContentDelta::InputJsonDelta { partial_json } => {
                        let cc_index = self.block_to_tool.get(&parsed.index).copied().unwrap_or(0);
                        let chunk = ChatCompletionChunk::tool_call_delta_chunk(
                            &self.msg_id,
                            &self.msg_model,
                            cc_index,
                            &partial_json,
                        );
                        Ok(Some(format_sse_data(&chunk)))
                    }
                    // Thinking deltas are internal reasoning — no CC equivalent.
                    anthropic::ContentDelta::ThinkingDelta { .. } => Ok(None),
                    anthropic::ContentDelta::Other => Ok(None),
                }
            }

            anthropic::EventType::MESSAGE_DELTA => {
                let parsed: anthropic::MessageDeltaEvent = event.parse_data()?;
                let Some(stop_reason) = parsed.delta.stop_reason.as_deref() else {
                    return Ok(None);
                };
                let finish_reason = anthropic::StopReason::to_finish_reason(stop_reason);

                let chunk =
                    ChatCompletionChunk::finish_chunk(&self.msg_id, &self.msg_model, finish_reason);
                Ok(Some(format_sse_data(&chunk)))
            }

            anthropic::EventType::MESSAGE_STOP => Ok(Some(SSE_DONE.to_string())),

            // ping, content_block_start (text), content_block_stop, etc.
            _ => Ok(None),
        }
    }
}

// ── Responses API stream translation ─────────────────────────────────

/// Wrap a raw byte stream of Anthropic SSE events and translate each event
/// into one or more Responses API SSE events.
///
/// The returned stream yields `event: …\ndata: {json}\n\n` formatted bytes
/// suitable for direct use as a `text/event-stream` HTTP response body.
pub(crate) fn anthropic_to_responses_stream(
    upstream: BoxStream<'static, Result<Bytes, crate::error::Error>>,
) -> BoxStream<'static, Result<Bytes, crate::error::Error>> {
    let mut buf = Vec::<u8>::new();
    let mut state = ResponsesStreamState::default();

    let stream = upstream.flat_map(move |chunk| {
        let items: Vec<Result<Bytes, crate::error::Error>> = match chunk {
            Err(e) => vec![Err(e)],
            Ok(bytes) => {
                buf.extend_from_slice(&bytes);
                let mut out = Vec::new();

                while let Some(pos) = find_double_newline(&buf) {
                    let event_bytes: Vec<u8> = buf.drain(..pos).collect();
                    drain_separator(&mut buf);

                    let event_str = match std::str::from_utf8(&event_bytes) {
                        Ok(s) => s,
                        Err(_) => continue,
                    };

                    match state.translate(event_str) {
                        Ok(Some(translated)) => out.push(Ok(Bytes::from(translated))),
                        Ok(None) => {}
                        Err(e) => {
                            out.push(Err(e));
                            break;
                        }
                    }
                }

                out
            }
        };

        futures::stream::iter(items)
    });

    Box::pin(stream)
}

/// Per-tool-call state tracked during streaming.
struct ToolCallState {
    id: String,
    name: String,
    /// The output_index assigned to this tool call in the Responses API stream.
    output_index: u32,
    /// Completed arguments (populated at `content_block_stop` time).
    arguments: String,
}

/// Mutable state tracked across Anthropic → Responses API stream events.
#[derive(Default)]
struct ResponsesStreamState {
    msg_id: String,
    msg_model: String,
    /// All text content accumulated from `content_block_delta` events.
    accumulated_text: String,
    /// Input token count from the `message_start` event's usage.
    input_tokens: i64,
    /// Output token count stashed from the `message_delta` event.
    output_tokens: i64,
    /// Maps Anthropic content block index → tool call state.
    tool_calls: std::collections::HashMap<u32, ToolCallState>,
    /// Accumulated JSON arguments per content block index (in progress).
    tool_args: std::collections::HashMap<u32, String>,
    /// Next output index to assign (text message is 0, tool calls follow).
    next_output_index: u32,
    /// Monotonically increasing sequence number for emitted events.
    sequence_number: u32,
}

impl ResponsesStreamState {
    /// Return the current sequence number and advance it by one.
    fn next_seq(&mut self) -> u32 {
        let n = self.sequence_number;
        self.sequence_number += 1;
        n
    }

    /// Translate a single Anthropic SSE event block into Responses API SSE line(s).
    ///
    /// A single Anthropic event may map to multiple Responses API events
    /// (e.g. `message_start` → 3 events), so the returned `String` may
    /// contain multiple concatenated SSE events.
    fn translate(&mut self, raw: &str) -> Result<Option<String>, Error> {
        let Some(event) = SseEvent::parse(raw) else {
            return Ok(None);
        };
        let Some(event_type) = event.event_type() else {
            return Ok(None);
        };

        match event_type {
            anthropic::EventType::MESSAGE_START => {
                let parsed: anthropic::MessageStartEvent = event.parse_data()?;
                self.msg_id = parsed.message.id;
                self.msg_model = parsed.message.model;
                self.accumulated_text.clear();
                self.tool_calls.clear();
                self.tool_args.clear();
                self.next_output_index = 1; // text message is output_index 0

                // Capture input_tokens from the typed usage field.
                self.input_tokens = parsed.message.usage.map(|u| u.input_tokens).unwrap_or(0);

                let mut out = String::new();

                // response.created
                out.push_str(
                    &ResponsesStreamPayload::ResponseCreated {
                        response: StreamingResponseEnvelope {
                            id: self.msg_id.clone(),
                            object: "response".to_string(),
                            created_at: 0,
                            model: self.msg_model.clone(),
                            status: "in_progress".to_string(),
                            output: vec![],
                            usage: None,
                        },
                    }
                    .to_sse(),
                );

                // response.output_item.added
                out.push_str(
                    &ResponsesStreamPayload::OutputItemAdded {
                        output_index: 0,
                        item: ResponseOutputItem::Message {
                            id: format!("msg_{}", self.msg_id),
                            status: "in_progress".to_string(),
                            role: "assistant".to_string(),
                            content: vec![],
                            extra: Default::default(),
                        },
                    }
                    .to_sse(),
                );

                // response.content_part.added
                let seq = self.next_seq();
                let item_id = format!("msg_{}", self.msg_id);
                out.push_str(
                    &ResponsesStreamPayload::ContentPartAdded {
                        sequence_number: seq,
                        item_id,
                        output_index: 0,
                        content_index: 0,
                        part: ContentBlock::OutputText {
                            text: String::new(),
                            annotations: vec![],
                            logprobs: vec![],
                            extra: Default::default(),
                        },
                    }
                    .to_sse(),
                );

                Ok(Some(out))
            }

            anthropic::EventType::CONTENT_BLOCK_START => {
                let parsed: anthropic::ContentBlockStartEvent = event.parse_data()?;
                match parsed.content_block {
                    anthropic::ContentBlockStart::ToolUse { id, name } => {
                        let idx = self.next_output_index;
                        self.next_output_index += 1;
                        self.tool_calls.insert(
                            parsed.index,
                            ToolCallState {
                                id: id.clone(),
                                name: name.clone(),
                                output_index: idx,
                                arguments: String::new(),
                            },
                        );
                        self.tool_args.insert(parsed.index, String::new());

                        Ok(Some(
                            ResponsesStreamPayload::OutputItemAdded {
                                output_index: idx,
                                item: ResponseOutputItem::FunctionCall {
                                    id: id.clone(),
                                    call_id: id,
                                    name,
                                    arguments: String::new(),
                                    status: "in_progress".to_string(),
                                    extra: Default::default(),
                                },
                            }
                            .to_sse(),
                        ))
                    }
                    // Text blocks are handled via content_block_delta.
                    _ => Ok(None),
                }
            }

            anthropic::EventType::CONTENT_BLOCK_DELTA => {
                let parsed: anthropic::ContentBlockDeltaEvent = event.parse_data()?;
                match parsed.delta {
                    anthropic::ContentDelta::TextDelta { text } => {
                        self.accumulated_text.push_str(&text);
                        let seq = self.next_seq();
                        Ok(Some(
                            ResponsesStreamPayload::OutputTextDelta {
                                sequence_number: seq,
                                item_id: format!("msg_{}", self.msg_id),
                                output_index: 0,
                                content_index: 0,
                                delta: text,
                            }
                            .to_sse(),
                        ))
                    }
                    anthropic::ContentDelta::InputJsonDelta { partial_json } => {
                        self.tool_args
                            .entry(parsed.index)
                            .or_default()
                            .push_str(&partial_json);

                        let Some(tc) = self.tool_calls.get(&parsed.index) else {
                            return Ok(None);
                        };
                        let tc_id = tc.id.clone();
                        let tc_output_index = tc.output_index;
                        let seq = self.next_seq();
                        Ok(Some(
                            ResponsesStreamPayload::FunctionCallArgumentsDelta {
                                sequence_number: seq,
                                item_id: tc_id,
                                output_index: tc_output_index,
                                delta: partial_json,
                            }
                            .to_sse(),
                        ))
                    }
                    // Thinking deltas are internal reasoning — skip for now.
                    // Not yet mapped to response.reasoning_text.delta events;
                    // needs full reasoning streaming support (extended thinking).
                    anthropic::ContentDelta::ThinkingDelta { .. } => Ok(None),
                    anthropic::ContentDelta::Other => Ok(None),
                }
            }

            anthropic::EventType::MESSAGE_DELTA => {
                let parsed: anthropic::MessageDeltaEvent = event.parse_data()?;
                let Some(_stop_reason) = parsed.delta.stop_reason.as_deref() else {
                    return Ok(None);
                };

                // Capture output_tokens from the typed usage field.
                self.output_tokens = parsed.usage.map(|u| u.output_tokens).unwrap_or(0);

                let mut out = String::new();

                // Only emit text-done events if there was actual text content.
                if !self.accumulated_text.is_empty() {
                    let seq = self.next_seq();
                    out.push_str(
                        &ResponsesStreamPayload::OutputTextDone {
                            sequence_number: seq,
                            item_id: format!("msg_{}", self.msg_id),
                            output_index: 0,
                            content_index: 0,
                            text: self.accumulated_text.clone(),
                        }
                        .to_sse(),
                    );

                    out.push_str(
                        &ResponsesStreamPayload::OutputItemDone {
                            output_index: 0,
                            item: ResponseOutputItem::Message {
                                id: format!("msg_{}", self.msg_id),
                                status: "completed".to_string(),
                                role: "assistant".to_string(),
                                content: vec![ContentBlock::OutputText {
                                    text: self.accumulated_text.clone(),
                                    annotations: vec![],
                                    logprobs: vec![],
                                    extra: Default::default(),
                                }],
                                extra: Default::default(),
                            },
                        }
                        .to_sse(),
                    );
                }

                if out.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(out))
                }
            }

            anthropic::EventType::CONTENT_BLOCK_STOP => {
                let parsed: anthropic::ContentBlockStopEvent = event.parse_data()?;

                if let Some(tc) = self.tool_calls.get_mut(&parsed.index) {
                    let args = self.tool_args.remove(&parsed.index).unwrap_or_default();
                    // Stash completed arguments for use in MESSAGE_STOP.
                    tc.arguments = args.clone();

                    // Extract values before calling next_seq() to avoid borrow conflict.
                    let tc_id = tc.id.clone();
                    let tc_name = tc.name.clone();
                    let tc_output_index = tc.output_index;

                    let mut out = String::new();

                    // response.function_call_arguments.done
                    let seq = self.next_seq();
                    out.push_str(
                        &ResponsesStreamPayload::FunctionCallArgumentsDone {
                            sequence_number: seq,
                            item_id: tc_id.clone(),
                            output_index: tc_output_index,
                            arguments: args.clone(),
                        }
                        .to_sse(),
                    );

                    // response.output_item.done
                    out.push_str(
                        &ResponsesStreamPayload::OutputItemDone {
                            output_index: tc_output_index,
                            item: ResponseOutputItem::FunctionCall {
                                id: tc_id.clone(),
                                call_id: tc_id,
                                name: tc_name,
                                arguments: args,
                                status: "completed".to_string(),
                                extra: Default::default(),
                            },
                        }
                        .to_sse(),
                    );

                    Ok(Some(out))
                } else {
                    Ok(None) // text block stop — nothing to emit
                }
            }

            anthropic::EventType::MESSAGE_STOP => {
                let total = self.input_tokens + self.output_tokens;

                // Build the output array: text message first, then tool calls.
                let mut output = vec![];
                if !self.accumulated_text.is_empty() {
                    output.push(ResponseOutputItem::Message {
                        id: format!("msg_{}", self.msg_id),
                        status: "completed".to_string(),
                        role: "assistant".to_string(),
                        content: vec![ContentBlock::OutputText {
                            text: self.accumulated_text.clone(),
                            annotations: vec![],
                            logprobs: vec![],
                            extra: Default::default(),
                        }],
                        extra: Default::default(),
                    });
                }
                // Collect tool calls sorted by output_index for deterministic ordering.
                let mut tcs: Vec<_> = self.tool_calls.values().collect();
                tcs.sort_by_key(|tc| tc.output_index);
                for tc in tcs {
                    output.push(ResponseOutputItem::FunctionCall {
                        id: tc.id.clone(),
                        call_id: tc.id.clone(),
                        name: tc.name.clone(),
                        arguments: tc.arguments.clone(),
                        status: "completed".to_string(),
                        extra: Default::default(),
                    });
                }

                Ok(Some(
                    ResponsesStreamPayload::ResponseCompleted {
                        response: StreamingResponseEnvelope {
                            id: self.msg_id.clone(),
                            object: "response".to_string(),
                            created_at: 0,
                            model: self.msg_model.clone(),
                            status: "completed".to_string(),
                            output,
                            usage: Some(Usage::new(self.input_tokens, self.output_tokens, total)),
                        },
                    }
                    .to_sse(),
                ))
            }

            // ping, etc.
            _ => Ok(None),
        }
    }
}

// ── Responses API → Chat Completions stream translation ──────────────

/// Wrap a byte stream of Responses API SSE events and translate each
/// into Chat Completions SSE chunks.
///
/// This is the reverse of [`chat_completions_to_responses_stream`]: it
/// consumes `event: …\ndata: {json}\n\n` formatted Responses API events
/// and emits `data: {json}\n\n` formatted Chat Completions chunks.
pub(crate) fn responses_to_chat_completions_stream(
    upstream: BoxStream<'static, Result<Bytes, crate::error::Error>>,
) -> BoxStream<'static, Result<Bytes, crate::error::Error>> {
    let mut buf = Vec::<u8>::new();
    let mut state = ResponsesToChatState::new();

    let stream = upstream.flat_map(move |chunk| {
        let items: Vec<Result<Bytes, crate::error::Error>> = match chunk {
            Err(e) => vec![Err(e)],
            Ok(bytes) => {
                buf.extend_from_slice(&bytes);
                let mut out = Vec::new();

                while let Some(pos) = find_double_newline(&buf) {
                    let event_bytes: Vec<u8> = buf.drain(..pos).collect();
                    drain_separator(&mut buf);

                    let event_str = match std::str::from_utf8(&event_bytes) {
                        Ok(s) => s,
                        Err(_) => continue,
                    };

                    match state.translate(event_str) {
                        Ok(Some(translated)) => out.push(Ok(Bytes::from(translated))),
                        Ok(None) => {}
                        Err(e) => {
                            out.push(Err(e));
                            break;
                        }
                    }
                }

                out
            }
        };

        futures::stream::iter(items)
    });

    Box::pin(stream)
}

/// Typed representation of a `response.created` SSE event payload.
#[derive(Deserialize)]
struct ResponseCreatedData {
    response: ResponseCreatedResponse,
}

/// The response envelope within a `response.created` event.
#[derive(Deserialize)]
struct ResponseCreatedResponse {
    #[serde(default)]
    id: String,
    #[serde(default)]
    model: String,
}

/// Typed representation of a `response.output_text.delta` SSE event payload.
#[derive(Deserialize)]
struct OutputTextDeltaData {
    #[serde(default)]
    delta: String,
}

/// Mutable state for translating Responses API SSE events to Chat Completions format.
struct ResponsesToChatState {
    msg_id: String,
    msg_model: String,
}

impl ResponsesToChatState {
    fn new() -> Self {
        Self {
            msg_id: String::new(),
            msg_model: String::new(),
        }
    }

    /// Translate a single Responses API SSE event block into Chat Completions SSE line(s).
    fn translate(&mut self, raw: &str) -> Result<Option<String>, Error> {
        let Some(event) = SseEvent::parse(raw) else {
            return Ok(None);
        };
        let Some(event_type) = event.event_type() else {
            return Ok(None);
        };

        match event_type {
            "response.created" => {
                let parsed: ResponseCreatedData = event.parse_data()?;
                self.msg_id = parsed.response.id;
                self.msg_model = parsed.response.model;

                let chunk = ChatCompletionChunk::role_chunk(&self.msg_id, &self.msg_model);
                Ok(Some(format_sse_data(&chunk)))
            }

            "response.output_text.delta" => {
                let parsed: OutputTextDeltaData = event.parse_data()?;

                let chunk = ChatCompletionChunk::content_chunk(
                    &self.msg_id,
                    &self.msg_model,
                    &parsed.delta,
                );
                Ok(Some(format_sse_data(&chunk)))
            }

            "response.completed" => {
                let chunk =
                    ChatCompletionChunk::finish_chunk(&self.msg_id, &self.msg_model, "stop");
                let mut out = format_sse_data(&chunk);
                out.push_str(SSE_DONE);
                Ok(Some(out))
            }

            // output_item.added, content_part.added, output_text.done,
            // output_item.done, etc.
            _ => Ok(None),
        }
    }
}

// ── Chat Completions → Responses API stream translation ──────────────

/// Wrap a byte stream of Chat Completions SSE chunks and translate each
/// into one or more Responses API SSE events.
///
/// This handles the format produced by OpenAI-compatible endpoints (e.g.
/// Gemini via Vertex AI) and converts it to the Responses API event
/// stream that Responses-API clients expect.
pub(crate) fn chat_completions_to_responses_stream(
    upstream: BoxStream<'static, Result<Bytes, crate::error::Error>>,
) -> BoxStream<'static, Result<Bytes, crate::error::Error>> {
    let mut buf = Vec::<u8>::new();
    let mut state = ChatToResponsesStreamState::new();

    let stream = upstream.flat_map(move |chunk| {
        let items: Vec<Result<Bytes, crate::error::Error>> = match chunk {
            Err(e) => vec![Err(e)],
            Ok(bytes) => {
                buf.extend_from_slice(&bytes);
                let mut out = Vec::new();

                while let Some(pos) = find_double_newline(&buf) {
                    let event_bytes: Vec<u8> = buf.drain(..pos).collect();
                    drain_separator(&mut buf);

                    let event_str = match std::str::from_utf8(&event_bytes) {
                        Ok(s) => s,
                        Err(_) => continue,
                    };

                    match state.translate(event_str) {
                        Ok(Some(translated)) => out.push(Ok(Bytes::from(translated))),
                        Ok(None) => {}
                        Err(e) => {
                            out.push(Err(e));
                            break;
                        }
                    }
                }

                out
            }
        };

        futures::stream::iter(items)
    });

    Box::pin(stream)
}

/// Mutable state for translating Chat Completions SSE chunks to Responses format.
struct ChatToResponsesStreamState {
    msg_id: String,
    msg_model: String,
    accumulated_text: String,
    is_first: bool,
    seq_num: u32,
}

impl ChatToResponsesStreamState {
    fn new() -> Self {
        Self {
            msg_id: String::from("resp_unknown"),
            msg_model: String::from("unknown"),
            accumulated_text: String::new(),
            is_first: true,
            seq_num: 0,
        }
    }

    /// Translate a single Chat Completions SSE `data:` line into Responses API SSE event(s).
    ///
    /// Chat Completions SSE has no `event:` field — each event is simply
    /// `data: {json}` (or `data: [DONE]`).
    fn translate(&mut self, raw: &str) -> Result<Option<String>, Error> {
        let Some(event) = SseEvent::parse(raw) else {
            return Ok(None);
        };
        // Chat Completions SSE has no event: field, just data:

        // The terminal sentinel — we already emitted response.completed on
        // the finish chunk, so nothing to do here.
        if event.data == "[DONE]" {
            return Ok(None);
        }

        let chunk: ChatCompletionChunk = event.parse_data()?;
        let Some(choice) = chunk.choices.first() else {
            return Ok(None);
        };

        // First chunk: has `delta.role` set.
        if self.is_first && choice.delta.role.is_some() {
            self.is_first = false;
            self.msg_id = chunk.id;
            self.msg_model = chunk.model;
            self.accumulated_text.clear();

            let mut out = String::new();

            // response.created
            out.push_str(
                &ResponsesStreamPayload::ResponseCreated {
                    response: StreamingResponseEnvelope {
                        id: self.msg_id.clone(),
                        object: "response".to_string(),
                        created_at: 0,
                        model: self.msg_model.clone(),
                        status: "in_progress".to_string(),
                        output: vec![],
                        usage: None,
                    },
                }
                .to_sse(),
            );

            // response.output_item.added
            out.push_str(
                &ResponsesStreamPayload::OutputItemAdded {
                    output_index: 0,
                    item: ResponseOutputItem::Message {
                        id: format!("msg_{}", self.msg_id),
                        status: "in_progress".to_string(),
                        role: "assistant".to_string(),
                        content: vec![],
                        extra: Default::default(),
                    },
                }
                .to_sse(),
            );

            // response.content_part.added
            let seq = self.seq_num;
            self.seq_num += 1;
            let item_id = format!("msg_{}", self.msg_id);
            out.push_str(
                &ResponsesStreamPayload::ContentPartAdded {
                    sequence_number: seq,
                    item_id,
                    output_index: 0,
                    content_index: 0,
                    part: ContentBlock::OutputText {
                        text: String::new(),
                        annotations: vec![],
                        logprobs: vec![],
                        extra: Default::default(),
                    },
                }
                .to_sse(),
            );

            return Ok(Some(out));
        }

        // Finish chunk: `finish_reason` is set.
        if let Some(ref reason) = choice.finish_reason {
            let _ = reason; // used only to detect the finish; mapped to "completed"
            let mut out = String::new();

            let text_content = ContentBlock::OutputText {
                text: self.accumulated_text.clone(),
                annotations: vec![],
                logprobs: vec![],
                extra: Default::default(),
            };

            // response.output_text.done
            let seq = self.seq_num;
            self.seq_num += 1;
            out.push_str(
                &ResponsesStreamPayload::OutputTextDone {
                    sequence_number: seq,
                    item_id: format!("msg_{}", self.msg_id),
                    output_index: 0,
                    content_index: 0,
                    text: self.accumulated_text.clone(),
                }
                .to_sse(),
            );

            let message_item = ResponseOutputItem::Message {
                id: format!("msg_{}", self.msg_id),
                status: "completed".to_string(),
                role: "assistant".to_string(),
                content: vec![text_content],
                extra: Default::default(),
            };

            // response.output_item.done
            out.push_str(
                &ResponsesStreamPayload::OutputItemDone {
                    output_index: 0,
                    item: message_item.clone(),
                }
                .to_sse(),
            );

            // response.completed
            out.push_str(
                &ResponsesStreamPayload::ResponseCompleted {
                    response: StreamingResponseEnvelope {
                        id: self.msg_id.clone(),
                        object: "response".to_string(),
                        created_at: 0,
                        model: self.msg_model.clone(),
                        status: "completed".to_string(),
                        output: vec![message_item],
                        usage: Some(Usage::new(0, 0, 0)),
                    },
                }
                .to_sse(),
            );

            return Ok(Some(out));
        }

        // Content delta: `delta.content` is present and non-empty.
        if let Some(ref text) = choice.delta.content
            && !text.is_empty()
        {
            self.accumulated_text.push_str(text);
            let seq = self.seq_num;
            self.seq_num += 1;
            return Ok(Some(
                ResponsesStreamPayload::OutputTextDelta {
                    sequence_number: seq,
                    item_id: format!("msg_{}", self.msg_id),
                    output_index: 0,
                    content_index: 0,
                    delta: text.clone(),
                }
                .to_sse(),
            ));
        }

        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::stream;
    use serde_json::json;

    /// Collect all output chunks from the translator, concatenated as a string.
    async fn run_stream(input_chunks: Vec<Bytes>) -> String {
        let upstream: BoxStream<'static, Result<Bytes, crate::error::Error>> =
            Box::pin(stream::iter(input_chunks.into_iter().map(Ok)));
        let output = anthropic_to_chat_completions_stream(upstream);
        let results: Vec<_> = output.collect().await;
        results
            .into_iter()
            .map(|r| String::from_utf8(r.unwrap().to_vec()).unwrap())
            .collect::<Vec<_>>()
            .join("")
    }

    /// Parse the JSON from a single `data: {json}\n\n` SSE line.
    fn parse_sse_chunk(line: &str) -> serde_json::Value {
        let json_str = line
            .strip_prefix("data: ")
            .expect("expected 'data: ' prefix");
        let json_str = json_str.trim();
        serde_json::from_str(json_str).expect("valid JSON")
    }

    fn full_anthropic_stream() -> String {
        [
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_123\",\"model\":\"claude-opus-4-6\",\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":25,\"output_tokens\":1}}}\n",
            "\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n",
            "\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello\"}}\n",
            "\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\" world\"}}\n",
            "\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n",
            "\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":15}}\n",
            "\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n",
            "\n",
        ]
        .concat()
    }

    #[tokio::test]
    async fn complete_stream_translation() {
        let input = full_anthropic_stream();
        let output = run_stream(vec![Bytes::from(input)]).await;
        let chunks: Vec<&str> = output.split("data: ").filter(|s| !s.is_empty()).collect();

        assert_eq!(chunks.len(), 5, "expected 5 output chunks, got: {chunks:?}");

        // First chunk: role announcement
        let c0 = parse_sse_chunk(&format!("data: {}", chunks[0]));
        assert_eq!(c0["id"], "msg_123");
        assert_eq!(c0["object"], "chat.completion.chunk");
        assert_eq!(c0["model"], "claude-opus-4-6");
        assert_eq!(c0["choices"][0]["delta"]["role"], "assistant");
        assert!(c0["choices"][0]["finish_reason"].is_null());

        // Second chunk: "Hello"
        let c1 = parse_sse_chunk(&format!("data: {}", chunks[1]));
        assert_eq!(c1["choices"][0]["delta"]["content"], "Hello");

        // Third chunk: " world"
        let c2 = parse_sse_chunk(&format!("data: {}", chunks[2]));
        assert_eq!(c2["choices"][0]["delta"]["content"], " world");

        // Fourth chunk: finish_reason
        let c3 = parse_sse_chunk(&format!("data: {}", chunks[3]));
        assert_eq!(c3["choices"][0]["finish_reason"], "stop");
        // delta should be empty object
        assert!(c3["choices"][0]["delta"].as_object().unwrap().is_empty());

        // Fifth chunk: [DONE]
        assert_eq!(chunks[4].trim(), "[DONE]");
    }

    #[tokio::test]
    async fn partial_chunks_across_boundaries() {
        // Split the stream at awkward byte boundaries to test buffering.
        let input = full_anthropic_stream();
        let bytes = input.as_bytes();

        // Split into small pieces of 37 bytes (a prime, to misalign with events).
        let pieces: Vec<Bytes> = bytes.chunks(37).map(Bytes::copy_from_slice).collect();
        assert!(pieces.len() > 3, "should have multiple pieces");

        let output = run_stream(pieces).await;

        // Should produce the same output as sending it all at once.
        let expected = run_stream(vec![Bytes::from(full_anthropic_stream())]).await;
        assert_eq!(output, expected);
    }

    #[tokio::test]
    async fn ping_events_skipped() {
        let input = [
            "event: ping\n",
            "data: {\"type\":\"ping\"}\n",
            "\n",
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_p\",\"model\":\"claude\",\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n",
            "\n",
            "event: ping\n",
            "data: {\"type\":\"ping\"}\n",
            "\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n",
            "\n",
        ]
        .concat();

        let output = run_stream(vec![Bytes::from(input)]).await;
        let chunks: Vec<&str> = output.split("data: ").filter(|s| !s.is_empty()).collect();

        // Only message_start (role chunk) and message_stop ([DONE]).
        assert_eq!(chunks.len(), 2, "pings should be skipped: {chunks:?}");
    }

    #[tokio::test]
    async fn text_block_start_stop_skipped() {
        let input = [
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_s\",\"model\":\"m\",\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n",
            "\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n",
            "\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n",
            "\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}\n",
            "\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n",
            "\n",
        ]
        .concat();

        let output = run_stream(vec![Bytes::from(input)]).await;
        let chunks: Vec<&str> = output.split("data: ").filter(|s| !s.is_empty()).collect();

        // message_start -> role chunk, message_delta -> finish, message_stop -> [DONE]
        assert_eq!(
            chunks.len(),
            3,
            "block start/stop should be skipped: {chunks:?}"
        );
    }

    #[tokio::test]
    async fn max_tokens_maps_to_length() {
        let input = [
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_m\",\"model\":\"m\",\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n",
            "\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":4096}}\n",
            "\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n",
            "\n",
        ]
        .concat();

        let output = run_stream(vec![Bytes::from(input)]).await;
        assert!(output.contains("\"finish_reason\":\"length\""));
    }

    fn anthropic_tool_call_stream_for_cc() -> String {
        [
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_tc\",\"model\":\"claude-opus-4-6\",\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":20,\"output_tokens\":1}}}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Let me check.\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_01\",\"name\":\"get_weather\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"location\\\"\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\":\\\"NYC\\\"}\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":30}}\n\n",
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
        ].concat()
    }

    #[tokio::test]
    async fn complete_stream_translation_with_tool_calls() {
        let input = anthropic_tool_call_stream_for_cc();
        let output = run_stream(vec![Bytes::from(input)]).await;
        let chunks: Vec<&str> = output.split("data: ").filter(|s| !s.is_empty()).collect();

        // Expected chunks:
        // 1. Role chunk (from message_start)
        // 2. Content "Let me check." (from text delta)
        // 3. Tool call start (from content_block_start tool_use)
        // 4. Tool call arg delta 1
        // 5. Tool call arg delta 2
        // 6. Finish chunk with finish_reason "tool_calls"
        // 7. [DONE]
        assert_eq!(chunks.len(), 7, "expected 7 output chunks, got: {chunks:?}");

        // First chunk: role announcement
        let c0 = parse_sse_chunk(&format!("data: {}", chunks[0]));
        assert_eq!(c0["id"], "msg_tc");
        assert_eq!(c0["object"], "chat.completion.chunk");
        assert_eq!(c0["model"], "claude-opus-4-6");
        assert_eq!(c0["choices"][0]["delta"]["role"], "assistant");
        assert!(c0["choices"][0]["finish_reason"].is_null());

        // Second chunk: text content "Let me check."
        let c1 = parse_sse_chunk(&format!("data: {}", chunks[1]));
        assert_eq!(c1["choices"][0]["delta"]["content"], "Let me check.");

        // Third chunk: tool call start
        let c2 = parse_sse_chunk(&format!("data: {}", chunks[2]));
        let tc = &c2["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(tc["index"], 0);
        assert_eq!(tc["id"], "toolu_01");
        assert_eq!(tc["type"], "function");
        assert_eq!(tc["function"]["name"], "get_weather");
        assert_eq!(tc["function"]["arguments"], "");
        assert!(c2["choices"][0]["finish_reason"].is_null());

        // Fourth chunk: first argument delta
        let c3 = parse_sse_chunk(&format!("data: {}", chunks[3]));
        let tc3 = &c3["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(tc3["index"], 0);
        assert_eq!(tc3["function"]["arguments"], "{\"location\"");
        assert!(c3["choices"][0]["finish_reason"].is_null());

        // Fifth chunk: second argument delta
        let c4 = parse_sse_chunk(&format!("data: {}", chunks[4]));
        let tc4 = &c4["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(tc4["index"], 0);
        assert_eq!(tc4["function"]["arguments"], ":\"NYC\"}");
        assert!(c4["choices"][0]["finish_reason"].is_null());

        // Sixth chunk: finish with tool_calls reason
        let c5 = parse_sse_chunk(&format!("data: {}", chunks[5]));
        assert_eq!(c5["choices"][0]["finish_reason"], "tool_calls");
        assert!(c5["choices"][0]["delta"].as_object().unwrap().is_empty());

        // Seventh chunk: [DONE]
        assert_eq!(chunks[6].trim(), "[DONE]");
    }

    #[tokio::test]
    async fn error_propagated() {
        let upstream: BoxStream<'static, Result<Bytes, crate::error::Error>> =
            Box::pin(stream::iter(vec![
                Ok(Bytes::from("event: ping\ndata: {}\n\n")),
                Err(crate::error::Error::NetworkError("gone".into())),
            ]));
        let output = anthropic_to_chat_completions_stream(upstream);
        let results: Vec<_> = output.collect().await;

        // First item is the ping (skipped, so nothing), second is the error.
        // Actually the ping produces no output, so flat_map yields nothing for it.
        // The error chunk yields one Err.
        let errors: Vec<_> = results.iter().filter(|r| r.is_err()).collect();
        assert_eq!(errors.len(), 1);
    }

    #[test]
    fn translate_event_message_start() {
        let raw = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_42\",\"model\":\"claude-opus-4-6\",\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}";
        let mut state = ChatCompletionsStreamState::new();
        let result = state
            .translate(raw)
            .expect("should not error")
            .expect("should produce output");

        assert_eq!(state.msg_id, "msg_42");
        assert_eq!(state.msg_model, "claude-opus-4-6");
        assert!(result.starts_with("data: "));
        assert!(result.ends_with("\n\n"));

        let chunk = parse_sse_chunk(result.trim_end());
        assert_eq!(chunk["choices"][0]["delta"]["role"], "assistant");
    }

    #[test]
    fn translate_event_content_delta() {
        let raw = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}";
        let mut state = ChatCompletionsStreamState {
            msg_id: String::from("msg_1"),
            msg_model: String::from("m"),
            ..ChatCompletionsStreamState::new()
        };
        let result = state
            .translate(raw)
            .expect("should not error")
            .expect("should produce output");
        let chunk = parse_sse_chunk(result.trim_end());
        assert_eq!(chunk["choices"][0]["delta"]["content"], "hi");
    }

    #[test]
    fn translate_event_tool_call_json_delta() {
        // InputJsonDelta should now produce a tool_calls chunk (not be skipped).
        let raw = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{}\"}}";
        let mut state = ChatCompletionsStreamState {
            msg_id: String::from("msg_1"),
            msg_model: String::from("m"),
            tool_index: 1,
            block_to_tool: std::collections::HashMap::from([(1u32, 0u32)]),
        };
        let result = state
            .translate(raw)
            .expect("should not error")
            .expect("should produce output");
        let chunk = parse_sse_chunk(result.trim_end());
        assert_eq!(chunk["choices"][0]["delta"]["tool_calls"][0]["index"], 0);
        assert_eq!(
            chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"],
            "{}"
        );
    }

    #[test]
    fn find_double_newline_basic() {
        assert_eq!(find_double_newline(b"abc\n\ndef"), Some(3));
        assert_eq!(find_double_newline(b"\n\n"), Some(0));
        assert_eq!(find_double_newline(b"abc\ndef"), None);
        assert_eq!(find_double_newline(b""), None);
    }

    // ── Responses API stream tests ──────────────────────────────────

    /// Collect all output chunks from the Responses API translator.
    async fn run_responses_stream(input_chunks: Vec<Bytes>) -> String {
        let upstream: BoxStream<'static, Result<Bytes, crate::error::Error>> =
            Box::pin(stream::iter(input_chunks.into_iter().map(Ok)));
        let output = anthropic_to_responses_stream(upstream);
        let results: Vec<_> = output.collect().await;
        results
            .into_iter()
            .map(|r| String::from_utf8(r.unwrap().to_vec()).unwrap())
            .collect::<Vec<_>>()
            .join("")
    }

    /// Parse a Responses API SSE event: `event: <type>\ndata: <json>\n\n`.
    /// Returns (event_type, parsed_json).
    fn parse_responses_sse_event(raw: &str) -> (&str, serde_json::Value) {
        let mut event_type = "";
        let mut data_str = "";
        for line in raw.lines() {
            if let Some(rest) = line.strip_prefix("event: ") {
                event_type = rest.trim();
            } else if let Some(rest) = line.strip_prefix("data: ") {
                data_str = rest.trim();
            }
        }
        let value: serde_json::Value = serde_json::from_str(data_str).expect("valid JSON");
        (event_type, value)
    }

    /// Split concatenated Responses API SSE events into individual events.
    /// Each event is delimited by `\n\n`.
    fn split_responses_events(raw: &str) -> Vec<&str> {
        raw.split("\n\n").filter(|s| !s.is_empty()).collect()
    }

    #[test]
    fn translate_event_to_responses_message_start() {
        let raw = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_42\",\"model\":\"claude-opus-4-6\",\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}";
        let mut state = ResponsesStreamState::default();
        let result = state
            .translate(raw)
            .expect("should not error")
            .expect("should produce output");

        assert_eq!(state.msg_id, "msg_42");
        assert_eq!(state.msg_model, "claude-opus-4-6");
        assert_eq!(state.input_tokens, 10);

        let events = split_responses_events(&result);
        assert_eq!(
            events.len(),
            3,
            "message_start should produce 3 events: {events:?}"
        );

        let (typ0, data0) = parse_responses_sse_event(events[0]);
        assert_eq!(typ0, "response.created");
        assert_eq!(data0["response"]["id"], "msg_42");
        assert_eq!(data0["response"]["status"], "in_progress");
        assert_eq!(data0["response"]["output"], json!([]));

        let (typ1, data1) = parse_responses_sse_event(events[1]);
        assert_eq!(typ1, "response.output_item.added");
        assert_eq!(data1["output_index"], 0);
        assert_eq!(data1["item"]["type"], "message");
        assert_eq!(data1["item"]["role"], "assistant");

        let (typ2, data2) = parse_responses_sse_event(events[2]);
        assert_eq!(typ2, "response.content_part.added");
        assert_eq!(data2["output_index"], 0);
        assert_eq!(data2["content_index"], 0);
        assert_eq!(data2["part"]["type"], "output_text");
    }

    #[test]
    fn translate_event_to_responses_content_delta() {
        let raw = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}";
        let mut state = ResponsesStreamState {
            msg_id: "msg_1".to_string(),
            msg_model: "m".to_string(),
            ..Default::default()
        };
        let result = state
            .translate(raw)
            .expect("should not error")
            .expect("should produce output");

        let events = split_responses_events(&result);
        assert_eq!(events.len(), 1);

        let (typ, data) = parse_responses_sse_event(events[0]);
        assert_eq!(typ, "response.output_text.delta");
        assert_eq!(data["delta"], "hi");
        assert_eq!(data["output_index"], 0);
        assert_eq!(data["content_index"], 0);

        // Text should be accumulated.
        assert_eq!(state.accumulated_text, "hi");
    }

    #[tokio::test]
    async fn complete_responses_stream_translation() {
        let input = full_anthropic_stream();
        let output = run_responses_stream(vec![Bytes::from(input)]).await;
        let events = split_responses_events(&output);

        // Expected sequence:
        // message_start  -> response.created, output_item.added, content_part.added (3)
        // content_block_delta "Hello"  -> output_text.delta (1)
        // content_block_delta " world" -> output_text.delta (1)
        // message_delta   -> output_text.done, output_item.done (2)
        // message_stop    -> response.completed (1)
        // Total: 8
        assert_eq!(events.len(), 8, "expected 8 events, got: {events:#?}");

        // Verify event types in order.
        let event_types: Vec<&str> = events
            .iter()
            .map(|e| {
                for line in e.lines() {
                    if let Some(rest) = line.strip_prefix("event: ") {
                        return rest.trim();
                    }
                }
                ""
            })
            .collect();

        assert_eq!(
            event_types,
            vec![
                "response.created",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.done",
                "response.output_item.done",
                "response.completed",
            ]
        );

        // Verify response.created
        let (_, created) = parse_responses_sse_event(events[0]);
        assert_eq!(created["response"]["id"], "msg_123");
        assert_eq!(created["response"]["model"], "claude-opus-4-6");
        assert_eq!(created["response"]["status"], "in_progress");

        // Verify deltas
        let (_, delta0) = parse_responses_sse_event(events[3]);
        assert_eq!(delta0["delta"], "Hello");
        let (_, delta1) = parse_responses_sse_event(events[4]);
        assert_eq!(delta1["delta"], " world");

        // Verify output_text.done has accumulated text
        let (_, text_done) = parse_responses_sse_event(events[5]);
        assert_eq!(text_done["text"], "Hello world");

        // Verify output_item.done has the full content
        let (_, item_done) = parse_responses_sse_event(events[6]);
        assert_eq!(item_done["item"]["content"][0]["text"], "Hello world");

        // Verify response.completed has full text and usage
        let (_, completed) = parse_responses_sse_event(events[7]);
        assert_eq!(completed["response"]["status"], "completed");
        assert_eq!(
            completed["response"]["output"][0]["content"][0]["text"],
            "Hello world"
        );
        assert_eq!(completed["response"]["usage"]["input_tokens"], 25);
        assert_eq!(completed["response"]["usage"]["output_tokens"], 15);
        assert_eq!(completed["response"]["usage"]["total_tokens"], 40);
    }

    fn anthropic_tool_call_stream() -> String {
        [
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_tc\",\"model\":\"claude-opus-4-6\",\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":20,\"output_tokens\":1}}}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Let me check.\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_01\",\"name\":\"get_weather\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"loc\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"ation\\\":\\\"NYC\\\"}\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":30}}\n\n",
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
        ].concat()
    }

    #[tokio::test]
    async fn complete_responses_stream_with_tool_calls() {
        let input = anthropic_tool_call_stream();
        let output = run_responses_stream(vec![Bytes::from(input)]).await;
        let events = split_responses_events(&output);

        // Expected sequence:
        // message_start           -> response.created, output_item.added (msg), content_part.added (3)
        // content_block_start[0]  -> (text block, skipped)
        // content_block_delta[0]  -> output_text.delta "Let me check." (1)
        // content_block_stop[0]   -> (text block stop, skipped)
        // content_block_start[1]  -> output_item.added (function_call) (1)
        // content_block_delta[1]  -> function_call_arguments.delta (1)
        // content_block_delta[1]  -> function_call_arguments.delta (1)
        // content_block_stop[1]   -> function_call_arguments.done, output_item.done (2)
        // message_delta           -> output_text.done, output_item.done (for text) (2)
        // message_stop            -> response.completed (1)
        // Total: 12

        let event_types: Vec<&str> = events
            .iter()
            .map(|e| {
                for line in e.lines() {
                    if let Some(rest) = line.strip_prefix("event: ") {
                        return rest.trim();
                    }
                }
                ""
            })
            .collect();

        assert_eq!(
            event_types,
            vec![
                "response.created",
                "response.output_item.added", // text message at index 0
                "response.content_part.added",
                "response.output_text.delta", // "Let me check."
                "response.output_item.added", // function_call at index 1
                "response.function_call_arguments.delta",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
                "response.output_item.done", // function_call done
                "response.output_text.done", // text done (from message_delta)
                "response.output_item.done", // text message done
                "response.completed",
            ],
            "event types mismatch: {event_types:#?}"
        );

        // Verify the text delta
        let (_, text_delta) = parse_responses_sse_event(events[3]);
        assert_eq!(text_delta["delta"], "Let me check.");

        // Verify function_call output_item.added
        let (_, fc_added) = parse_responses_sse_event(events[4]);
        assert_eq!(fc_added["output_index"], 1);
        assert_eq!(fc_added["item"]["type"], "function_call");
        assert_eq!(fc_added["item"]["name"], "get_weather");
        assert_eq!(fc_added["item"]["id"], "toolu_01");
        assert_eq!(fc_added["item"]["call_id"], "toolu_01");
        assert_eq!(fc_added["item"]["status"], "in_progress");

        // Verify argument deltas
        let (_, arg_delta0) = parse_responses_sse_event(events[5]);
        assert_eq!(arg_delta0["delta"], "{\"loc");
        assert_eq!(arg_delta0["item_id"], "toolu_01");
        assert_eq!(arg_delta0["output_index"], 1);
        let (_, arg_delta1) = parse_responses_sse_event(events[6]);
        assert_eq!(arg_delta1["delta"], "ation\":\"NYC\"}");

        // Verify function_call_arguments.done
        let (_, args_done) = parse_responses_sse_event(events[7]);
        assert_eq!(args_done["arguments"], "{\"location\":\"NYC\"}");
        assert_eq!(args_done["item_id"], "toolu_01");
        assert_eq!(args_done["output_index"], 1);

        // Verify function_call output_item.done
        let (_, fc_done) = parse_responses_sse_event(events[8]);
        assert_eq!(fc_done["item"]["type"], "function_call");
        assert_eq!(fc_done["item"]["name"], "get_weather");
        assert_eq!(fc_done["item"]["arguments"], "{\"location\":\"NYC\"}");
        assert_eq!(fc_done["item"]["status"], "completed");

        // Verify text output_text.done
        let (_, text_done) = parse_responses_sse_event(events[9]);
        assert_eq!(text_done["text"], "Let me check.");

        // Verify response.completed has both text and function_call in output
        let (_, completed) = parse_responses_sse_event(events[11]);
        assert_eq!(completed["response"]["status"], "completed");
        let output = completed["response"]["output"].as_array().unwrap();
        assert_eq!(output.len(), 2, "output should have text + function_call");
        assert_eq!(output[0]["type"], "message");
        assert_eq!(output[0]["content"][0]["text"], "Let me check.");
        assert_eq!(output[1]["type"], "function_call");
        assert_eq!(output[1]["name"], "get_weather");
        assert_eq!(output[1]["arguments"], "{\"location\":\"NYC\"}");
        assert_eq!(output[1]["call_id"], "toolu_01");

        // Verify usage
        assert_eq!(completed["response"]["usage"]["input_tokens"], 20);
        assert_eq!(completed["response"]["usage"]["output_tokens"], 30);
        assert_eq!(completed["response"]["usage"]["total_tokens"], 50);
    }

    // ── Chat Completions → Responses API stream tests ────────────────

    fn full_chat_completions_stream() -> String {
        [
            "data: {\"id\":\"chatcmpl-abc\",\"object\":\"chat.completion.chunk\",\"model\":\"google/gemini-2.5-pro\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl-abc\",\"object\":\"chat.completion.chunk\",\"model\":\"google/gemini-2.5-pro\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl-abc\",\"object\":\"chat.completion.chunk\",\"model\":\"google/gemini-2.5-pro\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\" world\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl-abc\",\"object\":\"chat.completion.chunk\",\"model\":\"google/gemini-2.5-pro\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
        ].concat()
    }

    /// Collect all output chunks from the Chat Completions → Responses translator.
    async fn run_chat_to_responses_stream(input_chunks: Vec<Bytes>) -> String {
        let upstream: BoxStream<'static, Result<Bytes, crate::error::Error>> =
            Box::pin(stream::iter(input_chunks.into_iter().map(Ok)));
        let output = chat_completions_to_responses_stream(upstream);
        let results: Vec<_> = output.collect().await;
        results
            .into_iter()
            .map(|r| String::from_utf8(r.unwrap().to_vec()).unwrap())
            .collect::<Vec<_>>()
            .join("")
    }

    // ── Responses API → Chat Completions stream tests ─────────────

    fn full_responses_api_stream() -> String {
        [
            "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_123\",\"object\":\"response\",\"model\":\"gpt-4o\",\"status\":\"in_progress\",\"output\":[]}}\n\n",
            "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"msg_1\",\"role\":\"assistant\",\"content\":[]}}\n\n",
            "event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\"}}\n\n",
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"content_index\":0,\"delta\":\"Hello\"}\n\n",
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"content_index\":0,\"delta\":\" world\"}\n\n",
            "event: response.output_text.done\ndata: {\"type\":\"response.output_text.done\",\"output_index\":0,\"content_index\":0,\"text\":\"Hello world\"}\n\n",
            "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"msg_1\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"Hello world\"}]}}\n\n",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_123\",\"object\":\"response\",\"model\":\"gpt-4o\",\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"id\":\"msg_1\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"Hello world\"}]}]}}\n\n",
        ].concat()
    }

    /// Collect all output chunks from the Responses → Chat Completions translator.
    async fn run_responses_to_chat_stream(input_chunks: Vec<Bytes>) -> String {
        let upstream: BoxStream<'static, Result<Bytes, crate::error::Error>> =
            Box::pin(stream::iter(input_chunks.into_iter().map(Ok)));
        let output = responses_to_chat_completions_stream(upstream);
        let results: Vec<_> = output.collect().await;
        results
            .into_iter()
            .map(|r| String::from_utf8(r.unwrap().to_vec()).unwrap())
            .collect::<Vec<_>>()
            .join("")
    }

    #[tokio::test]
    async fn complete_responses_to_chat_stream_translation() {
        let input = full_responses_api_stream();
        let output = run_responses_to_chat_stream(vec![Bytes::from(input)]).await;
        let chunks: Vec<&str> = output.split("data: ").filter(|s| !s.is_empty()).collect();

        // role chunk, "Hello" delta, " world" delta, finish chunk, [DONE] = 5
        assert_eq!(chunks.len(), 5, "expected 5 output chunks, got: {chunks:?}");

        // First chunk: role announcement
        let c0 = parse_sse_chunk(&format!("data: {}", chunks[0]));
        assert_eq!(c0["id"], "resp_123");
        assert_eq!(c0["object"], "chat.completion.chunk");
        assert_eq!(c0["model"], "gpt-4o");
        assert_eq!(c0["choices"][0]["delta"]["role"], "assistant");
        assert!(c0["choices"][0]["finish_reason"].is_null());

        // Second chunk: "Hello"
        let c1 = parse_sse_chunk(&format!("data: {}", chunks[1]));
        assert_eq!(c1["choices"][0]["delta"]["content"], "Hello");

        // Third chunk: " world"
        let c2 = parse_sse_chunk(&format!("data: {}", chunks[2]));
        assert_eq!(c2["choices"][0]["delta"]["content"], " world");

        // Fourth chunk: finish_reason
        let c3 = parse_sse_chunk(&format!("data: {}", chunks[3]));
        assert_eq!(c3["choices"][0]["finish_reason"], "stop");
        assert!(c3["choices"][0]["delta"].as_object().unwrap().is_empty());

        // Fifth chunk: [DONE]
        assert_eq!(chunks[4].trim(), "[DONE]");
    }

    #[tokio::test]
    async fn complete_chat_to_responses_stream_translation() {
        let input = full_chat_completions_stream();
        let output = run_chat_to_responses_stream(vec![Bytes::from(input)]).await;
        let events = split_responses_events(&output);

        // Expected sequence:
        // role chunk     -> response.created, output_item.added, content_part.added (3)
        // "Hello" delta  -> output_text.delta (1)
        // " world" delta -> output_text.delta (1)
        // finish chunk   -> output_text.done, output_item.done, response.completed (3)
        // [DONE]         -> (skipped)
        // Total: 8
        assert_eq!(events.len(), 8, "expected 8 events, got: {events:#?}");

        // Verify event types in order.
        let event_types: Vec<&str> = events
            .iter()
            .map(|e| {
                for line in e.lines() {
                    if let Some(rest) = line.strip_prefix("event: ") {
                        return rest.trim();
                    }
                }
                ""
            })
            .collect();

        assert_eq!(
            event_types,
            vec![
                "response.created",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.done",
                "response.output_item.done",
                "response.completed",
            ]
        );

        // Verify response.created
        let (_, created) = parse_responses_sse_event(events[0]);
        assert_eq!(created["response"]["id"], "chatcmpl-abc");
        assert_eq!(created["response"]["model"], "google/gemini-2.5-pro");
        assert_eq!(created["response"]["status"], "in_progress");

        // Verify deltas
        let (_, delta0) = parse_responses_sse_event(events[3]);
        assert_eq!(delta0["delta"], "Hello");
        let (_, delta1) = parse_responses_sse_event(events[4]);
        assert_eq!(delta1["delta"], " world");

        // Verify output_text.done has accumulated text
        let (_, text_done) = parse_responses_sse_event(events[5]);
        assert_eq!(text_done["text"], "Hello world");

        // Verify output_item.done has the full content
        let (_, item_done) = parse_responses_sse_event(events[6]);
        assert_eq!(item_done["item"]["content"][0]["text"], "Hello world");

        // Verify response.completed
        let (_, completed) = parse_responses_sse_event(events[7]);
        assert_eq!(completed["response"]["status"], "completed");
    }

    // ── Full Anthropic → CC conversation (unit-level translate) ──────

    /// Walk each event of a complete Anthropic text-only stream through
    /// ChatCompletionsStreamState::translate(), verifying the output at
    /// each step and that the assembled sequence forms a valid CC stream.
    #[test]
    fn anthropic_to_cc_full_conversation_unit() {
        let mut state = ChatCompletionsStreamState::new();
        let mut outputs: Vec<String> = Vec::new();

        // 1. message_start → role chunk
        let raw = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_123\",\"model\":\"claude-opus-4-6\",\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}}";
        let result = state
            .translate(raw)
            .unwrap()
            .expect("message_start should produce output");
        assert_eq!(state.msg_id, "msg_123");
        assert_eq!(state.msg_model, "claude-opus-4-6");
        let chunk = parse_sse_chunk(result.trim_end());
        assert_eq!(chunk["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(chunk["id"], "msg_123");
        assert_eq!(chunk["model"], "claude-opus-4-6");
        outputs.push(result);

        // 2. content_block_start (text) → None
        let raw = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}";
        assert!(
            state.translate(raw).unwrap().is_none(),
            "text block start should produce None"
        );

        // 3. content_block_delta "Hello" → content chunk
        let raw = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello\"}}";
        let result = state
            .translate(raw)
            .unwrap()
            .expect("text delta should produce output");
        let chunk = parse_sse_chunk(result.trim_end());
        assert_eq!(chunk["choices"][0]["delta"]["content"], "Hello");
        outputs.push(result);

        // 4. content_block_delta " world" → content chunk
        let raw = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\" world\"}}";
        let result = state
            .translate(raw)
            .unwrap()
            .expect("text delta should produce output");
        let chunk = parse_sse_chunk(result.trim_end());
        assert_eq!(chunk["choices"][0]["delta"]["content"], " world");
        outputs.push(result);

        // 5. content_block_stop → None
        let raw = "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}";
        assert!(
            state.translate(raw).unwrap().is_none(),
            "content_block_stop should produce None"
        );

        // 6. message_delta with stop_reason → finish chunk
        let raw = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}";
        let result = state
            .translate(raw)
            .unwrap()
            .expect("message_delta should produce output");
        let chunk = parse_sse_chunk(result.trim_end());
        assert_eq!(chunk["choices"][0]["finish_reason"], "stop");
        assert!(chunk["choices"][0]["delta"].as_object().unwrap().is_empty());
        outputs.push(result);

        // 7. message_stop → [DONE]
        let raw = "event: message_stop\ndata: {\"type\":\"message_stop\"}";
        let result = state
            .translate(raw)
            .unwrap()
            .expect("message_stop should produce output");
        assert_eq!(result, SSE_DONE);
        outputs.push(result);

        // Verify the collected outputs form a valid CC stream:
        // - All non-DONE outputs parse as JSON
        // - All have object "chat.completion.chunk"
        // - Consistent id/model throughout
        for output in &outputs[..outputs.len() - 1] {
            let json_str = output.strip_prefix("data: ").unwrap().trim();
            let v: serde_json::Value = serde_json::from_str(json_str).unwrap();
            assert_eq!(v["object"], "chat.completion.chunk");
            assert_eq!(v["id"], "msg_123");
            assert_eq!(v["model"], "claude-opus-4-6");
        }
        assert_eq!(outputs.len(), 5, "role + 2 deltas + finish + DONE");
    }

    // ── Anthropic tool use → CC (unit-level translate) ───────────────

    #[test]
    fn anthropic_tool_use_to_cc_unit() {
        let mut state = ChatCompletionsStreamState::new();

        // message_start
        let raw = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_tool\",\"model\":\"claude-opus-4-6\",\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":20,\"output_tokens\":1}}}";
        let result = state.translate(raw).unwrap().unwrap();
        let chunk = parse_sse_chunk(result.trim_end());
        assert_eq!(chunk["choices"][0]["delta"]["role"], "assistant");

        // content_block_start (tool_use) → tool_call_start chunk
        let raw = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"call_1\",\"name\":\"read_file\"}}";
        let result = state
            .translate(raw)
            .unwrap()
            .expect("tool_use block start should produce output");
        let chunk = parse_sse_chunk(result.trim_end());
        let tc = &chunk["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(tc["id"], "call_1");
        assert_eq!(tc["type"], "function");
        assert_eq!(tc["function"]["name"], "read_file");
        assert_eq!(tc["function"]["arguments"], "");
        assert_eq!(tc["index"], 0);

        // input_json_delta partial: '{"pa'
        let raw = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"pa\"}}";
        let result = state
            .translate(raw)
            .unwrap()
            .expect("json delta should produce output");
        let chunk = parse_sse_chunk(result.trim_end());
        assert_eq!(
            chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"],
            "{\"pa"
        );
        assert_eq!(chunk["choices"][0]["delta"]["tool_calls"][0]["index"], 0);

        // input_json_delta partial: 'th":"/etc/hostname"}'
        let raw = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"th\\\":\\\"/etc/hostname\\\"}\"}}";
        let result = state
            .translate(raw)
            .unwrap()
            .expect("json delta should produce output");
        let chunk = parse_sse_chunk(result.trim_end());
        assert_eq!(
            chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"],
            "th\":\"/etc/hostname\"}"
        );

        // content_block_stop → None (for CC translation)
        let raw = "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}";
        assert!(state.translate(raw).unwrap().is_none());

        // message_delta with stop_reason "tool_use" → finish_reason "tool_calls"
        let raw = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":30}}";
        let result = state.translate(raw).unwrap().unwrap();
        let chunk = parse_sse_chunk(result.trim_end());
        assert_eq!(chunk["choices"][0]["finish_reason"], "tool_calls");

        // message_stop → [DONE]
        let raw = "event: message_stop\ndata: {\"type\":\"message_stop\"}";
        let result = state.translate(raw).unwrap().unwrap();
        assert_eq!(result, SSE_DONE);
    }

    // ── Anthropic → Responses API full sequence (unit-level) ─────────

    #[test]
    fn anthropic_to_responses_full_conversation_unit() {
        let mut state = ResponsesStreamState::default();

        // 1. message_start → response.created + output_item.added + content_part.added
        let raw = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_123\",\"model\":\"claude-opus-4-6\",\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}}";
        let result = state.translate(raw).unwrap().unwrap();
        let events = split_responses_events(&result);
        assert_eq!(events.len(), 3, "message_start should produce 3 events");

        let types: Vec<&str> = events
            .iter()
            .map(|e| parse_responses_sse_event(e).0)
            .collect();
        assert_eq!(
            types,
            [
                "response.created",
                "response.output_item.added",
                "response.content_part.added"
            ]
        );

        let (_, created) = parse_responses_sse_event(events[0]);
        assert_eq!(created["response"]["id"], "msg_123");
        assert_eq!(created["response"]["model"], "claude-opus-4-6");
        assert_eq!(created["response"]["status"], "in_progress");

        let (_, added) = parse_responses_sse_event(events[1]);
        assert_eq!(added["item"]["role"], "assistant");
        assert_eq!(added["output_index"], 0);

        let (_, part) = parse_responses_sse_event(events[2]);
        assert_eq!(part["part"]["type"], "output_text");

        // 2. content_block_start (text) → None
        let raw = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}";
        assert!(state.translate(raw).unwrap().is_none());

        // 3. content_block_delta "Hello" → output_text.delta
        let raw = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello\"}}";
        let result = state.translate(raw).unwrap().unwrap();
        let events = split_responses_events(&result);
        assert_eq!(events.len(), 1);
        let (typ, data) = parse_responses_sse_event(events[0]);
        assert_eq!(typ, "response.output_text.delta");
        assert_eq!(data["delta"], "Hello");

        // 4. content_block_delta " world" → output_text.delta
        let raw = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\" world\"}}";
        let result = state.translate(raw).unwrap().unwrap();
        let events = split_responses_events(&result);
        let (typ, data) = parse_responses_sse_event(events[0]);
        assert_eq!(typ, "response.output_text.delta");
        assert_eq!(data["delta"], " world");

        // 5. content_block_stop → None (text block)
        let raw = "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}";
        assert!(state.translate(raw).unwrap().is_none());

        // 6. message_delta → output_text.done + output_item.done
        let raw = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}";
        let result = state.translate(raw).unwrap().unwrap();
        let events = split_responses_events(&result);
        assert_eq!(events.len(), 2);
        let types: Vec<&str> = events
            .iter()
            .map(|e| parse_responses_sse_event(e).0)
            .collect();
        assert_eq!(
            types,
            ["response.output_text.done", "response.output_item.done"]
        );

        let (_, text_done) = parse_responses_sse_event(events[0]);
        assert_eq!(text_done["text"], "Hello world");

        let (_, item_done) = parse_responses_sse_event(events[1]);
        assert_eq!(item_done["item"]["content"][0]["text"], "Hello world");
        assert_eq!(item_done["item"]["status"], "completed");

        // 7. message_stop → response.completed
        let raw = "event: message_stop\ndata: {\"type\":\"message_stop\"}";
        let result = state.translate(raw).unwrap().unwrap();
        let events = split_responses_events(&result);
        assert_eq!(events.len(), 1);
        let (typ, data) = parse_responses_sse_event(events[0]);
        assert_eq!(typ, "response.completed");
        assert_eq!(data["response"]["status"], "completed");
        assert_eq!(
            data["response"]["output"][0]["content"][0]["text"],
            "Hello world"
        );
        assert_eq!(data["response"]["usage"]["input_tokens"], 10);
        assert_eq!(data["response"]["usage"]["output_tokens"], 5);
        assert_eq!(data["response"]["usage"]["total_tokens"], 15);
    }

    // ── Chat Completions → Responses API (unit-level translate) ──────

    #[test]
    fn chat_to_responses_full_conversation_unit() {
        let mut state = ChatToResponsesStreamState::new();

        // 1. First chunk (role) → response.created + output_item.added + content_part.added
        let raw = "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gemini-2.5\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}";
        let result = state.translate(raw).unwrap().unwrap();
        let events = split_responses_events(&result);
        assert_eq!(events.len(), 3, "role chunk should produce 3 events");
        let types: Vec<&str> = events
            .iter()
            .map(|e| parse_responses_sse_event(e).0)
            .collect();
        assert_eq!(
            types,
            [
                "response.created",
                "response.output_item.added",
                "response.content_part.added"
            ]
        );

        let (_, created) = parse_responses_sse_event(events[0]);
        assert_eq!(created["response"]["id"], "chatcmpl-1");
        assert_eq!(created["response"]["model"], "gemini-2.5");
        assert_eq!(created["response"]["status"], "in_progress");

        // 2. Content delta "Hello" → output_text.delta
        let raw = "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gemini-2.5\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"},\"finish_reason\":null}]}";
        let result = state.translate(raw).unwrap().unwrap();
        let events = split_responses_events(&result);
        assert_eq!(events.len(), 1);
        let (typ, data) = parse_responses_sse_event(events[0]);
        assert_eq!(typ, "response.output_text.delta");
        assert_eq!(data["delta"], "Hello");

        // 3. Content delta " there" → output_text.delta
        let raw = "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gemini-2.5\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\" there\"},\"finish_reason\":null}]}";
        let result = state.translate(raw).unwrap().unwrap();
        let events = split_responses_events(&result);
        let (typ, data) = parse_responses_sse_event(events[0]);
        assert_eq!(typ, "response.output_text.delta");
        assert_eq!(data["delta"], " there");

        // 4. Finish chunk → output_text.done + output_item.done + response.completed
        let raw = "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gemini-2.5\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}";
        let result = state.translate(raw).unwrap().unwrap();
        let events = split_responses_events(&result);
        assert_eq!(events.len(), 3, "finish chunk should produce 3 events");
        let types: Vec<&str> = events
            .iter()
            .map(|e| parse_responses_sse_event(e).0)
            .collect();
        assert_eq!(
            types,
            [
                "response.output_text.done",
                "response.output_item.done",
                "response.completed"
            ]
        );

        let (_, text_done) = parse_responses_sse_event(events[0]);
        assert_eq!(text_done["text"], "Hello there");

        let (_, item_done) = parse_responses_sse_event(events[1]);
        assert_eq!(item_done["item"]["content"][0]["text"], "Hello there");
        assert_eq!(item_done["item"]["status"], "completed");

        let (_, completed) = parse_responses_sse_event(events[2]);
        assert_eq!(completed["response"]["status"], "completed");

        // 5. [DONE] → None
        let raw = "data: [DONE]";
        assert!(
            state.translate(raw).unwrap().is_none(),
            "[DONE] should produce None"
        );
    }

    // ── Responses API → CC (unit-level translate) ────────────────────

    #[test]
    fn responses_to_cc_full_conversation_unit() {
        let mut state = ResponsesToChatState::new();

        // response.created → role chunk
        let raw = "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_42\",\"object\":\"response\",\"model\":\"gpt-4o\",\"status\":\"in_progress\",\"output\":[]}}";
        let result = state.translate(raw).unwrap().unwrap();
        let chunk = parse_sse_chunk(result.trim_end());
        assert_eq!(chunk["id"], "resp_42");
        assert_eq!(chunk["model"], "gpt-4o");
        assert_eq!(chunk["choices"][0]["delta"]["role"], "assistant");

        // output_item.added → None
        let raw = "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"msg_1\",\"role\":\"assistant\",\"content\":[]}}";
        assert!(state.translate(raw).unwrap().is_none());

        // content_part.added → None
        let raw = "event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\"}}";
        assert!(state.translate(raw).unwrap().is_none());

        // output_text.delta "Hi" → content chunk
        let raw = "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"content_index\":0,\"delta\":\"Hi\"}";
        let result = state.translate(raw).unwrap().unwrap();
        let chunk = parse_sse_chunk(result.trim_end());
        assert_eq!(chunk["choices"][0]["delta"]["content"], "Hi");
        assert_eq!(chunk["id"], "resp_42");

        // output_text.done → None
        let raw = "event: response.output_text.done\ndata: {\"type\":\"response.output_text.done\",\"output_index\":0,\"content_index\":0,\"text\":\"Hi\"}";
        assert!(state.translate(raw).unwrap().is_none());

        // response.completed → finish chunk + [DONE]
        let raw = "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_42\",\"object\":\"response\",\"model\":\"gpt-4o\",\"status\":\"completed\",\"output\":[]}}";
        let result = state.translate(raw).unwrap().unwrap();
        // Should contain a finish chunk and then [DONE]
        assert!(
            result.contains("\"finish_reason\":\"stop\""),
            "should have stop finish_reason"
        );
        assert!(result.contains("[DONE]"), "should end with [DONE]");
    }

    // ── Error handling in streams ────────────────────────────────────

    #[test]
    fn cc_translate_invalid_json_is_error() {
        let mut state = ChatCompletionsStreamState::new();
        let raw = "event: message_start\ndata: {not valid json!!!}";
        let result = state.translate(raw);
        assert!(result.is_err(), "invalid JSON should produce an error");
        let err = result.unwrap_err();
        assert!(
            err.to_string().contains("malformed message_start"),
            "error should mention the event type: {err}"
        );
    }

    #[test]
    fn cc_translate_truncated_json_is_error() {
        let mut state = ChatCompletionsStreamState::new();
        let raw =
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg";
        let result = state.translate(raw);
        assert!(result.is_err(), "truncated JSON should produce an error");
        let err = result.unwrap_err();
        assert!(
            err.to_string().contains("malformed"),
            "error should be descriptive: {err}"
        );
    }

    #[test]
    fn cc_translate_missing_event_type_is_none() {
        let mut state = ChatCompletionsStreamState::new();
        // data-only line with no event: prefix
        let raw = "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\"}}";
        let result = state.translate(raw).unwrap();
        assert!(result.is_none(), "missing event type should produce None");
    }

    #[test]
    fn responses_translate_invalid_json_is_error() {
        let mut state = ResponsesStreamState::default();
        let raw = "event: message_start\ndata: <<<bad json>>>";
        let result = state.translate(raw);
        assert!(result.is_err(), "invalid JSON should produce an error");
    }

    #[test]
    fn responses_translate_truncated_json_is_error() {
        let mut state = ResponsesStreamState::default();
        let raw = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\"";
        let result = state.translate(raw);
        assert!(result.is_err(), "truncated JSON should produce an error");
    }

    #[test]
    fn chat_to_responses_translate_invalid_json_is_error() {
        let mut state = ChatToResponsesStreamState::new();
        let raw = "data: {broken json here}";
        let result = state.translate(raw);
        assert!(result.is_err(), "invalid JSON should produce an error");
        let err = result.unwrap_err();
        assert!(
            err.to_string().contains("malformed"),
            "error should be a malformed-data error: {err}"
        );
    }

    #[test]
    fn responses_to_cc_translate_invalid_json_is_error() {
        let mut state = ResponsesToChatState::new();
        let raw = "event: response.created\ndata: {this is not json}";
        let result = state.translate(raw);
        assert!(result.is_err(), "invalid JSON should produce an error");
    }

    #[test]
    fn cc_translate_blank_input_is_none() {
        let mut state = ChatCompletionsStreamState::new();
        let result = state.translate("").unwrap();
        assert!(result.is_none(), "blank input should produce None");
    }

    #[test]
    fn cc_translate_comment_only_is_none() {
        let mut state = ChatCompletionsStreamState::new();
        // SSE spec: lines starting with : are comments
        let result = state.translate(": this is a comment").unwrap();
        assert!(result.is_none(), "comment-only input should produce None");
    }

    // ── Anthropic thinking deltas are skipped ────────────────────────

    #[test]
    fn cc_translate_thinking_delta_skipped() {
        let mut state = ChatCompletionsStreamState::new();
        let raw = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"Let me reason about this...\"}}";
        let result = state.translate(raw).unwrap();
        assert!(
            result.is_none(),
            "thinking_delta should be skipped in CC translation"
        );
    }

    #[test]
    fn responses_translate_thinking_delta_skipped() {
        let mut state = ResponsesStreamState::default();
        let raw = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"Let me reason about this...\"}}";
        let result = state.translate(raw).unwrap();
        assert!(
            result.is_none(),
            "thinking_delta should be skipped in Responses translation"
        );
    }

    // ── Stop reason mapping edge cases ───────────────────────────────

    #[test]
    fn cc_translate_stop_sequence_maps_to_stop() {
        let mut state = ChatCompletionsStreamState {
            msg_id: "msg_1".into(),
            msg_model: "m".into(),
            ..ChatCompletionsStreamState::new()
        };
        let raw = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"stop_sequence\"},\"usage\":{\"output_tokens\":10}}";
        let result = state.translate(raw).unwrap().unwrap();
        let chunk = parse_sse_chunk(result.trim_end());
        assert_eq!(chunk["choices"][0]["finish_reason"], "stop");
    }

    #[test]
    fn cc_translate_message_delta_without_stop_reason_is_none() {
        let mut state = ChatCompletionsStreamState {
            msg_id: "msg_1".into(),
            msg_model: "m".into(),
            ..ChatCompletionsStreamState::new()
        };
        let raw = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{},\"usage\":{\"output_tokens\":10}}";
        let result = state.translate(raw).unwrap();
        assert!(
            result.is_none(),
            "message_delta without stop_reason should produce None"
        );
    }

    // ── Sequence number monotonicity ─────────────────────────────────

    #[test]
    fn responses_sequence_numbers_increase() {
        let mut state = ResponsesStreamState::default();

        // message_start
        let raw = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_seq\",\"model\":\"m\",\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}";
        let result = state.translate(raw).unwrap().unwrap();
        let events = split_responses_events(&result);
        // content_part.added has the first sequence number
        let (_, part) = parse_responses_sse_event(events[2]);
        let seq0 = part["sequence_number"].as_u64().unwrap();

        // Two text deltas
        let raw = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"a\"}}";
        let result = state.translate(raw).unwrap().unwrap();
        let events = split_responses_events(&result);
        let (_, data) = parse_responses_sse_event(events[0]);
        let seq1 = data["sequence_number"].as_u64().unwrap();
        assert!(
            seq1 > seq0,
            "sequence numbers should be monotonically increasing"
        );

        let raw = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"b\"}}";
        let result = state.translate(raw).unwrap().unwrap();
        let events = split_responses_events(&result);
        let (_, data) = parse_responses_sse_event(events[0]);
        let seq2 = data["sequence_number"].as_u64().unwrap();
        assert!(
            seq2 > seq1,
            "sequence numbers should be monotonically increasing"
        );
    }

    // ── Empty content delta is not emitted (CC → Responses) ─────────

    #[test]
    fn chat_to_responses_empty_content_skipped() {
        let mut state = ChatToResponsesStreamState::new();

        // Set up state with a first chunk
        let raw = "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}";
        state.translate(raw).unwrap(); // consume the first chunk

        // Empty content delta should be skipped
        let raw = "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\"},\"finish_reason\":null}]}";
        let result = state.translate(raw).unwrap();
        assert!(result.is_none(), "empty content delta should produce None");
    }

    // ── Multiple tool calls in one stream ────────────────────────────

    #[test]
    fn cc_translate_multiple_tool_calls_indexed() {
        let mut state = ChatCompletionsStreamState::new();

        // message_start
        let raw = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_multi\",\"model\":\"m\",\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}";
        state.translate(raw).unwrap();

        // First tool call at block index 0
        let raw = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"func_a\"}}";
        let result = state.translate(raw).unwrap().unwrap();
        let chunk = parse_sse_chunk(result.trim_end());
        assert_eq!(chunk["choices"][0]["delta"]["tool_calls"][0]["index"], 0);
        assert_eq!(
            chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
            "func_a"
        );

        // Second tool call at block index 1
        let raw = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t2\",\"name\":\"func_b\"}}";
        let result = state.translate(raw).unwrap().unwrap();
        let chunk = parse_sse_chunk(result.trim_end());
        assert_eq!(chunk["choices"][0]["delta"]["tool_calls"][0]["index"], 1);
        assert_eq!(
            chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
            "func_b"
        );
        assert_eq!(chunk["choices"][0]["delta"]["tool_calls"][0]["id"], "t2");

        // Delta for second tool call (block index 1 → CC tool index 1)
        let raw = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{}\"}}";
        let result = state.translate(raw).unwrap().unwrap();
        let chunk = parse_sse_chunk(result.trim_end());
        assert_eq!(chunk["choices"][0]["delta"]["tool_calls"][0]["index"], 1);
    }
}
