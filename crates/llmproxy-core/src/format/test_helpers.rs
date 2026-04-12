//! Mock response builders for testing streaming translators.
//!
//! These builders generate correctly-formatted SSE event sequences that
//! mirror what real APIs return. Each function returns a `Vec<String>`
//! where each element is one SSE event block (with `event:` and `data:` lines).

use serde_json::{Map, Value, json};

/// A content block in a mock Anthropic response stream.
pub(crate) enum MockContentBlock {
    Text(String),
    ToolUse {
        id: String,
        name: String,
        args: Map<String, Value>,
    },
    Thinking(String),
}

/// A tool call in a mock Chat Completions response stream.
pub(crate) struct MockToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Build a realistic Anthropic SSE stream from a sequence of content blocks.
///
/// Returns a `Vec<String>` where each element is one SSE event block,
/// including the `event:` and `data:` lines and trailing `\n\n`.
pub(crate) fn mock_anthropic_stream(
    id: &str,
    model: &str,
    blocks: &[MockContentBlock],
    stop_reason: &str,
) -> Vec<String> {
    let mut events = Vec::new();

    // message_start
    events.push(format!(
        "event: message_start\ndata: {}\n\n",
        json!({
            "type": "message_start",
            "message": {
                "id": id,
                "model": model,
                "role": "assistant",
                "content": [],
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 1,
                }
            }
        })
    ));

    for (index, block) in blocks.iter().enumerate() {
        let index = index as u32;
        match block {
            MockContentBlock::Text(text) => {
                // content_block_start
                events.push(format!(
                    "event: content_block_start\ndata: {}\n\n",
                    json!({
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {
                            "type": "text",
                            "text": "",
                        }
                    })
                ));

                // Emit the text in chunks of up to 20 chars to simulate streaming.
                let chunk_size = 20;
                let mut offset = 0;
                while offset < text.len() {
                    let end = (offset + chunk_size).min(text.len());
                    let chunk_text = &text[offset..end];
                    events.push(format!(
                        "event: content_block_delta\ndata: {}\n\n",
                        json!({
                            "type": "content_block_delta",
                            "index": index,
                            "delta": {
                                "type": "text_delta",
                                "text": chunk_text,
                            }
                        })
                    ));
                    offset = end;
                }

                // content_block_stop
                events.push(format!(
                    "event: content_block_stop\ndata: {}\n\n",
                    json!({
                        "type": "content_block_stop",
                        "index": index,
                    })
                ));
            }
            MockContentBlock::ToolUse { id, name, args } => {
                // content_block_start
                events.push(format!(
                    "event: content_block_start\ndata: {}\n\n",
                    json!({
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {
                            "type": "tool_use",
                            "id": id,
                            "name": name,
                        }
                    })
                ));

                // Emit args as a single JSON delta
                let args_json = serde_json::to_string(args).expect("args serialization");
                events.push(format!(
                    "event: content_block_delta\ndata: {}\n\n",
                    json!({
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": args_json,
                        }
                    })
                ));

                // content_block_stop
                events.push(format!(
                    "event: content_block_stop\ndata: {}\n\n",
                    json!({
                        "type": "content_block_stop",
                        "index": index,
                    })
                ));
            }
            MockContentBlock::Thinking(text) => {
                // content_block_start
                events.push(format!(
                    "event: content_block_start\ndata: {}\n\n",
                    json!({
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {
                            "type": "thinking",
                        }
                    })
                ));

                // thinking_delta
                events.push(format!(
                    "event: content_block_delta\ndata: {}\n\n",
                    json!({
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {
                            "type": "thinking_delta",
                            "thinking": text,
                        }
                    })
                ));

                // content_block_stop
                events.push(format!(
                    "event: content_block_stop\ndata: {}\n\n",
                    json!({
                        "type": "content_block_stop",
                        "index": index,
                    })
                ));
            }
        }
    }

    // message_delta
    events.push(format!(
        "event: message_delta\ndata: {}\n\n",
        json!({
            "type": "message_delta",
            "delta": {
                "stop_reason": stop_reason,
            },
            "usage": {
                "output_tokens": 15,
            }
        })
    ));

    // message_stop
    events.push(format!(
        "event: message_stop\ndata: {}\n\n",
        json!({
            "type": "message_stop",
        })
    ));

    events
}

/// Build a realistic Chat Completions SSE stream.
///
/// The `text` content is split into chunks, and `tool_calls` are emitted
/// after the text content. Returns a `Vec<String>` where each element is
/// one SSE event block (`data: {json}\n\n`).
pub(crate) fn mock_chat_completions_stream(
    id: &str,
    model: &str,
    text: &str,
    tool_calls: &[MockToolCall],
) -> Vec<String> {
    let mut events = Vec::new();

    // Role chunk
    events.push(format!(
        "data: {}\n\n",
        json!({
            "id": id,
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "content": "",
                },
                "finish_reason": null,
            }]
        })
    ));

    // Text content chunks (split into ~20 char pieces)
    if !text.is_empty() {
        let chunk_size = 20;
        let mut offset = 0;
        while offset < text.len() {
            let end = (offset + chunk_size).min(text.len());
            let chunk_text = &text[offset..end];
            events.push(format!(
                "data: {}\n\n",
                json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "content": chunk_text,
                        },
                        "finish_reason": null,
                    }]
                })
            ));
            offset = end;
        }
    }

    // Tool call chunks
    for (i, tc) in tool_calls.iter().enumerate() {
        // Start chunk with id and name
        events.push(format!(
            "data: {}\n\n",
            json!({
                "id": id,
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {
                        "tool_calls": [{
                            "index": i,
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": "",
                            }
                        }]
                    },
                    "finish_reason": null,
                }]
            })
        ));
        // Arguments delta
        events.push(format!(
            "data: {}\n\n",
            json!({
                "id": id,
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {
                        "tool_calls": [{
                            "index": i,
                            "function": {
                                "arguments": tc.arguments,
                            }
                        }]
                    },
                    "finish_reason": null,
                }]
            })
        ));
    }

    // Finish chunk
    let finish_reason = if tool_calls.is_empty() {
        "stop"
    } else {
        "tool_calls"
    };
    events.push(format!(
        "data: {}\n\n",
        json!({
            "id": id,
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason,
            }]
        })
    ));

    // [DONE]
    events.push("data: [DONE]\n\n".to_string());

    events
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::stream::{
        anthropic_to_chat_completions_stream, anthropic_to_responses_stream,
        chat_completions_to_responses_stream,
    };
    use bytes::Bytes;
    use futures::StreamExt;
    use futures::stream::BoxStream;

    /// Concatenate all mock events into a single byte stream and feed
    /// through the given translator, collecting all output as a string.
    async fn feed_anthropic_to_cc(events: &[String]) -> String {
        let input: String = events.iter().map(|s| s.as_str()).collect();
        let upstream: BoxStream<'static, Result<Bytes, crate::error::Error>> =
            Box::pin(futures::stream::iter(vec![Ok(Bytes::from(input))]));
        let output = anthropic_to_chat_completions_stream(upstream);
        let results: Vec<_> = output.collect().await;
        results
            .into_iter()
            .map(|r| String::from_utf8(r.unwrap().to_vec()).unwrap())
            .collect::<Vec<_>>()
            .join("")
    }

    async fn feed_anthropic_to_responses(events: &[String]) -> String {
        let input: String = events.iter().map(|s| s.as_str()).collect();
        let upstream: BoxStream<'static, Result<Bytes, crate::error::Error>> =
            Box::pin(futures::stream::iter(vec![Ok(Bytes::from(input))]));
        let output = anthropic_to_responses_stream(upstream);
        let results: Vec<_> = output.collect().await;
        results
            .into_iter()
            .map(|r| String::from_utf8(r.unwrap().to_vec()).unwrap())
            .collect::<Vec<_>>()
            .join("")
    }

    async fn feed_cc_to_responses(events: &[String]) -> String {
        let input: String = events.iter().map(|s| s.as_str()).collect();
        let upstream: BoxStream<'static, Result<Bytes, crate::error::Error>> =
            Box::pin(futures::stream::iter(vec![Ok(Bytes::from(input))]));
        let output = chat_completions_to_responses_stream(upstream);
        let results: Vec<_> = output.collect().await;
        results
            .into_iter()
            .map(|r| String::from_utf8(r.unwrap().to_vec()).unwrap())
            .collect::<Vec<_>>()
            .join("")
    }

    #[tokio::test]
    async fn mock_anthropic_text_stream_translates_to_cc() {
        let events = mock_anthropic_stream(
            "msg_1",
            "claude-opus-4-6",
            &[MockContentBlock::Text("Hello world".into())],
            "end_turn",
        );
        let output = feed_anthropic_to_cc(&events).await;

        // Should contain the text content
        assert!(
            output.contains("Hello world"),
            "output should contain text: {output}"
        );
        // Should have a finish reason
        assert!(
            output.contains("\"finish_reason\":\"stop\""),
            "output should have stop finish_reason: {output}"
        );
        // Should end with [DONE]
        assert!(
            output.contains("[DONE]"),
            "output should end with [DONE]: {output}"
        );
    }

    #[tokio::test]
    async fn mock_anthropic_tool_stream_translates_to_cc() {
        let mut args = Map::new();
        args.insert("city".into(), json!("NYC"));

        let events = mock_anthropic_stream(
            "msg_2",
            "claude-opus-4-6",
            &[MockContentBlock::ToolUse {
                id: "tool_1".into(),
                name: "get_weather".into(),
                args,
            }],
            "tool_use",
        );
        let output = feed_anthropic_to_cc(&events).await;

        // Should contain the tool call name
        assert!(
            output.contains("get_weather"),
            "output should contain tool name: {output}"
        );
        // Should contain tool_calls finish reason
        assert!(
            output.contains("\"finish_reason\":\"tool_calls\""),
            "output should have tool_calls finish_reason: {output}"
        );
    }

    #[tokio::test]
    async fn mock_anthropic_text_stream_translates_to_responses() {
        let events = mock_anthropic_stream(
            "msg_3",
            "claude-opus-4-6",
            &[MockContentBlock::Text("Hello from responses".into())],
            "end_turn",
        );
        let output = feed_anthropic_to_responses(&events).await;

        // Should contain response.created
        assert!(
            output.contains("response.created"),
            "output should contain response.created: {output}"
        );
        // Should contain the text
        assert!(
            output.contains("Hello from responses"),
            "output should contain text: {output}"
        );
        // Should contain response.completed
        assert!(
            output.contains("response.completed"),
            "output should contain response.completed: {output}"
        );
    }

    #[tokio::test]
    async fn mock_anthropic_mixed_stream_translates_to_responses() {
        let mut args = Map::new();
        args.insert("query".into(), json!("test"));

        let events = mock_anthropic_stream(
            "msg_4",
            "claude-opus-4-6",
            &[
                MockContentBlock::Text("Let me search.".into()),
                MockContentBlock::ToolUse {
                    id: "tool_2".into(),
                    name: "search".into(),
                    args,
                },
            ],
            "tool_use",
        );
        let output = feed_anthropic_to_responses(&events).await;

        // Should contain both text and tool call
        assert!(
            output.contains("Let me search."),
            "output should contain text: {output}"
        );
        assert!(
            output.contains("search"),
            "output should contain tool name: {output}"
        );
        assert!(
            output.contains("function_call"),
            "output should contain function_call: {output}"
        );
    }

    #[tokio::test]
    async fn mock_anthropic_thinking_stream_translates() {
        let events = mock_anthropic_stream(
            "msg_5",
            "claude-opus-4-6",
            &[
                MockContentBlock::Thinking("Let me reason...".into()),
                MockContentBlock::Text("The answer is 42.".into()),
            ],
            "end_turn",
        );
        let output = feed_anthropic_to_cc(&events).await;

        // Thinking should be skipped in CC translation; only text passes through
        assert!(
            output.contains("The answer is 42."),
            "output should contain text: {output}"
        );
        assert!(
            !output.contains("Let me reason"),
            "thinking should not appear in CC output: {output}"
        );
    }

    #[tokio::test]
    async fn mock_cc_text_stream_translates_to_responses() {
        let events =
            mock_chat_completions_stream("chatcmpl-1", "gemini-2.5-pro", "Hello from CC", &[]);
        let output = feed_cc_to_responses(&events).await;

        // Should contain response.created
        assert!(
            output.contains("response.created"),
            "output should contain response.created: {output}"
        );
        // Should contain the text
        assert!(
            output.contains("Hello from CC"),
            "output should contain text: {output}"
        );
        // Should contain response.completed
        assert!(
            output.contains("response.completed"),
            "output should contain response.completed: {output}"
        );
    }

    #[tokio::test]
    async fn mock_cc_tool_stream_translates_to_responses() {
        let events = mock_chat_completions_stream(
            "chatcmpl-2",
            "gemini-2.5-pro",
            "Searching...",
            &[MockToolCall {
                id: "call_1".into(),
                name: "search".into(),
                arguments: r#"{"q":"test"}"#.into(),
            }],
        );
        let output = feed_cc_to_responses(&events).await;

        // Should contain the text
        assert!(
            output.contains("Searching..."),
            "output should contain text: {output}"
        );
        // The CC→Responses translator currently only handles text, not
        // tool calls, so we just verify it doesn't panic and produces output.
        assert!(
            output.contains("response.created"),
            "output should contain response.created"
        );
    }

    #[test]
    fn mock_anthropic_stream_event_count() {
        // A single text block should produce:
        // message_start (1) + content_block_start (1) + content_block_delta(s) (1 for "hi")
        // + content_block_stop (1) + message_delta (1) + message_stop (1) = 6
        let events = mock_anthropic_stream(
            "msg_test",
            "model",
            &[MockContentBlock::Text("hi".into())],
            "end_turn",
        );
        assert_eq!(
            events.len(),
            6,
            "single short text block should produce 6 events: {events:#?}"
        );

        // Verify each event has correct SSE format
        for event in &events {
            assert!(event.ends_with("\n\n"), "event should end with \\n\\n");
            // Each should have at least a data: line
            assert!(
                event.contains("data: "),
                "event should have data line: {event}"
            );
        }
    }

    #[test]
    fn mock_cc_stream_event_count() {
        // No tool calls: role (1) + text chunks + finish (1) + [DONE] (1)
        // "Hello" is 5 chars, fits in one chunk
        let events = mock_chat_completions_stream("id", "m", "Hello", &[]);
        // role + 1 text chunk + finish + DONE = 4
        assert_eq!(
            events.len(),
            4,
            "short text should produce 4 events: {events:#?}"
        );

        // Empty text, no tools: role + finish + DONE = 3
        let events = mock_chat_completions_stream("id", "m", "", &[]);
        assert_eq!(
            events.len(),
            3,
            "empty text should produce 3 events: {events:#?}"
        );
    }

    #[test]
    fn mock_anthropic_stream_all_events_valid_json() {
        let mut args = Map::new();
        args.insert("key".into(), json!("value"));

        let events = mock_anthropic_stream(
            "msg_json",
            "claude-opus-4-6",
            &[
                MockContentBlock::Thinking("think".into()),
                MockContentBlock::Text("hello".into()),
                MockContentBlock::ToolUse {
                    id: "t1".into(),
                    name: "func".into(),
                    args,
                },
            ],
            "tool_use",
        );

        for event in &events {
            // Extract the data: line
            for line in event.lines() {
                if let Some(data) = line.strip_prefix("data: ") {
                    let _: serde_json::Value =
                        serde_json::from_str(data.trim()).unwrap_or_else(|e| {
                            panic!("invalid JSON in event data: {e}\ndata: {data}")
                        });
                }
            }
        }
    }
}
