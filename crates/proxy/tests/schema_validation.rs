//! Validate our typed responses against the vendored OpenResponses JSON schemas.
//!
//! These tests ensure our serde output matches the official schema,
//! catching missing required fields, wrong types, and invalid enum values.
//!
//! The fixture tests at the bottom serve as documentation and regression tests
//! with known shapes. The proptest tests complement them by generating random
//! valid instances and verifying they still pass schema validation.

use proptest::prelude::*;
use serde_json::Value;
use std::path::Path;
use std::sync::LazyLock;

const SCHEMA_DIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/schemas/components/schemas"
);

/// Load a JSON schema from the vendored schemas directory.
fn load_schema(name: &str) -> Value {
    let path = Path::new(SCHEMA_DIR).join(name);
    let content = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to load schema {name}: {e}"));
    serde_json::from_str(&content).unwrap_or_else(|e| panic!("failed to parse schema {name}: {e}"))
}

/// Custom retriever that resolves `$ref`s by loading sibling JSON files
/// from the vendored schema directory.
struct SchemaRetriever;

impl jsonschema::Retrieve for SchemaRetriever {
    fn retrieve(
        &self,
        uri: &jsonschema::Uri<String>,
    ) -> Result<Value, Box<dyn std::error::Error + Send + Sync>> {
        let uri_str = uri.as_str();
        // Extract the filename from the URI path. The $refs look like
        // "./Foo.json" which resolves to "file:///…/schemas/Foo.json".
        let filename = uri_str.rsplit('/').next().unwrap_or(uri_str);
        let full_path = Path::new(SCHEMA_DIR).join(filename);
        let content = std::fs::read_to_string(&full_path)
            .map_err(|e| format!("failed to load schema ref {filename} (from {uri_str}): {e}"))?;
        let value: Value = serde_json::from_str(&content)
            .map_err(|e| format!("failed to parse schema ref {filename}: {e}"))?;
        Ok(value)
    }
}

/// Build a JSON schema validator with `$ref` resolution for sibling files.
fn validator(schema: &Value) -> jsonschema::Validator {
    let base_uri = format!("file://{}/", SCHEMA_DIR);
    jsonschema::options()
        .with_retriever(SchemaRetriever)
        .with_base_uri(base_uri)
        .should_ignore_unknown_formats(true)
        .build(schema)
        .expect("schema should compile")
}

/// Validate a JSON value against a named schema, panicking with details on failure.
fn validate_against_schema(value: &Value, schema_name: &str) {
    let schema = load_schema(schema_name);
    let v = validator(&schema);
    let errors: Vec<String> = v
        .iter_errors(value)
        .map(|e| format!("  - [{}] {e}", e.instance_path()))
        .collect();
    if !errors.is_empty() {
        panic!(
            "Schema validation failed for {schema_name} ({} errors):\n{}\nValue:\n{}",
            errors.len(),
            errors.join("\n"),
            serde_json::to_string_pretty(value).unwrap()
        );
    }
}

// ---------------------------------------------------------------------------
// Cached validators (built once, shared across proptest iterations)
// ---------------------------------------------------------------------------

/// Build a cached validator for a named schema. `jsonschema::Validator` is
/// `Send + Sync`, so `LazyLock` works fine.
macro_rules! cached_validator {
    ($name:ident, $schema:expr) => {
        static $name: LazyLock<jsonschema::Validator> = LazyLock::new(|| {
            let schema = load_schema($schema);
            validator(&schema)
        });
    };
}

cached_validator!(RESPONSE_RESOURCE_V, "ResponseResource.json");
cached_validator!(MESSAGE_V, "Message.json");
cached_validator!(FUNCTION_CALL_V, "FunctionCall.json");

/// Validate a JSON value against a pre-built validator, returning a
/// `Result` suitable for `prop_assert!`.
fn check_validator(v: &jsonschema::Validator, value: &Value) -> Result<(), String> {
    let errors: Vec<String> = v
        .iter_errors(value)
        .map(|e| format!("  - [{}] {e}", e.instance_path()))
        .collect();
    if errors.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "Schema validation failed ({} errors):\n{}\nValue:\n{}",
            errors.len(),
            errors.join("\n"),
            serde_json::to_string_pretty(value).unwrap()
        ))
    }
}

// ---------------------------------------------------------------------------
// Proptest strategies
// ---------------------------------------------------------------------------

use llmproxy_core::types::{
    ChatCompletionsChoice, ChatCompletionsMessage, ChatCompletionsResponse, ChatCompletionsUsage,
    ContentBlock, ResponseOutputItem, ResponsesResponse, ResponsesStreamPayload, Usage,
};

fn arb_usage() -> impl Strategy<Value = Usage> {
    (0i64..10000, 0i64..10000).prop_map(|(input, output)| Usage::new(input, output, input + output))
}

fn arb_content_block() -> impl Strategy<Value = ContentBlock> {
    ".*".prop_map(|text| ContentBlock::OutputText {
        text,
        annotations: vec![],
        logprobs: vec![],
        extra: Default::default(),
    })
}

fn arb_message_output() -> impl Strategy<Value = ResponseOutputItem> {
    (
        "[a-z0-9_]{1,20}",
        prop::collection::vec(arb_content_block(), 0..5),
    )
        .prop_map(|(id, content)| ResponseOutputItem::Message {
            id: format!("msg_{id}"),
            role: "assistant".to_string(),
            status: "completed".to_string(),
            content,
            extra: Default::default(),
        })
}

fn arb_function_call_output() -> impl Strategy<Value = ResponseOutputItem> {
    (
        "[a-z0-9_]{1,20}",
        "[a-z_]{1,20}",
        // Generate valid JSON object strings for arguments.
        "[a-z]{0,10}".prop_map(|v| format!(r#"{{"key":"{v}"}}"#)),
    )
        .prop_map(|(id, name, args)| ResponseOutputItem::FunctionCall {
            id: format!("call_{id}"),
            call_id: format!("call_{id}"),
            name,
            arguments: args,
            status: "completed".to_string(),
            extra: Default::default(),
        })
}

fn arb_output_item() -> impl Strategy<Value = ResponseOutputItem> {
    prop_oneof![arb_message_output(), arb_function_call_output(),]
}

fn arb_responses_response() -> impl Strategy<Value = ResponsesResponse> {
    (
        "[a-z0-9]{5,15}",
        "[a-z0-9-]{3,30}",
        prop::collection::vec(arb_output_item(), 0..4),
        // Usage can be either Some(usage) or None — the schema allows null.
        prop::option::of(arb_usage()),
    )
        .prop_map(|(id, model, output, usage)| {
            ResponsesResponse::completed(format!("resp_{id}"), model, output, usage)
        })
}

fn arb_chat_completions_response() -> impl Strategy<Value = ChatCompletionsResponse> {
    (
        "[a-z0-9]{5,15}",
        "[a-z0-9-]{3,30}",
        prop::option::of(".*"),
        (0i64..10000, 0i64..10000),
    )
        .prop_map(|(id, model, content, (p, c))| ChatCompletionsResponse {
            id: format!("chatcmpl_{id}"),
            object: "chat.completion".to_string(),
            model,
            choices: vec![ChatCompletionsChoice {
                index: 0,
                message: ChatCompletionsMessage {
                    role: "assistant".to_string(),
                    content,
                    tool_calls: None,
                },
                finish_reason: "stop".to_string(),
            }],
            // Always provide usage — the ResponseResource schema requires it.
            usage: Some(ChatCompletionsUsage {
                prompt_tokens: p,
                completion_tokens: c,
                total_tokens: p + c,
            }),
            extra: Default::default(),
        })
}

// ---------------------------------------------------------------------------
// Property-based tests
// ---------------------------------------------------------------------------

proptest! {
    #[test]
    fn prop_responses_response_validates(resp in arb_responses_response()) {
        let value = serde_json::to_value(&resp).unwrap();
        prop_assert!(
            check_validator(&RESPONSE_RESOURCE_V, &value).is_ok(),
            "{}",
            check_validator(&RESPONSE_RESOURCE_V, &value).unwrap_err()
        );
    }

    #[test]
    fn prop_message_validates(msg in arb_message_output()) {
        let value = serde_json::to_value(&msg).unwrap();
        prop_assert!(
            check_validator(&MESSAGE_V, &value).is_ok(),
            "{}",
            check_validator(&MESSAGE_V, &value).unwrap_err()
        );
    }

    #[test]
    fn prop_function_call_validates(fc in arb_function_call_output()) {
        let value = serde_json::to_value(&fc).unwrap();
        prop_assert!(
            check_validator(&FUNCTION_CALL_V, &value).is_ok(),
            "{}",
            check_validator(&FUNCTION_CALL_V, &value).unwrap_err()
        );
    }

    #[test]
    fn prop_chat_completions_to_responses_validates(resp in arb_chat_completions_response()) {
        let converted: ResponsesResponse = (&resp).into();
        let value = serde_json::to_value(&converted).unwrap();
        prop_assert!(
            check_validator(&RESPONSE_RESOURCE_V, &value).is_ok(),
            "{}",
            check_validator(&RESPONSE_RESOURCE_V, &value).unwrap_err()
        );
    }
}

// ---------------------------------------------------------------------------
// Fixture tests (existing)
// ---------------------------------------------------------------------------

#[test]
fn validate_responses_response() {
    let resp = ResponsesResponse::completed(
        "resp_abc123".to_string(),
        "gpt-4o".to_string(),
        vec![ResponseOutputItem::Message {
            id: "msg_001".to_string(),
            status: "completed".to_string(),
            role: "assistant".to_string(),
            content: vec![ContentBlock::OutputText {
                text: "Hello, world!".to_string(),
                annotations: vec![],
                logprobs: vec![],
                extra: Default::default(),
            }],
            extra: Default::default(),
        }],
        Some(Usage::new(10, 20, 30)),
    );
    let value = serde_json::to_value(&resp).unwrap();
    validate_against_schema(&value, "ResponseResource.json");
}

#[test]
fn validate_responses_response_with_function_call() {
    let resp = ResponsesResponse::completed(
        "resp_fc456".to_string(),
        "gpt-4o".to_string(),
        vec![ResponseOutputItem::FunctionCall {
            id: "fc_001".to_string(),
            call_id: "call_xyz".to_string(),
            name: "get_weather".to_string(),
            arguments: r#"{"location":"NYC"}"#.to_string(),
            status: "completed".to_string(),
            extra: Default::default(),
        }],
        Some(Usage::new(15, 25, 40)),
    );
    let value = serde_json::to_value(&resp).unwrap();
    validate_against_schema(&value, "ResponseResource.json");
}

#[test]
fn validate_message_output_item() {
    let item = ResponseOutputItem::Message {
        id: "msg_002".to_string(),
        status: "completed".to_string(),
        role: "assistant".to_string(),
        content: vec![ContentBlock::OutputText {
            text: "Test message".to_string(),
            annotations: vec![],
            logprobs: vec![],
            extra: Default::default(),
        }],
        extra: Default::default(),
    };
    let value = serde_json::to_value(&item).unwrap();
    validate_against_schema(&value, "Message.json");
}

#[test]
fn validate_function_call_output_item() {
    let item = ResponseOutputItem::FunctionCall {
        id: "fc_002".to_string(),
        call_id: "call_abc".to_string(),
        name: "search".to_string(),
        arguments: r#"{"query":"rust"}"#.to_string(),
        status: "completed".to_string(),
        extra: Default::default(),
    };
    let value = serde_json::to_value(&item).unwrap();
    validate_against_schema(&value, "FunctionCall.json");
}

#[test]
fn validate_streaming_output_text_delta() {
    let payload = ResponsesStreamPayload::OutputTextDelta {
        sequence_number: 3,
        item_id: "msg_001".to_string(),
        output_index: 0,
        content_index: 0,
        delta: "Hello".to_string(),
    };
    let value = serde_json::to_value(&payload).unwrap();
    validate_against_schema(&value, "ResponseOutputTextDeltaStreamingEvent.json");
}

#[test]
fn validate_streaming_content_part_added() {
    let payload = ResponsesStreamPayload::ContentPartAdded {
        sequence_number: 2,
        item_id: "msg_001".to_string(),
        output_index: 0,
        content_index: 0,
        part: ContentBlock::OutputText {
            text: String::new(),
            annotations: vec![],
            logprobs: vec![],
            extra: Default::default(),
        },
    };
    let value = serde_json::to_value(&payload).unwrap();
    validate_against_schema(&value, "ResponseContentPartAddedStreamingEvent.json");
}

#[test]
fn validate_streaming_function_call_arguments_delta() {
    let payload = ResponsesStreamPayload::FunctionCallArgumentsDelta {
        sequence_number: 5,
        item_id: "fc_003".to_string(),
        output_index: 0,
        delta: r#"{"loc"#.to_string(),
    };
    let value = serde_json::to_value(&payload).unwrap();
    validate_against_schema(
        &value,
        "ResponseFunctionCallArgumentsDeltaStreamingEvent.json",
    );
}

#[test]
fn validate_from_chat_completions_response() {
    let cc_resp = ChatCompletionsResponse {
        id: "chatcmpl_789".to_string(),
        object: "chat.completion".to_string(),
        model: "gpt-4o".to_string(),
        choices: vec![ChatCompletionsChoice {
            index: 0,
            message: ChatCompletionsMessage {
                role: "assistant".to_string(),
                content: Some("Chat completions hello".to_string()),
                tool_calls: None,
            },
            finish_reason: "stop".to_string(),
        }],
        usage: Some(ChatCompletionsUsage {
            prompt_tokens: 10,
            completion_tokens: 20,
            total_tokens: 30,
        }),
        extra: Default::default(),
    };

    let resp: ResponsesResponse = (&cc_resp).into();
    let value = serde_json::to_value(&resp).unwrap();
    validate_against_schema(&value, "ResponseResource.json");
}

#[test]
fn validate_usage_null_serialization() {
    // The OpenResponses schema requires `usage` to be present (either as
    // a Usage object or as `null`). Verify that `usage: None` serializes
    // as `null` rather than being omitted.
    let resp = ResponsesResponse::completed(
        "resp_no_usage".to_string(),
        "gpt-4o".to_string(),
        vec![],
        None,
    );
    let value = serde_json::to_value(&resp).unwrap();
    assert!(
        value.get("usage").is_some(),
        "usage field should be present in serialized JSON"
    );
    assert!(
        value["usage"].is_null(),
        "usage field should be null when None"
    );
    validate_against_schema(&value, "ResponseResource.json");
}

#[test]
fn validate_refusal_content_block() {
    let item = ResponseOutputItem::Message {
        id: "msg_refusal".to_string(),
        status: "completed".to_string(),
        role: "assistant".to_string(),
        content: vec![ContentBlock::Refusal {
            refusal: "I cannot help with that.".to_string(),
        }],
        extra: Default::default(),
    };
    let value = serde_json::to_value(&item).unwrap();
    assert_eq!(value["content"][0]["type"], "refusal");
    assert_eq!(value["content"][0]["refusal"], "I cannot help with that.");
    validate_against_schema(&value, "Message.json");
}
