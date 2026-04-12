//! llmproxy: A proxy for OpenAI-format LLM API requests to multiple backends.
//!
//! This crate provides a reusable library for routing LLM API requests
//! (OpenAI Chat Completions and Responses API) to multiple backends including
//! OpenAI, OpenResponses, and GCP Vertex AI.
//!
//! The OpenAI Responses API schema is used as the canonical internal
//! representation -- all backends convert to/from this common type.

pub(crate) mod auth;
pub mod backend;
pub mod config;
pub mod error;
pub(crate) mod format;
pub(crate) mod retry;
pub mod server;
pub mod types;
