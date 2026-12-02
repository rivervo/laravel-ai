//! Agents, tools, structured output and embeddings for Laravel Rust: a port of
//! [Laravel AI](https://github.com/laravel/ai).
//!
//! See the [README](https://github.com/rivervo/laravel-ai) for the guide.

mod agent;
mod config;
pub mod conversations;
pub mod data;
mod embeddings;
mod error;
pub mod events;
mod gateway;
mod lab;
pub mod messages;
mod provider;
mod responses;
pub mod schema;
pub mod stream;
mod testing;
pub mod tools;
mod vercel;

pub use crate::agent::{Agent, AgentFake, AnonymousAgent, PendingPrompt, agent, agent_name};
pub use crate::config::{AiConfig, ProviderConfig};
pub use crate::conversations::{ConversationState, Participant, RemembersConversations};
pub use crate::embeddings::{Embeddings, EmbeddingsFake, EmbeddingsResponse};
pub use crate::error::AiError;
pub use crate::lab::{Lab, Provider, Providers};
pub use crate::provider::AiServiceProvider;
pub use crate::responses::AgentResponse;
pub use crate::stream::{StreamEvent, StreamEventKind, StreamableAgentResponse, StreamedAgentResponse};
pub use crate::testing::{AiState, FakeResponse};
pub use crate::tools::{Request, Tool, Tools};
