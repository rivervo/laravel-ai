//! Laravel AI's events: `Laravel\Ai\Events`.

use laravel::event::Event;
use serde_json::{Map, Value};

use crate::embeddings::EmbeddingsResponse;
use crate::responses::AgentResponse;

/// What an agent was prompted with: `Laravel\Ai\Prompts\AgentPrompt`.
#[derive(Debug, Clone, PartialEq)]
pub struct AgentPrompt {
    /// The agent's type name.
    pub agent: String,
    /// The prompt.
    pub prompt: String,
    /// The provider's name.
    pub provider: String,
    /// The model.
    pub model: String,
    /// The timeout in seconds.
    pub timeout: u64,
}

impl AgentPrompt {
    /// Whether the prompt contains `text`: `contains`.
    #[must_use]
    pub fn contains(&self, text: &str) -> bool {
        self.prompt.contains(text)
    }
}

/// An agent is about to be prompted: `PromptingAgent`.
#[derive(Debug, Clone, Event)]
pub struct PromptingAgent {
    /// The invocation's ID.
    pub invocation_id: String,
    /// The prompt.
    pub prompt: AgentPrompt,
}

/// An agent answered: `AgentPrompted`.
#[derive(Debug, Clone, Event)]
pub struct AgentPrompted {
    /// The invocation's ID.
    pub invocation_id: String,
    /// The prompt.
    pub prompt: AgentPrompt,
    /// The answer.
    pub response: AgentResponse,
}

/// An agent is about to stream its answer: `StreamingAgent`.
#[derive(Debug, Clone, Event)]
pub struct StreamingAgent {
    /// The invocation's ID.
    pub invocation_id: String,
    /// The prompt.
    pub prompt: AgentPrompt,
}

/// An agent streamed its answer: `AgentStreamed`.
#[derive(Debug, Clone, Event)]
pub struct AgentStreamed {
    /// The invocation's ID.
    pub invocation_id: String,
    /// The prompt.
    pub prompt: AgentPrompt,
    /// The whole streamed answer.
    pub response: crate::stream::StreamedAgentResponse,
}

/// An agent's provider failed and the next one is prompted: `AgentFailedOver`.
#[derive(Debug, Clone, Event)]
pub struct AgentFailedOver {
    /// The invocation's ID.
    pub invocation_id: String,
    /// The agent's type name.
    pub agent: String,
    /// The provider that failed.
    pub provider: String,
    /// Its model.
    pub model: String,
    /// The error's message.
    pub error: String,
}

/// A tool is about to run: `InvokingTool`.
#[derive(Debug, Clone, Event)]
pub struct InvokingTool {
    /// The agent invocation's ID.
    pub invocation_id: String,
    /// The tool invocation's ID.
    pub tool_invocation_id: String,
    /// The agent's type name.
    pub agent: String,
    /// The tool's name.
    pub tool: String,
    /// The arguments.
    pub arguments: Map<String, Value>,
}

/// A tool ran: `ToolInvoked`.
#[derive(Debug, Clone, Event)]
pub struct ToolInvoked {
    /// The agent invocation's ID.
    pub invocation_id: String,
    /// The tool invocation's ID.
    pub tool_invocation_id: String,
    /// The agent's type name.
    pub agent: String,
    /// The tool's name.
    pub tool: String,
    /// The arguments.
    pub arguments: Map<String, Value>,
    /// The result.
    pub result: Value,
    /// How long it took, in milliseconds.
    pub time: f64,
}

/// What embeddings were requested for: `Laravel\Ai\Prompts\EmbeddingsPrompt`.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingsPrompt {
    /// The inputs.
    pub inputs: Vec<String>,
    /// The dimensions.
    pub dimensions: u32,
    /// The provider's name.
    pub provider: String,
    /// The model.
    pub model: String,
}

impl EmbeddingsPrompt {
    /// Whether any input contains `text`: `contains`.
    #[must_use]
    pub fn contains(&self, text: &str) -> bool {
        self.inputs.iter().any(|input| input.contains(text))
    }
}

/// Embeddings are about to be generated: `GeneratingEmbeddings`.
#[derive(Debug, Clone, Event)]
pub struct GeneratingEmbeddings {
    /// The invocation's ID.
    pub invocation_id: String,
    /// The prompt.
    pub prompt: EmbeddingsPrompt,
}

/// Embeddings were generated: `EmbeddingsGenerated`.
#[derive(Debug, Clone, Event)]
pub struct EmbeddingsGenerated {
    /// The invocation's ID.
    pub invocation_id: String,
    /// The prompt.
    pub prompt: EmbeddingsPrompt,
    /// The embeddings.
    pub response: EmbeddingsResponse,
}

/// Dispatches inside an application; outside one there are no listeners.
pub(crate) async fn dispatch<E: Send + Sync + 'static>(event: E) -> laravel::Result<()> {
    if laravel::context::Context::current().is_none() {
        return Ok(());
    }
    laravel::event::dispatch(event).await
}
