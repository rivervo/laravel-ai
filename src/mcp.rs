//! Tools of a Laravel MCP server, given to an agent: `Laravel\Ai\Tools\McpServerTool`.
//!
//! Needs the `mcp` feature.
//!
//! ```ignore
//! use laravel_ai::mcp::McpServerTool;
//!
//! fn tools(&self, tools: &mut Tools) {
//!     tools.add(McpServerTool::new(CurrentWeatherTool));
//! }
//! ```

use futures_util::StreamExt;
use laravel_mcp::{Reply, Response};
use serde_json::Value;

use crate::schema::{JsonSchema, Properties, Type};
use crate::tools::{Request, Tool};

/// A [`laravel_mcp::Tool`] the agent may call: `McpServerTool`.
pub struct McpServerTool<T> {
    tool: T,
}

impl<T: laravel_mcp::Tool> McpServerTool<T> {
    /// Wraps the MCP server's tool.
    pub const fn new(tool: T) -> Self {
        Self { tool }
    }

    /// The MCP tool.
    pub const fn tool(&self) -> &T {
        &self.tool
    }
}

impl<T: laravel_mcp::Tool> Tool for McpServerTool<T> {
    fn name(&self) -> String {
        self.tool.name()
    }

    fn description(&self) -> String {
        self.tool.description()
    }

    async fn handle(&self, request: Request) -> laravel::Result<String> {
        let reply = self
            .tool
            .handle(laravel_mcp::Request::new(request.all().clone(), None))
            .await?;
        convert_reply(reply).await
    }

    fn schema(&self, _schema: &JsonSchema) -> Properties {
        let properties = self.tool.schema(&laravel_mcp::schema::JsonSchema);
        let object = laravel_mcp::schema::JsonSchema.object(properties).to_value();
        Type::from_value(&object)
            .map(|object| object.properties().clone())
            .unwrap_or_default()
    }
}

/// `convertResponse()`.
async fn convert_reply(reply: Reply) -> laravel::Result<String> {
    let responses = match reply {
        Reply::Factory(factory) => {
            if let Some(structured) = factory.structured_content().filter(|content| !content.is_empty()) {
                return Ok(json(structured));
            }
            factory.responses().to_vec()
        }
        Reply::Response(response) => vec![response],
        Reply::Responses(responses) => responses,
        Reply::Stream(mut stream) => {
            let mut responses = Vec::new();
            while let Some(reply) = stream.next().await {
                match reply? {
                    Reply::Response(response) => responses.push(response),
                    Reply::Responses(more) => responses.extend(more),
                    Reply::Factory(factory) => responses.extend(factory.responses().iter().cloned()),
                    Reply::Stream(_) => {}
                }
            }
            responses
        }
    };
    Ok(final_response(&responses))
}

/// `finalResponse()`: the last response that isn't a notification.
fn final_response(responses: &[Response]) -> String {
    let Some(last) = responses.iter().rev().find(|response| !response.is_notification()) else {
        return String::new();
    };
    let text = last.content().to_string();
    if last.is_error() { error_message(&text) } else { text }
}

/// `errorMessage()`.
fn error_message(text: &str) -> String {
    if text.is_empty() {
        "MCP tool error.".to_owned()
    } else {
        format!("MCP tool error: {text}")
    }
}

/// `json()`: unescaped slashes and unicode, as `serde_json` writes them.
fn json(content: &serde_json::Map<String, Value>) -> String {
    serde_json::to_string(content).unwrap_or_default()
}
