//! Tools of a Laravel MCP server, called by an agent.
#![cfg(feature = "mcp")]

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai::mcp::McpServerTool;
use laravel_ai::schema::JsonSchema as AiSchema;
use laravel_ai::{Agent, AiServiceProvider, Tool, Tools};
use laravel_mcp::schema::{JsonSchema, Properties};
use laravel_mcp::{Reply, Request, Response};
use serde_json::json;

fn create() -> Application {
    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_envs([("OPENAI_API_KEY", "sk-openai")])
        .with_providers(|providers| {
            providers.add(AiServiceProvider);
        })
        .create()
}

struct CurrentWeatherTool;

impl laravel_mcp::Tool for CurrentWeatherTool {
    fn description(&self) -> String {
        "Gets the current weather.".into()
    }

    fn schema(&self, schema: &JsonSchema) -> Properties {
        vec![
            ("city".into(), schema.string().description("The city.").required()),
            ("days".into(), schema.integer()),
        ]
    }

    async fn handle(&self, request: Request) -> laravel::Result<Reply> {
        let city = request
            .get("city")
            .and_then(|city| city.as_str())
            .unwrap_or_default()
            .to_owned();
        if city == "Atlantis" {
            return Ok(Response::error("Unknown city.").into());
        }
        Ok(Response::text(format!("Sunny in {city}")).into())
    }
}

struct StructuredTool;

impl laravel_mcp::Tool for StructuredTool {
    async fn handle(&self, _request: Request) -> laravel::Result<Reply> {
        Ok(Response::structured(json!({ "temperature": 18, "url": "https://example.com/a/b" })).into())
    }
}

#[test]
fn the_tool_keeps_its_name_description_and_schema() {
    let tool = McpServerTool::new(CurrentWeatherTool);

    assert_eq!(tool.name(), "current-weather-tool");
    assert_eq!(tool.description(), "Gets the current weather.");
    let schema = AiSchema.object(tool.schema(&AiSchema)).to_value();
    assert_eq!(
        schema,
        json!({
            "type": "object",
            "properties": { "city": { "description": "The city.", "type": "string" }, "days": { "type": "integer" } },
            "required": ["city"],
        })
    );
}

struct Forecaster;

impl Agent for Forecaster {
    fn instructions(&self) -> String {
        "Forecast.".into()
    }

    fn tools(&self, tools: &mut Tools) {
        tools.add(McpServerTool::new(CurrentWeatherTool));
        tools.add(McpServerTool::new(StructuredTool));
    }
}

fn call(name: &str, arguments: &str) -> serde_json::Value {
    json!({
        "status": "completed",
        "output": [{ "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": name, "arguments": arguments }],
        "usage": {},
    })
}

fn text(text: &str) -> serde_json::Value {
    json!({ "status": "completed", "output": [{ "type": "message", "content": [{ "type": "output_text", "text": text }] }], "usage": {} })
}

#[laravel::test(app = create)]
async fn agents_call_mcp_server_tools(_app: Application) -> laravel::Result<()> {
    let _http = client::fake().with(
        "api.openai.com/v1/responses",
        client::sequence()
            .push(call("current-weather-tool", "{\"city\":\"Baku\"}"))
            .push(text("Done."))
            .push(call("current-weather-tool", "{\"city\":\"Atlantis\"}"))
            .push(text("Done."))
            .push(call("structured-tool", "{}"))
            .push(text("Done.")),
    );

    let sunny = Forecaster.prompt("Weather?").await?;
    let unknown = Forecaster.prompt("Weather?").await?;
    let structured = Forecaster.prompt("Weather?").await?;

    assert_eq!(sunny.steps[0].tool_results[0].result, "Sunny in Baku");
    assert_eq!(unknown.steps[0].tool_results[0].result, "MCP tool error: Unknown city.");
    assert_eq!(
        structured.steps[0].tool_results[0].result,
        "{\"temperature\":18,\"url\":\"https://example.com/a/b\"}"
    );
    Ok(())
}
