//! OpenAI's Responses API: `Laravel\Ai\Gateway\OpenAi\OpenAiGateway`.

use serde_json::{Map, Value, json};

use super::{
    DEFAULT_ERROR_HANDLING, StepRequest, StepResponse, client, decode_structured_output, json_body, send,
    tool_definitions,
};
use crate::data::{FinishReason, Meta, TextUsage, ToolCall, Usage};
use crate::embeddings::EmbeddingsResponse;
use crate::lab::Provider;
use crate::messages::Message;
use crate::schema::ObjectSchema;

fn base_url(provider: &Provider) -> String {
    provider
        .config()
        .url
        .clone()
        .unwrap_or_else(|| "https://api.openai.com/v1".to_owned())
}

fn request(provider: &Provider, timeout: u64) -> laravel::http::client::PendingRequest {
    let key = provider.config().key.clone().unwrap_or_default();
    client(
        provider,
        &base_url(provider),
        vec![("Authorization".into(), format!("Bearer {key}"))],
        timeout,
    )
}

/// The `input` items: `MapsMessages::mapMessagesToInput`.
fn input(request: &StepRequest) -> Vec<Value> {
    let mut input = Vec::new();
    if !request.instructions.is_empty() {
        input.push(json!({ "role": "system", "content": request.instructions }));
    }
    for message in &request.messages {
        match message {
            Message::User { content } => {
                input.push(json!({ "role": "user", "content": [{ "type": "input_text", "text": content }] }));
            }
            Message::Assistant {
                content,
                tool_calls,
                replay_blocks,
                replay_blocks_provider,
            } => {
                if !replay_blocks.is_empty() && replay_blocks_provider.as_deref() == Some("openai") {
                    input.extend(replay_blocks.iter().cloned());
                    continue;
                }
                for call in tool_calls {
                    input.push(json!({
                        "type": "function_call",
                        "call_id": call.result_id.clone().unwrap_or_else(|| call.id.clone()),
                        "name": call.name,
                        "arguments": Value::Object(call.arguments.clone()).to_string(),
                    }));
                }
                if !content.is_empty() {
                    input.push(json!({ "role": "assistant", "content": [{ "type": "output_text", "text": content }] }));
                }
            }
            Message::ToolResult { tool_results } => {
                for result in tool_results {
                    input.push(json!({
                        "type": "function_call_output",
                        "call_id": result.result_id.clone().unwrap_or_else(|| result.id.clone()),
                        "output": result_text(&result.result),
                    }));
                }
            }
        }
    }
    input
}

/// `ToolResult::text()`: a string as it is, anything else as JSON.
pub(crate) fn result_text(result: &Value) -> String {
    match result {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// The request body: `buildTextRequestBody` with `mergeSharedResponsesRequestOptions`.
fn body(request: &StepRequest) -> Value {
    let mut body = Map::new();
    body.insert("model".into(), json!(request.model));
    body.insert("input".into(), Value::Array(input(request)));

    let tools: Vec<Value> = tool_definitions(&request.tools)
        .into_iter()
        .map(|tool| {
            let schema = tool.schema.unwrap_or_else(|| json!({}));
            json!({
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "strict": tool.strict,
                "parameters": {
                    "type": "object",
                    "properties": schema.get("properties").cloned().unwrap_or_else(|| json!({})),
                    "required": schema.get("required").cloned().unwrap_or_else(|| json!([])),
                    "additionalProperties": false,
                },
            })
        })
        .collect();
    if !tools.is_empty() {
        body.insert("tool_choice".into(), json!("auto"));
        body.insert("tools".into(), Value::Array(tools));
    }

    if let Some(properties) = &request.schema {
        let schema = ObjectSchema::new(properties.clone()).strict(request.options.strict);
        body.insert(
            "text".into(),
            json!({
                "format": {
                    "type": "json_schema",
                    "name": schema.schema_name(),
                    "schema": schema.to_schema(),
                    "strict": request.options.strict,
                },
            }),
        );
    }

    if let Some(max_tokens) = request.options.max_tokens {
        body.insert("max_output_tokens".into(), json!(max_tokens));
    }
    if let Some(temperature) = request.options.temperature {
        body.insert("temperature".into(), json!(temperature));
    }
    if let Some(top_p) = request.options.top_p {
        body.insert("top_p".into(), json!(top_p));
    }
    if let Some(options) = &request.options.provider_options {
        for (key, value) in options {
            body.insert(key.clone(), value.clone());
        }
    }
    if request.provider.config().get("store").and_then(Value::as_bool) == Some(false) {
        body.insert("store".into(), json!(false));
    }

    Value::Object(body)
}

/// Generates one step: `HandlesTextSteps::generateTextStep`.
pub(crate) async fn generate_text_step(request: &StepRequest) -> laravel::Result<StepResponse> {
    let body = body(request);
    let response = send(request.provider.name(), &DEFAULT_ERROR_HANDLING, || {
        self::request(&request.provider, request.timeout)
            .post("responses")
            .json(&body)
    })
    .await?;
    let data = json_body(&response)?;
    Ok(parse(&data, request))
}

/// `ParsesTextResponses::parseTextResponse`.
fn parse(data: &Value, request: &StepRequest) -> StepResponse {
    let output = data["output"].as_array().cloned().unwrap_or_default();

    let text: String = output
        .iter()
        .filter(|item| item["type"] == "message")
        .flat_map(|item| item["content"].as_array().cloned().unwrap_or_default())
        .filter(|part| part["type"] == "output_text")
        .filter_map(|part| part["text"].as_str().map(str::to_owned))
        .collect::<Vec<_>>()
        .join("");

    let tool_calls: Vec<ToolCall> = output
        .iter()
        .filter(|item| item["type"] == "function_call")
        .map(|item| {
            let arguments = item["arguments"]
                .as_str()
                .and_then(|arguments| serde_json::from_str::<Map<String, Value>>(arguments).ok())
                .unwrap_or_default();
            let mut call = ToolCall::new(
                item["id"].as_str().unwrap_or_default(),
                item["name"].as_str().unwrap_or_default(),
                arguments,
            );
            call.result_id = item["call_id"].as_str().map(str::to_owned);
            call
        })
        .collect();

    let usage = &data["usage"];
    let usage = TextUsage {
        input_tokens: usage["input_tokens"].as_u64().unwrap_or(0),
        output_tokens: usage["output_tokens"].as_u64().unwrap_or(0),
        cache_read_input_tokens: usage["input_tokens_details"]["cached_tokens"].as_u64(),
        cache_write_input_tokens: usage["input_tokens_details"]["cache_write_tokens"].as_u64(),
        reasoning_tokens: usage["output_tokens_details"]["reasoning_tokens"].as_u64(),
    };

    let structured = request.schema.as_ref().map(|_| decode_structured_output(&text));

    StepResponse {
        text,
        finish_reason: finish_reason(data, &output),
        tool_calls,
        usage,
        meta: Meta::new(
            request.provider.name(),
            data["model"].as_str().unwrap_or(&request.model),
        ),
        structured,
        replay_blocks: output,
        ..StepResponse::default()
    }
}

/// `extractFinishReason`.
fn finish_reason(data: &Value, output: &[Value]) -> FinishReason {
    if data["status"] == "incomplete" {
        return match data["incomplete_details"]["reason"].as_str() {
            Some("max_output_tokens") => FinishReason::Length,
            Some("content_filter") => FinishReason::ContentFilter,
            _ => FinishReason::Unknown,
        };
    }
    if output.iter().any(|item| item["type"] == "function_call") {
        return FinishReason::ToolCalls;
    }
    match data["status"].as_str() {
        Some("failed") => FinishReason::Error,
        Some("completed") | None => match output.last().map(|item| item["type"].as_str().unwrap_or_default()) {
            Some("message") | None => FinishReason::Stop,
            Some(_) => FinishReason::Unknown,
        },
        Some(_) => FinishReason::Unknown,
    }
}

/// `OpenAiGateway::generateEmbeddings`.
pub(crate) async fn generate_embeddings(
    provider: &Provider,
    model: &str,
    inputs: &[String],
    dimensions: u32,
    timeout: u64,
    provider_options: &Map<String, Value>,
) -> laravel::Result<EmbeddingsResponse> {
    let mut body = provider_options.clone();
    body.insert("model".into(), json!(model));
    body.insert("input".into(), json!(inputs));
    body.insert("dimensions".into(), json!(dimensions));
    let body = Value::Object(body);

    let response = send(provider.name(), &DEFAULT_ERROR_HANDLING, || {
        request(provider, timeout).post("embeddings").json(&body)
    })
    .await?;
    let data = json_body(&response)?;

    let mut items = data["data"].as_array().cloned().unwrap_or_default();
    items.sort_by_key(|item| item["index"].as_u64().unwrap_or(0));
    let embeddings = items
        .iter()
        .map(|item| {
            item["embedding"]
                .as_array()
                .map(|values| values.iter().filter_map(Value::as_f64).collect())
                .unwrap_or_default()
        })
        .collect();

    Ok(EmbeddingsResponse {
        embeddings,
        usage: Usage {
            input_tokens: data["usage"]["prompt_tokens"].as_u64().unwrap_or(0),
            output_tokens: 0,
        },
        meta: Meta::new(provider.name(), model),
    })
}
