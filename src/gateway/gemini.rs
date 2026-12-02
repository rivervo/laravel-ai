//! Gemini's Interactions API: `Laravel\Ai\Gateway\Gemini\GeminiGateway`.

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

fn request(provider: &Provider, timeout: u64) -> laravel::http::client::PendingRequest {
    let config = provider.config();
    let url = config
        .url
        .clone()
        .unwrap_or_else(|| "https://generativelanguage.googleapis.com/v1beta/".to_owned());
    let mut headers = Vec::new();
    if let Some(key) = config.key.clone().filter(|key| !key.is_empty()) {
        headers.push(("x-goog-api-key".to_owned(), key));
    }
    client(provider, &url, headers, timeout)
}

fn input(request: &StepRequest) -> Vec<Value> {
    let mut input = Vec::new();
    for message in &request.messages {
        match message {
            Message::User { content } => {
                let content = if content.is_empty() {
                    json!([])
                } else {
                    json!([{ "type": "text", "text": content }])
                };
                input.push(json!({ "type": "user_input", "content": content }));
            }
            Message::Assistant {
                content,
                tool_calls,
                replay_blocks,
                replay_blocks_provider,
            } => {
                if !replay_blocks.is_empty() && replay_blocks_provider.as_deref() == Some("gemini") {
                    input.extend(replay_blocks.iter().cloned());
                    continue;
                }
                if !content.is_empty() {
                    input.push(json!({ "type": "model_output", "content": [{ "type": "text", "text": content }] }));
                }
                for call in tool_calls {
                    input.push(json!({
                        "type": "function_call",
                        "id": call.id,
                        "name": call.name,
                        "arguments": Value::Object(call.arguments.clone()),
                    }));
                }
            }
            Message::ToolResult { tool_results } => {
                for result in tool_results {
                    input.push(json!({
                        "type": "function_result",
                        "name": result.name,
                        "call_id": result.id,
                        "result": [{ "type": "text", "text": super::openai::result_text(&result.result) }],
                    }));
                }
            }
        }
    }
    input
}

/// `convertNullableTypes`: `["string", "null"]` becomes `"string"` with `nullable: true`.
fn convert_nullable_types(mut schema: Map<String, Value>) -> Map<String, Value> {
    schema.remove("additionalProperties");
    if let Some(Value::Array(types)) = schema.get("type").cloned()
        && types.iter().any(|kind| kind == "null")
    {
        let remaining: Vec<Value> = types.into_iter().filter(|kind| kind != "null").collect();
        if remaining.len() == 1 {
            schema.insert("type".into(), remaining[0].clone());
            schema.insert("nullable".into(), json!(true));
        }
    }
    if let Some(Value::Object(properties)) = schema.get_mut("properties") {
        for property in properties.values_mut() {
            if let Value::Object(map) = property.take() {
                *property = Value::Object(convert_nullable_types(map));
            }
        }
    }
    if let Some(Value::Object(items)) = schema.get("items").cloned() {
        schema.insert("items".into(), Value::Object(convert_nullable_types(items)));
    }
    schema
}

/// `assembleRequestBody`.
fn body(request: &StepRequest) -> Value {
    let mut body = Map::new();
    body.insert("model".into(), json!(request.model));
    body.insert("input".into(), Value::Array(input(request)));
    body.insert("store".into(), json!(false));
    if !request.instructions.is_empty() {
        body.insert("system_instruction".into(), json!(request.instructions));
    }

    let tools: Vec<Value> = tool_definitions(&request.tools)
        .into_iter()
        .map(|tool| {
            let mut definition = json!({ "type": "function", "name": tool.name, "description": tool.description });
            if let Some(schema) = tool.schema {
                let mut parameters = Map::new();
                parameters.insert("type".into(), json!("object"));
                parameters.insert(
                    "properties".into(),
                    schema.get("properties").cloned().unwrap_or_else(|| json!({})),
                );
                parameters.insert(
                    "required".into(),
                    schema.get("required").cloned().unwrap_or_else(|| json!([])),
                );
                definition["parameters"] = Value::Object(convert_nullable_types(parameters));
            }
            definition
        })
        .collect();
    if !tools.is_empty() {
        body.insert("tools".into(), Value::Array(tools));
    }

    if let Some(properties) = &request.schema {
        body.insert(
            "response_format".into(),
            json!({ "type": "text", "mime_type": "application/json", "schema": ObjectSchema::new(properties.clone()).to_schema() }),
        );
    }

    let mut generation = Map::new();
    if let Some(max_tokens) = request.options.max_tokens {
        generation.insert("max_output_tokens".into(), json!(max_tokens));
    }
    if let Some(temperature) = request.options.temperature {
        generation.insert("temperature".into(), json!(temperature));
    }
    if let Some(top_p) = request.options.top_p {
        generation.insert("top_p".into(), json!(top_p));
    }
    if let Some(options) = &request.options.provider_options {
        for (key, value) in options {
            match (key.as_str(), value) {
                ("generation_config" | "generationConfig", Value::Object(config)) => generation.extend(config.clone()),
                _ => {
                    generation.insert(key.clone(), value.clone());
                }
            }
        }
    }
    if !generation.is_empty() {
        body.insert("generation_config".into(), Value::Object(generation));
    }
    Value::Object(body)
}

/// Generates one step: `GeminiGateway::generateTextStep`.
pub(crate) async fn generate_text_step(request: &StepRequest) -> laravel::Result<StepResponse> {
    let body = body(request);
    let response = send(request.provider.name(), &DEFAULT_ERROR_HANDLING, || {
        self::request(&request.provider, request.timeout)
            .post("interactions")
            .json(&body)
    })
    .await?;
    let data = json_body(&response)?;
    Ok(parse(&data, request))
}

fn text_of(step: &Value) -> String {
    let blocks = step
        .get("summary")
        .or_else(|| step.get("content"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    blocks
        .iter()
        .filter_map(|block| block["text"].as_str())
        .collect::<Vec<_>>()
        .join("")
}

fn parse(data: &Value, request: &StepRequest) -> StepResponse {
    let steps = data["steps"].as_array().cloned().unwrap_or_default();
    let text: String = steps
        .iter()
        .filter(|step| step["type"] == "model_output")
        .map(text_of)
        .collect();
    let reasoning: String = steps
        .iter()
        .filter(|step| step["type"] == "thought")
        .map(text_of)
        .filter(|text| !text.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");

    let tool_calls: Vec<ToolCall> = steps
        .iter()
        .filter(|step| step["type"] == "function_call")
        .map(|step| {
            ToolCall::new(
                step["id"].as_str().unwrap_or_default(),
                step["name"].as_str().unwrap_or_default(),
                step["arguments"].as_object().cloned().unwrap_or_default(),
            )
        })
        .collect();

    let finish_reason = if !tool_calls.is_empty() {
        FinishReason::ToolCalls
    } else if data["errors"].as_array().is_some_and(|errors| {
        errors.iter().any(|error| {
            let code = error["code"].as_str().unwrap_or_default().to_lowercase();
            code.contains("safety") || code.contains("blocked") || code.contains("prohibited")
        })
    }) {
        FinishReason::ContentFilter
    } else {
        match data["status"].as_str() {
            Some("completed") => FinishReason::Stop,
            Some("incomplete") => FinishReason::Length,
            Some("requires_action") => FinishReason::ToolCalls,
            _ => FinishReason::Unknown,
        }
    };

    let usage = &data["usage"];
    let reasoning_tokens = usage["total_thought_tokens"].as_u64();
    let usage = TextUsage {
        input_tokens: usage["total_input_tokens"].as_u64().unwrap_or(0),
        output_tokens: usage["total_output_tokens"].as_u64().unwrap_or(0) + reasoning_tokens.unwrap_or(0),
        cache_read_input_tokens: usage["total_cached_tokens"].as_u64(),
        cache_write_input_tokens: None,
        reasoning_tokens,
    };

    let structured = request.schema.as_ref().map(|_| decode_structured_output(&text));

    StepResponse {
        text,
        tool_calls,
        finish_reason,
        usage,
        meta: Meta::new(request.provider.name(), &request.model),
        structured,
        replay_blocks: steps,
        reasoning,
    }
}

/// `GeminiGateway::generateEmbeddings`, with `batchEmbedContents`.
pub(crate) async fn generate_embeddings(
    provider: &Provider,
    model: &str,
    inputs: &[String],
    dimensions: u32,
    timeout: u64,
    provider_options: &Map<String, Value>,
) -> laravel::Result<EmbeddingsResponse> {
    let model = model.strip_prefix("models/").unwrap_or(model).to_owned();
    let requests: Vec<Value> = inputs
        .iter()
        .map(|input| {
            let mut item = provider_options.clone();
            item.remove("output_dimensionality");
            item.insert("model".into(), json!(format!("models/{model}")));
            item.insert("content".into(), json!({ "parts": [{ "text": input }] }));
            item.insert("outputDimensionality".into(), json!(dimensions));
            Value::Object(item)
        })
        .collect();
    let body = json!({ "requests": requests });
    let path = format!("models/{model}:batchEmbedContents");

    let response = send(provider.name(), &DEFAULT_ERROR_HANDLING, || {
        request(provider, timeout).post(&path).json(&body)
    })
    .await?;
    let data = json_body(&response)?;

    let embeddings = data["embeddings"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .map(|item| {
            item["values"]
                .as_array()
                .map(|values| values.iter().filter_map(Value::as_f64).collect())
                .unwrap_or_default()
        })
        .collect();

    Ok(EmbeddingsResponse {
        embeddings,
        usage: Usage {
            input_tokens: data["usageMetadata"]["promptTokenCount"].as_u64().unwrap_or(0),
            output_tokens: 0,
        },
        meta: Meta::new(provider.name(), &model),
    })
}
