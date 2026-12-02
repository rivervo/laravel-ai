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

/// `MapsAttachments::mapAttachment()`, for a file whose content was inlined, remote files too.
fn attachment(file: &crate::files::File) -> Value {
    use crate::files::{FileKind, FileSource};
    let (kind, default_mime) = match file.kind {
        FileKind::Image => ("image", "image/png"),
        FileKind::Document => ("document", "application/octet-stream"),
        FileKind::Audio => ("audio", "audio/mp3"),
        FileKind::Video => ("video", "video/mp4"),
    };
    match &file.source {
        FileSource::Provider { id } => json!({ "type": kind, "uri": id }),
        _ => json!({
            "type": kind,
            "mime_type": file.mime.as_deref().unwrap_or(default_mime),
            "data": file.base64().unwrap_or_default(),
        }),
    }
}

fn input(request: &StepRequest) -> Vec<Value> {
    let mut input = Vec::new();
    for message in &request.messages {
        match message {
            Message::User { content, attachments } => {
                let mut parts = if content.is_empty() {
                    Vec::new()
                } else {
                    vec![json!({ "type": "text", "text": content })]
                };
                parts.extend(attachments.iter().map(attachment));
                input.push(json!({ "type": "user_input", "content": parts }));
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

/// `appendStepText()`.
fn append_step_text(step: &mut Map<String, Value>, kind: &str, text: &str, key: &str) {
    step.entry("type").or_insert_with(|| json!(kind));
    let blocks = step
        .entry(key)
        .or_insert_with(|| json!([{ "type": "text", "text": "" }]));
    if !blocks.is_array() || blocks.as_array().is_some_and(Vec::is_empty) {
        *blocks = json!([{ "type": "text", "text": "" }]);
    }
    let first = &mut blocks[0];
    let current = first["text"].as_str().unwrap_or_default().to_owned();
    first["text"] = json!(format!("{current}{text}"));
    if first.get("type").is_none() {
        first["type"] = json!("text");
    }
}

/// `isProviderToolStep()`.
fn is_provider_tool_step(step: &Map<String, Value>) -> bool {
    let kind = step.get("type").and_then(Value::as_str).unwrap_or_default();
    kind != "function_call" && kind != "function_result" && (kind.ends_with("_call") || kind.ends_with("_result"))
}

/// Streams one step: `HandlesTextStreaming::processTextStream()` over the Interactions API's
/// server-sent events.
pub(crate) fn stream_step(request: StepRequest, invocation_id: String) -> super::StepStream {
    use futures_util::StreamExt;

    use crate::stream::{StreamEvent, StreamEventKind, event_id};

    async_stream::try_stream! {
        let mut body = body(&request);
        body["stream"] = json!(true);
        let response = super::send_stream(request.provider.name(), &DEFAULT_ERROR_HANDLING, || {
            self::request(&request.provider, request.timeout).post("interactions?alt=sse").json(&body)
        })
        .await?;
        let provider = request.provider.name().to_owned();
        let event = |kind| StreamEvent::new(kind).with_invocation_id(invocation_id.clone());

        let message_id = event_id();
        let mut reasoning_id = String::new();
        let mut stream_started = false;
        let mut text_started = false;
        let mut in_reasoning = false;
        let mut text = String::new();
        let mut steps: std::collections::BTreeMap<u64, Map<String, Value>> = std::collections::BTreeMap::new();
        let mut partial: std::collections::BTreeMap<u64, String> = std::collections::BTreeMap::new();
        let mut last = Value::Null;

        let mut events = response.events();
        while let Some(sse) = events.next().await {
            let sse = sse?;
            let Ok(data) = serde_json::from_str::<Value>(sse.data()) else { continue };
            let kind = data["event_type"].as_str().unwrap_or_default().to_owned();

            if kind == "error" || data.get("error").is_some() {
                yield super::StepItem::Event(event(StreamEventKind::Error {
                    code: data["error"]["code"].as_str().map(str::to_owned)
                        .or_else(|| data["error"]["code"].as_i64().map(|code| code.to_string()))
                        .unwrap_or_else(|| "unknown_error".to_owned()),
                    message: data["error"]["message"].as_str().unwrap_or("Unknown error").to_owned(),
                    recoverable: false,
                    metadata: None,
                    usage: None,
                }));
                yield super::StepItem::Done(None);
                return;
            }
            if !stream_started {
                stream_started = true;
                let model = data["interaction"]["model"].as_str().or_else(|| data["model"].as_str()).unwrap_or(&request.model).to_owned();
                yield super::StepItem::Event(event(StreamEventKind::StreamStart { provider: provider.clone(), model, metadata: None }));
            }
            if kind == "interaction.completed" {
                last = if data["interaction"].is_object() { data["interaction"].clone() } else { data.clone() };
                continue;
            }
            let index = data["index"].as_u64().unwrap_or(0);
            if let Some(step) = data["step"].as_object() {
                let entry = steps.entry(index).or_default();
                for (key, value) in step {
                    entry.insert(key.clone(), value.clone());
                }
            }
            if kind == "step.start" {
                let step = steps.entry(index).or_default();
                if step.get("type").and_then(Value::as_str) == Some("function_call") {
                    let id = step.get("id").and_then(Value::as_str).unwrap_or_default().to_owned();
                    let name = step.get("name").and_then(Value::as_str).unwrap_or_default().to_owned();
                    if !id.is_empty() && !name.is_empty() {
                        yield super::StepItem::Event(event(StreamEventKind::ToolInputStart { tool_id: id, tool_name: name }));
                    }
                }
            }
            if let Some(delta) = data["delta"].as_object() {
                let delta_type = delta.get("type").and_then(Value::as_str).unwrap_or_default().to_owned();
                {
                    let step = steps.entry(index).or_default();
                    for (key, value) in delta {
                        if !matches!(key.as_str(), "type" | "text" | "content") {
                            step.insert(key.clone(), value.clone());
                        }
                    }
                }
                if delta_type == "thought" || delta_type == "thought_summary" {
                    let reasoning = delta.get("content").and_then(|content| content["text"].as_str())
                        .or_else(|| delta.get("text").and_then(Value::as_str))
                        .unwrap_or_default()
                        .to_owned();
                    append_step_text(steps.entry(index).or_default(), "thought", &reasoning, "summary");
                    if !reasoning.is_empty() {
                        if !in_reasoning {
                            in_reasoning = true;
                            reasoning_id = event_id();
                            yield super::StepItem::Event(event(StreamEventKind::ReasoningStart { reasoning_id: reasoning_id.clone() }));
                        }
                        yield super::StepItem::Event(event(StreamEventKind::ReasoningDelta {
                            reasoning_id: reasoning_id.clone(),
                            delta: reasoning,
                            summary: None,
                        }));
                    }
                } else if delta_type == "text" {
                    let delta_text = delta.get("text").and_then(Value::as_str).unwrap_or_default().to_owned();
                    append_step_text(steps.entry(index).or_default(), "model_output", &delta_text, "content");
                    if in_reasoning {
                        in_reasoning = false;
                        yield super::StepItem::Event(event(StreamEventKind::ReasoningEnd {
                            reasoning_id: std::mem::take(&mut reasoning_id),
                            summary: None,
                        }));
                    }
                    if !delta_text.is_empty() {
                        if !text_started {
                            text_started = true;
                            yield super::StepItem::Event(event(StreamEventKind::TextStart { message_id: message_id.clone() }));
                        }
                        text.push_str(&delta_text);
                        yield super::StepItem::Event(event(StreamEventKind::TextDelta { message_id: message_id.clone(), delta: delta_text }));
                    }
                } else if delta_type == "arguments_delta" {
                    let fragment = delta.get("arguments").and_then(Value::as_str).unwrap_or_default().to_owned();
                    let arguments = partial.entry(index).or_default();
                    arguments.push_str(&fragment);
                    let decoded = serde_json::from_str::<Value>(arguments).ok().filter(Value::is_object).unwrap_or_else(|| json!({}));
                    let step = steps.entry(index).or_default();
                    step.entry("type").or_insert_with(|| json!("function_call"));
                    step.insert("arguments".into(), decoded);
                    let id = step.get("id").and_then(Value::as_str).unwrap_or_default().to_owned();
                    let has_name = step.get("name").and_then(Value::as_str).is_some_and(|name| !name.is_empty());
                    if !fragment.is_empty() && !id.is_empty() && has_name {
                        yield super::StepItem::Event(event(StreamEventKind::ToolInputDelta { tool_id: id, delta: fragment }));
                    }
                }
            }
            if kind == "step.stop"
                && let Some(step) = steps.get(&index)
                && is_provider_tool_step(step)
            {
                let step_type = step.get("type").and_then(Value::as_str).unwrap_or_default().to_owned();
                yield super::StepItem::Event(event(StreamEventKind::ProviderTool {
                    item_id: step.get("id").and_then(Value::as_str).unwrap_or_default().to_owned(),
                    tool_type: step_type.trim_end_matches("_call").trim_end_matches("_result").to_owned(),
                    data: Value::Object(step.clone()),
                    status: if step_type.ends_with("_result") { "result_received".to_owned() } else { "completed".to_owned() },
                    provider: provider.clone(),
                }));
            }
        }

        if in_reasoning {
            yield super::StepItem::Event(event(StreamEventKind::ReasoningEnd { reasoning_id: reasoning_id.clone(), summary: None }));
        }
        if text_started {
            yield super::StepItem::Event(event(StreamEventKind::TextEnd { message_id: message_id.clone() }));
        }

        let mut data = if last.is_object() { last.clone() } else { json!({}) };
        let finished_by_length = data["status"] == "incomplete";
        // `wasCutOff()`: function calls whose arguments the length limit cut off are dropped.
        let cut_off: Vec<u64> = partial
            .iter()
            .filter(|(_, arguments)| finished_by_length && !(arguments.is_empty() || serde_json::from_str::<Value>(arguments).is_ok()))
            .map(|(index, _)| *index)
            .collect();
        data["steps"] = Value::Array(
            steps
                .into_iter()
                .filter(|(index, _)| !cut_off.contains(index))
                .map(|(_, step)| Value::Object(step))
                .collect(),
        );
        let mut parsed = parse(&data, &request);
        if !text.is_empty() {
            parsed.text = text;
        }
        if last.is_null() {
            parsed.usage = TextUsage::default();
        }
        for tool_call in &parsed.tool_calls {
            yield super::StepItem::Event(event(StreamEventKind::ToolCall { tool_call: tool_call.clone() }));
        }
        for citation in &parsed.meta.citations {
            yield super::StepItem::Event(event(StreamEventKind::Citation { message_id: message_id.clone(), citation: citation.clone() }));
        }
        parsed.meta = crate::data::Meta { citations: parsed.meta.citations.clone(), ..crate::data::Meta::new(&provider, &request.model) };
        yield super::StepItem::Done(Some(parsed));
    }
    .boxed()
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
