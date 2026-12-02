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

/// `MapsAttachments::mapAttachments()`, for a file whose local or stored content was inlined.
fn attachment(file: &crate::files::File) -> Value {
    use crate::files::{FileKind, FileSource};
    let data_url = |mime: &str| format!("data:{mime};base64,{}", file.base64().unwrap_or_default());
    let mut part = match (&file.kind, &file.source) {
        (FileKind::Image, FileSource::Provider { id }) => json!({ "type": "input_image", "file_id": id }),
        (FileKind::Image, FileSource::Remote { url }) => json!({ "type": "input_image", "image_url": url }),
        (FileKind::Image, _) => {
            json!({ "type": "input_image", "image_url": data_url(file.mime.as_deref().unwrap_or("image/png")) })
        }
        (_, FileSource::Provider { id }) => json!({ "type": "input_file", "file_id": id }),
        (_, FileSource::Remote { url }) => {
            let mut part = json!({ "type": "input_file", "file_url": url });
            if let Some(name) = &file.name {
                part["filename"] = json!(name);
            }
            part
        }
        (_, _) => {
            let mime = file.mime.as_deref().unwrap_or("application/octet-stream");
            json!({
                "type": "input_file",
                "file_data": data_url(mime),
                "filename": file.name.clone().unwrap_or_else(|| crate::files::fallback_filename(file.mime.as_deref())),
            })
        }
    };
    for (key, value) in &file.provider_options {
        if part.get(key).is_none() {
            part[key] = value.clone();
        }
    }
    part
}

/// The `input` items: `MapsMessages::mapMessagesToInput`.
fn input(request: &StepRequest) -> Vec<Value> {
    let mut input = Vec::new();
    if !request.instructions.is_empty() {
        input.push(json!({ "role": "system", "content": request.instructions }));
    }
    for message in &request.messages {
        match message {
            Message::User { content, attachments } => {
                let mut parts = vec![json!({ "type": "input_text", "text": content })];
                parts.extend(attachments.iter().map(attachment));
                input.push(json!({ "role": "user", "content": parts }));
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

/// Streams one step: `HandlesTextGeneration::processTextStream()` over the Responses API's
/// server-sent events.
pub(crate) fn stream_step(request: StepRequest, invocation_id: String) -> super::StepStream {
    use futures_util::StreamExt;

    use crate::stream::{StreamEvent, StreamEventKind, event_id};

    async_stream::try_stream! {
        let mut body = body(&request);
        body["stream"] = json!(true);
        let response = super::send_stream(request.provider.name(), &DEFAULT_ERROR_HANDLING, || {
            self::request(&request.provider, request.timeout).post("responses").json(&body)
        })
        .await?;
        let provider = request.provider.name().to_owned();
        let event = |kind| StreamEvent::new(kind).with_invocation_id(invocation_id.clone());

        let mut message_id = event_id();
        let mut reasoning_id = String::new();
        let mut stream_started = false;
        let mut text_started = false;
        let mut text = String::new();
        let mut tool_calls: Vec<ToolCall> = Vec::new();
        let mut pending: Vec<PendingCall> = Vec::new();
        let mut reasoning_items: Vec<Value> = Vec::new();
        let mut response_data = Value::Null;

        let mut events = response.events();
        while let Some(sse) = events.next().await {
            let sse = sse?;
            let Ok(data) = serde_json::from_str::<Value>(sse.data()) else { continue };
            let kind = data["type"].as_str().unwrap_or_default().to_owned();

            if kind == "error" || kind == "response.failed" {
                let error = if data["response"]["error"].is_object() {
                    data["response"]["error"].clone()
                } else if data["error"].is_object() {
                    data["error"].clone()
                } else {
                    data.clone()
                };
                let usage = data["response"]["usage"].is_object().then(|| usage_of(&data["response"]));
                yield super::StepItem::Event(event(StreamEventKind::Error {
                    code: error["code"].as_str().unwrap_or("unknown_error").to_owned(),
                    message: error["message"].as_str().unwrap_or("Unknown error").to_owned(),
                    recoverable: false,
                    metadata: None,
                    usage,
                }));
                yield super::StepItem::Done(None);
                return;
            }
            if kind == "response.created" && !stream_started {
                stream_started = true;
                yield super::StepItem::Event(event(StreamEventKind::StreamStart {
                    provider: provider.clone(),
                    model: data["response"]["model"].as_str().unwrap_or(&request.model).to_owned(),
                    metadata: None,
                }));
                continue;
            }
            if kind == "response.output_text.delta" {
                let delta = data["delta"].as_str().unwrap_or_default().to_owned();
                text.push_str(&delta);
                if !delta.is_empty() {
                    if !text_started {
                        text_started = true;
                        yield super::StepItem::Event(event(StreamEventKind::TextStart { message_id: message_id.clone() }));
                    }
                    yield super::StepItem::Event(event(StreamEventKind::TextDelta { message_id: message_id.clone(), delta }));
                }
                continue;
            }
            if kind == "response.output_text.annotation.added" {
                let annotation = &data["annotation"];
                if annotation["type"] == "url_citation" {
                    yield super::StepItem::Event(event(StreamEventKind::Citation {
                        message_id: message_id.clone(),
                        citation: crate::data::UrlCitation {
                            url: annotation["url"].as_str().unwrap_or_default().to_owned(),
                            title: annotation["title"].as_str().map(str::to_owned),
                            start_index: annotation["start_index"].as_u64(),
                            end_index: annotation["end_index"].as_u64(),
                        },
                    }));
                }
                continue;
            }
            if kind == "response.output_text.done" && text_started {
                yield super::StepItem::Event(event(StreamEventKind::TextEnd { message_id: message_id.clone() }));
                text_started = false;
                message_id = event_id();
                continue;
            }
            if kind == "response.reasoning_summary_text.delta" || kind == "response.reasoning_text.delta" {
                let delta = data["delta"].as_str().unwrap_or_default().to_owned();
                if !delta.is_empty() {
                    if reasoning_id.is_empty() {
                        reasoning_id = event_id();
                        yield super::StepItem::Event(event(StreamEventKind::ReasoningStart { reasoning_id: reasoning_id.clone() }));
                    }
                    yield super::StepItem::Event(event(StreamEventKind::ReasoningDelta {
                        reasoning_id: reasoning_id.clone(),
                        delta,
                        summary: None,
                    }));
                }
                continue;
            }
            let item_type = data["item"]["type"].as_str().unwrap_or_default().to_owned();
            if kind == "response.output_item.done" && item_type == "reasoning" {
                reasoning_items.push(data["item"].clone());
                if !reasoning_id.is_empty() {
                    yield super::StepItem::Event(event(StreamEventKind::ReasoningEnd {
                        reasoning_id: std::mem::take(&mut reasoning_id),
                        summary: None,
                    }));
                }
                continue;
            }
            if kind == "response.output_item.done" && item_type != "function_call" && item_type.ends_with("_call") {
                yield super::StepItem::Event(event(StreamEventKind::ProviderTool {
                    item_id: data["item"]["id"].as_str().unwrap_or_default().to_owned(),
                    tool_type: item_type.clone(),
                    data: data["item"].clone(),
                    status: "completed".to_owned(),
                    provider: provider.clone(),
                }));
                continue;
            }
            if let Some((tool_type, status)) = provider_tool_progress(&kind) {
                yield super::StepItem::Event(event(StreamEventKind::ProviderTool {
                    item_id: data["item_id"].as_str().unwrap_or_default().to_owned(),
                    tool_type,
                    data: data.clone(),
                    status,
                    provider: provider.clone(),
                }));
                continue;
            }
            if item_type == "function_call" && kind == "response.output_item.added" {
                let id = data["item"]["id"].as_str().unwrap_or_default().to_owned();
                let name = data["item"]["name"].as_str().unwrap_or_default().to_owned();
                let reasoning = reasoning_items.last().cloned();
                pending.push((id.clone(), data["item"]["call_id"].as_str().map(str::to_owned), name.clone(), String::new(), reasoning));
                if !id.is_empty() && !name.is_empty() {
                    yield super::StepItem::Event(event(StreamEventKind::ToolInputStart { tool_id: id, tool_name: name }));
                }
                continue;
            }
            if kind == "response.function_call_arguments.delta" {
                let id = data["item_id"].as_str().unwrap_or_default();
                let delta = data["delta"].as_str().unwrap_or_default().to_owned();
                if let Some(call) = pending.iter_mut().find(|call| call.0 == id) {
                    call.3.push_str(&delta);
                    if !delta.is_empty() && !call.2.is_empty() {
                        yield super::StepItem::Event(event(StreamEventKind::ToolInputDelta { tool_id: id.to_owned(), delta }));
                    }
                }
                continue;
            }
            if kind == "response.function_call_arguments.done" {
                let id = data["item_id"].as_str().unwrap_or_default();
                let arguments = data["arguments"].as_str().unwrap_or_default();
                if let Some(call) = pending.iter_mut().find(|call| call.0 == id) {
                    if !arguments.is_empty() {
                        call.3 = arguments.to_owned();
                    }
                    let parsed = serde_json::from_str::<Map<String, Value>>(if call.3.is_empty() { "{}" } else { &call.3 })
                        .unwrap_or_default();
                    let mut tool_call = ToolCall::new(call.0.clone(), call.2.clone(), parsed);
                    tool_call.result_id = call.1.clone();
                    if let Some(reasoning) = &call.4 {
                        tool_call.reasoning_id = reasoning["id"].as_str().map(str::to_owned);
                        tool_call.reasoning_summary = Some(reasoning["summary"].clone());
                        tool_call.reasoning_encrypted_content = reasoning["encrypted_content"].as_str().map(str::to_owned);
                    }
                    tool_calls.push(tool_call.clone());
                    yield super::StepItem::Event(event(StreamEventKind::ToolCall { tool_call }));
                }
                continue;
            }
            if kind == "response.completed" || kind == "response.incomplete" {
                response_data = data["response"].clone();
            }
        }

        if response_data.is_null() {
            yield super::StepItem::Done(None);
            return;
        }
        let mut parsed = parse(&response_data, &request);
        parsed.text = text;
        parsed.tool_calls = tool_calls;
        yield super::StepItem::Done(Some(parsed));
    }
    .boxed()
}

/// A function call being streamed: its ID, call ID, name, arguments so far, and the reasoning
/// item before it.
type PendingCall = (String, Option<String>, String, String, Option<Value>);

/// `response.{type}_call[_code].{status}`: a provider tool's progress.
fn provider_tool_progress(kind: &str) -> Option<(String, String)> {
    let rest = kind.strip_prefix("response.")?;
    let (head, status) = rest.split_once('.')?;
    let (tool, code) = match head.strip_suffix("_code") {
        Some(tool) => (tool, true),
        None => (head, false),
    };
    if !tool.ends_with("_call") || tool == "function_call" || !tool.chars().all(|c| c.is_ascii_lowercase() || c == '_')
    {
        return None;
    }
    Some((
        tool.to_owned(),
        if code {
            format!("code_{status}")
        } else {
            status.to_owned()
        },
    ))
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

    let usage = usage_of(data);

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

/// `extractUsage`.
fn usage_of(data: &Value) -> TextUsage {
    let usage = &data["usage"];
    TextUsage {
        input_tokens: usage["input_tokens"].as_u64().unwrap_or(0),
        output_tokens: usage["output_tokens"].as_u64().unwrap_or(0),
        cache_read_input_tokens: usage["input_tokens_details"]["cached_tokens"].as_u64(),
        cache_write_input_tokens: usage["input_tokens_details"]["cache_write_tokens"].as_u64(),
        reasoning_tokens: usage["output_tokens_details"]["reasoning_tokens"].as_u64(),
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
