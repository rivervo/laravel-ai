//! Anthropic's Messages API: `Laravel\Ai\Gateway\Anthropic\AnthropicGateway`.

use serde_json::{Map, Value, json};

use super::{
    DEFAULT_ERROR_HANDLING, StepRequest, StepResponse, client, decode_structured_output, json_body, send,
    tool_definitions,
};
use crate::data::{FinishReason, Meta, TextUsage, ToolCall};
use crate::lab::Provider;
use crate::messages::Message;
use crate::schema::ObjectSchema;

const STRUCTURED_TOOL: &str = "output_structured_data";

fn request(provider: &Provider, timeout: u64) -> laravel::http::client::PendingRequest {
    let config = provider.config();
    let url = config
        .url
        .clone()
        .unwrap_or_else(|| "https://api.anthropic.com/v1".to_owned());
    let version = config
        .get("version")
        .and_then(Value::as_str)
        .unwrap_or("2023-06-01")
        .to_owned();
    client(
        provider,
        &url,
        vec![
            ("x-api-key".into(), config.key.clone().unwrap_or_default()),
            ("anthropic-version".into(), version),
        ],
        timeout,
    )
}

/// `supportsNativeStructuredOutput`: `use_native_structured_output`, `true` by default.
fn native_structured_output(provider: &Provider) -> bool {
    provider
        .config()
        .get("use_native_structured_output")
        .and_then(Value::as_bool)
        .unwrap_or(true)
}

/// `supportsSamplingParameters`: `^claude-(3-|(opus|sonnet|haiku)-4(-[0-6])?(-\d{8})?$)`.
fn supports_sampling(model: &str) -> bool {
    let Some(rest) = model.strip_prefix("claude-") else {
        return false;
    };
    if rest.starts_with("3-") {
        return true;
    }
    let Some(tail) = ["opus-4", "sonnet-4", "haiku-4"]
        .iter()
        .find_map(|family| rest.strip_prefix(family))
    else {
        return false;
    };
    if tail.is_empty() {
        return true;
    }
    let Some(tail) = tail.strip_prefix('-') else {
        return false;
    };
    let minor = |part: &str| part.len() == 1 && ('0'..='6').contains(&part.chars().next().unwrap_or('x'));
    let date = |part: &str| part.len() == 8 && part.bytes().all(|byte| byte.is_ascii_digit());
    match tail.split('-').collect::<Vec<_>>().as_slice() {
        [part] => minor(part) || date(part),
        [first, second] => minor(first) && date(second),
        _ => false,
    }
}

fn messages(request: &StepRequest) -> Vec<Value> {
    let mut mapped = Vec::new();
    for message in &request.messages {
        match message {
            Message::User { content } => mapped.push(json!({ "role": "user", "content": content })),
            Message::Assistant {
                content,
                tool_calls,
                replay_blocks,
                replay_blocks_provider,
            } => {
                if !replay_blocks.is_empty() && replay_blocks_provider.as_deref() == Some("anthropic") {
                    mapped.push(json!({ "role": "assistant", "content": replay_blocks }));
                    continue;
                }
                let mut blocks = Vec::new();
                if !content.is_empty() {
                    blocks.push(json!({ "type": "text", "text": content }));
                }
                for call in tool_calls {
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": Value::Object(call.arguments.clone()),
                    }));
                }
                if !blocks.is_empty() {
                    mapped.push(json!({ "role": "assistant", "content": blocks }));
                }
            }
            Message::ToolResult { tool_results } => {
                let content: Vec<Value> = tool_results
                    .iter()
                    .map(|result| {
                        let mut block = json!({
                            "type": "tool_result",
                            "tool_use_id": result.id,
                            "content": super::openai::result_text(&result.result),
                        });
                        if result.failed {
                            block["is_error"] = json!(true);
                        }
                        block
                    })
                    .collect();
                mapped.push(json!({ "role": "user", "content": content }));
            }
        }
    }
    mapped
}

fn body(request: &StepRequest) -> Value {
    let native = native_structured_output(&request.provider);
    let mut body = Map::new();
    body.insert("model".into(), json!(request.model));
    body.insert("messages".into(), Value::Array(messages(request)));
    body.insert("max_tokens".into(), json!(request.options.max_tokens.unwrap_or(64_000)));
    if !request.instructions.is_empty() {
        body.insert("system".into(), json!(request.instructions));
    }

    let mut tools: Vec<Value> = tool_definitions(&request.tools)
        .into_iter()
        .map(|tool| {
            let strict = tool.strict && native;
            let mut input_schema = json!({ "type": "object", "properties": {} });
            if let Some(schema) = tool.schema {
                let schema = if strict { sanitize(schema) } else { schema };
                input_schema["properties"] = schema.get("properties").cloned().unwrap_or_else(|| json!({}));
                input_schema["required"] = schema.get("required").cloned().unwrap_or_else(|| json!([]));
            }
            let mut definition =
                json!({ "name": tool.name, "description": tool.description, "input_schema": input_schema });
            if strict {
                definition["strict"] = json!(true);
                definition["input_schema"]["additionalProperties"] = json!(false);
            }
            definition
        })
        .collect();
    let has_tools = !tools.is_empty();

    if let Some(properties) = &request.schema {
        let schema = ObjectSchema::new(properties.clone()).to_schema();
        if native {
            body.insert(
                "output_config".into(),
                json!({ "format": { "type": "json_schema", "schema": sanitize(schema) } }),
            );
            if has_tools {
                body.insert("tools".into(), Value::Array(tools));
                body.insert("tool_choice".into(), json!({ "type": "auto" }));
            }
        } else {
            tools.push(json!({
                "name": STRUCTURED_TOOL,
                "description": "Output the structured data matching the required schema.",
                "input_schema": {
                    "type": "object",
                    "properties": schema.get("properties").cloned().unwrap_or_else(|| json!({})),
                    "required": schema.get("required").cloned().unwrap_or_else(|| json!([])),
                },
            }));
            let choice = if has_tools {
                json!({ "type": "any" })
            } else {
                json!({ "type": "tool", "name": STRUCTURED_TOOL })
            };
            body.insert("tools".into(), Value::Array(tools));
            body.insert("tool_choice".into(), choice);
        }
    } else if has_tools {
        body.insert("tools".into(), Value::Array(tools));
        body.insert("tool_choice".into(), json!({ "type": "auto" }));
    }

    if supports_sampling(&request.model) {
        if let Some(temperature) = request.options.temperature {
            body.insert("temperature".into(), json!(temperature));
        } else if let Some(top_p) = request.options.top_p {
            body.insert("top_p".into(), json!(top_p));
        }
    }
    if let Some(options) = &request.options.provider_options {
        for (key, value) in options {
            body.insert(key.clone(), value.clone());
        }
    }
    Value::Object(body)
}

/// Generates one step: `AnthropicGateway::generateTextStep`.
pub(crate) async fn generate_text_step(request: &StepRequest) -> laravel::Result<StepResponse> {
    let body = body(request);
    let response = send(request.provider.name(), &DEFAULT_ERROR_HANDLING, || {
        self::request(&request.provider, request.timeout)
            .post("messages")
            .json(&body)
    })
    .await?;
    let data = json_body(&response)?;
    Ok(parse(&data, request))
}

fn parse(data: &Value, request: &StepRequest) -> StepResponse {
    let content = data["content"].as_array().cloned().unwrap_or_default();
    let text: String = content
        .iter()
        .filter(|block| block["type"] == "text")
        .filter_map(|block| block["text"].as_str())
        .collect::<Vec<_>>()
        .join("");
    let reasoning: String = content
        .iter()
        .filter(|block| block["type"] == "thinking")
        .filter_map(|block| block["thinking"].as_str())
        .collect::<Vec<_>>()
        .join("\n\n");

    let all_calls: Vec<ToolCall> = content
        .iter()
        .filter(|block| block["type"] == "tool_use")
        .map(|block| {
            ToolCall::new(
                block["id"].as_str().unwrap_or_default(),
                block["name"].as_str().unwrap_or_default(),
                block["input"].as_object().cloned().unwrap_or_default(),
            )
        })
        .collect();
    let structured_call = all_calls.iter().find(|call| call.name == STRUCTURED_TOOL).cloned();
    let tool_calls: Vec<ToolCall> = all_calls
        .into_iter()
        .filter(|call| call.name != STRUCTURED_TOOL)
        .collect();

    let structured = if request.schema.is_some() || structured_call.is_some() {
        let mut data = structured_call.map(|call| call.arguments).unwrap_or_default();
        if data.is_empty() && !text.is_empty() {
            data = decode_structured_output(&text);
        }
        Some(data)
    } else {
        None
    };

    let usage = &data["usage"];
    let cache_read = usage["cache_read_input_tokens"].as_u64();
    let cache_write = usage["cache_creation_input_tokens"].as_u64();
    let usage = TextUsage {
        input_tokens: usage["input_tokens"].as_u64().unwrap_or(0) + cache_read.unwrap_or(0) + cache_write.unwrap_or(0),
        output_tokens: usage["output_tokens"].as_u64().unwrap_or(0),
        cache_read_input_tokens: cache_read,
        cache_write_input_tokens: cache_write,
        reasoning_tokens: usage["output_tokens_details"]["thinking_tokens"].as_u64(),
    };

    let mut finish_reason = match data["stop_reason"].as_str().unwrap_or_default() {
        "end_turn" | "stop_sequence" => FinishReason::Stop,
        "tool_use" => FinishReason::ToolCalls,
        "pause_turn" => FinishReason::Continue,
        "max_tokens" | "model_context_window_exceeded" => FinishReason::Length,
        "refusal" => FinishReason::ContentFilter,
        _ => FinishReason::Unknown,
    };
    // Only the structured output "tool" was called: the answer is complete.
    if finish_reason == FinishReason::ToolCalls && tool_calls.is_empty() {
        finish_reason = FinishReason::Stop;
    }

    StepResponse {
        text,
        tool_calls,
        finish_reason,
        usage,
        meta: Meta::new(
            request.provider.name(),
            data["model"].as_str().unwrap_or(&request.model),
        ),
        structured,
        replay_blocks: content,
        reasoning,
    }
}

const NUMERIC_KEYWORDS: [&str; 5] = [
    "minimum",
    "exclusiveMinimum",
    "maximum",
    "exclusiveMaximum",
    "multipleOf",
];
const REJECTED_KEYWORDS: [&str; 38] = [
    "minimum",
    "exclusiveMinimum",
    "maximum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "pattern",
    "maxItems",
    "uniqueItems",
    "contains",
    "minContains",
    "maxContains",
    "prefixItems",
    "unevaluatedItems",
    "minProperties",
    "maxProperties",
    "patternProperties",
    "propertyNames",
    "dependentRequired",
    "dependentSchemas",
    "unevaluatedProperties",
    "not",
    "if",
    "then",
    "else",
    "examples",
    "deprecated",
    "readOnly",
    "writeOnly",
    "contentEncoding",
    "contentMediaType",
    "contentSchema",
    "$schema",
    "$id",
    "$anchor",
    "$comment",
    "$dynamicRef",
];
const SUPPORTED_FORMATS: [&str; 10] = [
    "date-time",
    "time",
    "date",
    "duration",
    "email",
    "hostname",
    "uri",
    "ipv4",
    "ipv6",
    "uuid",
];

/// `AnthropicSchemaSanitizer::sanitize`: moves the constraints Anthropic's native structured
/// output rejects into the description.
pub(crate) fn sanitize(schema: Value) -> Value {
    match schema {
        Value::Object(map) => node(map),
        other => other,
    }
}

fn node(schema: Map<String, Value>) -> Value {
    let mut schema = match expand_union_type(schema) {
        Value::Object(map) => map,
        other => return other,
    };
    let mut notes: Vec<String> = Vec::new();

    if let Some(min_items) = schema.get("minItems").and_then(Value::as_u64)
        && min_items > 1
    {
        notes.push(format!("Must contain at least {min_items} items."));
        schema.insert("minItems".into(), json!(1));
    }
    if let Some(format) = schema.get("format").and_then(Value::as_str).map(str::to_owned)
        && !SUPPORTED_FORMATS.contains(&format.as_str())
    {
        notes.push(format!("Format: {format}."));
        schema.remove("format");
    }
    if let Some(members) = schema.get("enum").cloned() {
        let supported = members
            .as_array()
            .is_some_and(|members| members.iter().all(|member| !member.is_array() && !member.is_object()));
        if !supported {
            notes.push(format!("Must be one of: {members}."));
            schema.remove("enum");
        }
    }
    if schema.contains_key("additionalProperties") {
        schema.insert("additionalProperties".into(), json!(false));
    }
    if let Some(Value::Array(one_of)) = schema.remove("oneOf") {
        let mut any_of = schema
            .remove("anyOf")
            .and_then(|value| value.as_array().cloned())
            .unwrap_or_default();
        any_of.extend(one_of);
        schema.insert("anyOf".into(), Value::Array(any_of));
    }
    for keyword in REJECTED_KEYWORDS.iter().chain(["$dynamicAnchor", "$vocabulary"].iter()) {
        if let Some(value) = schema.remove(*keyword)
            && let Some(note) = note(keyword, &value)
        {
            notes.push(note);
        }
    }

    if !notes.is_empty() {
        let mut description = schema
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_owned();
        if !description.is_empty() && !description.ends_with(['.', '!', '?', ':', ';']) {
            description.push('.');
        }
        schema.insert(
            "description".into(),
            json!(format!("{description} {}", notes.join(" ")).trim()),
        );
    }

    for keyword in ["properties", "$defs", "definitions"] {
        if let Some(Value::Object(children)) = schema.get_mut(keyword) {
            for child in children.values_mut() {
                *child = sanitize(child.take());
            }
        }
    }
    for keyword in ["anyOf", "allOf"] {
        if let Some(Value::Array(children)) = schema.get_mut(keyword) {
            for child in children.iter_mut() {
                *child = sanitize(child.take());
            }
        }
    }
    if let Some(items) = schema.get_mut("items") {
        *items = match items.take() {
            Value::Array(list) => Value::Array(list.into_iter().map(sanitize).collect()),
            other => sanitize(other),
        };
    }
    Value::Object(schema)
}

fn expand_union_type(mut schema: Map<String, Value>) -> Value {
    let Some(Value::Array(types)) = schema.get("type").cloned() else {
        return Value::Object(schema);
    };
    let mut unique: Vec<String> = Vec::new();
    for kind in types.iter().filter_map(Value::as_str) {
        if !unique.iter().any(|existing| existing == kind) {
            unique.push(kind.to_owned());
        }
    }
    if unique.len() == 1 {
        schema.insert("type".into(), json!(unique[0]));
        return Value::Object(schema);
    }
    let description = schema.remove("description");
    schema.remove("type");
    let branches: Vec<Value> = unique
        .iter()
        .map(|kind| {
            if kind == "null" {
                json!({ "type": "null" })
            } else {
                let mut branch = schema.clone();
                branch.insert("type".into(), json!(kind));
                // `['type' => $type, ...$schema]`: the type comes first.
                let mut ordered = Map::new();
                ordered.insert("type".into(), json!(kind));
                ordered.extend(branch.into_iter().filter(|(key, _)| key != "type"));
                Value::Object(ordered)
            }
        })
        .collect();
    let mut expanded = Map::new();
    expanded.insert("anyOf".into(), Value::Array(branches));
    if let Some(description) = description.filter(|description| !description.is_null()) {
        expanded.insert("description".into(), description);
    }
    Value::Object(expanded)
}

fn note(keyword: &str, value: &Value) -> Option<String> {
    if NUMERIC_KEYWORDS.contains(&keyword) && !value.is_number() {
        return None;
    }
    let text = match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    };
    let characters = |value: &Value| {
        let count = value.as_u64().unwrap_or(0);
        format!("{text} {}", if count == 1 { "character" } else { "characters" })
    };
    Some(match keyword {
        "minimum" => format!("Must be at least {text}."),
        "exclusiveMinimum" => format!("Must be greater than {text}."),
        "maximum" => format!("Must be at most {text}."),
        "exclusiveMaximum" => format!("Must be less than {text}."),
        "multipleOf" => format!("Must be a multiple of {text}."),
        "minLength" => format!("Must be at least {}.", characters(value)),
        "maxLength" => format!("Must be at most {}.", characters(value)),
        "pattern" => format!("Must match the pattern {text}."),
        "maxItems" => format!("Must contain at most {text} items."),
        "minContains" => format!("Must contain at least {text} matching items."),
        "maxContains" => format!("Must contain at most {text} matching items."),
        "uniqueItems" if value == &Value::Bool(true) => "All items must be unique.".to_owned(),
        "minProperties" => format!("Must have at least {text} properties."),
        "maxProperties" => format!("Must have at most {text} properties."),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_parameters_follow_php() {
        assert!(supports_sampling("claude-3-haiku-20240307"));
        assert!(supports_sampling("claude-sonnet-4"));
        assert!(supports_sampling("claude-sonnet-4-5"));
        assert!(supports_sampling("claude-opus-4-1-20250805"));
        assert!(!supports_sampling("claude-sonnet-4-7"));
        assert!(!supports_sampling("claude-sonnet-5-5"));
    }

    #[test]
    fn the_sanitizer_moves_constraints_into_descriptions() {
        let schema = json!({
            "type": "object",
            "properties": {
                "name": { "type": "string", "minLength": 1, "maxLength": 5, "description": "The name" },
                "age": { "type": ["integer", "null"], "minimum": 0 },
            },
        });
        assert_eq!(
            sanitize(schema),
            json!({
                "type": "object",
                "properties": {
                    "name": { "type": "string", "description": "The name. Must be at least 1 character. Must be at most 5 characters." },
                    "age": { "anyOf": [{ "type": "integer", "description": "Must be at least 0." }, { "type": "null" }] },
                },
            })
        );
    }
}
