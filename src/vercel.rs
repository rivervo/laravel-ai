//! The Vercel AI SDK's data stream protocol: `Streaming\Protocols\VercelDataProtocol`.

use futures_util::StreamExt;
use laravel::http::sse::{Event, EventStream};
use serde_json::{Map, Value, json};

use crate::data::TextUsage;
use crate::stream::{StreamEvent, StreamEventKind, StreamableAgentResponse};

struct State {
    message_id: Option<String>,
    invocation_id: String,
    started: bool,
    errored: bool,
}

impl State {
    /// `yieldPart()`: a `start` part (and its `start-step`) before the first part.
    fn part(&mut self, part: Value, out: &mut Vec<Value>) {
        if part["type"] == "start" {
            self.started = true;
            let mut part = part;
            if let Some(id) = &self.message_id {
                part["messageId"] = json!(id);
            }
            out.push(part);
            out.push(json!({ "type": "start-step" }));
            return;
        }
        if !self.started {
            let start = json!({ "type": "start", "messageId": self.invocation_id });
            self.part(start, out);
        }
        out.push(part);
    }
}

/// `mapEvent()`.
fn map_event(event: &StreamEvent) -> Option<Value> {
    Some(match &event.kind {
        StreamEventKind::StreamStart { .. } => json!({ "type": "start", "messageId": event.id }),
        StreamEventKind::TextStart { message_id } => json!({ "type": "text-start", "id": message_id }),
        StreamEventKind::TextDelta { message_id, delta } => {
            json!({ "type": "text-delta", "id": message_id, "delta": delta })
        }
        StreamEventKind::TextEnd { message_id } => json!({ "type": "text-end", "id": message_id }),
        StreamEventKind::ReasoningStart { reasoning_id } => json!({ "type": "reasoning-start", "id": reasoning_id }),
        StreamEventKind::ReasoningDelta {
            reasoning_id, delta, ..
        } => {
            json!({ "type": "reasoning-delta", "id": reasoning_id, "delta": delta })
        }
        StreamEventKind::ReasoningEnd { reasoning_id, .. } => json!({ "type": "reasoning-end", "id": reasoning_id }),
        StreamEventKind::ToolInputStart { tool_id, tool_name } => {
            json!({ "type": "tool-input-start", "toolCallId": tool_id, "toolName": tool_name })
        }
        StreamEventKind::ToolInputDelta { tool_id, delta } => {
            json!({ "type": "tool-input-delta", "toolCallId": tool_id, "inputTextDelta": delta })
        }
        StreamEventKind::ToolInputError {
            tool_id,
            tool_name,
            input,
            error,
        } => json!({
            "type": "tool-input-error",
            "toolCallId": tool_id,
            "toolName": tool_name,
            "input": input,
            "errorText": error,
        }),
        StreamEventKind::ToolCall { tool_call } => json!({
            "type": "tool-input-available",
            "toolCallId": tool_call.id,
            "toolName": tool_call.name,
            "input": Value::Object(tool_call.arguments.clone()),
        }),
        StreamEventKind::ToolResult {
            tool_result,
            successful,
            error,
            denied,
            preliminary,
        } => {
            if *denied {
                json!({ "type": "tool-output-denied", "toolCallId": tool_result.id })
            } else if !successful {
                json!({
                    "type": "tool-output-error",
                    "toolCallId": tool_result.id,
                    "errorText": error.clone().unwrap_or_else(|| "The tool call failed.".to_owned()),
                })
            } else {
                let mut part = json!({
                    "type": "tool-output-available",
                    "toolCallId": tool_result.id,
                    "output": tool_result.result,
                });
                if *preliminary {
                    part["preliminary"] = json!(true);
                }
                part
            }
        }
        StreamEventKind::Citation { citation, .. } => {
            let mut part = Map::new();
            part.insert("type".into(), json!("source-url"));
            part.insert("sourceId".into(), json!(citation.url));
            part.insert("url".into(), json!(citation.url));
            if let Some(title) = &citation.title {
                part.insert("title".into(), json!(title));
            }
            Value::Object(part)
        }
        StreamEventKind::Error { message, .. } => json!({ "type": "error", "errorText": message }),
        StreamEventKind::ProviderTool {
            item_id,
            tool_type,
            data,
            status,
            provider,
        } => json!({
            "type": "custom",
            "kind": format!("{provider}.{tool_type}"),
            "providerMetadata": { provider.clone(): { "itemId": item_id, "status": status, "data": data } },
        }),
        _ => return None,
    })
}

/// `finishPart()`.
fn finish_part(reason: &str, usage: &TextUsage) -> Value {
    let finish_reason = match reason {
        "stop" => "stop",
        "tool_calls" => "tool-calls",
        "length" => "length",
        "content_filter" => "content-filter",
        "error" => "error",
        _ => "other",
    };
    json!({
        "type": "finish",
        "finishReason": finish_reason,
        "messageMetadata": {
            "usage": {
                "inputTokens": usage.input_tokens,
                "outputTokens": usage.output_tokens,
                "totalTokens": usage.total_tokens(),
                "reasoningTokens": usage.reasoning_tokens,
                "cachedInputTokens": usage.cache_read_input_tokens,
            },
        },
    })
}

/// The response's parts as server-sent events, with the `x-vercel-ai-ui-message-stream: v1`
/// header and a `[DONE]` terminator: `VercelDataProtocol::response()`.
pub(crate) fn event_stream(response: StreamableAgentResponse, message_id: Option<String>) -> EventStream {
    let invocation_id = response.invocation_id.clone();
    EventStream::channel(move |sse| async move {
        let mut state = State {
            message_id,
            invocation_id,
            started: false,
            errored: false,
        };
        let mut tool_calls: Vec<String> = Vec::new();
        let mut reason: Option<String> = None;
        let mut usage = TextUsage::default();
        let mut response = response;
        while let Some(event) = response.next().await {
            let mut parts = Vec::new();
            let event = match event {
                Ok(event) => event,
                Err(error) => {
                    // The response is already streaming: a masked error part instead of the error.
                    if !error.to_string().is_empty() {
                        tracing_report(&error);
                    }
                    if !state.errored {
                        state.part(
                            json!({ "type": "error", "errorText": "An error occurred." }),
                            &mut parts,
                        );
                    }
                    for part in parts {
                        sse.send(Event::message(part.to_string())).await?;
                    }
                    return Ok(());
                }
            };
            match &event.kind {
                StreamEventKind::StreamStart { .. } if state.started => {
                    parts.push(json!({ "type": "finish-step" }));
                    parts.push(json!({ "type": "start-step" }));
                }
                StreamEventKind::ToolResult { tool_result, .. }
                    if !tool_calls.contains(&tool_result.id) && state.message_id.is_none() => {}
                StreamEventKind::ToolApprovalRequest { approvals } => {
                    for approval in approvals {
                        let part = json!({
                            "type": "tool-approval-request",
                            "toolCallId": approval["id"],
                            "approvalId": approval["id"],
                            "reason": approval["reason"],
                        });
                        state.part(part, &mut parts);
                    }
                }
                StreamEventKind::StreamEnd {
                    reason: end,
                    usage: end_usage,
                    ..
                } => {
                    reason = Some(end.clone());
                    usage = usage.add(end_usage);
                }
                kind => {
                    if let StreamEventKind::ToolCall { tool_call } = kind {
                        tool_calls.push(tool_call.id.clone());
                    }
                    if matches!(kind, StreamEventKind::Error { .. }) {
                        state.errored = true;
                    }
                    if let Some(part) = map_event(&event) {
                        state.part(part, &mut parts);
                    }
                }
            }
            for part in parts {
                sse.send(Event::message(part.to_string())).await?;
            }
        }
        if state.started && !state.errored {
            sse.send(Event::message(json!({ "type": "finish-step" }).to_string()))
                .await?;
            if let Some(reason) = reason {
                sse.send(Event::message(finish_part(&reason, &usage).to_string()))
                    .await?;
            }
        }
        Ok(())
    })
    .end_with(Event::message("[DONE]"))
    .with_header("Cache-Control", "no-cache, no-transform")
    .with_header("x-vercel-ai-ui-message-stream", "v1")
}

/// Reports a stream failure, as `report($e)` does.
fn tracing_report(error: &laravel::Error) {
    tracing::error!(target: "laravel_ai", "{error}");
}
