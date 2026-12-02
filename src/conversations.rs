//! Conversation memory: `RemembersConversations`, the `RememberConversation` middleware and
//! `DatabaseConversationStore`, over the `agent_conversations` and `agent_conversation_messages`
//! tables.

use std::sync::Mutex;

use laravel::db::{self, Values, col};
use laravel::model::Model;
use serde_json::{Map, Value, json};

use crate::agent::Agent;
use crate::config;
use crate::data::{Meta, Step, TextUsage, ToolCall, ToolResult};
use crate::messages::Message;

/// Who a conversation belongs to: a model's morph class and key, as
/// `Conversation::participantType()` and `participantKey()` give them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Participant {
    /// The morph class, such as `App\Models\User` or a morph map name.
    pub kind: String,
    /// The key.
    pub id: String,
}

impl Participant {
    /// A participant from its type and key.
    pub fn new(kind: impl Into<String>, id: impl ToString) -> Self {
        Self {
            kind: kind.into(),
            id: id.to_string(),
        }
    }

    /// The model as a participant: its morph class and key.
    pub fn model<M: Model>(model: &M) -> Self
    where
        M::Key: ToString,
    {
        Self::new(M::META.morph, M::META.key.get(model).to_string())
    }
}

/// The conversation an agent is in: the state `RemembersConversations` keeps on the agent. Put
/// one in the agent's struct and return it from [`Agent::conversation`].
#[derive(Debug, Default)]
pub struct ConversationState {
    id: Mutex<Option<String>>,
    participant: Mutex<Option<Participant>>,
}

impl Clone for ConversationState {
    fn clone(&self) -> Self {
        Self {
            id: Mutex::new(self.current()),
            participant: Mutex::new(self.participant()),
        }
    }
}

impl ConversationState {
    /// The conversation's ID: `currentConversation()`.
    pub fn current(&self) -> Option<String> {
        self.id.lock().expect("the conversation state").clone()
    }

    /// The participant: `conversationParticipant()`.
    pub fn participant(&self) -> Option<Participant> {
        self.participant.lock().expect("the conversation state").clone()
    }

    /// Starts a new conversation for the participant: `forParticipant()`.
    pub fn for_participant(&self, participant: Participant) {
        *self.id.lock().expect("the conversation state") = None;
        *self.participant.lock().expect("the conversation state") = Some(participant);
    }

    /// Continues a conversation: `continue($conversationId, as: $participant)`.
    pub fn continue_conversation(&self, conversation_id: impl Into<String>, participant: Option<Participant>) {
        *self.id.lock().expect("the conversation state") = Some(conversation_id.into());
        *self.participant.lock().expect("the conversation state") = participant;
    }

    fn set_id(&self, id: String) {
        *self.id.lock().expect("the conversation state") = Some(id);
    }
}

/// The methods of PHP's `RemembersConversations` trait, for an agent whose
/// [`Agent::conversation`] returns its state:
///
/// ```ignore
/// #[derive(Default)]
/// struct SalesCoach {
///     conversation: ConversationState,
/// }
///
/// impl Agent for SalesCoach {
///     fn instructions(&self) -> String { "You are a sales coach.".into() }
///     fn conversation(&self) -> Option<&ConversationState> { Some(&self.conversation) }
/// }
///
/// let response = SalesCoach::default().for_user(&user).prompt("Hello!").await?;
/// let next = SalesCoach::default().continue_conversation(&response.conversation_id.unwrap(), &user)
///     .prompt("Tell me more.").await?;
/// ```
pub trait RemembersConversations: Agent + Sized {
    /// The agent's state, or a panic naming the missing [`Agent::conversation`].
    fn conversation_state(&self) -> &ConversationState {
        self.conversation().unwrap_or_else(|| {
            panic!(
                "`{}` doesn't remember conversations: return its `ConversationState` from `Agent::conversation`",
                std::any::type_name::<Self>()
            )
        })
    }

    /// Starts a conversation for the participant: `forParticipant()`.
    #[must_use]
    fn for_participant(self, participant: Participant) -> Self {
        self.conversation_state().for_participant(participant);
        self
    }

    /// Starts a conversation for the user: `forUser()`.
    #[must_use]
    fn for_user<M: Model>(self, user: &M) -> Self
    where
        M::Key: ToString,
    {
        self.for_participant(Participant::model(user))
    }

    /// Continues a conversation as the user: `continue($conversationId, as: $user)`.
    #[must_use]
    fn continue_conversation<M: Model>(self, conversation_id: &str, user: &M) -> Self
    where
        M::Key: ToString,
    {
        self.conversation_state()
            .continue_conversation(conversation_id, Some(Participant::model(user)));
        self
    }

    /// Continues a conversation, or starts one when there is no ID: `continueOrStart()`.
    #[must_use]
    fn continue_or_start<M: Model>(self, conversation_id: Option<&str>, user: &M) -> Self
    where
        M::Key: ToString,
    {
        match conversation_id {
            Some(id) => self.continue_conversation(id, user),
            None => self.for_user(user),
        }
    }

    /// Continues the user's last conversation with this agent: `continueLastConversation()`.
    ///
    /// # Errors
    ///
    /// Fails when the conversations can't be read.
    fn continue_last_conversation<M: Model>(self, user: &M) -> impl Future<Output = laravel::Result<Self>> + Send
    where
        M::Key: ToString,
    {
        let participant = Participant::model(user);
        async move {
            let id = latest_conversation_id(&participant, std::any::type_name::<Self>()).await?;
            let state = self.conversation_state();
            *state.participant.lock().expect("the conversation state") = Some(participant);
            *state.id.lock().expect("the conversation state") = id;
            Ok(self)
        }
    }

    /// The conversation's ID: `currentConversation()`.
    fn current_conversation(&self) -> Option<String> {
        self.conversation_state().current()
    }
}

impl<A: Agent + Sized> RemembersConversations for A {}

fn conversations() -> db::Builder {
    let config = config::current().conversations;
    let table = db::table(config.conversations_table);
    match config.connection {
        Some(connection) => table.connection(connection),
        None => table,
    }
}

fn messages() -> db::Builder {
    let config = config::current().conversations;
    let table = db::table(config.messages_table);
    match config.connection {
        Some(connection) => table.connection(connection),
        None => table,
    }
}

fn keys(participant: Option<&Participant>) -> (Option<String>, Option<i64>) {
    match participant {
        Some(participant) => (Some(participant.kind.clone()), participant.id.parse::<i64>().ok()),
        None => (None, None),
    }
}

/// `latestConversationId()`.
pub(crate) async fn latest_conversation_id(participant: &Participant, agent: &str) -> laravel::Result<Option<String>> {
    let (kind, id) = keys(Some(participant));
    messages()
        .filter(col("participant_type").eq(kind))
        .filter(col("participant_id").eq(id))
        .filter(col("agent").eq(agent.to_owned()))
        .order_by(col("id").desc())
        .value("conversation_id")
        .await
}

/// `storeConversation()`.
pub(crate) async fn store_conversation(
    participant: Option<&Participant>,
    title: &str,
    id: Option<String>,
) -> laravel::Result<String> {
    let id = id.unwrap_or_else(|| laravel::str::uuid7().to_string());
    let (kind, key) = keys(participant);
    let now = laravel::now().timestamp();
    conversations()
        .insert(
            Values::new()
                .set("id", id.clone())
                .set("participant_type", kind)
                .set("participant_id", key)
                .set("title", title.to_owned())
                .set("created_at", now)
                .set("updated_at", now),
        )
        .await?;
    Ok(id)
}

async fn touch(conversation_id: &str) -> laravel::Result<()> {
    conversations()
        .filter(col("id").eq(conversation_id.to_owned()))
        .update(Values::new().set("updated_at", laravel::now().timestamp()))
        .await?;
    Ok(())
}

fn message_row(id: &str, conversation_id: &str, participant: Option<&Participant>, agent: &str, role: &str) -> Values {
    let (kind, key) = keys(participant);
    let now = laravel::now().timestamp();
    Values::new()
        .set("id", id.to_owned())
        .set("conversation_id", conversation_id.to_owned())
        .set("participant_type", kind)
        .set("participant_id", key)
        .set("agent", agent.to_owned())
        .set("role", role.to_owned())
        .set("created_at", now)
        .set("updated_at", now)
}

/// `storeUserMessage()`.
pub(crate) async fn store_user_message(
    conversation_id: &str,
    participant: Option<&Participant>,
    agent: &str,
    content: &str,
) -> laravel::Result<String> {
    let id = laravel::str::uuid7().to_string();
    messages()
        .insert(
            message_row(&id, conversation_id, participant, agent, "user")
                .set("content", content.to_owned())
                .set("attachments", "[]".to_owned())
                .set("steps", "[]".to_owned())
                .set("usage", "[]".to_owned())
                .set("meta", "[]".to_owned())
                .set("status", "completed".to_owned()),
        )
        .await?;
    touch(conversation_id).await?;
    Ok(id)
}

/// `toolCallsFor()`: each call with its result, without the reasoning keys.
fn tool_calls_for(calls: &[ToolCall], results: &[ToolResult]) -> Vec<Value> {
    calls
        .iter()
        .map(|call| {
            let mut stored = Map::new();
            stored.insert("id".into(), json!(call.id));
            stored.insert("name".into(), json!(call.name));
            stored.insert("arguments".into(), Value::Object(call.arguments.clone()));
            stored.insert("result_id".into(), json!(call.result_id));
            if let Some(signature) = &call.thought_signature {
                stored.insert("thought_signature".into(), json!(signature));
            }
            if let Some(result) = results.iter().find(|result| result.id == call.id) {
                stored.insert("result".into(), result.result.clone());
                stored.insert("denied".into(), json!(result.denied));
                stored.insert("failed".into(), json!(result.failed));
            }
            Value::Object(stored)
        })
        .collect()
}

/// `contentFor()`: the text of the steps, a step after tool calls starting a new paragraph.
fn content_for(steps: &[Value]) -> String {
    let mut chunks: Vec<String> = vec![String::new()];
    let mut previous_had_calls = false;
    for step in steps {
        if previous_had_calls {
            chunks.push(String::new());
        }
        chunks
            .last_mut()
            .expect("a chunk")
            .push_str(step["content"].as_str().unwrap_or_default());
        previous_had_calls = step["tool_calls"].as_array().is_some_and(|calls| !calls.is_empty());
    }
    chunks
        .into_iter()
        .filter(|text| !text.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// `storeAssistantMessage()`.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn store_assistant_message(
    conversation_id: &str,
    participant: Option<&Participant>,
    agent: &str,
    text: &str,
    steps: &[Step],
    usage: &TextUsage,
    meta: &Meta,
    structured: bool,
    error: Option<&str>,
) -> laravel::Result<String> {
    let id = laravel::str::uuid7().to_string();
    let stored_steps: Vec<Value> = if steps.is_empty() {
        vec![
            json!({ "content": text, "tool_calls": [], "reasoning": "", "replay_blocks": [], "provider_tool_calls": [] }),
        ]
    } else {
        steps
            .iter()
            .map(|step| {
                json!({
                    "content": step.text,
                    "tool_calls": tool_calls_for(&step.tool_calls, &step.tool_results),
                    "reasoning": step.reasoning,
                    "replay_blocks": [],
                    "provider_tool_calls": [],
                })
            })
            .collect()
    };
    let content = if structured {
        text.to_owned()
    } else {
        content_for(&stored_steps)
    };
    let mut meta = serde_json::to_value(meta).unwrap_or_else(|_| json!({}));
    if let Some(error) = error {
        meta["error"] = json!(error);
    }
    let status = if error.is_some() { "failed" } else { "completed" };
    messages()
        .insert(
            message_row(&id, conversation_id, participant, agent, "assistant")
                .set("content", content)
                .set("attachments", "[]".to_owned())
                .set("steps", Value::Array(stored_steps).to_string())
                .set("usage", serde_json::to_string(usage).unwrap_or_else(|_| "[]".into()))
                .set("meta", meta.to_string())
                .set("status", status.to_owned()),
        )
        .await?;
    touch(conversation_id).await?;
    Ok(id)
}

/// `getLatestConversationMessages()`: the newest `limit` messages, oldest first, with each
/// assistant turn as its steps' messages and tool results.
pub(crate) async fn latest_messages(conversation_id: &str, limit: usize) -> laravel::Result<Vec<Message>> {
    let rows: Vec<(String, String, String, String, String)> = messages()
        .filter(col("conversation_id").eq(conversation_id.to_owned()))
        .order_by(col("id").desc())
        .limit(limit as u64)
        .select([col("role"), col("content"), col("steps"), col("meta"), col("status")])
        .get()
        .await?;
    let mut result = Vec::new();
    for (role, content, steps, meta, status) in rows.into_iter().rev() {
        if role == "user" {
            result.push(Message::user(content));
            continue;
        }
        let provider = serde_json::from_str::<Value>(&meta)
            .ok()
            .and_then(|meta| meta["provider"].as_str().map(str::to_owned));
        let failed = status == "failed";
        let steps: Vec<Value> = serde_json::from_str::<Value>(&steps)
            .ok()
            .and_then(|steps| steps.as_array().cloned())
            .unwrap_or_default();
        for step in steps {
            let content = step["content"].as_str().unwrap_or_default().to_owned();
            let all_calls = step["tool_calls"].as_array().cloned().unwrap_or_default();
            let replayed: Vec<&Value> = all_calls
                .iter()
                .filter(|call| failed || call.get("result").is_some())
                .collect();
            let tool_calls: Vec<ToolCall> = replayed
                .iter()
                .map(|call| {
                    let mut tool_call = ToolCall::new(
                        call["id"].as_str().unwrap_or_default(),
                        call["name"].as_str().unwrap_or_default(),
                        call["arguments"].as_object().cloned().unwrap_or_default(),
                    );
                    tool_call.result_id = call["result_id"].as_str().map(str::to_owned);
                    tool_call.thought_signature = call["thought_signature"].as_str().map(str::to_owned);
                    tool_call
                })
                .collect();
            let tool_results: Vec<ToolResult> = replayed
                .iter()
                .map(|call| ToolResult {
                    id: call["id"].as_str().unwrap_or_default().to_owned(),
                    name: call["name"].as_str().unwrap_or_default().to_owned(),
                    arguments: call["arguments"].as_object().cloned().unwrap_or_default(),
                    result: call.get("result").cloned().unwrap_or_else(|| {
                        json!("This tool call was interrupted before a result was recorded, so it may or may not have run.")
                    }),
                    result_id: call["result_id"].as_str().map(str::to_owned),
                    denied: call["denied"].as_bool().unwrap_or(false),
                    failed: call["failed"].as_bool().unwrap_or(false),
                })
                .collect();
            if !(content.is_empty() && tool_calls.is_empty()) {
                result.push(Message::Assistant {
                    content,
                    tool_calls,
                    replay_blocks: Vec::new(),
                    replay_blocks_provider: provider.clone(),
                });
            }
            if !tool_results.is_empty() {
                result.push(Message::ToolResult { tool_results });
            }
        }
    }
    Ok(result)
}

/// What `RememberConversation` needs from an agent before the prompt runs.
#[derive(Clone)]
pub(crate) struct Turn {
    pub(crate) pending_id: Option<String>,
    pub(crate) participant: Option<Participant>,
    pub(crate) remembers: bool,
}

/// The turn to record afterwards: `RememberConversation::handle()`'s pending conversation ID.
pub(crate) fn turn_for(state: Option<&ConversationState>) -> Option<Turn> {
    let state = state?;
    let current = state.current();
    let participant = state.participant();
    Some(Turn {
        remembers: participant.is_some() || current.is_some(),
        pending_id: current.is_none().then(|| laravel::str::uuid7().to_string()),
        participant,
    })
}

/// The stored history a remembering agent prompts with: its `messages()`.
pub(crate) async fn history(state: Option<&ConversationState>, max_messages: usize) -> laravel::Result<Vec<Message>> {
    match state.and_then(ConversationState::current) {
        Some(id) => latest_messages(&id, max_messages).await,
        None => Ok(Vec::new()),
    }
}

/// Starts remembering: the stored history to prompt with, and the turn to record afterwards.
pub(crate) async fn begin(
    state: Option<&ConversationState>,
    max_messages: usize,
) -> laravel::Result<(Vec<Message>, Option<Turn>)> {
    let turn = turn_for(state);
    let history = history(state, max_messages).await?;
    Ok((history, turn))
}

/// `generateTitle()`: a title from the title agent, or the prompt cut to a length.
async fn generate_title(prompt: &str, provider: &str, faked: bool) -> String {
    let limit = |text: &str, length: usize| -> String {
        if text.chars().count() <= length {
            return text.to_owned();
        }
        let cut: String = text.chars().take(length).collect();
        let cut = match cut.rfind(char::is_whitespace) {
            Some(space) if space > 0 => cut[..space].to_owned(),
            _ => cut,
        };
        format!("{}...", cut.trim_end())
    };
    if !config::current().conversations.generate_title {
        return limit(prompt, 50);
    }
    let excerpt = limit(prompt, 500);
    // A faked conversation must not reach a real provider for its title.
    if faked && !crate::testing::is_faked::<ConversationTitleAgent>() {
        let words: Vec<&str> = excerpt.split_whitespace().collect();
        let mut fake = format!(
            "Fake response for prompt: {}",
            words.iter().take(10).copied().collect::<Vec<_>>().join(" ")
        );
        if words.len() > 10 {
            fake.push_str("...");
        }
        return if fake.chars().count() > 100 {
            format!("{}...", fake.chars().take(100).collect::<String>())
        } else {
            fake
        };
    }
    match ConversationTitleAgent.prompt(excerpt).provider(provider).await {
        Ok(response) => {
            let title = response.text;
            if title.chars().count() > 100 {
                format!("{}...", title.chars().take(100).collect::<String>())
            } else {
                title
            }
        }
        Err(_) => limit(prompt, 100),
    }
}

/// Records the turn: the conversation when it's new, the user's message and the answer.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn remember(
    state: &ConversationState,
    turn: &Turn,
    agent: &str,
    provider: &str,
    prompt: &str,
    text: &str,
    steps: &[Step],
    usage: &TextUsage,
    meta: &Meta,
    structured: bool,
    error: Option<&str>,
    faked: bool,
) -> laravel::Result<Option<String>> {
    if !turn.remembers {
        return Ok(None);
    }
    let participant = turn.participant.as_ref();
    if turn.pending_id.is_some() || state.current().is_none() {
        let title = generate_title(prompt, provider, faked).await;
        let id = store_conversation(participant, &title, turn.pending_id.clone()).await?;
        state.set_id(id);
    }
    let conversation_id = state.current().expect("a conversation");
    store_user_message(&conversation_id, participant, agent, prompt).await?;
    store_assistant_message(
        &conversation_id,
        participant,
        agent,
        text,
        steps,
        usage,
        meta,
        structured,
        error,
    )
    .await?;
    Ok(Some(conversation_id))
}

/// `ConversationTitleAgent`.
pub struct ConversationTitleAgent;

impl Agent for ConversationTitleAgent {
    fn instructions(&self) -> String {
        "Generate a concise 3-5 word title for a conversation that starts with the following message. Use the same language as the message. Respond with only the title, no quotes or punctuation.".into()
    }
}
