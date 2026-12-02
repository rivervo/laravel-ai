//! Conversation memory: `RemembersConversations` over the conversation tables.

use futures_util::StreamExt;
use laravel::db::{self, col};
use laravel::http::client;
use laravel::model::{create, model};
use laravel::testing::prelude::*;
use laravel::time::Timestamp;
use laravel_ai::conversations::ConversationTitleAgent;
use laravel_ai::{Agent, AiServiceProvider, ConversationState, RemembersConversations};
use serde_json::json;

#[model]
pub struct User {
    pub id: i64,
    pub name: String,
    pub created_at: Option<Timestamp>,
    pub updated_at: Option<Timestamp>,
}

fn create() -> Application {
    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_envs([("DATABASE_URL", "sqlite::memory:"), ("OPENAI_API_KEY", "sk-openai")])
        .with_providers(|providers| {
            providers.add(AiServiceProvider);
        })
        .with_migrations(laravel::db::migrations!("tests/database/migrations"))
        .refresh_database()
        .create()
}

#[derive(Default)]
struct SalesCoach {
    conversation: ConversationState,
}

impl Agent for SalesCoach {
    fn instructions(&self) -> String {
        "You are a sales coach.".into()
    }

    fn conversation(&self) -> Option<&ConversationState> {
        Some(&self.conversation)
    }
}

fn openai_text(text: &str) -> serde_json::Value {
    json!({
        "model": "gpt-6.2-sol",
        "status": "completed",
        "output": [{ "type": "message", "content": [{ "type": "output_text", "text": text }] }],
        "usage": { "input_tokens": 10, "output_tokens": 5 },
    })
}

async fn user() -> laravel::Result<User> {
    create!(User { name: "Taylor" }).await
}

#[laravel::test(app = create)]
async fn conversations_are_stored_and_continued(_app: Application) -> laravel::Result<()> {
    let _titles = ConversationTitleAgent::fake(["Closing deals"]);
    let http = client::fake().with(
        "api.openai.com/v1/responses",
        client::sequence()
            .push(openai_text("Ask for the sale."))
            .push(openai_text("Follow up tomorrow.")),
    );
    let user = user().await?;

    let first = SalesCoach::default().for_user(&user).prompt("How do I close?").await?;
    let conversation_id = first.conversation_id.clone().expect("a conversation");

    let title: Option<String> = db::table("agent_conversations")
        .filter(col("id").eq(conversation_id.clone()))
        .value("title")
        .await?;
    assert_eq!(title.as_deref(), Some("Closing deals"));
    let rows: Vec<(String, String, String)> = db::table("agent_conversation_messages")
        .select([col("role"), col("content"), col("status")])
        .order_by(col("id"))
        .get()
        .await?;
    assert_eq!(
        rows,
        [
            ("user".to_owned(), "How do I close?".to_owned(), "completed".to_owned()),
            (
                "assistant".to_owned(),
                "Ask for the sale.".to_owned(),
                "completed".to_owned()
            ),
        ]
    );

    let second = SalesCoach::default()
        .continue_conversation(&conversation_id, &user)
        .prompt("And then?")
        .await?;
    assert_eq!(second.conversation_id.as_deref(), Some(conversation_id.as_str()));
    // The stored turn is replayed before the new prompt.
    http.assert_sent(|request| {
        let input = &request.data()["input"];
        input[1]["content"][0]["text"] == "How do I close?"
            && input[2]["content"][0]["text"] == "Ask for the sale."
            && input[3]["content"][0]["text"] == "And then?"
    });
    let count: i64 = db::table("agent_conversation_messages").count().await? as i64;
    assert_eq!(count, 4);

    let last = SalesCoach::default().continue_last_conversation(&user).await?;
    assert_eq!(last.current_conversation().as_deref(), Some(conversation_id.as_str()));
    Ok(())
}

#[laravel::test(app = create)]
async fn agents_without_a_participant_or_conversation_store_nothing(_app: Application) -> laravel::Result<()> {
    let _fake = SalesCoach::fake(["Hi"]);
    let response = SalesCoach::default().prompt("Hello").await?;
    assert_eq!(response.conversation_id, None);
    assert_eq!(db::table("agent_conversations").count().await?, 0);
    Ok(())
}

#[laravel::test(app = create)]
async fn faked_agents_remember_with_a_faked_title(_app: Application) -> laravel::Result<()> {
    let _fake = SalesCoach::fake(["Hi there"]);
    let user = user().await?;
    let response = SalesCoach::default().for_user(&user).prompt("Hello coach").await?;
    let title: Option<String> = db::table("agent_conversations")
        .filter(col("id").eq(response.conversation_id.expect("a conversation")))
        .value("title")
        .await?;
    assert_eq!(title.as_deref(), Some("Fake response for prompt: Hello coach"));
    Ok(())
}

#[laravel::test(app = create)]
async fn streamed_answers_are_remembered(_app: Application) -> laravel::Result<()> {
    let _fake = SalesCoach::fake(["Streamed answer"]);
    let user = user().await?;
    let mut stream = SalesCoach::default().for_user(&user).stream("Hello")?;
    let conversation_id = stream
        .conversation_id()
        .map(str::to_owned)
        .expect("the pending conversation");
    while let Some(event) = stream.next().await {
        event?;
    }
    let content: Option<String> = db::table("agent_conversation_messages")
        .filter(col("conversation_id").eq(conversation_id))
        .filter(col("role").eq("assistant"))
        .value("content")
        .await?;
    assert_eq!(content.as_deref(), Some("Streamed answer"));
    Ok(())
}
