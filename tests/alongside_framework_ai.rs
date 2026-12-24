//! laravel-ai next to laravel-rust's own AI SDK (`laravel::ai`) in one application.
#![cfg(feature = "framework-ai")]

use laravel::db;
use laravel::testing::prelude::*;
use laravel_ai::classification::{Answer, FakeClassificationResponse};
use laravel_ai::support::AiStr;
use laravel_ai::{AiConfig, AiServiceProvider, Classification};

laravel::db::migrations!(fn framework_tables = "tests/database/framework_ai");

/// Both sets of tables: laravel::ai's under its fixed names, this crate's under other names.
fn create() -> Application {
    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_envs([("DATABASE_URL", "sqlite::memory:"), ("OPENAI_API_KEY", "sk-openai")])
        .with_config(|config, _| {
            let conversations = &mut config.section_mut::<AiConfig>().conversations;
            conversations.conversations_table = "laravel_ai_conversations".into();
            conversations.messages_table = "laravel_ai_conversation_messages".into();
        })
        .with_providers(|providers| {
            providers.add(AiServiceProvider);
        })
        .with_migrations(framework_tables())
        .refresh_database()
        .create()
}

/// Only laravel::ai's tables: this crate's migrations are turned off.
fn create_without_migrations() -> Application {
    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_envs([("DATABASE_URL", "sqlite::memory:"), ("OPENAI_API_KEY", "sk-openai")])
        .with_config(|config, _| {
            config.section_mut::<AiConfig>().ignore_migrations();
        })
        .with_providers(|providers| {
            providers.add(AiServiceProvider);
        })
        .with_migrations(framework_tables())
        .refresh_database()
        .create()
}

#[laravel::test(app = create)]
async fn both_conversation_tables_exist_with_renamed_tables(_app: Application) -> laravel::Result<()> {
    let connection = db::default_connection()?;
    for table in [
        "agent_conversations",
        "agent_conversation_messages",
        "laravel_ai_conversations",
        "laravel_ai_conversation_messages",
    ] {
        assert!(connection.schema().has_table(table).await?, "{table}");
    }
    Ok(())
}

#[laravel::test(app = create_without_migrations)]
async fn ignore_migrations_leaves_the_tables_to_the_application(_app: Application) -> laravel::Result<()> {
    let connection = db::default_connection()?;
    assert!(connection.schema().has_table("agent_conversations").await?);
    // laravel::ai's messages table has a `payload` column; this crate's has `steps`.
    assert!(
        !connection
            .schema()
            .has_column("agent_conversation_messages", "steps")
            .await?
    );
    Ok(())
}

#[laravel::test(app = create)]
async fn this_crates_text_methods_are_called_by_their_trait(_app: Application) -> laravel::Result<()> {
    let _fake = Classification::fake([FakeClassificationResponse::from(vec![(
        "decision",
        Answer::Boolean { probability: 0.9 },
    )])]);

    // `laravel::prelude` brings in `laravel::ai::AiText`, which also has `decide`, so the call
    // names the trait.
    assert!(AiStr::decide("Buy now!!!", "Is this spam?").await?);
    Ok(())
}
