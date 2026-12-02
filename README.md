# Laravel AI for Laravel Rust

`laravel-ai` is a port of [Laravel AI](https://github.com/laravel/ai) to [Laravel Rust](https://crates.io/crates/laravel-rust). It lets you build agents that talk to AI providers: give them instructions, a conversation and tools, get text or structured output back, and generate embeddings, with fakes for testing.

> [!NOTE]
> This is a community port maintained by [Rivervo](https://github.com/rivervo). It is not an official Laravel package. It follows laravel/ai **v1.4.3**: the same configuration and environment variables, the same request formats for each provider, the same events, error messages and testing assertions, with Rust naming.

- [Installation](#installation)
- [Configuration](#configuration)
- [Agents](#agents)
- [Tools](#tools)
- [Structured output](#structured-output)
- [Anonymous agents](#anonymous-agents)
- [Embeddings](#embeddings)
- [Events](#events)
- [Errors](#errors)
- [Testing](#testing)
- [Differences from PHP](#differences-from-php)
- [Not yet ported (planned for 0.2)](#not-yet-ported-planned-for-02)
- [License](#license)

## Installation

Add the crate to your application:

```shell
cargo add laravel-ai
```

Register the service provider in `src/app.rs`:

```rust
use laravel_ai::AiServiceProvider;

Application::configure()
    .with_providers(|providers| {
        providers.add(AiServiceProvider);
    })
```

Then set the API key of each provider you use in `.env`:

```ini
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
GEMINI_API_KEY=
```

## Configuration

The settings are those of `config/ai.php`, with the same environment variables. `ai.default` (`openai`) is the provider agents use, and `ai.default_for_embeddings` (`openai`) the one embeddings use.

In 0.1, agents talk to **OpenAI** (the Responses API), **Anthropic** (the Messages API) and **Gemini** (the Interactions API), and embeddings come from **OpenAI** and **Gemini**. Each provider's default models are PHP's: `gpt-6.2-sol`, `claude-sonnet-5-5` and `gemini-4-hydrogen` for text, `text-embedding-3-small` and `gemini-embedding-2` for embeddings. Override them, the base URL or other options per provider:

```rust
use laravel_ai::{AiConfig, ProviderConfig};

Application::configure()
    .with_config(|config, _| {
        let ai = config.section_mut::<AiConfig>();
        ai.default = "anthropic".into();
        ai.providers.insert(
            "openai".into(),
            ProviderConfig::new("openai")
                .key(std::env::var("OPENAI_API_KEY").unwrap_or_default())
                .option("models", serde_json::json!({ "text": { "default": "gpt-6-luna" } })),
        );
    })
```

## Agents

An agent is a type with instructions, the counterpart of a PHP class implementing `Agent` with `Promptable`:

```rust
use laravel_ai::Agent;

struct SalesCoach;

impl Agent for SalesCoach {
    fn instructions(&self) -> String {
        "You are a sales coach, analyzing transcripts and providing feedback.".into()
    }
}

let response = SalesCoach.prompt("Analyze this sales transcript...").await?;

println!("{}", response.text);
```

Choose the provider, model or timeout per prompt, as PHP's named arguments:

```rust
SalesCoach.prompt("...").provider("anthropic").model("claude-haiku-5-5").timeout(120).await?;
```

Or per agent, as PHP's attributes, by overriding the trait's methods:

| Method | PHP | Default |
|---|---|---|
| `provider()` | `#[Provider]` | `ai.default` |
| `model()` | `#[Model]` | the provider's default model |
| `timeout()` | `#[Timeout]` | 60 seconds |
| `max_steps()` | `#[MaxSteps]` | 1.5 × the tools, at most 25, or 5 without tools |
| `max_tokens()` | `#[MaxTokens]` | the provider's default (64,000 for Anthropic) |
| `temperature()` | `#[Temperature]` | the provider's default |

To continue a conversation, return its messages, as `Conversational::messages()`:

```rust
use laravel_ai::messages::Message;

fn messages(&self) -> Vec<Message> {
    vec![Message::user("Hello!"), Message::assistant("Hi! How can I help?")]
}
```

The `AgentResponse` has the final `text`, the summed `usage`, the provider and model in `meta`, and every step in `steps`, with `tool_calls()` and `tool_results()`.

## Tools

A tool is a type with a description, a schema for its arguments, and a handler:

```rust
use laravel_ai::schema::{JsonSchema, Properties};
use laravel_ai::{Request, Tool};

struct RandomNumberGenerator;

impl Tool for RandomNumberGenerator {
    fn description(&self) -> String {
        "This tool may be used to generate cryptographically secure random numbers.".into()
    }

    async fn handle(&self, request: Request) -> laravel::Result<String> {
        let min = request.get("min").and_then(|min| min.as_i64()).unwrap_or(0);
        let max = request.get("max").and_then(|max| max.as_i64()).unwrap_or(100);
        Ok(rand::random_range(min..=max).to_string())
    }

    fn schema(&self, schema: &JsonSchema) -> Properties {
        vec![
            ("min".into(), schema.integer().min(0).required()),
            ("max".into(), schema.integer().required()),
        ]
    }
}
```

Give the agent its tools, as `HasTools::tools()`:

```rust
fn tools(&self, tools: &mut Tools) {
    tools.add(RandomNumberGenerator);
}
```

The agent calls the tools the model asks for and sends the results back until the model answers, within the step budget. A tool's name is its type's name; override `name()` to change it. A tool that fails, or one the model invents, becomes a failed result the model is told about.

## Structured output

Return a schema to get structured output, as `HasStructuredOutput::schema()`. The response indexes into the result, as PHP's `StructuredAgentResponse` is an array:

```rust
impl Agent for Scorer {
    fn instructions(&self) -> String {
        "Score the sales transcript.".into()
    }

    fn schema(&self, schema: &JsonSchema) -> Option<Properties> {
        Some(vec![
            ("feedback".into(), schema.string().required()),
            ("score".into(), schema.integer().min(1).max(10).required()),
        ])
    }
}

let response = Scorer.prompt("Analyze this sales transcript...").await?;
let score = &response["score"];
```

For Anthropic, constraints its native structured output rejects (such as `minimum` or `maxLength`) are moved into the field's description, as PHP's `AnthropicSchemaSanitizer` does.

## Anonymous agents

For a one-off prompt, use `agent()`, PHP's helper of the same name:

```rust
let response = laravel_ai::agent("You are an expert at software development.")
    .prompt("Tell me about Laravel")
    .await?;
```

## Embeddings

```rust
use laravel_ai::Embeddings;

let response = Embeddings::for_inputs(["Napa Valley has great wine.", "Laravel is a PHP framework."])
    .dimensions(1536)
    .await?;

let first: Option<&Vec<f64>> = response.first();
```

`provider("gemini")`, `model(..)` and `timeout(..)` choose the rest, as `generate()`'s arguments.

## Events

The package dispatches PHP's events:

- `PromptingAgent` and `AgentPrompted`, around a prompt;
- `InvokingTool` and `ToolInvoked`, around each tool call;
- `GeneratingEmbeddings` and `EmbeddingsGenerated`, around embeddings.

```rust
use laravel_ai::events::AgentPrompted;

#[listener]
pub async fn log_usage(event: Event<AgentPrompted>) -> laravel::Result<()> {
    tracing::info!("{} used {} tokens", event.prompt.agent, event.response.usage.total_tokens());
    Ok(())
}
```

## Errors

Failed requests become an `AiError` with PHP's messages: `Missing or invalid API key for AI provider [openai].`, `Application rate limited by AI provider [openai].`, `AI provider [openai] is overloaded.`, `AI provider [openai] has insufficient credits or quota.` and `Could not connect to AI provider [openai].` A rate limited or overloaded provider that asks to wait at most ten seconds is retried once.

## Testing

Fake an agent so prompts get your answers and nothing is sent, as `Agent::fake()`:

```rust
use laravel_ai::Agent;

#[laravel::test]
async fn transcripts_are_analyzed(app: Application) -> laravel::Result<()> {
    let fake = SalesCoach::fake(["Close the deal."]);

    app.post("/transcripts/1/analyze").await.assert_ok();

    fake.assert_prompted(|prompt| prompt.contains("transcript"));
    fake.assert_prompted_times(1);
    Ok(())
}
```

After its answers run out, a fake answers `Fake response for prompt: ...`, or fake data matching a structured agent's schema. `fake_using(|prompt| ...)` answers with a closure. The assertions are PHP's: `assert_prompted`, `assert_prompted_with`, `assert_prompted_times`, `assert_not_prompted` and `assert_never_prompted`.

Fake embeddings with `Embeddings::fake()`, which returns random unit vectors, and assert with `assert_generated`, `assert_not_generated` and `assert_nothing_generated`.

Fakes belong to the test's application, so parallel tests don't see each other's. This package's own tests fake the providers' APIs with the framework's HTTP client fake:

```shell
cargo test --all-features
```

## Differences from PHP

- **Agents are traits**, and PHP's attributes (`#[Provider]`, `#[Model]`, `#[Timeout]`...) are trait methods.
- **Tool schemas and structured output use the package's `JsonSchema` builder**, the counterpart of `illuminate/json-schema`.
- **`Embeddings::for` is `for_inputs`**, because `for` is a Rust keyword.

## Not yet ported (planned for 0.2)

- **Streaming** (`stream()`, server-sent events to the browser, broadcasting) and **queued prompts** (`queue()`).
- **Conversation memory** (`RemembersConversations` and the `agent_conversations` tables), **provider failover** between several providers, and **tool approvals**.
- **The other providers**: Azure OpenAI, Bedrock, Cohere, DeepSeek, ElevenLabs, Groq, Jina, Mistral, Ollama, OpenRouter, OpenAI-compatible APIs and the others PHP ships.
- **Attachments** (images and documents in prompts), **images**, **audio**, **transcription**, **files**, **vector stores**, **reranking**, **classification**, **embedding caching**, provider tools (web search and others), middleware and skills.

## License

Laravel AI for Laravel Rust is open-sourced software licensed under the [MIT license](LICENSE.md). Laravel AI is © Taylor Otwell.
