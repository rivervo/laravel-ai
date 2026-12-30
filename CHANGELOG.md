# Changelog

All notable changes to this package are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## Unreleased

## 0.7.0 — 2026-12-30

- Requires laravel-rust 0.7 (`laravel-rust = "0.7"`) and, with the `mcp` feature, laravel-mcp 0.7 (`laravel-mcp = "0.7"`, its release for laravel-rust 0.7). No code changes: the crate has its own provider gateway and types (`StepResponse`, `Step`, stream events), so the new fields 0.6 added to `laravel::ai`'s types don't touch it, and 0.7's file references in `laravel::ai`'s stored conversations and its `Attachment::from_url` error apply to `laravel::ai` only. Next to `laravel::ai` nothing changed since 0.6.1: `laravel::ai::tables!()` still creates `agent_conversations` and `agent_conversation_messages`, and the prelude brings in the same traits. Applications on laravel-rust 0.5 keep using 0.6.x. Applications follow the [laravel-rust upgrade guide](https://github.com/laravel/rust-framework/blob/v0.7.0/docs/upgrade.md) (sections 0.6.0 and 0.7.0).

## 0.6.1 — 2026-12-24

- `AiConfig::ignore_migrations()` (`registers_migrations`) leaves the conversation tables to the application, for example next to laravel-rust's `laravel::ai::tables!()`, which creates tables with the same default names.
- README: [Using alongside laravel::ai](README.md#using-alongside-laravelai), on the table names and calling `AiStr::decide(..)` by its trait where `laravel::ai`'s `AiText` is in scope too.
- A `framework-ai` feature turns on laravel-rust's `ai` feature, so the crate is built and tested next to `laravel::ai`.

## 0.6.0 — 2026-12-24

- Requires laravel-rust 0.5 (`laravel-rust = "0.5"`). The crate uses none of the APIs 0.5 changed, so its code doesn't change. Applications on laravel-rust 0.4 keep using 0.5.x. The `mcp` feature uses laravel-mcp 0.6 (`laravel-mcp = "0.6"`), its release for laravel-rust 0.5 (rivervo/laravel-mcp#5). Support for laravel-rust 0.5 by @tpharaoh (#7). Applications follow the [laravel-rust upgrade guide](https://github.com/laravel/rust-framework/blob/v0.5.0/docs/upgrade.md).
- laravel-rust 0.5 has its own AI SDK behind its `ai` feature. Its `laravel::ai::tables!()` migration creates `agent_conversations` and `agent_conversation_messages`, this crate's default table names, with different columns, so both migrations can't run as they are. An application that adds the built-in tables keeps this crate's under other names: rename them in a migration and set `ai.conversations.tables.*` to match. With `ai` on, `laravel::prelude` also brings in `laravel::ai`'s `AiText`, `AiSlice` and `AiEmbeddings` traits, whose `decide`, `to_audio` and `to_embeddings` share names with this crate's `AiStr` and `AiCollection`. Where both are imported, those calls are ambiguous (E0034): import one set, or call this crate's as `AiStr::decide(text, …)`.
- Storing a resumed turn's approval results works as PHP's `storeApprovalResults()`: in one transaction it locks the conversation's paused rows, picks the one whose pending calls the results answer (not just the newest paused row), leaves calls that already have a result alone, and fails with `AiError::ApprovalMismatch` when no paused row matches. The results are recorded as soon as the decided tools have run, before the provider is called again, so two overlapping resumes of one paused turn (a double-clicked Approve button, a retried request) record it once, and the second fails instead of answering the turn twice. Thanks @tpharaoh, #8.
- Dependencies: tokio 1.55 in the lockfile (#9).

## 0.5.0 — 2026-12-17

- Requires laravel-rust 0.4 (`laravel-rust = "0.4"`). The crate uses none of the APIs 0.4 changed, so its code doesn't change. Thanks @MElkmeshi (#6). Applications follow the [laravel-rust upgrade guide](https://github.com/laravel/rust-framework/blob/v0.4.0/docs/upgrade.md).
- The `mcp` feature uses laravel-mcp 0.5 (`laravel-mcp = "0.5"`), the release for laravel-rust 0.4.
- Dependencies: tokio 1.54.2, indexmap 2.15 (lockfile).

## 0.4.0 — 2026-12-09

- Requires laravel-rust 0.3 (`laravel-rust = "0.3"`; unified database API without sqlx). The conversation migrations take `laravel::db::Transaction` (was `AnyTransaction`); the table layout is unchanged. See the [laravel-rust upgrade guide](https://github.com/laravel/rust-framework/blob/v0.3.0/docs/upgrade.md) for the application side.
- The `mcp` feature requires laravel-mcp 0.4, its laravel-rust 0.3 release.

## 0.3.1 — 2026-12-04

- A conversation's messages keep the order they were saved in when two are saved in the same millisecond, such as a prompt and a quick reply: the database store gives messages version 7 UUIDs that keep increasing within a millisecond, as PHP's `Str::uuid7()` does, so ordering by `id` stays correct. The table layout is unchanged.

## 0.3.0 — 2026-12-04

- Requires laravel-rust 0.2 (`laravel-rust = "0.2"`): the provider declares its conversation migrations with `laravel::db::migrations!` at module level, as 0.2 requires. See the [laravel-rust upgrade guide](https://github.com/laravel/rust-framework/blob/v0.2.0/docs/upgrade.md) for the application side (sticky connections by default, `first_or_create` / `update_or_create` read from the writer).
- The `mcp` feature requires laravel-mcp 0.3, its laravel-rust 0.2 release.
- Dependencies: base64 0.23, md-5 0.11, sha2 0.11, rand 0.10.

## 0.2.0 — 2026-12-02

The rest of Laravel AI v1.4.3.

### Added

- Every provider: Azure OpenAI, Amazon Bedrock, Cohere, DeepSeek, ElevenLabs, Groq, Jina, Mistral, Ollama, OpenRouter, OpenAI-compatible APIs, TypeSafe, Voyage AI and xAI.
- Streaming with PHP's events, server-sent events, the Vercel AI SDK data stream protocol and the Agent User Interaction (AG-UI) protocol.
- Conversation memory (`RemembersConversations`, `ConversationStore`, `DatabaseConversationStore`, pagination and ownership checks), tool approvals with `Decisions`, provider failover, queued prompts and broadcasting.
- `ToolChoice`, continuation between OpenAI steps, step middleware, `#[RepairToolCalls]`, `#[CacheInstructions]` and `#[CacheToolDefinitions]`, and the step, tool, approval and failure events.
- Provider tools (web search, web fetch, code execution, file search, tool search), `AgentTool`, `SimilaritySearch`, file storage tools, skills, and MCP tools (`McpServerTool`, `McpTool`) behind the `mcp` feature.
- Images, speech, transcription, provider files, vector stores, reranking and classification, each with fakes; embedding caching, multimodal inputs and failover.
- Attachments in prompts, `AgentInput`, `with_messages`, `with_tools`, structured anonymous agents, the Vercel and AG-UI chat readers, `SummarizeAgent` and the `AiStr` and `AiCollection` helpers.
- The `make:agent`, `make:tool`, `make:agent-middleware` and `agent:chat` commands.

### Changed

- Tool calls resolve as in PHP: a call to a tool the agent doesn't have ends the run, a call on the last step isn't run, and a failing tool tells the model `The tool call failed: ...`.
- The failoverable `AiError` variants hold the full message, so a provider's own text is kept; `AiError::rate_limited(provider)` and the others build PHP's default messages.
- A provider that doesn't support a provider tool leaves it out instead of failing.
- Embeddings with a model and no dimensions fail unless the provider picks the dimensions.

## 0.1.0 — 2026-12-02

First release, porting the core of Laravel AI v1.4.3.
