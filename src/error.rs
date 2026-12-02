//! Laravel AI's errors: `Laravel\Ai\Exceptions`.

/// An error from Laravel AI or a provider.
///
/// The `RateLimited`, `ProviderOverloaded`, `ProviderConnection` and `InsufficientCredits`
/// errors are failoverable: a prompt given several providers tries the next one after them.
#[derive(Debug, Clone, thiserror::Error)]
pub enum AiError {
    /// The provider answered with an error: `AiException`.
    #[error("{0}")]
    Provider(String),

    /// The provider rejected the API key: `InvalidApiKeyException`.
    #[error("Missing or invalid API key for AI provider [{provider}]. {message}")]
    InvalidApiKey {
        /// The provider's name.
        provider: String,
        /// The HTTP status and body.
        message: String,
    },

    /// The provider rate limited the application: `RateLimitedException`.
    #[error("Application rate limited by AI provider [{0}].")]
    RateLimited(String),

    /// The provider is overloaded: `ProviderOverloadedException`.
    #[error("AI provider [{0}] is overloaded.")]
    ProviderOverloaded(String),

    /// Bedrock's service is overloaded or a model isn't ready: `ProviderOverloadedException`,
    /// with the message `BedrockException` gives it.
    #[error("AI provider [{0}] is overloaded or unavailable.")]
    ProviderUnavailable(String),

    /// The provider couldn't be reached: `ProviderConnectionException`.
    #[error("Could not connect to AI provider [{0}].")]
    ProviderConnection(String),

    /// The provider's account has no credits left: `InsufficientCreditsException`.
    #[error("AI provider [{0}] has insufficient credits or quota.")]
    InsufficientCredits(String),

    /// The model called a tool the agent doesn't have: `NoSuchToolException`.
    #[error("Model tried to call unavailable tool '{0}'.")]
    NoSuchTool(String),

    /// The provider's stream reported an error: `StreamErrorException`.
    #[error("{0}")]
    Stream(String),

    /// An argument was invalid: PHP's `InvalidArgumentException`.
    #[error("{0}")]
    InvalidArgument(String),

    /// The approval decisions don't fit the pending tool calls: `ApprovalMismatchException`.
    #[error("{0}")]
    ApprovalMismatch(String),
    /// The operation isn't supported: PHP's `LogicException` and `RuntimeException`.
    #[error("{0}")]
    Unsupported(String),
}

impl AiError {
    /// Whether a prompt given several providers should try the next one after this error:
    /// `FailoverableException`.
    pub const fn is_failoverable(&self) -> bool {
        matches!(
            self,
            Self::RateLimited(_)
                | Self::ProviderOverloaded(_)
                | Self::ProviderUnavailable(_)
                | Self::ProviderConnection(_)
                | Self::InsufficientCredits(_)
        )
    }
}
