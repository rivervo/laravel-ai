//! Embeddings: `Laravel\Ai\Embeddings` and `PendingEmbeddingsGeneration`.

use std::future::{Future, IntoFuture};
use std::pin::Pin;

use serde_json::Map;

use crate::config;
use crate::data::{Meta, Usage};
use crate::events::{self, EmbeddingsGenerated, EmbeddingsPrompt, GeneratingEmbeddings};
use crate::gateway;
use crate::lab::Provider;
use crate::testing;

/// Generated embeddings: `Laravel\Ai\Responses\EmbeddingsResponse`.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingsResponse {
    /// One vector per input, in order.
    pub embeddings: Vec<Vec<f64>>,
    /// The tokens used.
    pub usage: Usage,
    /// The provider and model.
    pub meta: Meta,
}

impl EmbeddingsResponse {
    /// The first vector: `first()`.
    #[must_use]
    pub fn first(&self) -> Option<&Vec<f64>> {
        self.embeddings.first()
    }

    /// The number of vectors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.embeddings.len()
    }

    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.embeddings.is_empty()
    }
}

/// Generates embeddings for inputs: `Embeddings::for($inputs)`.
///
/// ```ignore
/// use laravel_ai::Embeddings;
///
/// let response = Embeddings::for_inputs(["Napa Valley has great wine."]).dimensions(1536).await?;
/// let vector = response.first();
/// ```
#[derive(Debug, Clone)]
#[must_use = "embeddings are generated when awaited"]
pub struct Embeddings {
    inputs: Vec<String>,
    dimensions: Option<u32>,
    timeout: u64,
    provider: Option<String>,
    model: Option<String>,
    provider_options: Map<String, serde_json::Value>,
}

impl Embeddings {
    /// Embeddings of these inputs: `Embeddings::for`.
    pub fn for_inputs<S: Into<String>>(inputs: impl IntoIterator<Item = S>) -> Self {
        Self {
            inputs: inputs.into_iter().map(Into::into).collect(),
            dimensions: None,
            timeout: 30,
            provider: None,
            model: None,
            provider_options: Map::new(),
        }
    }

    /// The vectors' dimensions: `dimensions($dimensions)`. The provider's default otherwise.
    pub fn dimensions(mut self, dimensions: u32) -> Self {
        self.dimensions = Some(dimensions);
        self
    }

    /// The timeout in seconds: `timeout($seconds)`. 30 by default.
    pub fn timeout(mut self, seconds: u64) -> Self {
        self.timeout = seconds;
        self
    }

    /// The provider, `default_for_embeddings` otherwise: `generate(provider: ...)`.
    pub fn provider(mut self, provider: impl Into<String>) -> Self {
        self.provider = Some(provider.into());
        self
    }

    /// The model, the provider's default otherwise: `generate(model: ...)`.
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Options passed to the provider as they are.
    pub fn provider_options(mut self, options: Map<String, serde_json::Value>) -> Self {
        self.provider_options = options;
        self
    }

    /// Generates the embeddings: `generate()`.
    ///
    /// # Errors
    ///
    /// Fails when the provider can't generate embeddings or the request fails.
    pub async fn generate(self) -> laravel::Result<EmbeddingsResponse> {
        let config = config::current();
        let name = self
            .provider
            .clone()
            .unwrap_or_else(|| config.default_for_embeddings.clone());
        let provider = Provider::named(&config, &name);
        let model = self
            .model
            .clone()
            .unwrap_or_else(|| provider.default_embeddings_model());
        let dimensions = self
            .dimensions
            .unwrap_or_else(|| provider.default_embeddings_dimensions());
        let prompt = EmbeddingsPrompt {
            inputs: self.inputs.clone(),
            dimensions,
            provider: provider.name().to_owned(),
            model: model.clone(),
        };
        let invocation_id = laravel::str::uuid7().to_string();

        let state = testing::state();
        if state.with(|state| state.embeddings_faked) {
            state.with(|state| state.embeddings.push(prompt.clone()));
            let embeddings = self.inputs.iter().map(|_| fake_vector(dimensions)).collect();
            return Ok(EmbeddingsResponse {
                embeddings,
                usage: Usage::default(),
                meta: Meta::new(provider.name(), &model),
            });
        }

        provider.ensure_embeddings()?;
        events::dispatch(GeneratingEmbeddings {
            invocation_id: invocation_id.clone(),
            prompt: prompt.clone(),
        })
        .await?;
        let response = gateway::generate_embeddings(
            &provider,
            &model,
            &self.inputs,
            dimensions,
            self.timeout,
            &self.provider_options,
        )
        .await?;
        events::dispatch(EmbeddingsGenerated {
            invocation_id,
            prompt,
            response: response.clone(),
        })
        .await?;
        Ok(response)
    }

    /// Fakes embeddings for the running application: `Embeddings::fake()`. Each input gets a
    /// random unit vector of the requested dimensions.
    pub fn fake() -> EmbeddingsFake {
        testing::state().with(|state| {
            state.embeddings_faked = true;
            state.embeddings.clear();
        });
        EmbeddingsFake
    }
}

impl IntoFuture for Embeddings {
    type Output = laravel::Result<EmbeddingsResponse>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.generate())
    }
}

/// `Embeddings::fakeEmbedding`: a random vector of length 1.
fn fake_vector(dimensions: u32) -> Vec<f64> {
    use rand::Rng;
    let mut rng = rand::rng();
    let vector: Vec<f64> = (0..dimensions).map(|_| rng.random_range(-1.0..1.0)).collect();
    let length = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
    if length == 0.0 {
        return vector;
    }
    vector.into_iter().map(|value| value / length).collect()
}

/// The fake [`Embeddings::fake`] returns, with PHP's assertions.
#[derive(Debug)]
pub struct EmbeddingsFake;

impl EmbeddingsFake {
    fn recorded(&self) -> Vec<EmbeddingsPrompt> {
        testing::state().with(|state| state.embeddings.clone())
    }

    /// Asserts embeddings were generated for a prompt matching `matches`: `assertGenerated`.
    ///
    /// # Panics
    ///
    /// Panics when none matched.
    #[track_caller]
    pub fn assert_generated(&self, matches: impl Fn(&EmbeddingsPrompt) -> bool) {
        assert!(
            self.recorded().iter().any(matches),
            "An expected embeddings generation was not recorded."
        );
    }

    /// Asserts no embeddings were generated for a prompt matching `matches`: `assertNotGenerated`.
    ///
    /// # Panics
    ///
    /// Panics when one matched.
    #[track_caller]
    pub fn assert_not_generated(&self, matches: impl Fn(&EmbeddingsPrompt) -> bool) {
        assert!(
            !self.recorded().iter().any(matches),
            "An unexpected embeddings generation was recorded."
        );
    }

    /// Asserts no embeddings were generated: `assertNothingGenerated`.
    ///
    /// # Panics
    ///
    /// Panics when some were.
    #[track_caller]
    pub fn assert_nothing_generated(&self) {
        assert!(
            self.recorded().is_empty(),
            "Unexpected embeddings generations were recorded."
        );
    }
}

impl Drop for EmbeddingsFake {
    fn drop(&mut self) {
        if laravel::context::Context::current().is_some() {
            testing::state().with(|state| state.embeddings_faked = false);
        }
    }
}
