//! The service provider: `AiServiceProvider`.

use laravel::config::{Config, Env};
use laravel::foundation::ServiceProvider;

laravel::db::migrations!(fn migrations = "database/migrations");

/// Registers the [`AiConfig`](crate::AiConfig) section, read from the environment like
/// `config/ai.php`, the conversation migrations (unless
/// [`ignore_migrations`](crate::AiConfig::ignore_migrations) turns them off) and the
/// [console commands](crate::console):
///
/// ```ignore
/// use laravel_ai::AiServiceProvider;
///
/// Application::configure()
///     .with_providers(|providers| {
///         providers.add(AiServiceProvider);
///     })
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct AiServiceProvider;

impl ServiceProvider for AiServiceProvider {
    fn config(&self, config: &mut Config, env: &Env) {
        config.discover(env!("CARGO_CRATE_NAME"), env);
    }

    fn register(&self, app: &mut laravel::container::Registrar) {
        // The conversation tables, as PHP's package migration creates them, unless the
        // application creates them itself (`AiConfig::ignore_migrations`).
        if app.config().section::<crate::AiConfig>().registers_migrations {
            app.migrations().add(migrations());
        }
        // The `make:agent`, `make:tool`, `make:agent-middleware` and `agent:chat` commands.
        app.discover(env!("CARGO_CRATE_NAME"));
    }
}
