// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Resolution of the API key shared by the serving commands (`serve`, `route`).
//!
//! `--api-key` wins. Without it, `ONECAT_API_KEY` keeps the secret out of the process table:
//! the arguments of a process are readable by every user, its environment only by its owner.
//! A blank value means "no authentication", exactly as a blank `--api-key` always did. The
//! key is resolved once per command and the outcome is reported at startup; the key itself
//! is never logged.

/// Environment variable read as the API key when `--api-key` is omitted.
pub(crate) const API_KEY_ENV: &str = "ONECAT_API_KEY";

/// State of [`API_KEY_ENV`] in the process environment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum EnvApiKey {
    Absent,
    Present(String),
    /// Set to bytes that are not valid UTF-8.
    NotUtf8,
}

/// Where a non-blank API key came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ApiKeySource {
    Flag,
    Env,
}

/// Outcome of the resolution. `key` is `None` when authentication is disabled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedApiKey {
    pub(crate) key: Option<String>,
    pub(crate) source: Option<ApiKeySource>,
    /// Startup warning about a value that was supplied but cannot be used.
    pub(crate) warning: Option<String>,
}

pub(crate) fn resolve_api_key_from(flag: Option<String>, env: EnvApiKey) -> ResolvedApiKey {
    let env_usable = matches!(env, EnvApiKey::Present(ref value) if !value.trim().is_empty());
    if let Some(raw) = flag {
        if raw.trim().is_empty() {
            let mut warning =
                String::from("--api-key is blank: API key authentication is disabled");
            if env_usable {
                warning.push_str(" (ONECAT_API_KEY is ignored because --api-key takes precedence)");
            }
            return ResolvedApiKey {
                key: None,
                source: None,
                warning: Some(warning),
            };
        }
        return ResolvedApiKey {
            key: Some(raw),
            source: Some(ApiKeySource::Flag),
            warning: None,
        };
    }
    match env {
        EnvApiKey::Present(value) if !value.trim().is_empty() => ResolvedApiKey {
            key: Some(value),
            source: Some(ApiKeySource::Env),
            warning: None,
        },
        EnvApiKey::Present(_) => ResolvedApiKey {
            key: None,
            source: None,
            warning: Some(format!(
                "{API_KEY_ENV} is set but blank: API key authentication is disabled"
            )),
        },
        EnvApiKey::NotUtf8 => ResolvedApiKey {
            key: None,
            source: None,
            warning: Some(format!(
                "{API_KEY_ENV} is not valid UTF-8: API key authentication is disabled"
            )),
        },
        EnvApiKey::Absent => ResolvedApiKey {
            key: None,
            source: None,
            warning: None,
        },
    }
}

pub(crate) fn read_env_api_key() -> EnvApiKey {
    match std::env::var_os(API_KEY_ENV) {
        None => EnvApiKey::Absent,
        Some(value) => match value.into_string() {
            Ok(text) => EnvApiKey::Present(text),
            Err(_) => EnvApiKey::NotUtf8,
        },
    }
}

/// Resolves the API key for one command and reports the outcome at startup.
pub(crate) fn resolve_api_key(flag: Option<String>) -> ResolvedApiKey {
    let resolved = resolve_api_key_from(flag, read_env_api_key());
    match resolved.source {
        Some(ApiKeySource::Flag) => {
            tracing::info!("API key authentication enabled (source: --api-key)");
        }
        Some(ApiKeySource::Env) => {
            tracing::info!("API key authentication enabled (source: {API_KEY_ENV})");
        }
        None => {
            tracing::info!(
                "API key authentication disabled (no --api-key and {API_KEY_ENV} is unset)"
            );
        }
    }
    if let Some(warning) = &resolved.warning {
        tracing::warn!("{warning}");
    }
    resolved
}

#[cfg(test)]
#[path = "api_key_tests.rs"]
mod api_key_tests;
