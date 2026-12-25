// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Unit tests of the API key resolution. They only exercise the pure resolver, so they never
//! touch the process environment and cannot interfere with each other or with other tests.

use super::{ApiKeySource, EnvApiKey, ResolvedApiKey, resolve_api_key_from};

const BLANK_ENV: &str = "ONECAT_API_KEY is set but blank: API key authentication is disabled";

fn resolved(
    key: Option<&str>,
    source: Option<ApiKeySource>,
    warning: Option<&str>,
) -> ResolvedApiKey {
    ResolvedApiKey {
        key: key.map(str::to_owned),
        source,
        warning: warning.map(str::to_owned),
    }
}

#[test]
fn flag_wins_over_the_environment() {
    assert_eq!(
        resolve_api_key_from(
            Some("from-flag".into()),
            EnvApiKey::Present("from-env".into())
        ),
        resolved(Some("from-flag"), Some(ApiKeySource::Flag), None),
    );
}

#[test]
fn environment_is_used_when_the_flag_is_omitted() {
    // The value is passed through untouched, exactly as before this module existed.
    assert_eq!(
        resolve_api_key_from(None, EnvApiKey::Present("  from-env ".into())),
        resolved(Some("  from-env "), Some(ApiKeySource::Env), None),
    );
}

#[test]
fn blank_flag_with_a_valid_environment_disables_authentication() {
    // Same result as before the environment fallback existed: an explicit blank flag means
    // "no authentication" and does not fall back to the environment.
    let outcome = resolve_api_key_from(Some("  ".into()), EnvApiKey::Present("from-env".into()));
    assert_eq!(outcome.key, None);
    assert_eq!(outcome.source, None);
    let warning = outcome.warning.expect("a blank flag must be reported");
    assert!(warning.starts_with("--api-key is blank"), "{warning}");
    assert!(warning.contains("ONECAT_API_KEY is ignored"), "{warning}");
}

#[test]
fn blank_flag_without_the_environment_disables_authentication() {
    let outcome = resolve_api_key_from(Some(String::new()), EnvApiKey::Absent);
    assert_eq!(outcome.key, None);
    let warning = outcome.warning.expect("a blank flag must be reported");
    assert!(warning.starts_with("--api-key is blank"), "{warning}");
    assert!(!warning.contains("ignored"), "{warning}");
}

#[test]
fn blank_environment_disables_authentication_and_warns() {
    for blank in ["", " ", "\t\n"] {
        assert_eq!(
            resolve_api_key_from(None, EnvApiKey::Present(blank.into())),
            resolved(None, None, Some(BLANK_ENV)),
            "blank value {blank:?}"
        );
    }
}

#[test]
fn absent_environment_disables_authentication_without_warning() {
    assert_eq!(
        resolve_api_key_from(None, EnvApiKey::Absent),
        resolved(None, None, None)
    );
}

#[test]
fn non_utf8_environment_disables_authentication_and_warns() {
    let outcome = resolve_api_key_from(None, EnvApiKey::NotUtf8);
    assert_eq!(outcome.key, None);
    let warning = outcome.warning.expect("a non-UTF-8 value must be reported");
    assert!(warning.contains("not valid UTF-8"), "{warning}");
}

#[test]
fn a_valid_environment_enables_authentication() {
    let outcome = resolve_api_key_from(None, EnvApiKey::Present("from-env".into()));
    assert_eq!(outcome.key.as_deref(), Some("from-env"));
    assert_eq!(outcome.source, Some(ApiKeySource::Env));
}
