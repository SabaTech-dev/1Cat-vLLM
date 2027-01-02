// Standalone test harness for resolve_api_key.
// The function below is extracted VERBATIM by tests-review/build_harness.sh from
// crates/onecat-cli/src/main.rs at branch prod/main-20261224-key (commit 1ae01cfd37).
// Rationale: `cargo test -p onecat-cli` requires the full CUDA/engine build (~28 min per
// ORIGEN.txt); this harness proves the exact shipped logic without that build.

fn resolve_api_key(arg: Option<String>) -> Option<String> {
    arg.or_else(|| std::env::var("ONECAT_API_KEY").ok())
        .filter(|s| !s.trim().is_empty())
}

use std::sync::Mutex;

static ENV_LOCK: Mutex<()> = Mutex::new(());

fn with_env(value: Option<&str>, f: impl FnOnce()) {
    let _guard = ENV_LOCK.lock().unwrap();
    match value {
        Some(v) => std::env::set_var("ONECAT_API_KEY", v),
        None => std::env::remove_var("ONECAT_API_KEY"),
    }
    f();
    std::env::remove_var("ONECAT_API_KEY");
}

#[test]
fn valid_flag_wins_over_env() {
    with_env(Some("env-key"), || {
        assert_eq!(resolve_api_key(Some("flag-key".into())), Some("flag-key".into()));
    });
}

#[test]
fn env_used_when_flag_absent() {
    with_env(Some("env-key"), || {
        assert_eq!(resolve_api_key(None), Some("env-key".into()));
    });
}

#[test]
fn both_absent_is_none() {
    with_env(None, || assert_eq!(resolve_api_key(None), None));
}

#[test]
fn empty_env_is_none() {
    with_env(Some(""), || assert_eq!(resolve_api_key(None), None));
}

#[test]
fn whitespace_only_env_is_none() {
    with_env(Some("   "), || assert_eq!(resolve_api_key(None), None));
}

#[test]
fn empty_flag_does_not_fall_back_to_env() {
    with_env(Some("env-key"), || {
        assert_eq!(resolve_api_key(Some(String::new())), None);
    });
}

#[test]
fn whitespace_flag_does_not_fall_back_to_env() {
    with_env(Some("env-key"), || {
        assert_eq!(resolve_api_key(Some("   ".into())), None);
    });
}

#[test]
fn env_value_used_verbatim_without_trim() {
    with_env(Some("  padded-key  "), || {
        assert_eq!(resolve_api_key(None), Some("  padded-key  ".into()));
    });
}

#[test]
fn valid_flag_ignores_blank_env() {
    with_env(Some(""), || {
        assert_eq!(resolve_api_key(Some("flag-key".into())), Some("flag-key".into()));
    });
}
