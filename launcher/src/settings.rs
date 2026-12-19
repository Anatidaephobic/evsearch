//! The launcher's own settings, kept as JSON in the user's config folder. Watch settings live in
//! the engine and are read and saved through the server.

use std::path::PathBuf;

use anyhow::{Context as _, Result};
use gpui::{App, Global};
use serde::{Deserialize, Serialize};

use crate::api;
use crate::theme::ThemeChoice;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// The system-wide shortcut, GPUI style ("alt-cmd-space").
    pub shortcut: String,
    /// Where `evsearch serve` listens.
    pub server_url: String,
    /// Start `evsearch serve` when it isn't running.
    pub start_server: bool,
    /// The `evsearch` program to start. Empty: look in the usual places.
    pub evsearch_path: String,
    /// Open the launcher app when you log in. Off until you turn it on in Settings.
    pub open_at_login: bool,
    pub theme: ThemeChoice,
    /// personal, code or all.
    pub scope: String,
    /// How many results to ask for.
    pub result_count: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            shortcut: crate::hotkey::default_shortcut().into(),
            server_url: api::DEFAULT_BASE_URL.into(),
            start_server: true,
            evsearch_path: String::new(),
            open_at_login: false,
            theme: ThemeChoice::System,
            scope: "personal".into(),
            result_count: 40,
        }
    }
}

impl Global for Settings {}

impl Settings {
    /// `EVSEARCH_LAUNCHER_SETTINGS` overrides the file, for tests and trying things out.
    pub fn path() -> PathBuf {
        if let Some(path) = std::env::var_os("EVSEARCH_LAUNCHER_SETTINGS") {
            return PathBuf::from(path);
        }
        dirs::config_dir().unwrap_or_else(std::env::temp_dir).join("evsearch").join("launcher.json")
    }

    pub fn load() -> Self {
        let path = Self::path();
        match std::fs::read_to_string(&path) {
            Ok(text) => match serde_json::from_str::<Settings>(&text) {
                Ok(settings) => settings.cleaned(),
                Err(err) => {
                    log::warn!("couldn't read {}: {err}; using defaults", path.display());
                    Settings::default()
                }
            },
            Err(_) => Settings::default(),
        }
    }

    fn cleaned(mut self) -> Self {
        if crate::hotkey::Shortcut::parse(&self.shortcut).is_err() {
            self.shortcut = crate::hotkey::default_shortcut().into();
        }
        if !matches!(self.scope.as_str(), "personal" | "code" | "all") {
            self.scope = "personal".into();
        }
        self.result_count = self.result_count.clamp(5, 100);
        if self.server_url.trim().is_empty() {
            self.server_url = api::DEFAULT_BASE_URL.into();
        }
        self
    }

    pub fn save(&self) -> Result<()> {
        let path = Self::path();
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).with_context(|| format!("couldn't make {}", dir.display()))?;
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(self)?)?;
        std::fs::rename(&tmp, &path).with_context(|| format!("couldn't save {}", path.display()))?;
        Ok(())
    }

    pub fn get(cx: &App) -> &Settings {
        cx.global::<Settings>()
    }

    /// Changes the settings, saves them, and tells everyone who watches the global.
    pub fn update(cx: &mut App, change: impl FnOnce(&mut Settings)) {
        let mut next = cx.global::<Settings>().clone();
        change(&mut next);
        let next = next.cleaned();
        if let Err(err) = next.save() {
            log::error!("{err:#}");
        }
        cx.set_global(next);
    }
}

/// Where the app keeps its log and the server's log.
pub fn data_dir() -> PathBuf {
    dirs::data_local_dir().unwrap_or_else(std::env::temp_dir).join("evsearch").join("launcher")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fills_in_missing_and_bad_values() {
        let parsed: Settings = serde_json::from_str(r#"{"shortcut":"nonsense","scope":"everything","result_count":5000}"#).unwrap();
        let cleaned = parsed.cleaned();
        assert_eq!(cleaned.shortcut, crate::hotkey::default_shortcut());
        assert_eq!(cleaned.scope, "personal");
        assert_eq!(cleaned.result_count, 100);
        assert_eq!(cleaned.server_url, api::DEFAULT_BASE_URL);
        assert!(cleaned.start_server);
    }

    #[test]
    fn saves_and_loads() {
        let dir = std::env::temp_dir().join(format!("evsearch-launcher-test-{}", std::process::id()));
        let path = dir.join("launcher.json");
        // SAFETY: the test sets a variable only this process reads.
        unsafe { std::env::set_var("EVSEARCH_LAUNCHER_SETTINGS", &path) };
        let settings = Settings { shortcut: "ctrl-shift-space".into(), theme: ThemeChoice::Dark, ..Default::default() };
        settings.save().unwrap();
        assert_eq!(Settings::load(), settings);
        let _ = std::fs::remove_dir_all(dir);
    }
}
