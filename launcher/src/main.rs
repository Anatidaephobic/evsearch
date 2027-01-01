//! evsearch Launcher: a keyboard-first search window for what evsearch has indexed.
//!
//! The app talks to `evsearch serve` on 127.0.0.1 and starts it when it isn't running. A global
//! shortcut opens the search window; a menu bar (macOS) or tray (Windows) icon opens Settings.

// Release builds on Windows are a GUI app, so starting one opens no console window next to it.
// Debug builds (`cargo run`) keep the console for their log lines.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod activity;
mod api;
mod autostart;
mod excerpt;
mod hotkey;
mod launcher;
mod onboarding;
#[cfg(windows)]
mod pipe;
mod results;
mod server;
mod settings;
mod settings_view;
mod state;
mod text_input;
mod theme;
mod tray;
mod window;

use std::sync::Mutex;

use futures::StreamExt as _;
use futures::channel::mpsc::{UnboundedSender, unbounded};
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState, hotkey::HotKey};
use gpui::{App, Global, QuitMode};

use crate::settings::Settings;
use crate::state::AppState;
use crate::theme::Theme;

/// Things the shortcut and the menu bar or tray icon ask the app to do. They arrive on other threads,
/// so they come through a channel to the main thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Command {
    ToggleLauncher,
    /// A click on the Windows tray icon.
    #[cfg_attr(not(target_os = "windows"), allow(dead_code))]
    ShowLauncher,
    OpenSettings,
    RunWatch,
    Quit,
}

struct Hotkeys {
    manager: Option<GlobalHotKeyManager>,
    registered: Option<HotKey>,
    error: Option<String>,
}

impl Global for Hotkeys {}

struct TrayHolder(#[allow(dead_code)] Option<tray::Tray>);
impl Global for TrayHolder {}

/// The id of the shortcut that's registered now, read on the event thread.
static HOTKEY_ID: Mutex<Option<u32>> = Mutex::new(None);

/// Registers the shortcut from Settings, replacing the old one.
pub fn register_shortcut(cx: &mut App) -> anyhow::Result<()> {
    let wanted = hotkey::Shortcut::parse(&Settings::get(cx).shortcut)?.to_hotkey()?;
    let hotkeys = cx.global_mut::<Hotkeys>();
    let Some(manager) = hotkeys.manager.as_ref() else {
        anyhow::bail!(hotkeys.error.clone().unwrap_or_else(|| "global shortcuts aren't available here".into()));
    };
    if hotkeys.registered == Some(wanted) {
        return Ok(());
    }
    if let Some(old) = hotkeys.registered.take() {
        let _ = manager.unregister(old);
    }
    match manager.register(wanted) {
        Ok(()) => {
            hotkeys.registered = Some(wanted);
            hotkeys.error = None;
            *HOTKEY_ID.lock().unwrap() = Some(wanted.id());
            Ok(())
        }
        Err(err) => {
            hotkeys.error = Some(err.to_string());
            Err(err.into())
        }
    }
}

/// Why the shortcut doesn't work, if it doesn't.
pub fn shortcut_problem(cx: &App) -> Option<String> {
    cx.try_global::<Hotkeys>().and_then(|h| h.error.clone())
}

fn set_up_hotkeys(commands: UnboundedSender<Command>, cx: &mut App) {
    let manager = match GlobalHotKeyManager::new() {
        Ok(manager) => Some(manager),
        Err(err) => {
            log::warn!("global shortcuts aren't available: {err}");
            None
        }
    };
    let error = manager.is_none().then(|| "global shortcuts aren't available on this desktop".to_string());
    cx.set_global(Hotkeys { manager, registered: None, error });
    GlobalHotKeyEvent::set_event_handler(Some(move |event: GlobalHotKeyEvent| {
        if event.state == HotKeyState::Pressed && *HOTKEY_ID.lock().unwrap() == Some(event.id) {
            let _ = commands.unbounded_send(Command::ToggleLauncher);
        }
    }));
    if let Err(err) = register_shortcut(cx) {
        log::warn!("couldn't register the shortcut: {err:#}");
    }
}

fn run_watch(cx: &mut App) {
    let client = AppState::client(cx);
    let task = cx.background_executor().spawn(async move { client.start_watch(false) });
    cx.spawn(async move |cx| {
        if let Err(err) = task.await {
            log::warn!("couldn't start Watch: {err}");
        }
        cx.update(AppState::refresh);
    })
    .detach();
}

fn handle(command: Command, cx: &mut App) {
    match command {
        Command::ToggleLauncher => window::toggle_launcher(cx),
        Command::ShowLauncher => window::show_launcher(cx),
        Command::OpenSettings => window::open_settings(None, cx),
        Command::RunWatch => run_watch(cx),
        Command::Quit => {
            server::stop_ours();
            cx.quit()
        }
    }
}

fn tray_status(cx: &App) -> String {
    let state = AppState::entity(cx).read(cx);
    match &state.watch {
        Some(summary) if state.server.is_running() => results::watch_line(summary, jiff::Timestamp::now()).1,
        _ => state.server.describe(),
    }
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("evsearch_launcher=info")).init();
    let background = std::env::args().any(|a| a == "--background");

    let app = gpui_platform::application();
    app.on_reopen(|cx| window::show_launcher(cx));
    app.run(move |cx: &mut App| {
        let settings = Settings::load();
        cx.set_global(settings);
        let choice = Settings::get(cx).theme;
        Theme::sync(choice, cx);
        text_input::bind_keys(cx);
        launcher::bind_keys(cx);
        // Stay out of the Dock and the app switcher; the menu bar icon is the way back in.
        #[cfg(target_os = "macos")]
        cx.set_activation_policy(gpui::ActivationPolicy::Accessory);
        // Closing the last window keeps the app running for the shortcut.
        cx.set_quit_mode(QuitMode::Explicit);

        AppState::init(cx);

        let (commands, mut incoming) = unbounded::<Command>();
        cx.spawn(async move |cx| {
            while let Some(command) = incoming.next().await {
                cx.update(|cx| handle(command, cx));
            }
        })
        .detach();

        set_up_hotkeys(commands.clone(), cx);

        // The menu bar icon has to be made once the event loop runs.
        let tray_commands = commands.clone();
        cx.spawn(async move |cx| {
            cx.update(|cx| {
                let shortcut = hotkey::Shortcut::parse(&Settings::get(cx).shortcut).map(|s| s.display()).unwrap_or_default();
                let tray = match tray::Tray::create(tray_commands, &shortcut) {
                    Ok(tray) => Some(tray),
                    Err(err) => {
                        log::info!("no menu bar icon: {err:#}");
                        None
                    }
                };
                cx.set_global(TrayHolder(tray));
                let state = AppState::entity(cx);
                cx.observe(&state, |_, cx| {
                    let status = tray_status(cx);
                    if let Some(tray) = cx.try_global::<TrayHolder>().and_then(|t| t.0.as_ref()) {
                        tray.set_status(&status);
                    }
                })
                .detach();
            });
        })
        .detach();

        cx.observe_global::<Settings>(|cx| {
            if let Err(err) = register_shortcut(cx) {
                log::warn!("couldn't register the shortcut: {err:#}");
            }
            let shortcut = hotkey::Shortcut::parse(&Settings::get(cx).shortcut).map(|s| s.display()).unwrap_or_default();
            if let Some(tray) = cx.try_global::<TrayHolder>().and_then(|t| t.0.as_ref()) {
                tray.set_shortcut(&shortcut);
            }
        })
        .detach();

        cx.on_app_quit(|_| async { server::stop_ours() }).detach();
        // Quitting by a signal skips on_app_quit; stop the server here too. If this app dies
        // without either (a crash, kill -9), the server sees it gone and stops by itself.
        if let Err(err) = ctrlc::set_handler(|| {
            server::stop_ours();
            std::process::exit(0);
        }) {
            log::warn!("couldn't watch for quit signals: {err}");
        }

        if !background {
            window::show_launcher(cx);
        }
    });
}
