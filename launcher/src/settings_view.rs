//! The settings window (mockup D): Get started, General, Watch & folders, Engine, About.

use std::path::PathBuf;
use std::time::Duration;

use gpui::{
    AnyElement, App, AppContext as _, Context, Entity, ExternalPaths, FocusHandle, Focusable, FontWeight,
    InteractiveElement, IntoElement, KeyDownEvent, ParentElement, PathPromptOptions, Render, SharedString,
    StatefulInteractiveElement, Styled, Subscription, Task, Window, div, prelude::FluentBuilder as _, px,
};

use crate::api::{
    ApiError, Background, FolderCount, Health, Job, LeftOut, ModelSetup, RerankFit, RerankSetup, Runtime, WatchConfig,
    WatchStatus,
};
use crate::hotkey::Shortcut;
use crate::results;
use crate::settings::Settings;
use crate::state::AppState;
use crate::text_input::{self, TextInput};
use crate::theme::{Theme, ThemeChoice};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Page {
    /// First-run setup: folders, background updates, the first index.
    Setup,
    General,
    Watch,
    Engine,
    About,
}

impl Page {
    const ALL: [Page; 5] = [Page::Setup, Page::General, Page::Watch, Page::Engine, Page::About];

    fn label(self) -> &'static str {
        match self {
            Page::Setup => "Get started",
            Page::General => "General",
            Page::Watch => "Folders",
            Page::Engine => "Advanced",
            Page::About => "About",
        }
    }
}

enum Load<T> {
    Loading,
    Ready(T),
    Failed(String),
}

pub struct SettingsView {
    page: Page,
    focus: FocusHandle,
    recording_shortcut: bool,
    shortcut_error: Option<String>,
    login_error: Option<String>,
    status: Load<WatchStatus>,
    watch_message: Option<String>,
    health: Option<Health>,
    engine_message: Option<String>,
    background: Option<Background>,
    background_message: Option<String>,
    rerank: Option<RerankSetup>,
    rerank_message: Option<String>,
    runtime: Option<Runtime>,
    runtime_message: Option<String>,
    model: Option<ModelSetup>,
    model_url: Entity<TextInput>,
    model_name: Entity<TextInput>,
    model_key: Entity<TextInput>,
    model_message: Option<String>,
    /// The server's warning that text would leave this computer, waiting for a yes.
    model_consent: Option<String>,
    model_busy: bool,
    /// A speed check started from this window is going; restart the server after it if needed.
    runtime_started: bool,
    /// This window restarted the server to load what the check picked.
    restarting: bool,
    _poll: Option<Task<()>>,
    _subscriptions: Vec<Subscription>,
}

impl SettingsView {
    pub fn new(page: Page, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let field = |placeholder: &'static str, cx: &mut Context<Self>| cx.new(|cx| TextInput::new(placeholder, cx).with_text_size(px(13.)));
        let model_url = field("http://localhost:11434", cx);
        let model_name = field("nomic-embed-text", cx);
        let model_key = cx.new(|cx| TextInput::new("Only for cloud services", cx).with_text_size(px(13.)).masked());
        let mut subscriptions = vec![
            cx.observe(&AppState::entity(cx), |_, _, cx| cx.notify()),
            cx.observe_global::<Settings>(|_, cx| cx.notify()),
            cx.observe_window_appearance(window, |_, _, cx| {
                let choice = Settings::get(cx).theme;
                if Theme::sync(choice, cx) {
                    cx.notify();
                }
            }),
            cx.on_release(|_, cx| crate::window::settings_closed(cx)),
        ];
        // A yes to sending text is for the address, model and key that were on screen.
        for input in [&model_url, &model_name, &model_key] {
            subscriptions.push(cx.subscribe(input, |this, _, _: &text_input::Changed, cx| {
                this.model_consent = None;
                cx.notify();
            }));
        }
        let mut this = Self {
            page,
            focus: cx.focus_handle(),
            recording_shortcut: false,
            shortcut_error: None,
            login_error: None,
            status: Load::Loading,
            watch_message: None,
            health: None,
            engine_message: None,
            background: None,
            background_message: None,
            rerank: None,
            rerank_message: None,
            runtime: None,
            runtime_message: None,
            model: None,
            model_url,
            model_name,
            model_key,
            model_message: None,
            model_consent: None,
            model_busy: false,
            runtime_started: false,
            restarting: false,
            _poll: None,
            _subscriptions: subscriptions,
        };
        this.reload(cx);
        this._poll = Some(cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(Duration::from_secs(5)).await;
                let keep = this.update(cx, |this, cx| {
                    let running = matches!(&this.status, Load::Ready(s) if s.running);
                    // The reranker's row changes by itself while it's set up, or waits for the card.
                    let rerank_moving = this.rerank.as_ref().is_some_and(|r| {
                        let waiting = |f: &RerankFit| matches!(f.verdict.as_str(), "short" | "checking");
                        r.downloading || r.timing || r.fit.as_ref().is_some_and(waiting)
                    });
                    if this.page != Page::General || running || rerank_moving {
                        this.reload(cx);
                    }
                });
                if keep.is_err() {
                    break;
                }
            }
        }));
        window.focus(&this.focus, cx);
        this
    }

    pub fn show_page(&mut self, page: Page, cx: &mut Context<Self>) {
        self.page = page;
        self.reload(cx);
        cx.notify();
    }

    fn reload(&mut self, cx: &mut Context<Self>) {
        let client = AppState::client(cx);
        // Asked for only where it's shown: the server loads PyTorch to answer.
        if self.page == Page::General {
            self.reload_rerank(cx);
        }
        if self.page == Page::Engine {
            self.reload_model(cx);
        }
        let work = cx
            .background_executor()
            .spawn(async move { (client.watch_status(), client.health(), client.background(), client.runtime()) });
        cx.spawn(async move |this, cx| {
            let (status, health, background, runtime) = work.await;
            let _ = this.update(cx, |this, cx| {
                this.status = match status {
                    Ok(status) => Load::Ready(status),
                    Err(err) => Load::Failed(err.to_string()),
                };
                this.health = health.ok();
                if let Ok(background) = background {
                    this.background = Some(background);
                }
                if let Ok(runtime) = runtime {
                    this.runtime_finished(&runtime, cx);
                    if this.restarting && !runtime.restart_needed {
                        this.restarting = false;
                        this.runtime_message = None;
                    }
                    this.runtime = Some(runtime);
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn reload_model(&mut self, cx: &mut Context<Self>) {
        let client = AppState::client(cx);
        let work = cx.background_executor().spawn(async move { client.model_setup() });
        cx.spawn(async move |this, cx| {
            let result = work.await;
            let _ = this.update(cx, |this, cx| {
                if let Ok(model) = result {
                    this.model = Some(model);
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn connect_model(&mut self, cx: &mut Context<Self>) {
        let url = self.model_url.read(cx).text().trim().to_string();
        let name = self.model_name.read(cx).text().trim().to_string();
        let key = self.model_key.read(cx).text().trim().to_string();
        if url.is_empty() || name.is_empty() {
            self.model_message = Some("Fill in the server address and the model name.".into());
            cx.notify();
            return;
        }
        let allow_remote = self.model_consent.is_some();
        let client = AppState::client(cx);
        let work = cx.background_executor().spawn(async move { client.set_model(&url, &name, &key, allow_remote) });
        self.model_busy = true;
        self.model_message = None;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let result = work.await;
            let _ = this.update(cx, |this, cx| {
                this.model_busy = false;
                match result {
                    Ok(model) => {
                        this.model_key.update(cx, |input, cx| input.set_text("", cx));
                        this.model_consent = None;
                        this.model_message = model.warning.clone();
                        this.model = Some(model);
                        this.reload(cx);
                    }
                    Err(ApiError::Status { status: 428, detail }) => this.model_consent = Some(detail),
                    Err(err) => this.model_message = Some(format!("Couldn't use that model: {err}")),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn reset_model(&mut self, cx: &mut Context<Self>) {
        let client = AppState::client(cx);
        let work = cx.background_executor().spawn(async move { client.reset_model() });
        self.model_busy = true;
        self.model_message = None;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let result = work.await;
            let _ = this.update(cx, |this, cx| {
                this.model_busy = false;
                match result {
                    Ok(model) => {
                        this.model_message = model.warning.clone();
                        this.model = Some(model);
                        this.reload(cx);
                    }
                    Err(err) => this.model_message = Some(format!("Couldn't switch back: {err}")),
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Picking your own model, on the Advanced page. Hidden until the server has answered,
    /// which an older one never does.
    fn model_section(&self, theme: &Theme, cx: &mut Context<Self>) -> Option<gpui::Div> {
        let model = self.model.as_ref()?;
        let text = |line: String, color| div().text_color(color).child(line);
        let field = |label: &str, input: &Entity<TextInput>| {
            div().flex().items_center().gap(px(12.)).child(div().w(px(110.)).flex_none().child(label.to_string())).child(
                div()
                    .flex()
                    .flex_1()
                    .min_w_0()
                    .px(px(8.))
                    .py(px(4.))
                    .rounded(px(6.))
                    .border_1()
                    .border_color(theme.border)
                    .bg(theme.panel)
                    .child(input.clone()),
            )
        };
        let mut section = section_with_tip(
            "Your own model",
            "Use a model from Ollama, LM Studio or a cloud service for your text. It gets its own \
             search index, so build that after switching. Pictures, sound and video aren't indexed \
             with it, and there are no code or audio tags.",
            theme,
        );
        // Damaged settings come with a warning; going back to the built-in model clears them.
        if !model.own && model.warning.is_some() && self.model_message.is_none() {
            section = section.child(text(model.warning.clone().unwrap_or_default(), theme.red)).child(div().flex().child(
                button("model-clear", "Use the built-in model", false, theme)
                    .on_click(cx.listener(|this, _, _, cx| this.reset_model(cx))),
            ));
        }
        if model.own {
            let name = model.model.clone().unwrap_or_default();
            let host = model.host.clone().unwrap_or_default();
            let key = if model.has_key { " Its key is in your computer's password store." } else { "" };
            section = section
                .child(text(format!("Using {name} at {host}.{key}"), theme.text))
                .child(text(
                    if model.local {
                        "Your text stays on this computer.".into()
                    } else {
                        format!("The text of your files and your searches is sent to {host}.")
                    },
                    theme.muted,
                ))
                .child(div().flex().pt(px(4.)).child(
                    button("model-reset", "Use the built-in model", false, theme)
                        .on_click(cx.listener(|this, _, _, cx| this.reset_model(cx))),
                ));
        }
        section = section
            .child(field("Server address", &self.model_url))
            .child(field("Model name", &self.model_name))
            .child(field("API key", &self.model_key));
        if let Some(warning) = self.model_consent.clone() {
            section = section.child(text(warning, theme.red));
        }
        let label = match (self.model_busy, self.model_consent.is_some()) {
            (true, _) => "Trying the server…",
            (false, true) => "Send my text there and use it",
            (false, false) => "Use this model",
        };
        section = section.child(div().flex().child(button("model-use", label, true, theme).on_click(cx.listener(
            |this, _, _, cx| {
                if !this.model_busy {
                    this.connect_model(cx);
                }
            },
        ))));
        Some(section.when_some(self.model_message.clone(), |d, m| d.child(text(m, theme.red))))
    }

    fn reload_rerank(&mut self, cx: &mut Context<Self>) {
        let client = AppState::client(cx);
        let work = cx.background_executor().spawn(async move { client.rerank_setup(None) });
        cx.spawn(async move |this, cx| {
            let result = work.await;
            let _ = this.update(cx, |this, cx| {
                if let Ok(rerank) = result {
                    this.rerank = Some(rerank);
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn set_rerank(&mut self, enabled: bool, cx: &mut Context<Self>) {
        let client = AppState::client(cx);
        let work = cx.background_executor().spawn(async move { client.set_rerank(enabled) });
        self.rerank_message = None;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let result = work.await;
            let _ = this.update(cx, |this, cx| {
                match result {
                    Ok(rerank) => this.rerank = Some(rerank),
                    Err(err) => this.rerank_message = Some(format!("Couldn't change the result order: {err}")),
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// The "Better result order" row, once the server has said whether this computer can do it.
    /// Macs can't yet, so they don't get the row.
    fn rerank_rows(&self, theme: &Theme, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let Some(rerank) = self.rerank.as_ref().filter(|_| !cfg!(target_os = "macos")) else {
            return Vec::new();
        };
        let label = "Better result order";
        let note = |text: String, color| div().text_color(color).text_size(px(12.)).child(text).into_any_element();
        let fit = rerank.fit.as_ref().map(|fit| fit_words(fit, theme).text_size(px(12.)).into_any_element());
        if !rerank.supported {
            let why = rerank.reason.clone().unwrap_or_default();
            let control = div().text_color(theme.faint).text_size(px(12.)).child("Not on this computer");
            let row = setting_row(label, Some(&why), control, theme).into_any_element();
            return [Some(row), fit].into_iter().flatten().collect();
        }
        // Saved as on but with no model (a download that failed) shows as off, so a click retries.
        let on = rerank.enabled && (rerank.downloaded || rerank.downloading);
        let size = rerank.download_gb.filter(|_| !rerank.downloaded);
        let download = size.map(|gb| format!(" Turning it on the first time downloads a model of about {gb:.1} GB."));
        let hint = format!(
            "Reads the best text results again on your graphics card and puts the closest first.{}",
            download.unwrap_or_default()
        );
        let control = toggle("rerank", on, theme).on_click(cx.listener(move |this, _, _, cx| this.set_rerank(!on, cx)));
        let mut rows = vec![setting_row(label, Some(&hint), control, theme).into_any_element()];
        rows.extend(fit);
        if rerank.downloading {
            rows.push(note("Downloading the model…".into(), theme.accent));
        } else if rerank.timing {
            rows.push(note("Timing it on your computer…".into(), theme.accent));
        }
        if let Some(error) = self.rerank_message.clone().or_else(|| rerank.error.clone()) {
            rows.push(note(error, theme.red));
        }
        rows
    }

    // Watch settings --------------------------------------------------------------------------

    fn config(&self) -> Option<WatchConfig> {
        match &self.status {
            Load::Ready(status) => Some(status.config.clone()),
            _ => None,
        }
    }

    fn save_config(&mut self, change: impl FnOnce(&mut WatchConfig), cx: &mut Context<Self>) {
        let Some(mut config) = self.config() else { return };
        change(&mut config);
        let client = AppState::client(cx);
        let work = cx.background_executor().spawn(async move { client.save_watch_config(&config) });
        cx.spawn(async move |this, cx| {
            let result = work.await;
            let _ = this.update(cx, |this, cx| {
                match result {
                    Ok(_) => this.watch_message = Some("Saved. The next update uses this.".into()),
                    Err(err) => this.watch_message = Some(format!("Couldn't save: {err}")),
                }
                this.reload(cx);
            });
        })
        .detach();
    }

    /// Saves the folders shown now without a message, e.g. the default ones on first run.
    fn save_config_quietly(&mut self, cx: &mut Context<Self>) {
        let Some(config) = self.config() else { return };
        let client = AppState::client(cx);
        cx.background_executor().spawn(async move { client.save_watch_config(&config) }).detach();
    }

    fn add_folders(&mut self, paths: Vec<PathBuf>, cx: &mut Context<Self>) {
        let folders: Vec<String> = paths.into_iter().filter(|p| p.is_dir()).map(|p| p.to_string_lossy().into_owned()).collect();
        if folders.is_empty() {
            self.watch_message = Some("Only folders can be added.".into());
            cx.notify();
            return;
        }
        self.save_config(
            move |config| {
                for folder in folders {
                    if !config.folders.contains(&folder) {
                        config.folders.push(folder);
                    }
                }
            },
            cx,
        );
    }

    fn pick_folders(&mut self, purpose: FolderPurpose, window: &mut Window, cx: &mut Context<Self>) {
        let paths = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: purpose == FolderPurpose::Watch,
            prompt: Some(
                match purpose {
                    FolderPurpose::Watch => "Add",
                    FolderPurpose::Include => "Always search",
                    FolderPurpose::Exclude => "Never search",
                }
                .into(),
            ),
        });
        cx.spawn_in(window, async move |this, cx| {
            if let Ok(Ok(Some(paths))) = paths.await {
                let _ = this.update(cx, |this, cx| match purpose {
                    FolderPurpose::Watch => this.add_folders(paths, cx),
                    FolderPurpose::Include | FolderPurpose::Exclude => {
                        let picked: Vec<String> = paths.into_iter().map(|p| p.to_string_lossy().into_owned()).collect();
                        this.save_config(
                            move |config| {
                                let list = if purpose == FolderPurpose::Include { &mut config.allow } else { &mut config.deny };
                                for path in picked {
                                    if !list.contains(&path) {
                                        list.push(path);
                                    }
                                }
                            },
                            cx,
                        )
                    }
                });
            }
        })
        .detach();
    }

    fn start_run(&mut self, dry_run: bool, cx: &mut Context<Self>) {
        let client = AppState::client(cx);
        let work = cx.background_executor().spawn(async move { client.start_watch(dry_run) });
        self.watch_message = Some(if dry_run { "Checking…".into() } else { "Starting the update…".into() });
        cx.notify();
        cx.spawn(async move |this, cx| {
            let result = work.await;
            let _ = this.update(cx, |this, cx| {
                this.watch_message = match result {
                    Ok(_) => None,
                    Err(ApiError::Status { status: 409, .. }) => Some("An update is already running.".into()),
                    Err(err) => Some(format!("Couldn't start the update: {err}")),
                };
                this.reload(cx);
                AppState::refresh(cx);
            });
        })
        .detach();
    }

    fn cancel_run(&mut self, cx: &mut Context<Self>) {
        let client = AppState::client(cx);
        let work = cx.background_executor().spawn(async move { client.cancel_watch() });
        cx.spawn(async move |this, cx| {
            let result = work.await;
            let _ = this.update(cx, |this, cx| {
                if let Err(err) = result {
                    this.watch_message = Some(format!("Couldn't stop the update: {err}"));
                }
                this.reload(cx);
            });
        })
        .detach();
    }

    // General ---------------------------------------------------------------------------------

    fn on_key_down(&mut self, event: &KeyDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        if !self.recording_shortcut {
            return;
        }
        cx.stop_propagation();
        let keystroke = &event.keystroke;
        if keystroke.key == "escape" && !keystroke.modifiers.modified() {
            self.recording_shortcut = false;
            cx.notify();
            return;
        }
        if matches!(keystroke.key.as_str(), "shift" | "control" | "alt" | "platform" | "function" | "") {
            return;
        }
        match Shortcut::from_keystroke(keystroke) {
            Ok(shortcut) => {
                let previous = Settings::get(cx).shortcut.clone();
                Settings::update(cx, |s| s.shortcut = shortcut.to_storage());
                match crate::register_shortcut(cx) {
                    Ok(()) => self.shortcut_error = None,
                    Err(err) => {
                        self.shortcut_error = Some(format!("{} is taken or not allowed ({err}). Try another.", shortcut.display()));
                        Settings::update(cx, |s| s.shortcut = previous);
                        let _ = crate::register_shortcut(cx);
                    }
                }
                self.recording_shortcut = false;
            }
            Err(err) => self.shortcut_error = Some(err.to_string()),
        }
        cx.notify();
    }

    fn set_open_at_login(&mut self, enabled: bool, cx: &mut Context<Self>) {
        match crate::autostart::set(enabled) {
            Ok(()) => {
                self.login_error = None;
                Settings::update(cx, |s| s.open_at_login = enabled);
            }
            Err(err) => self.login_error = Some(format!("{err:#}")),
        }
        cx.notify();
    }

    fn set_background(&mut self, enabled: bool, cx: &mut Context<Self>) {
        let client = AppState::client(cx);
        let work = cx.background_executor().spawn(async move { client.set_background(enabled) });
        self.background_message = Some(if enabled { "Turning on…".into() } else { "Turning off…".into() });
        cx.notify();
        cx.spawn(async move |this, cx| {
            let result = work.await;
            let _ = this.update(cx, |this, cx| {
                match result {
                    Ok(background) => {
                        this.background_message = None;
                        this.background = Some(background);
                    }
                    Err(err) => this.background_message = Some(format!("Couldn't change background updates: {err}")),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn start_runtime_check(&mut self, cx: &mut Context<Self>) {
        let client = AppState::client(cx);
        let work = cx.background_executor().spawn(async move { client.start_runtime_check() });
        self.runtime_message = None;
        self.runtime_started = true;
        if let Some(runtime) = self.runtime.as_mut() {
            runtime.running = true;
            runtime.error = None;
        }
        cx.notify();
        cx.spawn(async move |this, cx| {
            let result = work.await;
            let _ = this.update(cx, |this, cx| {
                match result {
                    Ok(runtime) => this.runtime = Some(runtime),
                    Err(err) => {
                        this.runtime_started = false;
                        this.runtime_message = Some(format!("Couldn't start the check: {err}"));
                        if let Some(runtime) = this.runtime.as_mut() {
                            runtime.running = false;
                        }
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// After a check started here ends: if it picked a runtime the server can only load at
    /// start (PyTorch in place of llama.cpp, or back), restart the server this app runs.
    fn runtime_finished(&mut self, runtime: &Runtime, cx: &mut Context<Self>) {
        if !self.runtime_started || runtime.running {
            return;
        }
        self.runtime_started = false;
        if runtime.restart_needed && crate::server::is_ours() {
            self.runtime_message = Some("Restarting search to use it…".into());
            self.restarting = true;
            crate::server::stop_ours();
            AppState::refresh(cx);
        }
    }

    fn unload_model(&mut self, cx: &mut Context<Self>) {
        let client = AppState::client(cx);
        let work = cx.background_executor().spawn(async move { client.unload() });
        cx.spawn(async move |this, cx| {
            let result = work.await;
            let _ = this.update(cx, |this, cx| {
                this.engine_message = Some(match result {
                    Ok(_) => "Memory freed. The next search takes a few seconds longer.".into(),
                    Err(err) => format!("Couldn't unload: {err}"),
                });
                this.reload(cx);
            });
        })
        .detach();
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FolderPurpose {
    Watch,
    Include,
    Exclude,
}

impl Focusable for SettingsView {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl Render for SettingsView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = Theme::get(cx).clone();
        let page: AnyElement = match self.page {
            Page::Setup => self.render_setup(&theme, cx).into_any_element(),
            Page::General => self.render_general(&theme, cx).into_any_element(),
            Page::Watch => self.render_watch(&theme, cx).into_any_element(),
            Page::Engine => self.render_engine(&theme, cx).into_any_element(),
            Page::About => self.render_about(&theme).into_any_element(),
        };
        div()
            .id("settings")
            .track_focus(&self.focus)
            .key_context("Settings")
            .on_key_down(cx.listener(Self::on_key_down))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| this.add_folders(paths.paths().to_vec(), cx)))
            .drag_over::<ExternalPaths>(move |style, _, _, _| style)
            .size_full()
            .flex()
            .bg(theme.bg)
            .text_color(theme.text)
            .text_size(px(13.))
            .child(
                div()
                    .w(px(200.))
                    .flex_none()
                    .h_full()
                    .bg(theme.panel)
                    .border_r_1()
                    .border_color(theme.border_soft)
                    .pt(px(if cfg!(target_os = "macos") { 20. } else { 12. }))
                    .px(px(8.))
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .children(Page::ALL.into_iter().map(|page| {
                        let active = page == self.page;
                        div()
                            .id(SharedString::from(format!("nav-{}", page.label())))
                            .px(px(10.))
                            .py(px(6.))
                            .rounded(px(6.))
                            .cursor_pointer()
                            .when(active, |d| d.bg(theme.selected).text_color(theme.text))
                            .when(!active, |d| d.text_color(theme.muted).hover(|s| s.bg(theme.surface)))
                            .child(page.label())
                            .on_click(cx.listener(move |this, _, _, cx| this.show_page(page, cx)))
                    })),
            )
            .child(div().id("page").flex_1().min_w_0().h_full().overflow_y_scroll().px(px(28.)).py(px(22.)).child(page))
    }
}

// Pieces ------------------------------------------------------------------------------------------

fn heading(title: &str, theme: &Theme) -> impl IntoElement {
    div().text_size(px(18.)).font_weight(FontWeight::SEMIBOLD).text_color(theme.text).child(title.to_string())
}

fn section(title: &str, theme: &Theme) -> gpui::Div {
    div()
        .flex()
        .flex_col()
        .gap(px(8.))
        .pt(px(18.))
        .child(div().text_size(px(12.)).font_weight(FontWeight::SEMIBOLD).text_color(theme.faint).child(title.to_uppercase()))
}

/// Whether the reranker is worth it here: the verdict, then what it goes by.
pub(crate) fn fit_words(fit: &RerankFit, theme: &Theme) -> gpui::Div {
    let color = match fit.verdict.as_str() {
        "recommended" => theme.green,
        "slow" | "too_slow" | "short" => theme.yellow,
        "no" => theme.red,
        _ => theme.muted,
    };
    div()
        .flex()
        .flex_col()
        .gap(px(2.))
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(7.))
                .child(div().size(px(8.)).flex_none().rounded(px(2.)).bg(color))
                .child(div().text_color(color).font_weight(FontWeight::SEMIBOLD).child(fit.title.clone())),
        )
        .when(!fit.detail.is_empty(), |d| d.child(div().text_color(theme.muted).child(fit.detail.clone())))
}

fn setting_row(label: &str, hint: Option<&str>, control: impl IntoElement, theme: &Theme) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .gap(px(16.))
        .py(px(6.))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .items_center()
                .gap(px(6.))
                .child(label.to_string())
                .when_some(hint, |d, hint| d.child(tip(label, hint, theme))),
        )
        .child(div().flex_none().child(control))
}

/// A section heading with its explanation behind a "?".
fn section_with_tip(title: &str, explanation: &str, theme: &Theme) -> gpui::Div {
    div().flex().flex_col().gap(px(8.)).pt(px(18.)).child(
        div()
            .flex()
            .items_center()
            .gap(px(6.))
            .child(div().text_size(px(12.)).font_weight(FontWeight::SEMIBOLD).text_color(theme.faint).child(title.to_uppercase()))
            .child(tip(title, explanation, theme)),
    )
}

/// A small "?" that shows `text` when the pointer rests on it.
fn tip(key: &str, text: &str, theme: &Theme) -> impl IntoElement {
    let text: SharedString = text.to_string().into();
    let colors = theme.clone();
    div()
        .id(SharedString::from(format!("tip-{key}")))
        .flex_none()
        .size(px(16.))
        .rounded_full()
        .border_1()
        .border_color(theme.border)
        .flex()
        .items_center()
        .justify_center()
        .text_size(px(10.5))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(theme.faint)
        .hover(|s| s.text_color(theme.text).border_color(theme.muted))
        .child("?")
        .tooltip(move |_, cx| cx.new(|_| Tip { text: text.clone(), theme: colors.clone() }).into())
}

struct Tip {
    text: SharedString,
    theme: Theme,
}

impl Render for Tip {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        let theme = &self.theme;
        div()
            .pl(px(8.))
            .pt(px(8.))
            .child(
                div()
                    .max_w(px(280.))
                    .px(px(10.))
                    .py(px(7.))
                    .rounded(px(6.))
                    .border_1()
                    .border_color(theme.border)
                    .bg(theme.panel)
                    .shadow_md()
                    .text_size(px(12.))
                    .line_height(px(17.))
                    .text_color(theme.text)
                    .child(self.text.clone()),
            )
    }
}

pub(crate) fn button(id: impl Into<SharedString>, label: impl Into<SharedString>, primary: bool, theme: &Theme) -> gpui::Stateful<gpui::Div> {
    let label: SharedString = label.into();
    div()
        .id(id.into())
        .px(px(11.))
        .py(px(5.))
        .rounded(px(6.))
        .cursor_pointer()
        .text_size(px(12.5))
        .when(primary, |b| b.bg(theme.accent).text_color(if theme.dark { theme.bg } else { gpui::white() }))
        .when(!primary, |b| b.border_1().border_color(theme.border).bg(theme.panel).hover(|s| s.bg(theme.surface)))
        .child(label)
}

pub(crate) fn toggle(id: impl Into<SharedString>, on: bool, theme: &Theme) -> gpui::Stateful<gpui::Div> {
    div()
        .id(id.into())
        .w(px(36.))
        .h(px(20.))
        .rounded(px(10.))
        .p(px(2.))
        .cursor_pointer()
        .flex()
        .when(on, |t| t.bg(theme.accent).justify_end())
        .when(!on, |t| t.bg(theme.surface).border_1().border_color(theme.border))
        .child(div().size(px(16.)).rounded(px(8.)).bg(gpui::white()).when(!on, |k| k.border_1().border_color(theme.border)))
}

fn segmented<T: Copy + PartialEq + 'static>(
    id: &str,
    options: &[(T, &str)],
    current: T,
    theme: &Theme,
    on_pick: impl Fn(T, &mut App) + 'static + Clone,
) -> impl IntoElement {
    div()
        .flex()
        .rounded(px(7.))
        .border_1()
        .border_color(theme.border)
        .overflow_hidden()
        .children(options.iter().enumerate().map(|(i, (value, label))| {
            let value = *value;
            let active = value == current;
            let on_pick = on_pick.clone();
            div()
                .id(SharedString::from(format!("{id}-{i}")))
                .px(px(10.))
                .py(px(4.))
                .text_size(px(12.))
                .cursor_pointer()
                .when(i > 0, |d| d.border_l_1().border_color(theme.border))
                .when(active, |d| d.bg(theme.accent_bg).text_color(theme.accent))
                .when(!active, |d| d.text_color(theme.muted).hover(|s| s.bg(theme.surface)))
                .child(label.to_string())
                .on_click(move |_, _, cx| on_pick(value, cx))
        }))
}

/// The Documents folder, offered as the first folder to search.
fn documents_folder() -> Option<String> {
    dirs::document_dir().filter(|p| p.is_dir()).map(|p| p.to_string_lossy().into_owned())
}

impl SettingsView {
    /// The switch for updates that run while the app is closed (Task Scheduler or systemd).
    fn background_row(&self, theme: &Theme, cx: &mut Context<Self>) -> AnyElement {
        let label = "Keep updating in the background";
        let row = match &self.background {
            Some(b) if b.supported => {
                let on = b.enabled;
                setting_row(
                    label,
                    Some("Checks your folders for new and changed files twice a day, even when this app is closed."),
                    toggle("background", on, theme).on_click(cx.listener(move |this, _, _, cx| this.set_background(!on, cx))),
                    theme,
                )
                .into_any_element()
            }
            Some(_) => setting_row(
                label,
                Some("Not available on this computer yet. Update now works any time."),
                div().text_color(theme.faint).child("Not yet"),
                theme,
            )
            .into_any_element(),
            None => setting_row(label, None, div().text_color(theme.faint).child("…"), theme).into_any_element(),
        };
        div()
            .flex()
            .flex_col()
            .child(row)
            .when_some(self.background_message.clone(), |d, m| d.child(div().text_color(theme.muted).child(m)))
            .into_any_element()
    }

    /// First-run setup, all in the window: folders, background updates, then the first index.
    fn render_setup(&self, theme: &Theme, cx: &mut Context<Self>) -> impl IntoElement {
        let intro = div()
            .pt(px(6.))
            .text_color(theme.muted)
            .child("evsearch searches inside the files in the folders you choose. Everything stays on this computer.");
        let problems = AppState::entity(cx).read(cx).setup_problems.clone();
        let intro = div()
            .flex()
            .flex_col()
            .child(intro)
            .children(problems.into_iter().map(|p| div().pt(px(6.)).text_color(theme.red).child(p)))
            .child(
                div().flex().pt(px(8.)).child(
                    button("show-tour", "Show the tour again", false, theme)
                        .on_click(cx.listener(|_, _, _, cx| crate::window::open_onboarding(cx))),
                ),
            );
        let status = match &self.status {
            Load::Ready(status) => status,
            Load::Loading | Load::Failed(_) => {
                let server = AppState::entity(cx).read(cx).server.describe();
                return div()
                    .flex()
                    .flex_col()
                    .child(heading("Get started", theme))
                    .child(intro)
                    .child(div().pt(px(16.)).text_color(theme.muted).child(server))
                    .into_any_element();
            }
        };
        let home = results::home_dir();
        let folders = status.config.folders.clone();
        let documents = documents_folder().filter(|d| !folders.contains(d));

        let step_folders = section("1. Choose folders to search", theme)
            .when(folders.is_empty(), |d| d.child(div().text_color(theme.muted).child("No folders yet.")))
            .children(folders.iter().map(|f| {
                div().px(px(10.)).py(px(6.)).rounded(px(6.)).bg(theme.panel).truncate().child(results::shorten_path(f, &home))
            }))
            .child(
                div()
                    .flex()
                    .gap(px(8.))
                    .pt(px(4.))
                    .when_some(documents, |d, docs| {
                        d.child(button("add-documents", "Add Documents", folders.is_empty(), theme).on_click(cx.listener(
                            move |this, _, _, cx| this.add_folders(vec![PathBuf::from(&docs)], cx),
                        )))
                    })
                    .child(
                        button("choose-folders", "Choose folders…", false, theme)
                            .on_click(cx.listener(|this, _, window, cx| this.pick_folders(FolderPurpose::Watch, window, cx))),
                    ),
            )
            .child(div().text_size(px(12.)).text_color(theme.faint).child("You can change these, and what's left out, under Folders."));

        let step_background = section("2. Keep it up to date", theme).child(self.background_row(theme, cx));
        let step_runtime = self.runtime_step(status.running, theme, cx);
        let checking = self.runtime.as_ref().is_some_and(|r| r.running);
        // Point at the speed check first while it hasn't run; it picks how the index is built.
        let check_first = self.runtime.as_ref().is_some_and(|r| r.supported && !r.checked);
        let index_number = if step_runtime.is_some() { "4" } else { "3" };

        let shortcut = Shortcut::parse(&Settings::get(cx).shortcut).map(|s| s.display()).unwrap_or_default();
        let files = status.index.files.unwrap_or(0);
        let saved = status.config_saved;
        let notice = self.watch_message.clone().or_else(|| job_notice(status.job.as_ref()));
        let step_index = section(&format!("{index_number}. Build your search index"), theme)
            .child(div().text_color(theme.muted).child(if status.running {
                "Reading your files. The first time takes a while; you can close this window and search as it goes.".to_string()
            } else if files > 0 {
                format!("Ready: {} files. Press {shortcut} to search.", results::thousands(files))
            } else {
                "evsearch reads your files once now, then keeps up with changes.".to_string()
            }))
            .when_some(notice, |d, m| d.child(div().text_color(theme.accent).child(m)))
            .child(div().flex().gap(px(8.)).pt(px(4.)).map(|d| {
                if status.running {
                    d.child(button("setup-cancel", "Stop", false, theme).on_click(cx.listener(|this, _, _, cx| this.cancel_run(cx))))
                } else if folders.is_empty() {
                    d.child(div().text_color(theme.faint).child("Add a folder first."))
                } else if checking {
                    d.child(div().text_color(theme.faint).child("Wait for the speed check to finish."))
                } else {
                    d.child(
                        button("setup-start", if files > 0 { "Update now" } else { "Start" }, files == 0 && !check_first, theme)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if !saved {
                                    // Keep the folders shown, so setup doesn't open again next time.
                                    this.save_config_quietly(cx);
                                }
                                this.start_run(false, cx)
                            })),
                    )
                }
            }));

        div()
            .flex()
            .flex_col()
            .child(heading("Get started", theme))
            .child(intro)
            .child(step_folders)
            .child(step_background)
            .children(step_runtime)
            .child(step_index)
            .into_any_element()
    }

    /// Step 3: time evsearch on this computer once (`evsearch tune`) and use the fastest runtime
    /// that gives the same results. None on a Mac, which has nothing to pick.
    fn runtime_step(&self, indexing: bool, theme: &Theme, cx: &mut Context<Self>) -> Option<AnyElement> {
        let runtime = self.runtime.as_ref()?;
        if !runtime.supported {
            return None;
        }
        let mut step = section("3. Pick the fastest setup", theme);
        if runtime.running {
            step = step.child(div().text_color(theme.muted).child(
                "Timing evsearch on this computer. This takes about a minute, and other apps may feel slow until it's done.",
            ));
        } else if let Some(error) = runtime.error.clone() {
            step = step
                .child(div().text_color(theme.red).child(format!("The check didn't finish: {error}")))
                .child(div().text_color(theme.muted).child("evsearch uses its usual settings until it does."));
        } else if runtime.checked {
            step = step
                .when_some(runtime.summary.clone(), |d, s| d.child(div().text_color(theme.text).child(s)))
                .when_some(runtime.reason.clone(), |d, r| d.child(div().text_size(px(12.)).text_color(theme.faint).child(r)));
            if let Some(offer) = &runtime.offer {
                let gain = offer.gain_percent.map(|g| format!("about {g}% ")).unwrap_or_default();
                let size = offer.download_gb.map(|gb| format!(" ({gb:.1} GB)")).unwrap_or_default();
                step = step.child(div().text_color(theme.muted).child(format!(
                    "PyTorch would index your files {gain}faster here. To add it{size}, run the evsearch installer again and say yes when it asks."
                )));
            }
            if runtime.restart_needed && self.runtime_message.is_none() {
                step = step.child(div().text_color(theme.accent).child("Close and reopen evsearch to switch to it."));
            }
        } else {
            step = step.child(div().text_color(theme.muted).child(
                "evsearch times itself on this computer once, to pick the fastest way to run here that gives the same results. It takes about a minute.",
            ));
        }
        step = step.when_some(self.runtime_message.clone(), |d, m| d.child(div().text_color(theme.accent).child(m)));
        if !runtime.running {
            let label = if runtime.error.is_some() { "Try again" } else if runtime.checked { "Check again" } else { "Check now" };
            step = step.child(div().flex().gap(px(8.)).pt(px(4.)).map(|d| {
                if indexing {
                    d.child(div().text_color(theme.faint).child("Wait for the index update to finish."))
                } else {
                    d.child(
                        button("setup-runtime", label, !runtime.checked, theme)
                            .on_click(cx.listener(|this, _, _, cx| this.start_runtime_check(cx))),
                    )
                }
            }));
        }
        Some(step.into_any_element())
    }
}

impl SettingsView {
    fn render_general(&self, theme: &Theme, cx: &mut Context<Self>) -> impl IntoElement {
        let settings = Settings::get(cx).clone();
        let shortcut = Shortcut::parse(&settings.shortcut).map(|s| s.display()).unwrap_or_default();
        let shortcut_control = if self.recording_shortcut {
            button("shortcut", "Press the new shortcut… (Esc to cancel)", true, theme)
        } else {
            button("shortcut", shortcut, false, theme)
        }
        .on_click(cx.listener(|this, _, _, cx| {
            this.recording_shortcut = !this.recording_shortcut;
            cx.notify();
        }));
        let login_on = crate::autostart::is_enabled().unwrap_or(settings.open_at_login);
        let rerank_rows = self.rerank_rows(theme, cx);
        div()
            .flex()
            .flex_col()
            .child(heading("General", theme))
            .child(
                section("Launcher", theme)
                    .child(setting_row("Shortcut", Some("Opens search from any app."), shortcut_control, theme))
                    .when_some(self.shortcut_error.clone(), |d, e| d.child(div().text_color(theme.red).text_size(px(12.)).child(e)))
                    .child(setting_row(
                        "Open at login",
                        Some("Starts this app when you log in."),
                        toggle("login", login_on, theme).on_click(cx.listener(move |this, _, _, cx| this.set_open_at_login(!login_on, cx))),
                        theme,
                    ))
                    .when_some(self.login_error.clone(), |d, e| d.child(div().text_color(theme.red).text_size(px(12.)).child(e))),
            )
            .child(
                section("Look", theme).child(setting_row(
                    "Appearance",
                    None,
                    segmented(
                        "theme",
                        &[(ThemeChoice::System, "System"), (ThemeChoice::Light, "Light"), (ThemeChoice::Dark, "Dark")],
                        settings.theme,
                        theme,
                        |choice, cx| {
                            Settings::update(cx, |s| s.theme = choice);
                            Theme::sync(choice, cx);
                            cx.refresh_windows();
                        },
                    ),
                    theme,
                )),
            )
            .child(
                section("Search", theme)
                    .child(setting_row(
                        "Look in",
                        Some("Code projects are folders with source code, like Git repositories."),
                        segmented(
                            "scope",
                            &[("personal", "Everyday files"), ("code", "Code projects"), ("all", "Both")],
                            match settings.scope.as_str() {
                                "code" => "code",
                                "all" => "all",
                                _ => "personal",
                            },
                            theme,
                            |scope, cx| Settings::update(cx, |s| s.scope = scope.to_string()),
                        ),
                        theme,
                    ))
                    .child(setting_row(
                        "Results to show",
                        None,
                        segmented(
                            "count",
                            &[(20u32, "20"), (40, "40"), (60, "60"), (100, "100")],
                            settings.result_count,
                            theme,
                            |count, cx| Settings::update(cx, |s| s.result_count = count),
                        ),
                        theme,
                    ))
                    .children(rerank_rows),
            )
    }

    fn render_watch(&self, theme: &Theme, cx: &mut Context<Self>) -> impl IntoElement {
        let status = match &self.status {
            Load::Loading => return div().child(heading("Folders", theme)).child(div().pt(px(16.)).text_color(theme.muted).child("Loading…")).into_any_element(),
            Load::Failed(err) => {
                let server = AppState::entity(cx).read(cx).server.describe();
                return div()
                    .flex()
                    .flex_col()
                    .gap(px(10.))
                    .child(heading("Folders", theme))
                    .child(div().text_color(theme.muted).child(format!("Couldn't read your folder settings: {err}")))
                    .child(div().text_color(theme.faint).child(server))
                    .into_any_element();
            }
            Load::Ready(status) => status,
        };
        let home = results::home_dir();
        let running = status.running;
        let job: Option<&Job> = status.job.as_ref();
        let config = &status.config;
        let rule_status = |path: &str| status.rules.iter().find(|r| r.path == path).map(|r| r.status.clone());

        let header = div()
            .flex()
            .items_center()
            .gap(px(8.))
            .child(div().flex_1().child(heading("Folders", theme)))
            .when(running, |h| {
                h.child(div().text_color(theme.accent).text_size(px(12.)).child("Updating…"))
                    .child(button("cancel", "Stop", false, theme).on_click(cx.listener(|this, _, _, cx| this.cancel_run(cx))))
            })
            .when(!running, |h| {
                h.child(button("preview", "Preview", false, theme).on_click(cx.listener(|this, _, _, cx| this.start_run(true, cx))))
                    .child(button("run", "Update now", true, theme).on_click(cx.listener(|this, _, _, cx| this.start_run(false, cx))))
            });

        let folders = section("Folders to search", theme)
            .child(
                div()
                    .flex()
                    .text_size(px(11.5))
                    .text_color(theme.faint)
                    .px(px(10.))
                    .child(div().flex_1().child("Folder"))
                    .child(div().w(px(110.)).child("Status"))
                    .child(div().w(px(80.)).child("Files"))
                    .child(div().w(px(30.))),
            )
            .children(config.folders.iter().enumerate().map(|(i, folder)| {
                let info = status.folders.iter().find(|f| &f.path == folder);
                let exists = info.map(|f| f.exists).unwrap_or_else(|| std::path::Path::new(folder).is_dir());
                let files = info.map(|f| results::thousands(f.files_indexed)).unwrap_or_else(|| "–".into());
                let folder_owned = folder.clone();
                div()
                    .flex()
                    .items_center()
                    .px(px(10.))
                    .py(px(7.))
                    .rounded(px(6.))
                    .bg(theme.panel)
                    .child(div().flex_1().min_w_0().truncate().child(results::shorten_path(folder, &home)))
                    .child(
                        div()
                            .w(px(110.))
                            .text_size(px(12.))
                            .text_color(if exists { theme.green } else { theme.red })
                            .child(if exists { "Added" } else { "Not found" }),
                    )
                    .child(div().w(px(80.)).text_color(theme.muted).child(files))
                    .child(
                        div()
                            .id(("remove-folder", i))
                            .w(px(30.))
                            .text_color(theme.faint)
                            .cursor_pointer()
                            .hover(|s| s.text_color(theme.red))
                            .child("✕")
                            .on_click(cx.listener(move |this, _, _, cx| {
                                let folder = folder_owned.clone();
                                this.save_config(move |c| c.folders.retain(|f| f != &folder), cx)
                            })),
                    )
            }))
            .child(
                div()
                    .id("add-folder")
                    .px(px(10.))
                    .py(px(8.))
                    .rounded(px(6.))
                    .border_1()
                    .border_dashed()
                    .border_color(theme.border)
                    .text_color(theme.muted)
                    .cursor_pointer()
                    .hover(|s| s.bg(theme.panel))
                    .child("+ Add folder… or drag a folder here")
                    .on_click(cx.listener(|this, _, window, cx| this.pick_folders(FolderPurpose::Watch, window, cx))),
            );

        let rule_rows: Vec<(String, String)> = config
            .allow
            .iter()
            .map(|p| ("Always".to_string(), p.clone()))
            .chain(config.deny.iter().map(|p| ("Never".to_string(), p.clone())))
            .collect();
        let rules = section_with_tip(
            "Exceptions",
            "Always search a folder that's normally left out, or never search one inside a folder you added. The more specific folder wins.",
            theme,
        )
            .children(rule_rows.into_iter().enumerate().map(|(i, (flag, path))| {
                let note = match rule_status(&path).as_deref() {
                    Some("outside_roots") => Some("not inside a folder you added"),
                    Some("missing") => Some("folder not found"),
                    _ => None,
                };
                let is_include = flag == "Always";
                let path_owned = path.clone();
                div()
                    .flex()
                    .items_center()
                    .gap(px(10.))
                    .px(px(10.))
                    .py(px(6.))
                    .rounded(px(6.))
                    .bg(theme.panel)
                    .child(
                        div()
                            .w(px(62.))
                            .text_size(px(12.))
                            .text_color(if is_include { theme.green } else { theme.orange })
                            .child(flag),
                    )
                    .child(div().flex_1().min_w_0().truncate().child(results::shorten_path(&path, &home)))
                    .when_some(note, |d, n| d.child(div().text_size(px(12.)).text_color(theme.yellow).child(n)))
                    .child(
                        div()
                            .id(("remove-rule", i))
                            .text_color(theme.faint)
                            .cursor_pointer()
                            .hover(|s| s.text_color(theme.red))
                            .child("✕")
                            .on_click(cx.listener(move |this, _, _, cx| {
                                let path = path_owned.clone();
                                this.save_config(
                                    move |c| {
                                        if is_include {
                                            c.allow.retain(|p| p != &path)
                                        } else {
                                            c.deny.retain(|p| p != &path)
                                        }
                                    },
                                    cx,
                                )
                            })),
                    )
            }))
            .child(
                div()
                    .flex()
                    .gap(px(8.))
                    .child(
                        button("add-include", "+ Always search…", false, theme)
                            .on_click(cx.listener(|this, _, window, cx| this.pick_folders(FolderPurpose::Include, window, cx))),
                    )
                    .child(
                        button("add-exclude", "+ Never search…", false, theme)
                            .on_click(cx.listener(|this, _, window, cx| this.pick_folders(FolderPurpose::Exclude, window, cx))),
                    ),
            );

        let left_out = left_out_rows(&status.folders, &config.include, &status.left_out, &home);
        let skipped = (!left_out.is_empty()).then(|| {
            let mut section = section_with_tip("Left out of your folders", LEFT_OUT_NOTE, theme);
            for row in left_out {
                let key = row.key;
                let on = row.on;
                section = section.child(setting_row(
                    row.label,
                    Some(&row.hint),
                    toggle(SharedString::from(format!("include-{key}")), on, theme)
                        .on_click(cx.listener(move |this, _, _, cx| this.save_config(move |c| set_include(c, key, !on), cx))),
                    theme,
                ));
            }
            section
        });

        let minutes = config.max_minutes;
        let on_battery = config.on_battery;
        let schedule = section("Updates", theme)
            .child(self.background_row(theme, cx))
            .child(setting_row(
                "Stop each update after",
                Some("A long update pauses here and picks up next time."),
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .child(button("minutes-down", "−", false, theme).on_click(cx.listener(move |this, _, _, cx| {
                        this.save_config(move |c| c.max_minutes = step_minutes(minutes, false), cx)
                    })))
                    .child(div().w(px(70.)).text_center().child(if minutes <= 0.0 { "no limit".to_string() } else { format!("{} min", minutes.round()) }))
                    .child(button("minutes-up", "+", false, theme).on_click(cx.listener(move |this, _, _, cx| {
                        this.save_config(move |c| c.max_minutes = step_minutes(minutes, true), cx)
                    }))),
                theme,
            ))
            .child(setting_row(
                "Update on battery power",
                None,
                toggle("battery", on_battery, theme).on_click(cx.listener(move |this, _, _, cx| this.save_config(move |c| c.on_battery = !on_battery, cx))),
                theme,
            ));

        let summary = AppState::entity(cx).read(cx).watch.clone();
        let mut last_lines: Vec<String> = Vec::new();
        let mut set_aside: Option<SetAside> = None;
        if let Some(summary) = &summary {
            last_lines.push(results::watch_line(summary, jiff::Timestamp::now()).1);
            if let Some(run) = &summary.last_run {
                let mut parts = Vec::new();
                if let Some(n) = run.files_scanned {
                    parts.push(format!("{} files checked", results::thousands(n)));
                }
                if let Some(n) = run.files_quarantined.filter(|n| *n > 0) {
                    parts.push(format!("{n} couldn't be read"));
                }
                if !parts.is_empty() {
                    last_lines.push(parts.join(" · "));
                }
                set_aside = set_aside_files(run);
            }
            // The launcher shows set-aside files itself, with links, in place of the engine's sentence.
            last_lines.extend(summary.problems.iter().filter(|p| set_aside.is_none() || !is_set_aside_problem(p)).cloned());
        }
        let last = section("Last update", theme)
            .children(last_lines.into_iter().map(|line| div().text_color(theme.muted).child(line)))
            .when_some(set_aside, |section, files| section.child(set_aside_block(files, theme, cx)));

        let model = section("Ready to search", theme).child(
            div().text_color(theme.muted).child(match status.index.files {
                Some(files) if files > 0 => format!("{} files", results::thousands(files)),
                _ => "Nothing yet. Add a folder, then choose Update now.".into(),
            }),
        );

        let notice = self.watch_message.clone().or_else(|| job_notice(job));
        div()
            .flex()
            .flex_col()
            .child(header)
            .when_some(notice, |d, m| d.child(div().pt(px(8.)).text_color(theme.accent).child(m)))
            .child(folders)
            .child(rules)
            .children(skipped)
            .child(schedule)
            .child(last)
            .child(model)
            .into_any_element()
    }

    fn render_engine(&self, theme: &Theme, cx: &mut Context<Self>) -> impl IntoElement {
        let settings = Settings::get(cx).clone();
        let server = AppState::entity(cx).read(cx).server.clone();
        let health_lines: Vec<String> = match &self.health {
            Some(h) => vec![
                // The server's own report names the built-in model, whichever one the index uses.
                match self.model.as_ref().filter(|m| m.own) {
                    Some(own) => format!("Search model: {} (yours)", own.model.clone().unwrap_or_default()),
                    None => format!("Search model: {}", h.model.clone().unwrap_or_else(|| "–".into())),
                },
                match (h.loaded, h.backend.as_deref().filter(|b| !b.is_empty())) {
                    (true, Some(backend)) => format!("In memory now ({backend})"),
                    (true, None) => "In memory now".into(),
                    (false, _) => "Not in memory. It loads when you open search.".into(),
                },
                format!(
                    "Frees memory after {} without a search",
                    h.idle_unload_seconds.map(|s| format!("{} min", (s / 60.0).round())).unwrap_or_else(|| "–".into())
                ),
            ],
            None => vec![server.describe()],
        };
        let start_server = settings.start_server;
        let model_section = self.model_section(theme, cx);
        div()
            .flex()
            .flex_col()
            .child(heading("Advanced", theme))
            .child(
                section("Search engine", theme)
                    .children(health_lines.into_iter().map(|l| div().text_color(theme.muted).child(l)))
                    .child(
                        div()
                            .flex()
                            .gap(px(8.))
                            .pt(px(4.))
                            .child(button("unload", "Free memory now", false, theme).on_click(cx.listener(|this, _, _, cx| this.unload_model(cx))))
                            .child(button("log", "Show log", false, theme).on_click(|_, _, cx| {
                                cx.reveal_path(&crate::server::log_path());
                            })),
                    ),
            )
            .children(model_section)
            .child(
                section("Running it", theme)
                    .child(setting_row(
                        "Start search automatically",
                        Some("Keeps search ready while this app is open, and stops it when you quit."),
                        toggle("start-server", start_server, theme).on_click(cx.listener(move |_, _, _, cx| {
                            Settings::update(cx, |s| s.start_server = !start_server);
                            AppState::refresh(cx);
                        })),
                        theme,
                    ))
                    .when_some(self.engine_message.clone(), |d, m| d.child(div().text_color(theme.muted).child(m))),
            )
    }

    fn render_about(&self, theme: &Theme) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .gap(px(8.))
            .child(heading("About", theme))
            .child(div().text_color(theme.muted).child(format!("evsearch Launcher {}", env!("CARGO_PKG_VERSION"))))
            .child(div().text_color(theme.muted).child("Searches inside the files in the folders you choose. Everything stays on this computer."))
            .child(div().text_color(theme.faint).child(format!("Settings file: {}", Settings::path().display())))
    }
}

/// One line on the run started from this window, if there is one worth mentioning.
fn job_notice(job: Option<&Job>) -> Option<String> {
    let job = job?;
    let number = |key: &str| job.result.as_ref().and_then(|r| r.get(key)).and_then(|v| v.as_u64()).unwrap_or(0);
    match (job.state.as_str(), job.dry_run) {
        ("running" | "queued", true) => Some("Checking…".into()),
        ("running" | "queued", false) => Some("Updating…".into()),
        ("finished", true) => Some(format!(
            "Preview: {} files would be checked. Nothing was changed.",
            results::thousands(number("files_scanned"))
        )),
        ("finished", false) => Some(format!(
            "Done: {} files checked.",
            results::thousands(number("files_scanned"))
        )),
        ("failed", _) => Some(format!("The update didn't finish: {}", job.error.clone().unwrap_or_default())),
        ("cancelled", _) => Some("Stopped.".into()),
        _ => None,
    }
}

fn set_include(config: &mut WatchConfig, what: &str, on: bool) {
    config.include.retain(|i| i != what);
    if on {
        config.include.push(what.to_string());
    }
}

/// 0 (no limit) → 5 → 10 → 15 → 20 → 30 → 45 → 60.
pub(crate) fn step_minutes(current: f64, up: bool) -> f64 {
    const STEPS: [f64; 8] = [0., 5., 10., 15., 20., 30., 45., 60.];
    let i = STEPS.iter().position(|s| (*s - current).abs() < 0.5).unwrap_or_else(|| {
        STEPS.iter().position(|s| *s > current).unwrap_or(STEPS.len() - 1)
    });
    if up { STEPS[(i + 1).min(STEPS.len() - 1)] } else { STEPS[i.saturating_sub(1)] }
}

const LEFT_OUT_NOTE: &str = if cfg!(windows) {
    "Some of your folders hold these. They're skipped unless you turn them on. App settings in AppData stay out either way; add an AppData folder under Exceptions to search it."
} else {
    "Some of your folders hold these. They're skipped unless you turn them on."
};

/// One switch in "Left out of your folders".
#[derive(Debug, PartialEq)]
struct LeftOutRow {
    key: &'static str,
    label: &'static str,
    hint: String,
    on: bool,
}

/// The System files and Apps switches only make sense for the folders the person picked, so a
/// switch shows only when a chosen folder holds that kind of file, the last update left some
/// out, or it is already on (so it can be turned off again).
fn left_out_rows(
    folders: &[FolderCount],
    include: &[String],
    left_out: &LeftOut,
    home: &str,
) -> Vec<LeftOutRow> {
    let (system_what, apps_what) = left_out_words();
    [("system", "System files", system_what, left_out.system), ("apps", "Apps", apps_what, left_out.apps)]
        .into_iter()
        .filter_map(|(key, label, what, count)| {
            let on = include.iter().any(|i| i == key);
            let holders: Vec<String> = folders
                .iter()
                .filter(|f| f.exists && f.reaches.iter().any(|r| r == key))
                .map(|f| results::shorten_path(&f.path, home))
                .collect();
            if !on && holders.is_empty() && count == 0 {
                return None;
            }
            let mut hint = match holders.as_slice() {
                [] if count > 0 => format!("Found inside your folders: {what}."),
                [] => format!("None of your folders hold {what} right now."),
                [one] => format!("{one} holds {what}."),
                [one, rest @ ..] => format!("{one} and {} more hold {what}.", rest.len()),
            };
            if count > 0 && !on {
                let noun = if count == 1 { "item" } else { "items" };
                hint.push_str(&format!(" The last update skipped {} {noun}.", results::thousands(count)));
            }
            if on {
                hint.push_str(" Included in search.");
            }
            Some(LeftOutRow { key, label, hint, on })
        })
        .collect()
}

/// What each switch covers on this computer, in a few words. The two are independent:
/// turning one on never turns on the other.
fn left_out_words() -> (&'static str, &'static str) {
    if cfg!(target_os = "macos") {
        ("macOS's own files", "apps and their parts")
    } else if cfg!(windows) {
        ("Windows's own files", "installed programs and games")
    } else {
        ("the system's own files", "installed programs")
    }
}

/// Files the last update couldn't read, for the "Last update" section.
#[derive(Clone, Debug, PartialEq)]
struct SetAside {
    total: u64,
    shown: Vec<PathBuf>,
}

/// Up to this many set-aside files get their own link; the rest are counted.
const SET_ASIDE_LINKS: usize = 5;

fn set_aside_files(run: &crate::api::LastRunSummary) -> Option<SetAside> {
    let total = run.files_quarantined.unwrap_or(0).max(run.quarantined_files.len() as u64);
    if total == 0 || run.quarantined_files.is_empty() {
        return None;
    }
    let shown = run.quarantined_files.iter().take(SET_ASIDE_LINKS).map(PathBuf::from).collect();
    Some(SetAside { total, shown })
}

/// The engine's own sentence about set-aside files, which the links replace.
fn is_set_aside_problem(problem: &str) -> bool {
    problem.contains("couldn't be read and") && problem.contains("set aside")
}

fn set_aside_sentence(files: &SetAside) -> String {
    let n = files.total;
    format!(
        "{n} file{} couldn't be read and {} set aside. {} tried again once {} change{}.",
        if n == 1 { "" } else { "s" },
        if n == 1 { "was" } else { "were" },
        if n == 1 { "It's" } else { "They're" },
        if n == 1 { "it" } else { "they" },
        if n == 1 { "s" } else { "" },
    )
}

fn set_aside_block(files: SetAside, theme: &Theme, cx: &mut Context<SettingsView>) -> AnyElement {
    let more = files.total.saturating_sub(files.shown.len() as u64);
    let links: Vec<AnyElement> = files.shown.iter().cloned().enumerate().map(|(i, path)| set_aside_link(i, path, theme, cx)).collect();
    div()
        .flex()
        .flex_col()
        .gap(px(4.))
        .child(div().text_color(theme.muted).child(set_aside_sentence(&files)))
        .children(links)
        .when(more > 0, |d| d.child(div().pl(px(12.)).text_color(theme.faint).child(format!("and {more} more"))))
        .into_any_element()
}

/// A file name that shows the file in Explorer, Finder or the file manager when clicked.
fn set_aside_link(i: usize, path: PathBuf, theme: &Theme, cx: &mut Context<SettingsView>) -> AnyElement {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| path.display().to_string());
    let folder = path.parent().map(|p| p.display().to_string()).unwrap_or_default();
    let tip: SharedString = format!("Show {} in its folder", path.display()).into();
    let colors = theme.clone();
    div()
        .flex()
        .items_baseline()
        .gap(px(8.))
        .pl(px(12.))
        .min_w_0()
        .child(
            div()
                .id(SharedString::from(format!("set-aside-{i}")))
                .flex_none()
                .cursor_pointer()
                .text_color(theme.accent)
                .underline()
                .hover(|s| s.text_color(theme.text))
                .child(name)
                .tooltip(move |_, cx| cx.new(|_| Tip { text: tip.clone(), theme: colors.clone() }).into())
                .on_click(cx.listener(move |_, _, _, cx| {
                    // Fall back to the folder when the file has gone since the update.
                    let target = if path.exists() { path.clone() } else { path.parent().map(PathBuf::from).unwrap_or_else(|| path.clone()) };
                    cx.reveal_path(&target);
                })),
        )
        .child(div().min_w_0().truncate().text_size(px(12.)).text_color(theme.faint).child(folder))
        .into_any_element()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minutes_step_through_the_usual_values() {
        assert_eq!(step_minutes(0., true), 5.);
        assert_eq!(step_minutes(5., false), 0.);
        assert_eq!(step_minutes(60., true), 60.);
        assert_eq!(step_minutes(12., true), 20.);
    }

    fn folder(path: &str, reaches: &[&str]) -> FolderCount {
        FolderCount { path: path.into(), exists: true, files_indexed: 0, reaches: reaches.iter().map(|r| r.to_string()).collect() }
    }

    #[test]
    fn left_out_switches_hide_when_no_folder_needs_them() {
        let folders = [folder("/home/ana/Documents", &[]), folder("/home/ana/Pictures", &[])];
        assert!(left_out_rows(&folders, &[], &LeftOut::default(), "/home/ana").is_empty());
    }

    #[test]
    fn left_out_switches_show_for_the_folder_that_needs_them() {
        let folders = [folder("/home/ana/Documents", &[]), folder("/opt", &["apps"])];
        let rows = left_out_rows(&folders, &[], &LeftOut::default(), "/home/ana");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].key, "apps");
        assert!(rows[0].hint.starts_with("/opt holds "), "{}", rows[0].hint);
        assert!(!rows[0].on);
    }

    #[test]
    fn left_out_switches_show_for_skipped_items_and_when_on() {
        let folders = [folder("/home/ana/Code", &[])];
        let left_out = LeftOut { system: 0, apps: 3 };
        let rows = left_out_rows(&folders, &["system".into()], &left_out, "/home/ana");
        assert_eq!(rows.iter().map(|r| r.key).collect::<Vec<_>>(), ["system", "apps"]);
        assert!(rows[0].on && rows[0].hint.contains("None of your folders"), "{}", rows[0].hint);
        assert!(rows[1].hint.contains("skipped 3 items"), "{}", rows[1].hint);
    }

    #[test]
    fn left_out_switches_ignore_missing_folders() {
        let mut gone = folder("/Applications", &["apps"]);
        gone.exists = false;
        assert!(left_out_rows(&[gone], &[], &LeftOut::default(), "/home/ana").is_empty());
    }

    #[test]
    fn include_toggles() {
        let mut config = WatchConfig { include: vec!["system".into()], ..Default::default() };
        set_include(&mut config, "apps", true);
        set_include(&mut config, "system", false);
        assert_eq!(config.include, vec!["apps".to_string()]);
    }

    fn run_with(total: Option<u64>, files: &[&str]) -> crate::api::LastRunSummary {
        crate::api::LastRunSummary {
            files_quarantined: total,
            quarantined_files: files.iter().map(|f| f.to_string()).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn set_aside_files_list_links_and_count_the_rest() {
        assert_eq!(set_aside_files(&run_with(Some(0), &[])), None);
        assert_eq!(set_aside_files(&run_with(Some(2), &[])), None, "no paths means no links; the engine's sentence stays");
        let one = set_aside_files(&run_with(Some(1), &[r"C:\Users\ana\Pictures\a.jpg"])).unwrap();
        assert_eq!(one.total, 1);
        assert_eq!(one.shown.len(), 1);
        assert_eq!(set_aside_sentence(&one), "1 file couldn't be read and was set aside. It's tried again once it changes.");
        let paths: Vec<String> = (0..7).map(|i| format!("/home/ana/p{i}.jpg")).collect();
        let refs: Vec<&str> = paths.iter().map(String::as_str).collect();
        let many = set_aside_files(&run_with(Some(60), &refs)).unwrap();
        assert_eq!((many.total, many.shown.len()), (60, SET_ASIDE_LINKS));
        assert_eq!(set_aside_sentence(&many), "60 files couldn't be read and were set aside. They're tried again once they change.");
    }

    #[test]
    fn set_aside_problem_matches_the_engine_sentence() {
        assert!(is_set_aside_problem("1 file couldn't be read and was set aside: 20250202_155637.jpg. They're tried again once they change."));
        assert!(is_set_aside_problem("3 files couldn't be read and were set aside: a.jpg, b.jpg, c.jpg, …. They're tried again once they change."));
        assert!(!is_set_aside_problem("The last run failed: disk full"));
    }
}
