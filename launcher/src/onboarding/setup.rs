//! The setup screens that follow the tour.

use std::path::PathBuf;
use std::time::Duration;

use gpui::{
    AnyElement, Context, ElementId, Entity, ExternalPaths, FontWeight, Hsla, InteractiveElement,
    IntoElement, Keystroke, ParentElement, PathPromptOptions, SharedString, Stateful, StatefulInteractiveElement,
    Styled, Window, div, prelude::FluentBuilder as _, px, rgb,
};

use super::flow::{self, Choices, Demo, Host, Scan, Step};
use super::{At, Onboarding, field_background};
use crate::api::{ApiError, Client, RerankFit, Runtime, WatchConfig};
use crate::hotkey::Shortcut;
use crate::results;
use crate::settings::Settings;
use crate::settings_view::{button, fit_words, step_minutes, toggle};
use crate::state::AppState;
use crate::text_input::TextInput;
use crate::theme::Theme;

const CARD_WIDTH: f32 = 520.;

impl Onboarding {
    pub(super) fn setup(&mut self, step: Step, theme: &Theme, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let (title, words, body): (&str, String, Vec<AnyElement>) = match step {
            Step::Model => self.model_step(theme, cx),
            Step::Engine => self.engine_step(theme, cx),
            Step::Rerank => self.rerank_step(theme, window, cx),
            Step::Folders => self.folders_step(theme, cx),
            Step::Updates => self.updates_step(theme, cx),
            Step::Ready => self.ready_step(theme, cx),
        };
        div()
            .id(("setup", step as usize))
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .items_center()
            .gap(px(10.))
            .px(px(16.))
            .py(px(16.))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| this.add_folders(paths.paths().to_vec(), cx)))
            .child(div().flex_none().text_size(px(24.)).font_weight(FontWeight::SEMIBOLD).child(title))
            .child(div().flex_none().mt(px(-6.)).mb(px(2.)).text_size(px(14.)).text_color(theme.muted).child(words))
            .children(body)
            .into_any_element()
    }

    // Model -------------------------------------------------------------------------------------

    pub(super) fn sends_text_away(&self, cx: &gpui::App) -> bool {
        self.own_model && flow::is_remote(self.model_url.read(cx).text())
    }

    fn model_step(&mut self, theme: &Theme, cx: &mut Context<Self>) -> (&'static str, String, Vec<AnyElement>) {
        let own = self.own_model;
        // With the form for your own showing, the tiles lose their pictures to make room.
        let compact = |tile: Stateful<gpui::Div>| tile.when(own, |t| t.min_h(px(96.)));
        let built = compact(tile("built", !own, theme))
            .when(!own, |t| t.child(icon(&BOX, theme.accent, theme)))
            .child(title("Built in"))
            .child(line("Runs on this computer. Text, pictures, sound and video.", theme))
            .child(small("Default · about 1 GB", theme))
            .on_click(cx.listener(|this, _, _, cx| this.pick_model(false, cx)));
        let yours = compact(tile("own", own, theme))
            .when(!own, |t| t.child(icon(&PLUG, theme.purple, theme)))
            .child(title("Your own"))
            .child(line("Ollama, LM Studio or a cloud key.", theme))
            .child(small("Text only", theme))
            .on_click(cx.listener(|this, _, _, cx| this.pick_model(true, cx)));
        let mut body = vec![tiles(vec![built, yours]).into_any_element()];
        if own {
            let field = |label: &'static str, input: &Entity<TextInput>| {
                div().flex().items_center().gap(px(10.)).py(px(3.)).child(div().w(px(104.)).flex_none().child(label)).child(
                    div()
                        .flex()
                        .flex_1()
                        .min_w_0()
                        .px(px(8.))
                        .py(px(5.))
                        .rounded(px(6.))
                        .border_1()
                        .border_color(theme.border)
                        .bg(theme.bg)
                        .child(input.clone()),
                )
            };
            let url = self.model_url.read(cx).text().to_string();
            let current = self.model.as_ref().filter(|m| m.own);
            let (note, color) = if flow::is_remote(&url) {
                (
                    format!(
                        "The text of your files and searches will be sent to {}. “Total privacy” no longer applies.",
                        flow::host_of(&url)
                    ),
                    theme.orange,
                )
            } else if let Some(model) = current.filter(|_| url.trim().is_empty()) {
                let name = model.model.clone().unwrap_or_default();
                let host = model.host.clone().unwrap_or_default();
                (format!("Using {name} at {host}. Fill these in to change it."), theme.muted)
            } else {
                ("Your text stays on this computer.".into(), theme.muted)
            };
            body.push(
                card(theme)
                    .child(field("Server address", &self.model_url))
                    .child(field("Model name", &self.model_name))
                    .child(field("API key", &self.model_key))
                    .child(div().pt(px(4.)).text_size(px(12.)).text_color(color).child(note))
                    .into_any_element(),
            );
        }
        for (text, color) in [(&self.model_consent, theme.orange), (&self.model_message, theme.red)] {
            if let Some(text) = text {
                body.push(div().flex_none().max_w(px(CARD_WIDTH)).text_color(color).child(text.clone()).into_any_element());
            }
        }
        ("Choose your model", "This is what reads your files.".into(), body)
    }

    fn pick_model(&mut self, own: bool, cx: &mut Context<Self>) {
        self.own_model = own;
        self.model_message = None;
        self.model_consent = None;
        cx.notify();
    }

    /// Next on the model screen: the model is switched here, so that the next screens fit it.
    pub(super) fn leave_model(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.model_busy {
            return;
        }
        let url = self.model_url.read(cx).text().trim().to_string();
        let name = self.model_name.read(cx).text().trim().to_string();
        let key = self.model_key.read(cx).text().trim().to_string();
        let has_own = self.model.as_ref().is_some_and(|m| m.own);
        let client = AppState::client(cx);
        // The button said "Send text there" for an address elsewhere, which is the yes.
        let allow_remote = flow::is_remote(&url) || self.model_consent.is_some();
        let call: Box<dyn FnOnce() -> Result<crate::api::ModelSetup, ApiError> + Send> = if self.own_model {
            if url.is_empty() && name.is_empty() && has_own {
                return self.forward(window, cx);
            }
            if url.is_empty() || name.is_empty() {
                self.model_message = Some("Fill in the server address and the model name.".into());
                return cx.notify();
            }
            Box::new(move || client.set_model(&url, &name, &key, allow_remote))
        } else if has_own {
            Box::new(move || client.reset_model())
        } else {
            return self.forward(window, cx);
        };
        self.model_busy = true;
        self.model_message = None;
        cx.notify();
        let work = cx.background_executor().spawn(async move { call() });
        cx.spawn_in(window, async move |this, cx| {
            let result = work.await;
            let busy = matches!(result, Err(ApiError::Status { status: 409, .. }));
            let _ = this.update_in(cx, |this, window, cx| {
                this.model_busy = false;
                if this.at != At::Setup(Step::Model) {
                    return;
                }
                match result {
                    Ok(model) => {
                        this.own_model = model.own;
                        this.model = Some(model);
                        this.model_consent = None;
                        this.model_key.update(cx, |input, cx| input.set_text("", cx));
                        this.forward(window, cx);
                    }
                    Err(ApiError::Status { status: 428, detail }) => this.model_consent = Some(detail),
                    Err(_) if busy => {
                        this.model_message = Some("Waiting for the speed check to finish…".into());
                        this.model_busy = true;
                    }
                    Err(err) => this.model_message = Some(format!("Couldn't use that model: {err}")),
                }
                cx.notify();
            });
            if busy {
                cx.background_executor().timer(Duration::from_secs(2)).await;
                let _ = this.update_in(cx, |this, window, cx| {
                    this.model_busy = false;
                    if this.at == At::Setup(Step::Model) {
                        this.leave_model(window, cx);
                    }
                });
            }
        })
        .detach();
    }

    // Engine ------------------------------------------------------------------------------------

    fn engine_step(&mut self, theme: &Theme, cx: &mut Context<Self>) -> (&'static str, String, Vec<AnyElement>) {
        let waiting = |words: &str| ("Your engine", words.to_string(), Vec::new());
        let Some(runtime) = self.runtime.clone() else {
            return waiting("Looking at your computer…");
        };
        if runtime.running {
            return waiting("Timing your computer. This takes about a minute; you can carry on.");
        }
        let selected = flow::selected_engine(Some(&runtime), self.engine.as_deref());
        let gain = flow::torch_gain(&runtime);
        let download = format!("{} GB download", gigabytes(runtime.pytorch.download_gb.unwrap_or(5.0)));
        let torch_small = if runtime.pytorch.installed { "Installed".to_string() } else { download.clone() };
        let llama_id = runtime.engine.clone().filter(|e| e.starts_with("llama")).unwrap_or_else(|| "llama-gpu".into());

        let heading;
        let row = if let Some(gain) = gain {
            heading = "Pick your engine";
            let llama = tile("llama", selected.starts_with("llama"), theme)
                .child(bars(9, theme.accent, theme))
                .child(title("llama.cpp"))
                .child(line("Ready now.", theme))
                .child(small("Small download", theme))
                .on_click(cx.listener(move |this, _, _, cx| this.pick_engine(llama_id.clone(), cx)));
            let torch = tile("torch", selected == "torch", theme)
                .child(bars(12, theme.green, theme))
                .child(title("PyTorch"))
                .child(line(format!("Indexes your files {gain}% faster."), theme))
                .child(small(torch_small, theme))
                .on_click(cx.listener(|this, _, _, cx| this.pick_engine("torch".into(), cx)));
            tiles(vec![llama, torch])
        } else {
            heading = "Your engine is ready";
            let torch = selected == "torch";
            let (words, extra) = if torch && !runtime.pytorch.installed {
                ("Added after setup.", download.clone())
            } else if runtime.error.is_some() {
                ("The usual choice.", if torch { "Installed".into() } else { "Small download".into() })
            } else if self.engine.is_some() || !runtime.checked {
                ("Ready now.", if torch { "Installed".into() } else { "Small download".into() })
            } else {
                ("The fastest here, and ready now.", if torch { "Installed".into() } else { "Small download".into() })
            };
            let only = tile("only", true, theme)
                .child(bars(12, theme.accent, theme))
                .child(title(if torch { "PyTorch" } else { "llama.cpp" }))
                .child(line(words, theme))
                .child(small(extra, theme));
            div().flex_none().flex().w(px(260.)).child(only)
        };
        let mut body = vec![row.into_any_element()];

        if !runtime.engines.is_empty() {
            let label = if self.show_engines { "Hide other engines" } else { "Choose another" };
            body.push(
                div()
                    .id("more-engines")
                    .flex_none()
                    .text_color(theme.accent)
                    .underline()
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.show_engines = !this.show_engines;
                        cx.notify();
                    }))
                    .child(label)
                    .into_any_element(),
            );
        }
        if self.show_engines {
            body.push(self.engine_list(&runtime, &selected, theme, cx));
        }
        if let Some(error) = runtime.error.clone() {
            body.push(div().flex_none().max_w(px(CARD_WIDTH)).text_color(theme.red).child(error).into_any_element());
            body.push(
                div()
                    .flex_none()
                    .child(button("check-again", "Try again", false, theme).on_click(cx.listener(|this, _, _, cx| this.check_speed(cx))))
                    .into_any_element(),
            );
        }
        let words = if runtime.checked {
            "Timed on this computer while you took the tour."
        } else {
            "Not timed yet."
        };
        (heading, words.into(), body)
    }

    fn engine_list(&self, runtime: &Runtime, selected: &str, theme: &Theme, cx: &mut Context<Self>) -> AnyElement {
        let mut list = card(theme);
        for option in &runtime.engines {
            let torch_missing = option.id == "torch" && !runtime.pytorch.installed;
            let cannot = torch_missing && !runtime.pytorch.can_install;
            let note = if cannot {
                runtime.pytorch.why_not.clone().unwrap_or_else(|| "Not available here".into())
            } else if torch_missing {
                format!("{} GB download", gigabytes(runtime.pytorch.download_gb.unwrap_or(5.0)))
            } else if option.recommended {
                "Recommended".into()
            } else if option.id == "llama-cpu" {
                "Slower, works anywhere".into()
            } else {
                String::new()
            };
            let id = option.id.clone();
            let on = id == selected;
            let row = div()
                .id(SharedString::from(format!("engine-{id}")))
                .flex()
                .justify_between()
                .items_center()
                .gap(px(10.))
                .px(px(10.))
                .py(px(6.))
                .rounded(px(6.))
                .border_1()
                .border_color(if on { theme.accent } else { gpui::transparent_black() })
                .when(on, |row| row.bg(theme.accent_bg))
                .child(div().flex_none().child(option.name.clone()))
                .child(div().min_w_0().text_size(px(11.)).text_color(theme.faint).child(note));
            list = list.child(if cannot {
                row.text_color(theme.faint).into_any_element()
            } else {
                row.cursor_pointer()
                    .hover(|s| s.bg(theme.surface))
                    .on_click(cx.listener(move |this, _, _, cx| this.pick_engine(id.clone(), cx)))
                    .into_any_element()
            });
        }
        list.into_any_element()
    }

    fn pick_engine(&mut self, engine: String, cx: &mut Context<Self>) {
        self.engine = Some(engine);
        cx.notify();
    }

    /// An engine that's already here is switched to right away. PyTorch is added after setup.
    pub(super) fn apply_engine(&mut self, cx: &mut Context<Self>) {
        let (Some(engine), Some(runtime)) = (self.engine.clone(), self.runtime.as_ref()) else { return };
        if runtime.engine.as_deref() == Some(engine.as_str()) || (engine == "torch" && !runtime.pytorch.installed) {
            return;
        }
        let client = AppState::client(cx);
        cx.background_executor()
            .spawn(async move {
                // If the server is busy, the switch is tried again when setup finishes.
                if let Err(err) = client.set_engine(&engine) {
                    log::warn!("couldn't switch the engine: {err}");
                }
            })
            .detach();
    }

    // Result order ------------------------------------------------------------------------------

    fn rerank_wanted(&self) -> bool {
        self.rerank_on.unwrap_or_else(|| self.rerank.as_ref().is_some_and(|r| r.enabled))
    }

    fn rerank_step(&mut self, theme: &Theme, window: &mut Window, cx: &mut Context<Self>) -> (&'static str, String, Vec<AnyElement>) {
        let demo = if cx.reduce_motion() {
            Demo::Sorted(1.0)
        } else {
            window.request_animation_frame();
            flow::demo(self.rerank_since.elapsed().as_secs_f32())
        };
        let supported = self.rerank.as_ref().is_none_or(|r| r.supported);
        let size = gigabytes(self.rerank.as_ref().and_then(|r| r.download_gb).unwrap_or(0.6));
        let hint = match self.rerank.as_ref() {
            // The verdict says why, except with an older server.
            Some(r) if !r.supported && r.fit.is_none() => r.reason.clone().unwrap_or_else(|| "Not available on this computer.".into()),
            Some(r) if !r.supported => "Search works without it.".into(),
            Some(r) if r.downloaded => "Already downloaded.".into(),
            _ => format!("Turning it on downloads {size} GB."),
        };
        let verdict = match self.rerank.as_ref() {
            None => Some(RerankFit { verdict: "checking".into(), title: "Looking at your computer…".into(), ..Default::default() }),
            Some(r) => r.fit.clone(),
        };
        let on = supported && self.rerank_wanted();
        let switch = toggle("rerank", on, theme).when(supported, |s| {
            s.on_click(cx.listener(move |this, _, _, cx| {
                this.rerank_on = Some(!on);
                cx.notify();
            }))
        });
        let choice = match verdict {
            None => row("Turn it on", Some(hint), switch, theme),
            Some(verdict) => div()
                .flex()
                .items_center()
                .gap(px(14.))
                .child(
                    fit_words(&verdict, theme)
                        .flex_1()
                        .min_w_0()
                        .child(div().text_size(px(11.5)).text_color(theme.faint).child(hint)),
                )
                .when(supported, |r| r.child(div().flex_none().child(switch))),
        };
        let body = vec![example(demo, theme).into_any_element(), card(theme).child(choice).into_any_element()];
        (
            "Better result order",
            "Vector search is noisy. A reranker can help make sure the best result makes it near the top of the list.".into(),
            body,
        )
    }

    // Folders -----------------------------------------------------------------------------------

    fn folders_step(&mut self, theme: &Theme, cx: &mut Context<Self>) -> (&'static str, String, Vec<AnyElement>) {
        let words = "Only what’s inside these gets searched.".to_string();
        let Some(config) = self.config.as_ref() else {
            return ("Choose your folders", words, vec![div().text_color(theme.faint).child("Loading…").into_any_element()]);
        };
        let home = results::home_dir();
        let mut folders = card(theme);
        for (i, folder) in config.folders.iter().enumerate() {
            folders = folders.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(10.))
                    .min_h(px(30.))
                    .child(div().size(px(10.)).flex_none().rounded(px(2.)).bg(theme.accent))
                    .child(div().flex_1().min_w_0().truncate().child(results::shorten_path(folder, &home)))
                    .child(
                        div()
                            .id(("remove", i))
                            .px(px(8.))
                            .rounded(px(6.))
                            .text_color(theme.muted)
                            .cursor_pointer()
                            .hover(|s| s.bg(theme.surface))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(config) = this.config.as_mut()
                                    && i < config.folders.len()
                                {
                                    config.folders.remove(i);
                                    cx.notify();
                                }
                            }))
                            .child("✕"),
                    ),
            );
        }
        folders = folders.child(
            div()
                .id("add-folder")
                .mt(px(4.))
                .px(px(10.))
                .py(px(5.))
                .rounded(px(6.))
                .border_1()
                .border_dashed()
                .border_color(theme.border)
                .text_color(theme.muted)
                .cursor_pointer()
                .hover(|s| s.bg(theme.surface))
                .on_click(cx.listener(|this, _, window, cx| this.pick_folders(window, cx)))
                .child("+ Add folder… or drag a folder here"),
        );
        let mut extras = card(theme);
        for (key, label) in [("system", "System files"), ("apps", "Apps")] {
            let on = config.include.iter().any(|i| i == key);
            let switch = toggle(key, on, theme).on_click(cx.listener(move |this, _, _, cx| {
                if let Some(config) = this.config.as_mut() {
                    set_include(config, key, !on);
                    cx.notify();
                }
            }));
            extras = extras.child(row(label, Some("Skipped unless you turn them on.".into()), switch, theme));
        }
        ("Choose your folders", words, vec![folders.into_any_element(), extras.into_any_element()])
    }

    fn pick_folders(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let paths = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: true,
            prompt: Some("Add".into()),
        });
        cx.spawn_in(window, async move |this, cx| {
            if let Ok(Ok(Some(paths))) = paths.await {
                let _ = this.update(cx, |this, cx| this.add_folders(paths, cx));
            }
        })
        .detach();
    }

    fn add_folders(&mut self, paths: Vec<PathBuf>, cx: &mut Context<Self>) {
        if self.at != At::Setup(Step::Folders) {
            return;
        }
        let Some(config) = self.config.as_mut() else { return };
        for path in paths.into_iter().filter(|p| p.is_dir()) {
            let path = path.to_string_lossy().into_owned();
            if !config.folders.contains(&path) {
                config.folders.push(path);
            }
        }
        cx.notify();
    }

    // The first scan and updates ----------------------------------------------------------------

    fn background_supported(&self) -> bool {
        self.background.as_ref().is_some_and(|b| b.supported)
    }

    fn scan_choice(&self) -> Scan {
        // Tonight is run by the background schedule, which not every computer has.
        if self.background_supported() { self.scan } else { Scan::Now }
    }

    fn background_wanted(&self) -> bool {
        self.background_on.unwrap_or_else(|| self.background.as_ref().is_some_and(|b| b.enabled))
    }

    fn updates_step(&mut self, theme: &Theme, cx: &mut Context<Self>) -> (&'static str, String, Vec<AnyElement>) {
        let scan = self.scan_choice();
        let mut choices = vec![
            tile("now", scan == Scan::Now, theme)
                .min_h(px(104.))
                .child(title("Start now"))
                .child(line("Search as it goes. Other apps may feel slower.", theme))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.scan = Scan::Now;
                    cx.notify();
                })),
        ];
        if self.background_supported() {
            choices.push(
                tile("tonight", scan == Scan::Tonight, theme)
                    .min_h(px(104.))
                    .child(title("Tonight"))
                    .child(line("Reads while you’re away. Leave the computer on.", theme))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.scan = Scan::Tonight;
                        cx.notify();
                    })),
            );
        }
        let row_of_tiles = if choices.len() == 1 {
            div().flex_none().flex().w(px(260.)).children(choices)
        } else {
            tiles(choices)
        };

        let mut settings = card(theme);
        if self.background_supported() {
            let on = self.background_wanted() || scan == Scan::Tonight;
            let switch = toggle("background", on, theme).on_click(cx.listener(move |this, _, _, cx| {
                this.background_on = Some(!on);
                // Without background updates there is nothing to run a scan tonight.
                if on {
                    this.scan = Scan::Now;
                }
                cx.notify();
            }));
            settings = settings.child(row(
                "Keep updating in the background",
                Some("Twice a day, even when the app is closed.".into()),
                switch,
                theme,
            ));
        }
        if let Some(config) = self.config.as_ref() {
            let on_battery = config.on_battery;
            let minutes = config.max_minutes;
            let battery = toggle("battery", on_battery, theme).on_click(cx.listener(move |this, _, _, cx| {
                if let Some(config) = this.config.as_mut() {
                    config.on_battery = !on_battery;
                    cx.notify();
                }
            }));
            let stepper_button = |id: &'static str, label: &'static str, up: bool, cx: &mut Context<Self>| {
                button(id, label, false, theme).on_click(cx.listener(move |this, _, _, cx| {
                    if let Some(config) = this.config.as_mut() {
                        config.max_minutes = step_minutes(config.max_minutes, up);
                        cx.notify();
                    }
                }))
            };
            let time = if minutes < 0.5 { "no limit".to_string() } else { format!("{minutes:.0} min") };
            let stepper = div()
                .flex()
                .flex_none()
                .items_center()
                .gap(px(6.))
                .child(stepper_button("less", "−", false, cx))
                .child(div().w(px(56.)).flex().justify_center().child(time))
                .child(stepper_button("more", "+", true, cx));
            settings = settings.child(row("Update on battery power", None, battery, theme)).child(row(
                "Stop each update after",
                Some("A long one picks up next time.".into()),
                stepper,
                theme,
            ));
        }
        (
            "The first scan",
            "It reads everything once. Later updates read only what changed.".into(),
            vec![row_of_tiles.into_any_element(), settings.into_any_element()],
        )
    }

    // Ready -------------------------------------------------------------------------------------

    fn ready_step(&mut self, theme: &Theme, cx: &mut Context<Self>) -> (&'static str, String, Vec<AnyElement>) {
        let shortcut = Shortcut::parse(&Settings::get(cx).shortcut).map(|s| s.display()).unwrap_or_default();
        let recording = self.recording_shortcut;
        let key = button(
            "record",
            if recording { "Press the new keys… (Esc to cancel)".to_string() } else { shortcut.clone() },
            false,
            theme,
        )
        .on_click(cx.listener(|this, _, window, cx| {
            this.recording_shortcut = !this.recording_shortcut;
            this.shortcut_error = None;
            this.focus.focus(window, cx);
            cx.notify();
        }));
        let at_login = Settings::get(cx).open_at_login;
        let login = toggle("login", at_login, theme).on_click(cx.listener(move |this, _, _, cx| this.set_open_at_login(!at_login, cx)));
        let mut body = vec![
            card(theme)
                .child(row("Shortcut", Some("Opens search from any app.".into()), key, theme))
                .child(row("Open at login", Some("Starts evsearch when you log in.".into()), login, theme))
                .into_any_element(),
        ];
        let problems = [
            self.shortcut_error.clone(),
            self.shortcut_error.is_none().then(|| crate::shortcut_problem(cx)).flatten(),
            self.login_error.clone(),
            self.finish_error.clone(),
        ];
        for problem in problems.into_iter().flatten() {
            body.push(div().flex_none().max_w(px(CARD_WIDTH)).text_color(theme.red).child(problem).into_any_element());
        }
        ("Ready to search", format!("Press {shortcut} in any app."), body)
    }

    pub(super) fn record_shortcut(&mut self, keystroke: &Keystroke, cx: &mut Context<Self>) {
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

    fn choices(&self) -> Option<Choices> {
        let config = self.config.as_ref()?;
        let wanted = self.rerank_wanted();
        let rerank = self.rerank.as_ref().filter(|r| r.supported && r.enabled != wanted).map(|_| wanted);
        Some(Choices {
            folders: config.folders.clone(),
            include: config.include.clone(),
            scan: self.scan_choice(),
            background: self.background_wanted(),
            on_battery: config.on_battery,
            max_minutes: config.max_minutes,
            rerank,
            engine: self.engine.clone().filter(|_| !self.own_model),
        })
    }

    /// Saves what was picked, then opens search. The engine, the reranker and the first scan
    /// carry on after this window has closed.
    pub(super) fn finish(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.finishing {
            return;
        }
        let Some(choices) = self.choices() else {
            self.finish_error = Some("Search is still starting. Try again in a moment.".into());
            return cx.notify();
        };
        self.finishing = true;
        self.finish_error = None;
        cx.notify();
        let client = AppState::client(cx);
        let settings = Settings::get(cx).clone();
        let save = {
            let (client, choices) = (client.clone(), choices.clone());
            cx.background_executor().spawn(async move { flow::save(&client, &choices) })
        };
        cx.spawn_in(window, async move |this, cx| {
            let saved = save.await;
            let _ = this.update_in(cx, |this, window, cx| {
                this.finishing = false;
                match saved {
                    Ok(()) => {
                        carry_on(client, settings, choices, cx);
                        window.remove_window();
                        cx.defer(crate::window::show_launcher);
                    }
                    Err(err) => this.finish_error = Some(err),
                }
                cx.notify();
            });
        })
        .detach();
    }
}

struct Running {
    client: Client,
    settings: Settings,
}

impl Host for Running {
    fn sleep(&self, time: Duration) {
        std::thread::sleep(time);
    }

    fn restart_server(&self) {
        if crate::server::is_ours() {
            crate::server::stop_ours();
            crate::server::ensure_running(&self.client, &self.settings);
        }
    }
}

/// Runs what's left of setup on its own thread: it can take as long as a PyTorch download.
/// Problems end up on the Settings window's first page.
fn carry_on(client: Client, settings: Settings, choices: Choices, cx: &mut gpui::App) {
    let (done, problems) = futures::channel::oneshot::channel();
    std::thread::spawn(move || {
        let host = Running { client: client.clone(), settings };
        let _ = done.send(flow::follow_up(&client, &choices, &host));
    });
    cx.spawn(async move |cx| {
        let problems = problems.await.unwrap_or_default();
        cx.update(|cx| {
            AppState::refresh(cx);
            if !problems.is_empty() {
                log::warn!("setup: {}", problems.join("; "));
                AppState::entity(cx).update(cx, |state, cx| {
                    state.setup_problems = problems;
                    cx.notify();
                });
                crate::window::open_settings(Some(crate::settings_view::Page::Setup), cx);
            }
        });
    })
    .detach();
}

fn set_include(config: &mut WatchConfig, what: &str, on: bool) {
    config.include.retain(|i| i != what);
    if on {
        config.include.push(what.to_string());
    }
}

/// "5.2", or "5" for a whole number.
fn gigabytes(size: f64) -> String {
    let text = format!("{size:.1}");
    text.strip_suffix(".0").map(str::to_string).unwrap_or(text)
}

// Pieces ------------------------------------------------------------------------------------------

const BOX: [&str; 9] = [
    ".........", ".#######.", ".#.....#.", ".#.###.#.", ".#.###.#.", ".#.###.#.", ".#.....#.", ".#######.", ".........",
];
const PLUG: [&str; 9] = [
    "..#...#..", "..#...#..", ".#######.", ".#.....#.", ".#.....#.", "..#...#..", "...###...", "....#....", "....#....",
];

/// A big square choice.
fn tile(id: &'static str, on: bool, theme: &Theme) -> Stateful<gpui::Div> {
    div()
        .id(id)
        // Equal halves, however long their words are.
        .flex_1()
        .min_w_0()
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .gap(px(7.))
        .min_h(px(166.))
        .p(px(12.))
        .rounded(px(12.))
        .border_2()
        .border_color(if on { theme.accent } else { theme.border })
        .bg(if on { theme.accent_bg } else { field_background(theme) })
        .cursor_pointer()
        .when(!on, |t| t.hover(|s| s.border_color(theme.faint)))
}

fn tiles(tiles: Vec<Stateful<gpui::Div>>) -> gpui::Div {
    div().flex_none().flex().gap(px(10.)).w(px(CARD_WIDTH)).children(tiles)
}

fn title(text: &'static str) -> gpui::Div {
    div().text_size(px(16.)).font_weight(FontWeight::BOLD).child(text)
}

fn line(text: impl Into<SharedString>, theme: &Theme) -> gpui::Div {
    div().w_full().text_center().text_color(theme.muted).child(text.into())
}

fn small(text: impl Into<SharedString>, theme: &Theme) -> gpui::Div {
    div().text_size(px(11.)).text_color(theme.faint).child(text.into())
}

fn icon(rows: &[&str; 9], color: Hsla, theme: &Theme) -> gpui::Div {
    let mut icon = div().flex().flex_col().gap(px(1.));
    for line in rows {
        let mut row = div().flex().gap(px(1.));
        for c in line.chars() {
            let fill = if c == '#' { color } else { theme.surface.opacity(0.35) };
            row = row.child(div().size(px(7.)).rounded(px(1.5)).bg(fill));
        }
        icon = icon.child(row);
    }
    icon
}

/// How fast an engine is, in twelve bars.
fn bars(filled: usize, color: Hsla, theme: &Theme) -> gpui::Div {
    let mut bars = div().flex().gap(px(2.));
    for i in 0..12 {
        bars = bars.child(div().w(px(8.)).h(px(22.)).rounded(px(2.)).bg(if i < filled { color } else { theme.surface }));
    }
    bars
}

fn card(theme: &Theme) -> gpui::Div {
    div()
        .flex_none()
        .flex()
        .flex_col()
        .gap(px(2.))
        .w(px(CARD_WIDTH))
        .px(px(12.))
        .py(px(8.))
        .rounded(px(10.))
        .border_1()
        .border_color(theme.border)
        .bg(field_background(theme))
}

fn row(label: &'static str, hint: Option<String>, control: impl IntoElement, theme: &Theme) -> gpui::Div {
    div()
        .flex()
        .items_center()
        .gap(px(12.))
        .py(px(5.))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .child(label)
                .children(hint.map(|hint| div().text_size(px(11.5)).text_color(theme.faint).child(hint))),
        )
        .child(div().flex_none().child(control))
}

/// The reranker, acted out: found fast, read one by one, then put in order.
fn example(demo: Demo, theme: &Theme) -> gpui::Div {
    const ORDINALS: [&str; 4] = ["1st", "2nd", "3rd", "4th"];
    const ROW: f32 = 34.;
    const STEP: f32 = 39.;
    let mut list = div().relative().h(px(152.));
    for (i, (name, words, to)) in flow::HITS.iter().enumerate() {
        let reading = match demo {
            Demo::Reading(row, along) if row == i => Some(along),
            _ => None,
        };
        let sorted = matches!(demo, Demo::Sorted(_));
        let best = sorted && *to == 0;
        let note = if sorted && *to != i {
            format!("was {}", ORDINALS[i])
        } else if sorted && words.is_none() {
            "stays".into()
        } else {
            String::new()
        };
        let middle: AnyElement = match words {
            Some(words) => div().flex_1().min_w_0().truncate().text_size(px(12.)).text_color(theme.muted).child(*words).into_any_element(),
            None => thumbnail().into_any_element(),
        };
        let border = if best { theme.green } else if reading.is_some() { theme.accent } else { theme.border };
        list = list.child(
            div()
                .id(ElementId::from(("hit", i)))
                .absolute()
                .left_0()
                .right_0()
                .top(px(flow::demo_position(i, demo) * STEP))
                .h(px(ROW))
                .flex()
                .items_center()
                .gap(px(8.))
                .px(px(10.))
                .rounded(px(8.))
                .border_1()
                .border_color(border)
                .bg(if reading.is_some() { theme.accent_bg } else { field_background(theme) })
                .overflow_hidden()
                .when_some(reading, |row, along| {
                    row.child(
                        div()
                            .absolute()
                            .top_0()
                            .bottom_0()
                            .w(px(36.))
                            .left(px(-36. + along * (CARD_WIDTH + 36.)))
                            .bg(theme.accent.opacity(0.28)),
                    )
                })
                .when(best, |row| row.child(div().absolute().left_0().top_0().bottom_0().w(px(3.)).bg(theme.green)))
                .child(div().size(px(8.)).flex_none().rounded(px(2.)).bg(theme.orange))
                .child(div().w(px(92.)).flex_none().font_weight(FontWeight::SEMIBOLD).text_size(px(12.)).child(*name))
                .child(middle)
                .child(div().ml_auto().flex_none().text_size(px(11.)).text_color(theme.faint).child(note)),
        );
    }
    let step = match demo {
        Demo::Found => "1. Found fast, in a rough order",
        Demo::Reading(..) => "2. Reading each one next to your words",
        Demo::Sorted(_) => "3. Closest answer on top",
    };
    div()
        .flex_none()
        .w(px(CARD_WIDTH))
        .flex()
        .flex_col()
        .gap(px(6.))
        .child(
            div()
                .px(px(12.))
                .py(px(7.))
                .rounded(px(8.))
                .border_1()
                .border_color(theme.border)
                .bg(theme.bg)
                .text_size(px(15.))
                .child("did the rent go through"),
        )
        .child(list)
        .child(div().flex().justify_center().text_size(px(12.)).text_color(theme.accent).child(step))
}

/// A tiny picture for the photo among the results.
fn thumbnail() -> gpui::Div {
    let mut picture = div().flex().flex_col().flex_none();
    for line in ["ssyy", "sssy", "bbbb", "bddb"] {
        let mut row = div().flex();
        for c in line.chars() {
            let color = match c {
                's' => 0x9ccbea,
                'y' => 0xf3d37a,
                'b' => 0x4f86b8,
                _ => 0x35628f,
            };
            row = row.child(div().size(px(6.)).bg(rgb(color)));
        }
        picture = picture.child(row);
    }
    picture
}
