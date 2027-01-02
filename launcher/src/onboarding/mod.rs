//! The first-run window: five tour screens over a moving pixel field, then the setup screens.
//! It looks like the launcher and can be skipped at any point.
//!
//! What it shows while setting up comes from the server, which may still be starting, so it
//! keeps asking. Folders, updates and the rest are saved when you leave the last screen.

mod field;
mod flow;
mod setup;

use std::cell::Cell;
use std::rc::Rc;
use std::time::{Duration, Instant};

use gpui::{
    AnyElement, App, AppContext as _, BorderStyle, Bounds, Context, Entity, FocusHandle, Focusable, FontWeight, Hsla,
    InteractiveElement, IntoElement, KeyDownEvent, MouseButton, MouseDownEvent, MouseMoveEvent, ParentElement, Pixels,
    Render, Rgba, SharedString, StatefulInteractiveElement, Styled, Subscription, Task, Window, canvas, div, point,
    prelude::FluentBuilder as _, px, quad, rgb, size,
};

use crate::api::{Background, ModelSetup, RerankSetup, Runtime, WatchConfig};
use crate::settings::Settings;
use crate::state::AppState;
use crate::text_input::{self, TextInput};
use crate::theme::Theme;

use field::{Drawing, Field, Ink};
use flow::{Scan, Step};

pub const WIDTH: f32 = 880.;
pub const HEIGHT: f32 = 560.;
const SEARCH_HEIGHT: f32 = 58.;
const FOOTER_HEIGHT: f32 = 44.;
const CAPTION_HEIGHT: f32 = 112.;
const STAGE_WIDTH: f32 = WIDTH - 34.;
const STAGE_HEIGHT: f32 = HEIGHT - SEARCH_HEIGHT - 14. - CAPTION_HEIGHT - FOOTER_HEIGHT - 2.;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum At {
    Tour(usize),
    Setup(Step),
}

/// What the server's word on the reranker goes by.
#[derive(Clone, Debug, Default, PartialEq)]
struct RerankFor {
    engine: Option<String>,
    checked: bool,
    running: bool,
}

pub struct Onboarding {
    at: At,
    focus: FocusHandle,

    // The tour.
    field: Field,
    search: Entity<TextInput>,
    /// What the screen last typed by itself; anything else in the field was typed by hand.
    typed: String,
    by_hand: bool,
    drawn: Instant,
    stage: Rc<Cell<Bounds<Pixels>>>,

    // What the server says.
    runtime: Option<Runtime>,
    model: Option<ModelSetup>,
    rerank: Option<RerankSetup>,
    /// What the answer above was asked for, to ask again when that changes.
    rerank_for: RerankFor,
    background: Option<Background>,
    config: Option<WatchConfig>,
    /// A speed check was asked for, so it isn't asked for twice.
    check_asked: bool,

    // What has been picked.
    own_model: bool,
    model_url: Entity<TextInput>,
    model_name: Entity<TextInput>,
    model_key: Entity<TextInput>,
    model_message: Option<String>,
    /// The server's warning that text would leave this computer.
    model_consent: Option<String>,
    model_busy: bool,
    engine: Option<String>,
    show_engines: bool,
    rerank_on: Option<bool>,
    rerank_since: Instant,
    scan: Scan,
    background_on: Option<bool>,
    recording_shortcut: bool,
    shortcut_error: Option<String>,
    login_error: Option<String>,
    finishing: bool,
    finish_error: Option<String>,

    _poll: Task<()>,
    _subscriptions: Vec<Subscription>,
}

impl Onboarding {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let search = cx.new(|cx| TextInput::new("Search your files", cx).with_text_size(px(19.)));
        let input = |placeholder: &'static str, cx: &mut Context<Self>| {
            cx.new(|cx| TextInput::new(placeholder, cx).with_text_size(px(13.)))
        };
        let model_url = input("http://localhost:11434", cx);
        let model_name = input("nomic-embed-text", cx);
        let model_key = cx.new(|cx| TextInput::new("Only for cloud services", cx).with_text_size(px(13.)).masked());

        let mut subscriptions = vec![
            cx.observe_global::<Settings>(|_, cx| cx.notify()),
            cx.observe_window_appearance(window, |_, _, cx| {
                let choice = Settings::get(cx).theme;
                if Theme::sync(choice, cx) {
                    cx.notify();
                }
            }),
            cx.on_release(|_, cx| crate::window::onboarding_closed(cx)),
            cx.subscribe(&search, |this, search, _: &text_input::Changed, cx| {
                let text = search.read(cx).text().to_string();
                if text != this.typed {
                    this.by_hand = true;
                    this.field.set_query(&text);
                    cx.notify();
                }
            }),
        ];
        // A yes to sending text is for the address, model and key that were on screen.
        for field in [&model_url, &model_name, &model_key] {
            subscriptions.push(cx.subscribe(field, |this, _, _: &text_input::Changed, cx| {
                this.model_consent = None;
                this.model_message = None;
                cx.notify();
            }));
        }

        let focus = cx.focus_handle();
        focus.focus(window, cx);
        let mut this = Self {
            at: At::Tour(0),
            focus,
            field: Field::new(cx.reduce_motion()),
            search,
            typed: String::new(),
            by_hand: false,
            drawn: Instant::now(),
            stage: Rc::default(),
            runtime: None,
            model: None,
            rerank: None,
            rerank_for: RerankFor::default(),
            background: None,
            config: None,
            check_asked: false,
            own_model: false,
            model_url,
            model_name,
            model_key,
            model_message: None,
            model_consent: None,
            model_busy: false,
            engine: None,
            show_engines: false,
            rerank_on: None,
            rerank_since: Instant::now(),
            scan: Scan::Now,
            background_on: None,
            recording_shortcut: false,
            shortcut_error: None,
            login_error: None,
            finishing: false,
            finish_error: None,
            _poll: Task::ready(()),
            _subscriptions: subscriptions,
        };
        this.field.set_size(STAGE_WIDTH, STAGE_HEIGHT);
        this._poll = this.poll(cx);
        this
    }

    /// Keeps asking the server for what the setup screens show. The engine's speed check starts
    /// here, as soon as there's a server, so that it runs while the tour is read.
    fn poll(&mut self, cx: &mut Context<Self>) -> Task<()> {
        cx.spawn(async move |this, cx| {
            loop {
                let Ok((client, need_config, need_model, need_rerank, need_background)) = this.update(cx, |this, cx| {
                    (
                        AppState::client(cx),
                        this.config.is_none(),
                        this.model.is_none(),
                        this.rerank_question(),
                        this.background.is_none(),
                    )
                }) else {
                    break;
                };
                let (runtime, config, model, rerank, background) = cx
                    .background_executor()
                    .spawn(async move {
                        (
                            client.runtime().ok(),
                            need_config.then(|| client.watch_config().ok()).flatten(),
                            need_model.then(|| client.model_setup().ok()).flatten(),
                            need_rerank.and_then(|q| Some((client.rerank_setup(q.engine.as_deref()).ok()?, q))),
                            need_background.then(|| client.background().ok()).flatten(),
                        )
                    })
                    .await;
                let updated = this.update(cx, |this, cx| {
                    let mut changed = false;
                    if let Some(runtime) = runtime {
                        this.got_runtime(runtime, cx);
                        changed = true;
                    }
                    if let Some(config) = config {
                        this.config = Some(config.config);
                        changed = true;
                    }
                    if let Some(model) = model {
                        this.own_model = model.own;
                        this.model = Some(model);
                        changed = true;
                    }
                    if let Some((rerank, question)) = rerank {
                        this.rerank = Some(rerank);
                        this.rerank_for = question;
                        changed = true;
                    }
                    if background.is_some() {
                        this.background = background;
                        changed = true;
                    }
                    if changed {
                        cx.notify();
                    }
                });
                if updated.is_err() {
                    break;
                }
                cx.background_executor().timer(Duration::from_secs(1)).await;
            }
        })
    }

    /// What to ask about the reranker now, if anything. The answer depends on the engine and on the
    /// speed check, and on the card's free memory, which is looked at again while it's on screen.
    fn rerank_question(&self) -> Option<RerankFor> {
        let question = RerankFor {
            engine: self.engine.clone().filter(|_| !self.own_model),
            checked: self.runtime.as_ref().is_some_and(|r| r.checked),
            running: self.runtime.as_ref().is_some_and(|r| r.running),
        };
        let on_screen = self.at == At::Setup(Step::Rerank);
        (on_screen || self.rerank.is_none() || self.rerank_for != question).then_some(question)
    }

    fn got_runtime(&mut self, runtime: Runtime, cx: &mut Context<Self>) {
        let check = runtime.supported && !runtime.checked && !runtime.running && runtime.error.is_none();
        // A model of your own needs no engine, so there is nothing to time.
        if check && !self.check_asked && !self.own_model && !cfg!(target_os = "macos") {
            self.check_speed(cx);
        }
        self.runtime = Some(runtime);
    }

    fn check_speed(&mut self, cx: &mut Context<Self>) {
        self.check_asked = true;
        let client = AppState::client(cx);
        cx.background_executor()
            .spawn(async move {
                // What happens shows in the next runtime report.
                if let Err(err) = client.start_runtime_check() {
                    log::warn!("couldn't start the speed check: {err}");
                }
            })
            .detach();
    }

    // Moving between screens -------------------------------------------------------------------

    fn steps(&self) -> Vec<Step> {
        flow::steps(cfg!(target_os = "macos"), self.own_model, self.runtime.as_ref())
    }

    fn go(&mut self, at: At, window: &mut Window, cx: &mut Context<Self>) {
        self.at = at;
        self.recording_shortcut = false;
        self.finish_error = None;
        self.focus.focus(window, cx);
        match at {
            At::Tour(screen) => {
                self.field.show(screen);
                self.by_hand = false;
                self.typed.clear();
                self.search.update(cx, |search, cx| search.set_text("", cx));
                self.drawn = Instant::now();
            }
            At::Setup(Step::Rerank) => self.rerank_since = Instant::now(),
            At::Setup(_) => {}
        }
        cx.notify();
    }

    fn next(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        match self.at {
            At::Tour(screen) if screen + 1 < field::SCREENS.len() => self.go(At::Tour(screen + 1), window, cx),
            At::Tour(_) => self.go(At::Setup(Step::Model), window, cx),
            At::Setup(Step::Model) => self.leave_model(window, cx),
            At::Setup(Step::Engine) => {
                self.apply_engine(cx);
                self.forward(window, cx);
            }
            At::Setup(Step::Ready) => self.finish(window, cx),
            At::Setup(_) => self.forward(window, cx),
        }
    }

    /// The setup screen after this one.
    fn forward(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let At::Setup(step) = self.at else { return };
        let steps = self.steps();
        let next = steps.iter().position(|s| *s == step).and_then(|i| steps.get(i + 1));
        self.go(At::Setup(next.copied().unwrap_or(Step::Ready)), window, cx);
    }

    fn back(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        match self.at {
            At::Tour(screen) => {
                if screen > 0 {
                    self.go(At::Tour(screen - 1), window, cx);
                }
            }
            At::Setup(step) => {
                let steps = self.steps();
                let at = steps.iter().position(|s| *s == step).unwrap_or(0);
                match at.checked_sub(1) {
                    Some(i) => self.go(At::Setup(steps[i]), window, cx),
                    None => self.go(At::Tour(field::SCREENS.len() - 1), window, cx),
                }
            }
        }
    }

    fn skip(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        match self.at {
            At::Tour(_) => self.go(At::Setup(Step::Model), window, cx),
            At::Setup(Step::Ready) => {}
            At::Setup(_) => self.go(At::Setup(Step::Ready), window, cx),
        }
    }

    fn on_key_down(&mut self, event: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        if self.recording_shortcut {
            cx.stop_propagation();
            self.record_shortcut(&event.keystroke, cx);
            return;
        }
        let keystroke = &event.keystroke;
        let typing = [&self.search, &self.model_url, &self.model_name, &self.model_key]
            .iter()
            .any(|input| input.focus_handle(cx).is_focused(window));
        if keystroke.modifiers.secondary(cx) {
            match keystroke.key.as_str() {
                "w" => window.remove_window(),
                "i" if matches!(self.at, At::Tour(_)) => self.go(At::Tour(field::PICTURE_SCREEN), window, cx),
                _ => return,
            }
        } else if keystroke.modifiers.modified() {
            return;
        } else {
            match keystroke.key.as_str() {
                "escape" => self.skip(window, cx),
                "enter" => self.next(window, cx),
                "left" if !typing => self.back(window, cx),
                "right" if !typing => self.next(window, cx),
                _ => return,
            }
        }
        cx.stop_propagation();
    }

    // Drawing -----------------------------------------------------------------------------------

    fn search_row(&mut self, theme: &Theme, cx: &mut Context<Self>) -> AnyElement {
        let row = div()
            .h(px(SEARCH_HEIGHT))
            .flex_none()
            .flex()
            .items_center()
            .gap(px(12.))
            .px(px(18.))
            .border_b_1()
            .border_color(theme.border_soft)
            .on_mouse_down(MouseButton::Left, |_, window, _| window.start_window_move())
            .child(div().text_size(px(20.)).text_color(theme.faint).child("⌕"));
        let still = |text: String, color: Hsla| div().flex_1().text_size(px(19.)).text_color(color).child(text);
        match self.at {
            At::Setup(step) => {
                let steps = self.steps();
                let n = steps.iter().position(|s| *s == step).unwrap_or(0) + 1;
                row.child(still(format!("Set up evsearch · {n} of {}", steps.len()), theme.faint)).into_any_element()
            }
            At::Tour(screen) => {
                let picture = screen == field::PICTURE_SCREEN && field::picture_phase(self.field.age()).0 == field::Phase::Picture;
                let middle: AnyElement = if screen == field::SEARCH_SCREEN {
                    // Clicking in the field shouldn't drag the window.
                    div()
                        .flex()
                        .flex_1()
                        .min_w_0()
                        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                        .child(self.search.clone())
                        .into_any_element()
                } else if screen == field::PICTURE_SCREEN && !picture {
                    still(self.typed.clone(), theme.text).into_any_element()
                } else if picture {
                    still(String::new(), theme.faint).into_any_element()
                } else {
                    still("Search your files".into(), theme.faint).into_any_element()
                };
                row.when(picture, |row| {
                    row.child(
                        div()
                            .px(px(8.))
                            .py(px(3.))
                            .rounded(px(6.))
                            .bg(theme.accent_bg)
                            .text_color(theme.accent)
                            .text_size(px(12.))
                            .child("Picture: sunset.jpg"),
                    )
                })
                .child(middle)
                .child(
                    div()
                        .id("by-picture")
                        .flex()
                        .flex_none()
                        .items_center()
                        .gap(px(6.))
                        .px(px(10.))
                        .py(px(5.))
                        .rounded(px(6.))
                        .border_1()
                        .border_color(theme.border)
                        .text_size(px(12.))
                        .text_color(theme.muted)
                        .cursor_pointer()
                        .hover(|s| s.bg(theme.surface))
                        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                        .on_click(cx.listener(|this, _, window, cx| this.go(At::Tour(field::PICTURE_SCREEN), window, cx)))
                        .child(kbd(theme, &crate::launcher::shortcut_label("secondary-i")))
                        .child("Search by picture…"),
                )
                .into_any_element()
            }
        }
    }

    fn tour(&mut self, screen: usize, theme: &Theme, window: &mut Window, cx: &mut Context<Self>) -> gpui::Div {
        // Move the field on to now.
        let seconds = self.drawn.elapsed().as_secs_f32().min(0.1);
        self.drawn = Instant::now();
        self.field.advance(seconds);
        if !self.by_hand {
            // With no motion, a screen starts where its typing ends.
            let age = if cx.reduce_motion() { 4.0 } else { self.field.age() };
            if let Some(text) = field::autotype(screen, age)
                && text != self.typed
            {
                self.typed = text.clone();
                self.field.set_query(&text);
                self.search.update(cx, |search, cx| search.set_text(text, cx));
            }
        }
        let drawing = self.field.draw();
        if !cx.reduce_motion() {
            window.request_animation_frame();
        }

        let inks = Inks::of(theme);
        let (title, words) = field::SCREENS[screen];
        div()
            .flex_1()
            .min_h_0()
            .flex()
            .flex_col()
            .child(self.stage(drawing, screen, theme, inks, cx))
            .child(
                div()
                    .h(px(CAPTION_HEIGHT))
                    .flex_none()
                    .flex()
                    .flex_col()
                    .items_center()
                    .pt(px(12.))
                    .px(px(20.))
                    .gap(px(4.))
                    .text_center()
                    .child(div().text_size(px(24.)).font_weight(FontWeight::SEMIBOLD).child(title))
                    .child(div().max_w(px(660.)).text_size(px(14.)).text_color(theme.muted).child(words)),
            )
    }

    fn stage(&mut self, drawing: Drawing, screen: usize, theme: &Theme, inks: Inks, cx: &mut Context<Self>) -> impl IntoElement {
        let back = field_background(theme);
        let Drawing { squares, tags, labels, hit } = drawing;
        let at = self.stage.clone();
        let paint = canvas(
            move |bounds, _, _| at.set(bounds),
            move |bounds, _, window, _| {
                for s in &squares {
                    let color = inks.color(s.ink, s.alpha);
                    let area = Bounds::new(
                        point(bounds.origin.x + px(s.x - s.w / 2.), bounds.origin.y + px(s.y - s.h / 2.)),
                        size(px(s.w), px(s.h)),
                    );
                    let none = Hsla { a: 0., ..color };
                    let (fill, line) = if s.outline > 0. { (none, color) } else { (color, none) };
                    window.paint_quad(quad(area, px(s.radius), fill, px(s.outline), line, BorderStyle::Solid));
                }
            },
        )
        .absolute()
        .size_full();

        let mut stage = div()
            .id("stage")
            .relative()
            .flex_1()
            .min_h_0()
            .mt(px(14.))
            .mx(px(16.))
            .rounded(px(10.))
            .bg(back)
            .overflow_hidden()
            .on_mouse_down(MouseButton::Left, cx.listener(|this, event: &MouseDownEvent, _, cx| {
                let area = this.stage.get();
                let (x, y) = (event.position.x - area.origin.x, event.position.y - area.origin.y);
                this.field.touch(f32::from(x), f32::from(y));
                cx.notify();
            }))
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, _| {
                let area = this.stage.get();
                let (x, y) = (event.position.x - area.origin.x, event.position.y - area.origin.y);
                this.field.pointer = Some((f32::from(x), f32::from(y)));
            }))
            .on_hover(cx.listener(|this, inside: &bool, _, _| {
                if !*inside {
                    this.field.pointer = None;
                }
            }))
            .child(paint);

        for label in labels {
            stage = stage.child(
                div()
                    .absolute()
                    .left(px(label.x - 50.))
                    .top(px(label.y - 8.))
                    .w(px(100.))
                    .flex()
                    .justify_center()
                    .text_size(px(11.))
                    .text_color(theme.faint)
                    .child(label.text),
            );
        }
        for tag in tags {
            let color = inks.color(Ink::Kind(tag.kind), 1.);
            let middle = tag.x.clamp(60., STAGE_WIDTH - 60.);
            // Above its point, or below it at the top edge.
            let top = if tag.y - tag.lift - 24. < 4. { tag.y + 10. } else { tag.y - tag.lift - 24. };
            stage = stage.child(
                div().absolute().left(px(middle - 90.)).top(px(top)).w(px(180.)).flex().justify_center().child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.))
                        .px(px(7.))
                        .py(px(2.))
                        .rounded(px(6.))
                        .border_1()
                        .border_color(color)
                        .bg(back)
                        .text_size(px(12.))
                        .opacity(tag.opacity)
                        .child(div().size(px(7.)).rounded(px(1.5)).bg(color))
                        .child(tag.name),
                ),
            );
        }
        if let Some((name, kind)) = hit {
            let color = inks.color(Ink::Kind(kind), 1.);
            stage = stage.child(
                div().absolute().left_0().right_0().bottom(px(42.)).flex().justify_center().child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(9.))
                        .px(px(12.))
                        .py(px(6.))
                        .rounded(px(8.))
                        .border_1()
                        .border_color(theme.accent)
                        .bg(theme.accent_bg)
                        .child(div().size(px(10.)).rounded(px(2.)).bg(color))
                        .child(div().font_weight(FontWeight::SEMIBOLD).child(name))
                        .child(div().text_size(px(12.)).text_color(theme.muted).child("closest match")),
                ),
            );
        }
        if screen == field::SEARCH_SCREEN && (self.by_hand || self.field.age() > 2.6 || cx.reduce_motion()) {
            let mut chips = div().absolute().left_0().right_0().bottom(px(8.)).flex().justify_center().gap(px(6.));
            for words in field::CHIPS {
                chips = chips.child(
                    div()
                        .id(words)
                        .px(px(10.))
                        .py(px(4.))
                        .rounded(px(6.))
                        .border_1()
                        .border_color(theme.border)
                        .bg(back)
                        .text_size(px(12.))
                        .text_color(theme.muted)
                        .cursor_pointer()
                        .hover(|s| s.text_color(theme.text))
                        // A click on a chip isn't a touch on the field behind it.
                        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.by_hand = true;
                            this.search.update(cx, |search, cx| search.set_text(words, cx));
                        }))
                        .child(words),
                );
            }
            stage = stage.child(chips);
        }
        stage
    }

    fn footer(&mut self, theme: &Theme, cx: &mut Context<Self>) -> impl IntoElement {
        let (count, current) = match self.at {
            At::Tour(screen) => (field::SCREENS.len(), screen),
            At::Setup(step) => {
                let steps = self.steps();
                (steps.len(), steps.iter().position(|s| *s == step).unwrap_or(0))
            }
        };
        let mut dots = div().flex().gap(px(6.)).mr_auto();
        for i in 0..count {
            let dot = div().h(px(7.)).rounded(px(1.5));
            dots = dots.child(if i == current { dot.w(px(18.)).bg(theme.accent) } else { dot.w(px(7.)).bg(theme.surface) });
        }
        let plain = |id: &'static str| {
            div().id(id).flex().items_center().gap(px(5.)).px(px(10.)).py(px(5.)).rounded(px(6.)).cursor_pointer().hover(|s| s.bg(theme.surface))
        };
        let back = self.at != At::Tour(0);
        let skip = match self.at {
            At::Tour(_) => Some("Skip tour"),
            At::Setup(Step::Ready) => None,
            At::Setup(_) => Some("Skip setup"),
        };
        div()
            .h(px(FOOTER_HEIGHT))
            .flex_none()
            .flex()
            .items_center()
            .gap(px(6.))
            .pl(px(16.))
            .pr(px(10.))
            .border_t_1()
            .border_color(theme.border_soft)
            .bg(theme.panel.opacity(0.82))
            .text_size(px(12.))
            .text_color(theme.muted)
            .child(dots)
            .when(back, |row| row.child(plain("back").on_click(cx.listener(|this, _, window, cx| this.back(window, cx))).child("Back")))
            .when_some(skip, |row, label| {
                row.child(
                    plain("skip")
                        .on_click(cx.listener(|this, _, window, cx| this.skip(window, cx)))
                        .child(kbd(theme, "esc"))
                        .child(label),
                )
            })
            .child(
                div()
                    .id("next")
                    .px(px(12.))
                    .py(px(5.))
                    .rounded(px(6.))
                    .bg(theme.accent)
                    .text_color(if theme.dark { rgb(0x1b1f26).into() } else { gpui::white() })
                    .font_weight(FontWeight::SEMIBOLD)
                    .cursor_pointer()
                    .hover(|s| s.opacity(0.9))
                    .on_click(cx.listener(|this, _, window, cx| this.next(window, cx)))
                    .child(self.next_label(cx)),
            )
    }

    fn next_label(&self, cx: &App) -> SharedString {
        match self.at {
            At::Tour(screen) if screen + 1 == field::SCREENS.len() => "Set up ↵".into(),
            At::Setup(Step::Ready) if self.finishing => "Saving…".into(),
            At::Setup(Step::Ready) => "Open search ↵".into(),
            At::Setup(Step::Model) if self.model_busy => "Connecting…".into(),
            At::Setup(Step::Model) if self.sends_text_away(cx) => "Send text there ↵".into(),
            _ => "Next ↵".into(),
        }
    }
}

impl Focusable for Onboarding {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl Render for Onboarding {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = Theme::get(cx).clone();
        let row = self.search_row(&theme, cx);
        let body: AnyElement = match self.at {
            At::Tour(screen) => self.tour(screen, &theme, window, cx).into_any_element(),
            At::Setup(step) => self.setup(step, &theme, window, cx),
        };
        // Where the system blurs what's behind the window, let a little of it through.
        let back = if cfg!(target_os = "linux") { theme.bg } else { theme.bg.opacity(0.84) };
        div()
            .id("onboarding")
            .track_focus(&self.focus)
            .key_context("Onboarding")
            .on_key_down(cx.listener(Self::on_key_down))
            .size_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .rounded(px(12.))
            .border_1()
            .border_color(theme.border)
            .bg(back)
            .text_color(theme.text)
            .text_size(px(13.))
            .child(row)
            .child(body)
            .child(self.footer(&theme, cx))
    }
}

fn kbd(theme: &Theme, keys: &str) -> impl IntoElement {
    div()
        .px(px(4.))
        .rounded(px(4.))
        .border_1()
        .border_color(theme.border)
        .text_size(px(11.))
        .text_color(theme.faint)
        .child(keys.to_string())
}

/// The sunken surface behind the field, tiles and cards.
fn field_background(theme: &Theme) -> Hsla {
    if theme.dark { rgb(0x1b1f26).into() } else { rgb(0xf1f1f3).into() }
}

/// The field's colours in this theme.
#[derive(Clone, Copy)]
struct Inks([Rgba; 6]);

impl Inks {
    fn of(theme: &Theme) -> Self {
        // Four kinds of file, what you search with, and the quiet rest.
        let hex: [u32; 6] = if theme.dark {
            [0x74ade8, 0xd0965f, 0xb477cf, 0xa1c181, 0xeef4ff, 0x8a90a0]
        } else {
            [0x3f57bd, 0xb05f1c, 0x8b35a5, 0x417036, 0x242529, 0x8d8e96]
        };
        Inks(hex.map(rgb))
    }

    fn color(&self, ink: Ink, alpha: f32) -> Hsla {
        let mut color = match ink {
            Ink::Kind(kind) => self.0[kind % 4],
            Ink::Query => self.0[4],
            Ink::Dim => self.0[5],
            Ink::Rgb(hex) => rgb(hex),
            Ink::Mix(weights) => {
                let mut mix = Rgba { r: 0., g: 0., b: 0., a: 1. };
                for (weight, part) in weights.iter().zip(self.0) {
                    mix.r += weight * part.r;
                    mix.g += weight * part.g;
                    mix.b += weight * part.b;
                }
                mix
            }
        };
        color.a = alpha;
        color.into()
    }
}
