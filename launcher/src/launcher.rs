//! The launcher window: a search field, filter chips, grouped results with a preview, and the
//! Watch status line. Mockup A in the approved designs.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use gpui::{
    AnyElement, App, AppContext as _, ClipboardItem, Context, Entity, ExternalPaths, FocusHandle, Focusable,
    FontWeight, HighlightStyle, Image, ImageFormat, InteractiveElement, IntoElement, KeyBinding,
    ObjectFit, ParentElement, PathPromptOptions, Render, ScrollHandle, SharedString, StatefulInteractiveElement,
    Styled, StyledImage as _, StyledText, Subscription, Task, Window, actions, div, img, prelude::FluentBuilder as _, px,
    relative,
};

use crate::api::{ApiError, Hit, SearchRequest, SimilarRequest};
use crate::excerpt::{self, Excerpt};
use crate::results::{self, Filter, Row, WatchTone};
use crate::settings::Settings;
use crate::state::AppState;
use crate::text_input::{self, TextInput};
use crate::theme::Theme;

actions!(
    launcher,
    [
        SelectNext,
        SelectPrev,
        OpenSelected,
        RevealSelected,
        CopyPath,
        Dismiss,
        PickImage,
        FindSimilar,
        ToggleActions,
        NextFilter,
        PrevFilter,
        OpenSettings,
    ]
);

pub const CONTEXT: &str = "Launcher";
pub const WIDTH: f32 = 880.;
pub const HEIGHT: f32 = 560.;

pub fn bind_keys(cx: &mut App) {
    cx.bind_keys([
        KeyBinding::new("down", SelectNext, Some(CONTEXT)),
        KeyBinding::new("up", SelectPrev, Some(CONTEXT)),
        KeyBinding::new("ctrl-n", SelectNext, Some(CONTEXT)),
        KeyBinding::new("ctrl-p", SelectPrev, Some(CONTEXT)),
        KeyBinding::new("enter", OpenSelected, Some(CONTEXT)),
        KeyBinding::new(crate::text_input::keys("secondary-enter"), RevealSelected, Some(CONTEXT)),
        KeyBinding::new(crate::text_input::keys("secondary-c"), CopyPath, Some(CONTEXT)),
        KeyBinding::new("escape", Dismiss, Some(CONTEXT)),
        KeyBinding::new(crate::text_input::keys("secondary-i"), PickImage, Some(CONTEXT)),
        KeyBinding::new(crate::text_input::keys("secondary-d"), FindSimilar, Some(CONTEXT)),
        KeyBinding::new(crate::text_input::keys("secondary-k"), ToggleActions, Some(CONTEXT)),
        KeyBinding::new("tab", NextFilter, Some(CONTEXT)),
        KeyBinding::new("shift-tab", PrevFilter, Some(CONTEXT)),
        KeyBinding::new(crate::text_input::keys("secondary-,"), OpenSettings, Some(CONTEXT)),
    ]);
}

/// How long to wait after the last key before searching.
const DEBOUNCE: Duration = Duration::from_millis(150);
/// How long the first order is on screen before asking for the reranked one, so that a pause
/// between two words doesn't start the graphics card.
const RERANK_DELAY: Duration = Duration::from_millis(300);
/// After this long, say that the model is loading.
const SLOW: Duration = Duration::from_millis(900);
const LIST_THUMB: u32 = 96;
const GRID_THUMB: u32 = 320;
const PREVIEW_THUMB: u32 = 512;
const GRID_COLUMNS: usize = 4;

/// What the search is by, besides the typed words.
#[derive(Clone, Debug, PartialEq)]
pub enum QueryBy {
    Text,
    /// Search by a picture on disk.
    Image(PathBuf),
    /// Things like one result.
    Similar { path: String, chunk_index: i64, name: String },
}

#[derive(Clone, Debug)]
enum Status {
    Idle,
    Searching { started: Instant, slow: bool },
    Done,
    Failed(String),
}

enum Thumb {
    Loading,
    Ready(Arc<Image>),
    Failed,
}

/// Things kept between openings of the launcher, so it opens where you left it.
#[derive(Clone, Default)]
pub struct Remembered {
    pub query: String,
    pub by: Option<QueryBy>,
    pub filter: Option<Filter>,
}

impl gpui::Global for Remembered {}

pub struct Launcher {
    input: Entity<TextInput>,
    focus: FocusHandle,
    by: QueryBy,
    filter: Filter,
    /// Hits of the last search across all kinds, for the chips' counts.
    all_hits: Vec<Hit>,
    /// The hits on screen (a filtered search when a chip other than All is on).
    hits: Vec<Hit>,
    rows: Vec<Row>,
    grid: Vec<usize>,
    weak_count: usize,
    show_weak: bool,
    /// Index into `rows` (list) or `grid` (grid).
    selected: usize,
    status: Status,
    search_seq: u64,
    search_task: Option<Task<()>>,
    thumbs: HashMap<(String, u32), Thumb>,
    /// Width and height of each loaded picture, by thumbnail address.
    thumb_sizes: HashMap<String, (u32, u32)>,
    /// Lines read from text and code files for the preview. None: not readable text.
    excerpts: HashMap<(String, i64), Option<Excerpt>>,
    scroll: ScrollHandle,
    show_actions: bool,
    notice: Option<String>,
    _subscriptions: Vec<Subscription>,
}

impl Launcher {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let input = cx.new(|cx| TextInput::new("Search your files", cx).with_text_size(px(19.)));
        let remembered = cx.try_global::<Remembered>().cloned().unwrap_or_default();
        let mut subscriptions = vec![
            cx.subscribe_in(&input, window, |this, _, _: &text_input::Changed, window, cx| {
                this.on_query_changed(window, cx)
            }),
            cx.observe(&AppState::entity(cx), |_, _, cx| cx.notify()),
            cx.observe_window_activation(window, |this, window, cx| {
                if !window.is_window_active() && !crate::window::dialog_open(cx) {
                    this.remember_now(cx);
                    crate::window::hide_launcher(window, cx);
                }
            }),
            cx.observe_window_appearance(window, |_, _, cx| {
                let choice = Settings::get(cx).theme;
                if Theme::sync(choice, cx) {
                    cx.notify();
                }
            }),
        ];
        subscriptions.push(cx.observe_global::<Settings>(|_, cx| cx.notify()));
        let mut this = Self {
            input,
            focus: cx.focus_handle(),
            by: remembered.by.clone().unwrap_or(QueryBy::Text),
            filter: remembered.filter.unwrap_or(Filter::All),
            all_hits: Vec::new(),
            hits: Vec::new(),
            rows: Vec::new(),
            grid: Vec::new(),
            weak_count: 0,
            show_weak: false,
            selected: 0,
            status: Status::Idle,
            search_seq: 0,
            search_task: None,
            thumbs: HashMap::new(),
            thumb_sizes: HashMap::new(),
            excerpts: HashMap::new(),
            scroll: ScrollHandle::new(),
            show_actions: false,
            notice: None,
            _subscriptions: subscriptions,
        };
        this.update_placeholder(cx);
        if !remembered.query.is_empty() {
            this.input.update(cx, |input, cx| {
                input.set_text(remembered.query.clone(), cx);
                input.select_all_text(cx);
            });
        } else if this.by != QueryBy::Text {
            this.search_now(cx);
        }
        let focus = this.input.focus_handle(cx);
        window.focus(&focus, cx);
        this
    }

    pub fn remember_now(&self, cx: &mut App) {
        cx.set_global(Remembered {
            query: self.input.read(cx).text().to_string(),
            by: Some(self.by.clone()),
            filter: Some(self.filter),
        });
    }

    fn update_placeholder(&mut self, cx: &mut Context<Self>) {
        let text = match &self.by {
            QueryBy::Text => "Search your files".to_string(),
            QueryBy::Image(path) => format!(
                "Like {} · add words to narrow it",
                path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
            ),
            QueryBy::Similar { name, .. } => format!("Like {name}"),
        };
        self.input.update(cx, |input, cx| input.set_placeholder(text, cx));
    }

    fn on_query_changed(&mut self, _window: &mut Window, cx: &mut Context<Self>) {
        self.notice = None;
        self.show_actions = false;
        if let QueryBy::Similar { .. } = self.by
            && !self.input.read(cx).text().is_empty()
        {
            // Typing after "find similar" starts a new word search.
            self.by = QueryBy::Text;
            self.update_placeholder(cx);
        }
        self.schedule_search(cx);
    }

    fn schedule_search(&mut self, cx: &mut Context<Self>) {
        self.search_seq += 1;
        let seq = self.search_seq;
        self.search_task = Some(cx.spawn(async move |this, cx| {
            cx.background_executor().timer(DEBOUNCE).await;
            let _ = this.update(cx, |this, cx| {
                if this.search_seq == seq {
                    this.search_now(cx);
                }
            });
        }));
    }

    fn has_query(&self, cx: &App) -> bool {
        self.by != QueryBy::Text || !self.input.read(cx).text().trim().is_empty()
    }

    /// Searches for what's in the field (and the picture, if any) under the current chip.
    fn search_now(&mut self, cx: &mut Context<Self>) {
        self.search_seq += 1;
        // Files may have changed since they were last read.
        self.excerpts.clear();
        let seq = self.search_seq;
        if !self.has_query(cx) {
            self.all_hits.clear();
            self.set_hits(Vec::new(), cx);
            self.status = Status::Idle;
            self.search_task = None;
            cx.notify();
            return;
        }
        let settings = Settings::get(cx).clone();
        let client = AppState::client(cx);
        let rerank_client = client.clone();
        let text = self.input.read(cx).text().trim().to_string();
        let filter = self.filter;
        let by = self.by.clone();
        let started = Instant::now();
        self.status = Status::Searching { started, slow: false };
        cx.notify();

        let work = cx.background_executor().spawn(async move {
            let top_k = settings.result_count;
            let request = |filter: Filter| SearchRequest {
                query: (!text.is_empty()).then(|| text.clone()),
                image: match &by {
                    QueryBy::Image(path) => Some(path.to_string_lossy().into_owned()),
                    _ => None,
                },
                formats: filter.formats(),
                scope: settings.scope.clone(),
                top_k,
                group_by_file: true,
                with_thumbnail_only: filter.shows_grid(),
                rerank: false,
            };
            let all = match &by {
                QueryBy::Similar { path, chunk_index, .. } => client.similar(&SimilarRequest {
                    path: path.clone(),
                    chunk_index: *chunk_index,
                    scope: settings.scope.clone(),
                    top_k,
                    include_same_file: false,
                    with_thumbnail_only: false,
                })?,
                _ => client.search(&request(Filter::All))?,
            };
            let shown = if filter == Filter::All || matches!(by, QueryBy::Similar { .. }) {
                None
            } else {
                Some(client.search(&request(filter))?)
            };
            // The request that would put the list on screen in a better order, if there is one.
            let (first, asked) = match &shown {
                Some(shown) => (shown, filter),
                None => (&all, Filter::All),
            };
            let again = first.rerank_available.then(|| SearchRequest { rerank: true, ..request(asked) });
            Ok::<_, ApiError>((all, shown, again))
        });

        self.search_task = Some(cx.spawn(async move |this, cx| {
            // Say so if the model is still loading.
            let slow_note = {
                let this = this.clone();
                let mut cx = cx.clone();
                cx.clone().spawn(async move |_| {
                    cx.background_executor().timer(SLOW).await;
                    let _ = this.update(&mut cx, |this, cx| {
                        if this.search_seq == seq
                            && let Status::Searching { started, .. } = this.status
                        {
                            this.status = Status::Searching { started, slow: true };
                            cx.notify();
                        }
                    });
                })
            };
            let result = work.await;
            drop(slow_note);
            let again = this.update(cx, |this, cx| {
                if this.search_seq != seq {
                    return None;
                }
                let mut next = None;
                match result {
                    Ok((all, shown, again)) => {
                        this.all_hits = all.hits.clone();
                        let hits = match shown {
                            Some(shown) => shown.hits,
                            None => all.hits.into_iter().filter(|h| filter.matches(h)).collect(),
                        };
                        this.set_hits(hits, cx);
                        this.status = Status::Done;
                        next = again;
                    }
                    Err(err) => {
                        this.status = Status::Failed(friendly_error(&err));
                        if err.is_unreachable() {
                            AppState::refresh(cx);
                        }
                    }
                }
                cx.notify();
                next
            });
            let Ok(Some(again)) = again else { return };

            // Second pass: the same search, reranked. The first order stays if anything goes wrong,
            // or if the list is already in use.
            cx.background_executor().timer(RERANK_DELAY).await;
            let wanted = this.update(cx, |this, _| this.search_seq == seq && this.untouched());
            if !matches!(wanted, Ok(true)) {
                return;
            }
            let response = cx.background_executor().spawn(async move { rerank_client.search(&again) }).await;
            let _ = this.update(cx, |this, cx| {
                if let Ok(response) = response
                    && this.search_seq == seq
                    && this.untouched()
                {
                    if filter == Filter::All {
                        this.all_hits = response.hits.clone();
                    }
                    this.set_hits(response.hits, cx);
                    cx.notify();
                }
            });
        }));
    }

    /// Whether the list is still as it arrived, so that re-sorting it moves nothing the user is
    /// looking at.
    fn untouched(&self) -> bool {
        self.selected == self.first_selectable()
            && !self.show_weak
            && !self.show_actions
            && self.scroll.offset().y > px(-8.) // Scrolled down is negative.
    }

    fn set_hits(&mut self, hits: Vec<Hit>, cx: &mut Context<Self>) {
        self.hits = hits;
        self.selected = 0;
        self.show_weak = false;
        self.rebuild_rows();
        self.selected = self.first_selectable();
        self.scroll.scroll_to_item(0);
        self.load_visible_thumbs(cx);
    }

    fn rebuild_rows(&mut self) {
        if self.filter.shows_grid() {
            let (grid, weak) = results::grid_hits(&self.hits, self.filter, self.show_weak);
            self.grid = grid;
            self.weak_count = weak;
            self.rows.clear();
        } else {
            self.rows = results::group(&self.hits, self.filter, self.show_weak);
            self.grid.clear();
            self.weak_count = self.rows.iter().find_map(|r| match r {
                Row::WeakToggle { count, .. } => Some(*count),
                _ => None,
            }).unwrap_or(0);
        }
    }

    fn first_selectable(&self) -> usize {
        if self.filter.shows_grid() { 0 } else { self.rows.iter().position(Row::selectable).unwrap_or(0) }
    }

    /// The hit under the selection, if the selection is on a hit.
    fn selected_hit(&self) -> Option<&Hit> {
        let index = if self.filter.shows_grid() {
            *self.grid.get(self.selected)?
        } else {
            match self.rows.get(self.selected)? {
                Row::Hit(i) => *i,
                _ => return None,
            }
        };
        self.hits.get(index)
    }

    fn move_selection(&mut self, forward: bool, cx: &mut Context<Self>) {
        if self.filter.shows_grid() {
            let n = self.grid.len() + usize::from(self.weak_count > 0);
            if n == 0 {
                return;
            }
            self.selected = if forward { (self.selected + 1).min(n - 1) } else { self.selected.saturating_sub(1) };
            self.scroll.scroll_to_item(self.selected / GRID_COLUMNS);
        } else {
            let mut next = self.selected;
            loop {
                let candidate = if forward { next.checked_add(1) } else { next.checked_sub(1) };
                match candidate {
                    Some(c) if c < self.rows.len() => {
                        next = c;
                        if self.rows[c].selectable() {
                            self.selected = c;
                            break;
                        }
                    }
                    _ => break,
                }
            }
            // Keep a section's heading in view when its first hit is selected.
            let target = if self.selected > 0 && !self.rows[self.selected - 1].selectable() && !forward {
                self.selected - 1
            } else {
                self.selected
            };
            self.scroll.scroll_to_item(target);
        }
        self.load_visible_thumbs(cx);
        cx.notify();
    }

    fn select_next(&mut self, _: &SelectNext, _: &mut Window, cx: &mut Context<Self>) {
        self.show_actions = false;
        self.move_selection(true, cx);
    }

    fn select_prev(&mut self, _: &SelectPrev, _: &mut Window, cx: &mut Context<Self>) {
        self.show_actions = false;
        self.move_selection(false, cx);
    }

    fn on_weak_toggle_selected(&self) -> bool {
        if self.filter.shows_grid() {
            self.selected == self.grid.len() && self.weak_count > 0
        } else {
            matches!(self.rows.get(self.selected), Some(Row::WeakToggle { .. }))
        }
    }

    fn toggle_weak(&mut self, cx: &mut Context<Self>) {
        self.show_weak = !self.show_weak;
        let keep = self.selected;
        self.rebuild_rows();
        self.selected = keep.min(self.rows.len().max(self.grid.len() + 1).saturating_sub(1));
        self.load_visible_thumbs(cx);
        cx.notify();
    }

    fn open_selected(&mut self, _: &OpenSelected, window: &mut Window, cx: &mut Context<Self>) {
        if self.on_weak_toggle_selected() {
            self.toggle_weak(cx);
            return;
        }
        let Some(hit) = self.selected_hit().cloned() else { return };
        if !hit.exists {
            self.notice = Some(format!("{} isn't there any more. It drops out of search at the next update.", hit.file_name));
            cx.notify();
            return;
        }
        let path = Path::new(&hit.file_path);
        if runs_when_opened(path) {
            // Opening a script with the system's default app can run it (on Windows a .js file
            // runs in Windows Script Host). Show it in its folder instead.
            cx.reveal_path(path);
        } else {
            cx.open_with_system(path);
        }
        self.dismiss_window(window, cx);
    }

    fn reveal_selected(&mut self, _: &RevealSelected, window: &mut Window, cx: &mut Context<Self>) {
        let Some(hit) = self.selected_hit().cloned() else { return };
        let path = PathBuf::from(&hit.file_path);
        let target = if path.exists() { path } else { PathBuf::from(&hit.folder) };
        cx.reveal_path(&target);
        self.dismiss_window(window, cx);
    }

    fn copy_path(&mut self, _: &CopyPath, _: &mut Window, cx: &mut Context<Self>) {
        if self.input.update(cx, |input, cx| input.copy_selection(cx)) {
            return;
        }
        let Some(hit) = self.selected_hit().cloned() else { return };
        cx.write_to_clipboard(ClipboardItem::new_string(hit.file_path.clone()));
        self.notice = Some(format!("Copied the path of {}", hit.file_name));
        self.show_actions = false;
        cx.notify();
    }

    fn dismiss(&mut self, _: &Dismiss, window: &mut Window, cx: &mut Context<Self>) {
        if self.show_actions {
            self.show_actions = false;
            cx.notify();
            return;
        }
        if self.by != QueryBy::Text {
            self.by = QueryBy::Text;
            self.update_placeholder(cx);
            self.search_now(cx);
            return;
        }
        if !self.input.read(cx).text().is_empty() {
            self.input.update(cx, |input, cx| input.set_text("", cx));
            return;
        }
        self.dismiss_window(window, cx);
    }

    fn dismiss_window(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.remember_now(cx);
        crate::window::hide_launcher(window, cx);
    }

    fn pick_image(&mut self, _: &PickImage, window: &mut Window, cx: &mut Context<Self>) {
        self.show_actions = false;
        let paths = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Search by this picture".into()),
        });
        crate::window::set_dialog_open(true, cx);
        cx.spawn_in(window, async move |this, cx| {
            let picked = paths.await;
            let _ = this.update_in(cx, |this, window, cx| {
                crate::window::set_dialog_open(false, cx);
                window.activate_window();
                if let Ok(Ok(Some(paths))) = picked
                    && let Some(path) = paths.into_iter().next()
                {
                    this.search_by_image(path, cx);
                }
            });
        })
        .detach();
    }

    pub fn search_by_image(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if !is_picture(&path) {
            self.notice = Some("That isn't a picture this app can search by (JPEG, PNG, HEIC, WebP, GIF, BMP, TIFF).".into());
            cx.notify();
            return;
        }
        self.by = QueryBy::Image(path);
        self.update_placeholder(cx);
        self.input.update(cx, |input, cx| input.set_text("", cx));
        self.search_now(cx);
    }

    fn find_similar(&mut self, _: &FindSimilar, _: &mut Window, cx: &mut Context<Self>) {
        self.show_actions = false;
        let Some(hit) = self.selected_hit().cloned() else { return };
        let Some(chunk_index) = hit.chunk_index else { return };
        self.by = QueryBy::Similar { path: hit.file_path.clone(), chunk_index, name: hit.file_name.clone() };
        self.input.update(cx, |input, cx| input.set_text("", cx));
        self.update_placeholder(cx);
        self.search_now(cx);
    }

    fn toggle_actions(&mut self, _: &ToggleActions, _: &mut Window, cx: &mut Context<Self>) {
        self.show_actions = !self.show_actions && self.selected_hit().is_some();
        cx.notify();
    }

    fn set_filter(&mut self, filter: Filter, cx: &mut Context<Self>) {
        if self.filter == filter {
            return;
        }
        self.filter = filter;
        self.show_actions = false;
        // Show what we already have at once, then fetch more of that kind.
        let local: Vec<Hit> = self.all_hits.iter().filter(|h| filter.matches(h)).cloned().collect();
        self.set_hits(local, cx);
        if filter != Filter::All && !matches!(self.by, QueryBy::Similar { .. }) {
            self.search_now(cx);
        }
        cx.notify();
    }

    fn next_filter(&mut self, _: &NextFilter, _: &mut Window, cx: &mut Context<Self>) {
        let i = Filter::ALL.iter().position(|f| *f == self.filter).unwrap_or(0);
        self.set_filter(Filter::ALL[(i + 1) % Filter::ALL.len()], cx);
    }

    fn prev_filter(&mut self, _: &PrevFilter, _: &mut Window, cx: &mut Context<Self>) {
        let i = Filter::ALL.iter().position(|f| *f == self.filter).unwrap_or(0);
        self.set_filter(Filter::ALL[(i + Filter::ALL.len() - 1) % Filter::ALL.len()], cx);
    }

    fn open_settings(&mut self, _: &OpenSettings, window: &mut Window, cx: &mut Context<Self>) {
        self.dismiss_window(window, cx);
        crate::window::open_settings(None, cx);
    }

    fn on_drop_paths(&mut self, paths: &ExternalPaths, _window: &mut Window, cx: &mut Context<Self>) {
        if let Some(path) = paths.paths().first() {
            self.search_by_image(path.clone(), cx);
        }
    }

    // Thumbnails ---------------------------------------------------------------------------

    fn load_visible_thumbs(&mut self, cx: &mut Context<Self>) {
        let mut wanted: Vec<(String, u32)> = Vec::new();
        if self.filter.shows_grid() {
            for &i in self.grid.iter().take(48) {
                if let Some(url) = self.hits[i].thumbnail_url.clone() {
                    wanted.push((url, GRID_THUMB));
                }
            }
        } else {
            for row in self.rows.iter().take(60) {
                if let Row::Hit(i) = row
                    && let Some(url) = self.hits[*i].thumbnail_url.clone()
                {
                    wanted.push((url, LIST_THUMB));
                }
            }
        }
        if let Some(url) = self.selected_hit().and_then(|h| h.thumbnail_url.clone()) {
            wanted.push((url, PREVIEW_THUMB));
        }
        for key in wanted {
            if self.thumbs.contains_key(&key) {
                continue;
            }
            self.thumbs.insert(key.clone(), Thumb::Loading);
            let client = AppState::client(cx);
            let (url, size) = key.clone();
            let fetch = cx.background_executor().spawn(async move { client.thumbnail(&url, size) });
            cx.spawn(async move |this, cx| {
                let result = fetch.await;
                let _ = this.update(cx, |this, cx| {
                    let thumb = match result {
                        Ok(bytes) => {
                            if let Some(size) = results::jpeg_size(&bytes) {
                                this.thumb_sizes.insert(key.0.clone(), size);
                            }
                            Thumb::Ready(Arc::new(Image::from_bytes(ImageFormat::Jpeg, bytes)))
                        }
                        Err(err) => {
                            log::debug!("thumbnail {}: {err}", key.0);
                            Thumb::Failed
                        }
                    };
                    this.thumbs.insert(key, thumb);
                    cx.notify();
                });
            })
            .detach();
        }
        self.load_excerpt(cx);
        // Don't let the cache grow without end over a long session.
        if self.thumbs.len() > 600 {
            self.thumbs.retain(|_, t| !matches!(t, Thumb::Failed));
            if self.thumbs.len() > 600 {
                self.thumbs.clear();
            }
        }
    }

    fn load_excerpt(&mut self, cx: &mut Context<Self>) {
        let Some(hit) = self.selected_hit().cloned() else { return };
        if !excerpt::readable(&hit) {
            return;
        }
        let key = (hit.file_path.clone(), hit.chunk_index.unwrap_or(0));
        if self.excerpts.contains_key(&key) {
            return;
        }
        if self.excerpts.len() > 200 {
            self.excerpts.clear();
        }
        let read = cx.background_executor().spawn(async move { excerpt::read(&hit) });
        cx.spawn(async move |this, cx| {
            let excerpt = read.await;
            let _ = this.update(cx, |this, cx| {
                this.excerpts.insert(key, excerpt);
                cx.notify();
            });
        })
        .detach();
    }

    fn excerpt(&self, hit: &Hit) -> Option<&Excerpt> {
        self.excerpts.get(&(hit.file_path.clone(), hit.chunk_index.unwrap_or(0)))?.as_ref()
    }

    fn thumb(&self, hit: &Hit, size: u32) -> Option<Arc<Image>> {
        let url = hit.thumbnail_url.as_ref()?;
        match self.thumbs.get(&(url.clone(), size)) {
            Some(Thumb::Ready(image)) => Some(image.clone()),
            _ => {
                // A smaller or bigger copy will do while the right size loads.
                [PREVIEW_THUMB, GRID_THUMB, LIST_THUMB].iter().find_map(|s| match self.thumbs.get(&(url.clone(), *s)) {
                    Some(Thumb::Ready(image)) => Some(image.clone()),
                    _ => None,
                })
            }
        }
    }
}

fn is_picture(path: &Path) -> bool {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    matches!(ext.as_str(), "jpg" | "jpeg" | "png" | "heic" | "heif" | "webp" | "gif" | "bmp" | "tif" | "tiff" | "avif")
}

fn friendly_error(err: &ApiError) -> String {
    match err {
        ApiError::Unreachable(_) => "Search isn't running. Starting it…".into(),
        ApiError::Status { status: 404, .. } => "Nothing to search yet. Choose folders in Settings.".into(),
        ApiError::Status { status: 409, detail } => detail.clone(),
        other => other.to_string(),
    }
}

impl Focusable for Launcher {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

// Drawing ------------------------------------------------------------------------------------

impl Render for Launcher {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = Theme::get(cx).clone();
        div()
            .id("launcher")
            .key_context(CONTEXT)
            .track_focus(&self.focus)
            .on_action(cx.listener(Self::select_next))
            .on_action(cx.listener(Self::select_prev))
            .on_action(cx.listener(Self::open_selected))
            .on_action(cx.listener(Self::reveal_selected))
            .on_action(cx.listener(Self::copy_path))
            .on_action(cx.listener(Self::dismiss))
            .on_action(cx.listener(Self::pick_image))
            .on_action(cx.listener(Self::find_similar))
            .on_action(cx.listener(Self::toggle_actions))
            .on_action(cx.listener(Self::next_filter))
            .on_action(cx.listener(Self::prev_filter))
            .on_action(cx.listener(Self::open_settings))
            .on_drop(cx.listener(Self::on_drop_paths))
            .drag_over::<ExternalPaths>(|style, _, _, _| style)
            .size_full()
            .flex()
            .flex_col()
            .bg(theme.bg)
            .text_color(theme.text)
            .text_size(px(13.))
            .rounded(px(if cfg!(target_os = "linux") { 0. } else { 12. }))
            .border_1()
            .border_color(theme.border)
            .overflow_hidden()
            .child(self.render_search_row(&theme, cx))
            .child(self.render_chips(&theme, cx))
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h_0()
                    .border_t_1()
                    .border_color(theme.border_soft)
                    .child(self.render_results(&theme, cx))
                    .child(self.render_preview(&theme, cx)),
            )
            .child(self.render_footer(&theme, cx))
    }
}

impl Launcher {
    fn render_search_row(&self, theme: &Theme, cx: &mut Context<Self>) -> impl IntoElement {
        let picture_chip = match &self.by {
            QueryBy::Text => None,
            QueryBy::Image(path) => Some(format!(
                "Picture: {}",
                path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
            )),
            QueryBy::Similar { name, .. } => Some(format!("Like: {name}")),
        };
        div()
            .h(px(58.))
            .flex()
            .flex_none()
            .items_center()
            .gap(px(12.))
            .px(px(18.))
            .child(div().text_size(px(20.)).text_color(theme.faint).child("⌕"))
            .when_some(picture_chip, |row, label| {
                row.child(
                    div()
                        .id("query-chip")
                        .flex()
                        .items_center()
                        .gap(px(6.))
                        .px(px(8.))
                        .py(px(3.))
                        .rounded(px(6.))
                        .bg(theme.accent_bg)
                        .text_color(theme.accent)
                        .text_size(px(12.))
                        .max_w(px(260.))
                        .child(div().truncate().child(label))
                        .child(div().text_color(theme.muted).child("✕"))
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.by = QueryBy::Text;
                            this.update_placeholder(cx);
                            this.search_now(cx);
                        })),
                )
            })
            .child(div().flex_1().min_w_0().child(self.input.clone()))
            .child(
                div()
                    .id("image-button")
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .px(px(9.))
                    .py(px(4.))
                    .rounded(px(6.))
                    .border_1()
                    .border_color(theme.border)
                    .text_color(theme.muted)
                    .text_size(px(12.))
                    .cursor_pointer()
                    .hover(|s| s.bg(theme.surface))
                    .child(kbd(theme, &shortcut_label("secondary-i")))
                    .child("Search by picture…")
                    .on_click(cx.listener(|this, _, window, cx| this.pick_image(&PickImage, window, cx))),
            )
    }

    fn render_chips(&self, theme: &Theme, cx: &mut Context<Self>) -> impl IntoElement {
        let counts = results::counts(&self.all_hits);
        let watch_files = AppState::entity(cx).read(cx).watch.as_ref().and_then(|w| w.files_indexed);
        let status = match &self.status {
            Status::Searching { slow: true, .. } => "Getting ready…".into(),
            Status::Searching { .. } => "Searching…".into(),
            _ => watch_files.map(|f| format!("{} files", results::thousands(f))).unwrap_or_default(),
        };
        div()
            .h(px(38.))
            .flex()
            .flex_none()
            .items_center()
            .gap(px(6.))
            .px(px(14.))
            .children(counts.into_iter().map(|(filter, count)| {
                let active = filter == self.filter;
                div()
                    .id(SharedString::from(format!("chip-{}", filter.label())))
                    .flex()
                    .items_center()
                    .gap(px(5.))
                    .px(px(9.))
                    .py(px(3.))
                    .rounded(px(999.))
                    .text_size(px(12.))
                    .cursor_pointer()
                    .when(active, |c| c.bg(theme.accent_bg).text_color(theme.accent))
                    .when(!active, |c| c.text_color(theme.muted).hover(|s| s.bg(theme.surface)))
                    .child(filter.label())
                    .when(count > 0 && !self.all_hits.is_empty(), |c| {
                        c.child(div().text_color(if active { theme.accent } else { theme.faint }).child(count.to_string()))
                    })
                    .on_click(cx.listener(move |this, _, _, cx| this.set_filter(filter, cx)))
            }))
            .child(div().flex_1())
            .child(div().text_size(px(12.)).text_color(theme.faint).child(status))
    }

    fn render_results(&self, theme: &Theme, cx: &mut Context<Self>) -> AnyElement {
        let list = div()
            .id("results")
            .w(px(430.))
            .flex_none()
            .h_full()
            .border_r_1()
            .border_color(theme.border_soft)
            .overflow_y_scroll()
            .track_scroll(&self.scroll)
            .py(px(4.));
        if let Some(message) = self.empty_message(cx) {
            return list.child(self.render_message(theme, &message)).into_any_element();
        }
        if self.filter.shows_grid() {
            return list.child(self.render_grid(theme, cx)).into_any_element();
        }
        let top_score = self.hits.iter().filter(|h| !h.weak).map(|h| h.score).fold(0.0_f64, f64::max).max(
            self.hits.iter().map(|h| h.score).fold(0.0_f64, f64::max),
        );
        let scores = results::bar_scores(&self.hits);
        let home = results::home_dir();
        let rows: Vec<AnyElement> = self
            .rows
            .iter()
            .enumerate()
            .map(|(ix, row)| match row {
                Row::Section(label) => div()
                    .h(px(26.))
                    .flex()
                    .items_end()
                    .px(px(16.))
                    .pb(px(4.))
                    .text_size(px(11.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme.faint)
                    .child(label.to_uppercase())
                    .into_any_element(),
                Row::Hit(i) => {
                    let bar = results::bar_fraction(scores[*i], top_score);
                    self.render_row(theme, ix, &self.hits[*i], bar, &home, cx).into_any_element()
                }
                Row::WeakToggle { count, shown } => self.render_weak_toggle(theme, ix, *count, *shown, cx).into_any_element(),
            })
            .collect();
        list.children(rows).into_any_element()
    }

    fn empty_message(&self, cx: &App) -> Option<String> {
        let state = AppState::entity(cx).read(cx);
        if !state.server.is_running() {
            return Some(state.server.describe());
        }
        match &self.status {
            Status::Failed(message) => Some(message.clone()),
            Status::Idle if !self.has_query(cx) => Some(
                "Search inside your documents, pictures, audio, video and code. Drop a picture here to find ones like it."
                    .into(),
            ),
            Status::Searching { slow: true, .. } if self.hits.is_empty() => {
                Some("Getting ready. The first search after a break takes a few seconds.".into())
            }
            Status::Done { .. } if self.hits.is_empty() && matches!(self.by, QueryBy::Similar { .. }) => {
                Some("Nothing else looks like this.".into())
            }
            Status::Done { .. } if self.hits.is_empty() => Some(if self.filter == Filter::All {
                "Nothing matches.".into()
            } else {
                format!("No {} match.", self.filter.label().to_lowercase())
            }),
            _ => None,
        }
    }

    fn render_message(&self, theme: &Theme, message: &str) -> impl IntoElement {
        div().p(px(18.)).text_color(theme.muted).text_size(px(13.)).line_height(px(19.)).child(message.to_string())
    }

    fn render_row(&self, theme: &Theme, ix: usize, hit: &Hit, fraction: f32, home: &str, cx: &mut Context<Self>) -> impl IntoElement {
        let selected = ix == self.selected;
        let location = results::location(hit);
        let subtitle = results::shorten_path(&hit.folder, home);
        let bar_color = if hit.weak { theme.yellow } else { theme.accent };
        div()
            .id(("row", ix))
            .h(px(46.))
            .mx(px(6.))
            .px(px(10.))
            .flex()
            .items_center()
            .gap(px(10.))
            .rounded(px(7.))
            .cursor_pointer()
            .when(selected, |r| r.bg(theme.selected))
            .when(!selected, |r| r.hover(|s| s.bg(theme.panel)))
            .child(self.render_badge(theme, hit, px(34.), LIST_THUMB))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .flex_1()
                    .min_w_0()
                    .gap(px(1.))
                    .child(
                        div()
                            .truncate()
                            .text_color(if hit.exists { theme.text } else { theme.faint })
                            .when(!hit.exists, |d| d.line_through())
                            .child(hit.file_name.clone()),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(px(6.))
                            .text_size(px(11.5))
                            .text_color(theme.faint)
                            .child(div().truncate().min_w_0().child(subtitle))
                            .when_some(location, |d, loc| d.child(div().flex_none().text_color(theme.muted).child(loc))),
                    ),
            )
            .child(
                div()
                    .w(px(46.))
                    .h(px(5.))
                    .flex_none()
                    .rounded(px(3.))
                    .bg(theme.surface)
                    .child(div().h_full().w(relative(fraction)).rounded(px(3.)).bg(bar_color)),
            )
            .on_click(cx.listener(move |this, event: &gpui::ClickEvent, window, cx| {
                this.selected = ix;
                this.show_actions = false;
                this.load_visible_thumbs(cx);
                if event.click_count() >= 2 {
                    this.open_selected(&OpenSelected, window, cx);
                }
                cx.notify();
            }))
    }

    fn render_weak_toggle(&self, theme: &Theme, ix: usize, count: usize, shown: bool, cx: &mut Context<Self>) -> impl IntoElement {
        let selected = ix == self.selected;
        let label = if shown {
            "Show fewer results".to_string()
        } else {
            format!("Show {count} more, less likely result{}", if count == 1 { "" } else { "s" })
        };
        div()
            .id(("weak", ix))
            .h(px(34.))
            .mx(px(6.))
            .px(px(10.))
            .flex()
            .items_center()
            .gap(px(8.))
            .rounded(px(7.))
            .cursor_pointer()
            .text_color(theme.muted)
            .text_size(px(12.))
            .when(selected, |r| r.bg(theme.selected))
            .when(!selected, |r| r.hover(|s| s.bg(theme.panel)))
            .child(div().text_color(theme.yellow).child(if shown { "▾" } else { "▸" }))
            .child(label)
            .on_click(cx.listener(move |this, _, _, cx| {
                this.selected = ix;
                this.toggle_weak(cx);
            }))
    }

    fn render_grid(&self, theme: &Theme, cx: &mut Context<Self>) -> impl IntoElement {
        let tile = px(96.);
        let mut tiles: Vec<AnyElement> = self
            .grid
            .iter()
            .enumerate()
            .map(|(pos, &i)| {
                let hit = &self.hits[i];
                let selected = pos == self.selected;
                div()
                    .id(("tile", pos))
                    .size(tile)
                    .rounded(px(8.))
                    .overflow_hidden()
                    .border_2()
                    .border_color(if selected { theme.accent } else { gpui::transparent_black() })
                    .bg(theme.panel)
                    .cursor_pointer()
                    .when(hit.weak, |t| t.opacity(0.6))
                    .child(match self.thumb(hit, GRID_THUMB) {
                        Some(image) => img(image).size_full().object_fit(ObjectFit::Cover).into_any_element(),
                        None => div()
                            .size_full()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_color(theme.faint)
                            .text_size(px(11.))
                            .child(results::badge_text(hit))
                            .into_any_element(),
                    })
                    .on_click(cx.listener(move |this, event: &gpui::ClickEvent, window, cx| {
                        this.selected = pos;
                        this.load_visible_thumbs(cx);
                        if event.click_count() >= 2 {
                            this.open_selected(&OpenSelected, window, cx);
                        }
                        cx.notify();
                    }))
                    .into_any_element()
            })
            .collect();
        if self.weak_count > 0 {
            let pos = self.grid.len();
            let selected = self.selected == pos;
            let label = if self.show_weak { "Fewer".to_string() } else { format!("+{} more", self.weak_count) };
            tiles.push(
                div()
                    .id("weak-tile")
                    .size(tile)
                    .rounded(px(8.))
                    .border_1()
                    .border_dashed()
                    .border_color(if selected { theme.accent } else { theme.border })
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_size(px(12.))
                    .text_color(theme.muted)
                    .cursor_pointer()
                    .child(label)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.selected = pos;
                        this.toggle_weak(cx);
                    }))
                    .into_any_element(),
            );
        }
        let mut grid_rows: Vec<AnyElement> = Vec::new();
        let mut tiles = tiles.into_iter().peekable();
        while tiles.peek().is_some() {
            let row: Vec<AnyElement> = tiles.by_ref().take(GRID_COLUMNS).collect();
            grid_rows.push(div().flex().gap(px(8.)).children(row).into_any_element());
        }
        div().flex().flex_col().gap(px(8.)).px(px(12.)).py(px(6.)).children(grid_rows)
    }

    /// A picture if the hit has one, otherwise a coloured tag with the file's extension.
    fn render_badge(&self, theme: &Theme, hit: &Hit, size: gpui::Pixels, thumb_size: u32) -> AnyElement {
        if let Some(image) = self.thumb(hit, thumb_size) {
            return div()
                .size(size)
                .flex_none()
                .rounded(px(6.))
                .overflow_hidden()
                .bg(theme.panel)
                .child(img(image).size_full().object_fit(ObjectFit::Cover))
                .into_any_element();
        }
        let color = theme.kind_color(results::badge_kind(hit));
        div()
            .size(size)
            .flex_none()
            .rounded(px(6.))
            .bg(color.opacity(0.16))
            .border_1()
            .border_color(color.opacity(0.35))
            .flex()
            .items_center()
            .justify_center()
            .text_size(px(10.))
            .font_weight(FontWeight::SEMIBOLD)
            .text_color(color)
            .child(results::badge_text(hit))
            .into_any_element()
    }

    fn render_preview(&self, theme: &Theme, _cx: &mut Context<Self>) -> impl IntoElement {
        let pane = div().id("preview").flex_1().min_w_0().h_full().p(px(18.)).flex().flex_col().gap(px(12.));
        let Some(hit) = self.selected_hit() else {
            return pane;
        };
        let home = results::home_dir();
        let strength = if hit.weak { ("loose match", theme.yellow) } else { ("close match", theme.green) };
        let mut meta: Vec<(String, AnyElement)> = vec![(
            "Match".into(),
            div()
                .flex()
                .gap(px(6.))
                .items_center()
                .child(results::kind_label(&hit.kind))
                .child(
                    div()
                        .px(px(5.))
                        .rounded(px(4.))
                        .text_size(px(11.))
                        .bg(strength.1.opacity(0.15))
                        .text_color(strength.1)
                        .child(strength.0),
                )
                .into_any_element(),
        )];
        if let Some(loc) = results::location(hit) {
            meta.push(("Found at".into(), div().child(loc).into_any_element()));
        }
        if let Some(note) = hit.contexts.last() {
            meta.push(("About this folder".into(), div().child(note.description.clone()).into_any_element()));
        }
        if !hit.exists {
            meta.push((
                "Note".into(),
                div().text_color(theme.yellow).child("This file isn't there any more.").into_any_element(),
            ));
        }
        let meta = div().flex().flex_none().flex_col().gap(px(5.)).children(meta.into_iter().map(|(label, value)| {
            div()
                .flex()
                .gap(px(10.))
                .text_size(px(12.))
                .child(div().w(px(76.)).flex_none().text_color(theme.faint).child(label))
                .child(div().flex_1().min_w_0().text_color(theme.muted).child(value))
        }));
        let has_picture = hit.thumbnail_url.is_some();
        let title = div()
            .flex()
            .flex_none()
            .items_center()
            .gap(px(10.))
            // A small badge says what kind of file it is; the big picture area is only for pictures.
            .when(!has_picture, |t| t.child(self.render_badge(theme, hit, px(30.), LIST_THUMB)))
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_w_0()
                    .flex_col()
                    .gap(px(2.))
                    .child(div().text_size(px(15.)).font_weight(FontWeight::SEMIBOLD).truncate().child(hit.file_name.clone()))
                    .child(div().text_size(px(12.)).text_color(theme.faint).truncate().child(results::shorten_path(&hit.file_path, &home))),
            );

        if has_picture {
            // The whole picture, as big as the pane allows, bound by whichever side runs out first.
            // Only a very long or very wide one is cropped, around its middle.
            let picture = match self.thumb(hit, PREVIEW_THUMB) {
                Some(image) => {
                    let extreme = hit
                        .thumbnail_url
                        .as_ref()
                        .and_then(|u| self.thumb_sizes.get(u))
                        .is_some_and(|size| results::extreme_shape(*size));
                    let fit = if extreme { ObjectFit::Cover } else { ObjectFit::Contain };
                    img(image).absolute().top_0().left_0().size_full().object_fit(fit).into_any_element()
                }
                None => div().into_any_element(),
            };
            let caption = results::clip_preview(&hit.preview, 240);
            let show_caption = !caption.is_empty() && caption != hit.file_name;
            return pane
                .child(div().relative().flex_1().min_h(px(120.)).w_full().rounded(px(8.)).overflow_hidden().child(picture))
                .child(title)
                .child(meta)
                .when(show_caption, |p| {
                    p.child(
                        div()
                            .flex_none()
                            .text_size(px(12.))
                            .line_height(px(17.))
                            .text_color(theme.muted)
                            .child(caption),
                    )
                });
        }

        let body: AnyElement = if let Some(excerpt) = self.excerpt(hit) {
            self.render_excerpt(theme, hit, excerpt)
        } else if excerpt::readable(hit) && hit.exists && !self.excerpts.contains_key(&(hit.file_path.clone(), hit.chunk_index.unwrap_or(0))) {
            div().text_size(px(12.)).text_color(theme.faint).child("Reading the file…").into_any_element()
        } else {
            let preview_text = results::clip_preview(&hit.preview, 2000);
            let highlights = results::term_ranges(&preview_text, &hit.matched_terms)
                .into_iter()
                .map(|r| (r, HighlightStyle { background_color: Some(theme.highlight), ..Default::default() }));
            div()
                .when(!preview_text.is_empty(), |d| {
                    d.p(px(10.))
                        .rounded(px(8.))
                        .bg(theme.panel)
                        .text_size(px(12.5))
                        .line_height(px(18.))
                        .text_color(theme.text)
                        .child(StyledText::new(preview_text).with_highlights(highlights))
                })
                .into_any_element()
        };
        pane.child(title).child(meta).child(
            div().id("preview-body").flex_1().min_h_0().overflow_y_scroll().child(body),
        )
    }

    /// The lines read from a text or code file, with the matched lines marked.
    fn render_excerpt(&self, theme: &Theme, hit: &Hit, excerpt: &Excerpt) -> AnyElement {
        let mono = if cfg!(target_os = "macos") {
            "Menlo"
        } else if cfg!(windows) {
            "Consolas"
        } else {
            "DejaVu Sans Mono"
        };
        let digits = excerpt.lines.last().map_or(1, |(n, _)| n.to_string().len()).max(2);
        let number_width = px(8. + 7.5 * digits as f32);
        let lines = excerpt.lines.iter().map(|(number, text)| {
            let hit_line = excerpt.is_hit_line(*number);
            let shown: SharedString = if text.is_empty() { " ".into() } else { text.clone().into() };
            let highlights: Vec<_> = results::term_ranges(&shown, &hit.matched_terms)
                .into_iter()
                .map(|r| (r, HighlightStyle { background_color: Some(theme.highlight), ..Default::default() }))
                .collect();
            div()
                .flex()
                .gap(px(8.))
                .px(px(6.))
                .when(hit_line, |d| d.bg(theme.accent_bg))
                .child(
                    div()
                        .w(number_width)
                        .flex_none()
                        .flex()
                        .justify_end()
                        .text_color(if hit_line { theme.accent } else { theme.faint })
                        .child(number.to_string()),
                )
                .child(div().flex_1().min_w_0().text_color(theme.text).child(StyledText::new(shown).with_highlights(highlights)))
        });
        div()
            .py(px(8.))
            .rounded(px(8.))
            .bg(theme.panel)
            .text_size(px(if excerpt.code { 12. } else { 12.5 }))
            .line_height(px(18.))
            .when(excerpt.code, |d| d.font_family(mono))
            .children(lines)
            .when(excerpt.more_after, |d| {
                d.child(div().px(px(6.)).pt(px(4.)).text_color(theme.faint).child("…"))
            })
            .into_any_element()
    }

    fn render_footer(&self, theme: &Theme, cx: &mut Context<Self>) -> impl IntoElement {
        let state = AppState::entity(cx).read(cx);
        let (tone, line) = if let Some(notice) = &self.notice {
            (WatchTone::Good, notice.clone())
        } else if !state.server.is_running() {
            (WatchTone::Off, state.server.describe())
        } else if let Some(summary) = &state.watch {
            results::watch_line(summary, jiff::Timestamp::now())
        } else {
            (WatchTone::Off, "Checking your folders…".to_string())
        };
        let dot = match tone {
            WatchTone::Good => theme.green,
            WatchTone::Busy => theme.accent,
            WatchTone::Waiting => theme.yellow,
            WatchTone::Problem => theme.red,
            WatchTone::Off => theme.faint,
        };
        let reveal = if cfg!(target_os = "macos") {
            "Show in Finder"
        } else if cfg!(windows) {
            "Show in Explorer"
        } else {
            "Show in folder"
        };
        let has_hit = self.selected_hit().is_some();
        // While something is downloading or being read, its progress stands where the status does.
        let crowded = self.selected_hit().is_some();
        let cells = if crowded { 10 } else { 24 };
        let progress = if self.notice.is_some() { None } else { crate::activity::bar(cells, crowded, theme, cx) };
        let busy = progress.is_some();
        div()
            .relative()
            .h(px(40.))
            .flex()
            .flex_none()
            .items_center()
            .gap(px(14.))
            .px(px(14.))
            .border_t_1()
            .border_color(theme.border_soft)
            .bg(theme.panel)
            .text_size(px(12.))
            .text_color(theme.muted)
            .children(progress)
            .when(!busy, |row| row.child(
                // The status looks and acts like a button: it opens the Folders page of Settings.
                div().flex_1().min_w_0().flex().child(
                    div()
                        .id("watch-status")
                        .flex()
                        .min_w_0()
                        .items_center()
                        .gap(px(7.))
                        .ml(px(-7.))
                        .px(px(7.))
                        .py(px(3.))
                        .rounded(px(6.))
                        .cursor_pointer()
                        .hover(|s| s.bg(theme.selected).text_color(theme.text))
                        .child(div().size(px(7.)).flex_none().rounded(px(4.)).bg(dot))
                        .child(div().truncate().child(line))
                        .child(div().flex_none().text_color(theme.faint).child("›"))
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.dismiss_window(window, cx);
                            crate::window::open_settings(Some(crate::settings_view::Page::Watch), cx);
                        })),
                ),
            ))
            .when(!has_hit, |f| {
                f.child(
                    div()
                        .id("open-settings")
                        .flex()
                        .flex_none()
                        .items_center()
                        .gap(px(5.))
                        .px(px(7.))
                        .py(px(3.))
                        .rounded(px(6.))
                        .cursor_pointer()
                        .hover(|s| s.bg(theme.selected).text_color(theme.text))
                        .child(kbd(theme, &shortcut_label("secondary-,")))
                        .child("Settings")
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.dismiss_window(window, cx);
                            crate::window::open_settings(None, cx);
                        })),
                )
            })
            .when(has_hit, |f| {
                f.child(hint(theme, "↵", "Open"))
                    .child(hint(theme, &shortcut_label("secondary-enter"), reveal))
                    .child(hint(theme, &shortcut_label("secondary-c"), "Copy path"))
                    .child(hint(theme, &shortcut_label("secondary-k"), "Actions"))
            })
            .when(self.show_actions && has_hit, |f| f.child(self.render_actions(theme, reveal, cx)))
    }

    fn render_actions(&self, theme: &Theme, reveal: &'static str, cx: &mut Context<Self>) -> impl IntoElement {
        let item = |id: &'static str, key: String, label: &'static str| {
            div()
                .id(id)
                .flex()
                .items_center()
                .justify_between()
                .gap(px(16.))
                .px(px(10.))
                .py(px(6.))
                .rounded(px(6.))
                .cursor_pointer()
                .text_color(theme.text)
                .hover(|s| s.bg(theme.selected))
                .child(label)
                .child(kbd(theme, &key))
        };
        div()
            .absolute()
            .right(px(10.))
            .bottom(px(44.))
            .w(px(250.))
            .p(px(5.))
            .flex()
            .flex_col()
            .rounded(px(9.))
            .bg(theme.panel)
            .border_1()
            .border_color(theme.border)
            .shadow_lg()
            .child(item("act-open", "↵".into(), "Open").on_click(cx.listener(|this, _, w, cx| this.open_selected(&OpenSelected, w, cx))))
            .child(
                item("act-reveal", shortcut_label("secondary-enter"), reveal)
                    .on_click(cx.listener(|this, _, w, cx| this.reveal_selected(&RevealSelected, w, cx))),
            )
            .child(
                item("act-copy", shortcut_label("secondary-c"), "Copy path")
                    .on_click(cx.listener(|this, _, w, cx| this.copy_path(&CopyPath, w, cx))),
            )
            .child(
                item("act-similar", shortcut_label("secondary-d"), "Find similar")
                    .on_click(cx.listener(|this, _, w, cx| this.find_similar(&FindSimilar, w, cx))),
            )
            .child(
                item("act-settings", shortcut_label("secondary-,"), "Settings…")
                    .on_click(cx.listener(|this, _, w, cx| this.open_settings(&OpenSettings, w, cx))),
            )
    }
}

fn kbd(theme: &Theme, keys: &str) -> impl IntoElement {
    div()
        .px(px(5.))
        .rounded(px(4.))
        .border_1()
        .border_color(theme.border)
        .bg(theme.surface)
        .text_size(px(11.))
        .text_color(theme.muted)
        .child(keys.to_string())
}

fn hint(theme: &Theme, keys: &str, label: &str) -> impl IntoElement {
    div().flex().flex_none().items_center().gap(px(5.)).child(kbd(theme, keys)).child(label.to_string())
}

/// "⌘↵" on a Mac, "Ctrl+↵" elsewhere, for a GPUI binding like "secondary-enter".
pub fn shortcut_label(binding: &str) -> String {
    let mac = cfg!(target_os = "macos");
    let key = binding.rsplit('-').next().unwrap_or(binding);
    let key = match key {
        "enter" => "↵".to_string(),
        "" => ",".to_string(),
        k => k.to_uppercase(),
    };
    let key = if binding.ends_with("-,") { ",".to_string() } else { key };
    if binding.starts_with("secondary-") {
        if mac { format!("⌘{key}") } else { format!("Ctrl+{key}") }
    } else {
        key
    }
}

/// Files that the system's default app may run rather than show: scripts and programs.
fn runs_when_opened(path: &Path) -> bool {
    const RUNNABLE: &[&str] = &[
        "bat", "cmd", "com", "exe", "msi", "scr", "ps1", "psm1", "vbs", "vbe", "js", "jse", "mjs", "cjs",
        "wsf", "wsh", "hta", "jar", "py", "pyw", "sh", "bash", "zsh", "fish", "rb", "php", "lua", "command",
        "lnk", "url", "app",
    ];
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| RUNNABLE.iter().any(|r| e.eq_ignore_ascii_case(r)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scripts_are_shown_not_run() {
        assert!(runs_when_opened(Path::new("C:/Users/me/Downloads/invoice.js")));
        assert!(runs_when_opened(Path::new("/home/me/setup.SH")));
        assert!(!runs_when_opened(Path::new("/home/me/notes.md")));
        assert!(!runs_when_opened(Path::new("/home/me/photo.jpg")));
        assert!(!runs_when_opened(Path::new("/home/me/Makefile")));
    }
}
