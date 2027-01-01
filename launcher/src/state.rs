//! State shared by the launcher, the settings window and the menu bar icon: whether the server
//! is up and how Watch is doing. Refreshed in the background.

use std::time::Duration;

use gpui::{App, AppContext as _, Context, Entity, Global, Task};

use crate::api::{Activity, Client, WatchSummary};
use crate::server::{self, ServerState};
use crate::settings::Settings;

pub struct AppState {
    pub server: ServerState,
    pub watch: Option<WatchSummary>,
    pub watch_error: Option<String>,
    /// Whether this run of the app has checked for a first-run setup yet.
    setup_checked: bool,
    /// What went wrong in the work setup left running after its window closed.
    pub setup_problems: Vec<String>,
    /// Downloads, checks and updates going on or stopped, for the progress bar.
    pub activity: Vec<Activity>,
    /// Why the last Stop or Resume didn't work.
    pub activity_error: Option<String>,
    _poller: Option<Task<()>>,
    _watcher: Option<Task<()>>,
}

struct SharedState(Entity<AppState>);
impl Global for SharedState {}

impl AppState {
    pub fn init(cx: &mut App) {
        let entity = cx.new(|cx| {
            let mut state = AppState { server: ServerState::Checking, watch: None, watch_error: None, setup_checked: false, setup_problems: Vec::new(),
                activity: Vec::new(), activity_error: None, _poller: None, _watcher: None,
            };
            state._poller = Some(state.start_polling(cx));
            state._watcher = Some(state.watch_activity(cx));
            state
        });
        cx.set_global(SharedState(entity));
    }

    pub fn entity(cx: &App) -> Entity<AppState> {
        cx.global::<SharedState>().0.clone()
    }

    pub fn client(cx: &App) -> Client {
        Client::new(&Settings::get(cx).server_url)
    }

    fn start_polling(&mut self, cx: &mut Context<Self>) -> Task<()> {
        cx.spawn(async move |this, cx| {
            loop {
                let (client, settings) = cx.update(|cx| (AppState::client(cx), Settings::get(cx).clone()));
                let check_setup = this.update(cx, |state, _| !state.setup_checked).unwrap_or(false);
                let background = cx.background_executor().clone();
                let (server, watch, needs_setup) = background
                    .spawn(async move {
                        let server = server::ensure_running(&client, &settings);
                        let watch = server.is_running().then(|| client.watch_summary());
                        // No saved folders yet: this is a first run, so show the setup.
                        let needs_setup = (check_setup && server.is_running())
                            .then(|| client.watch_config().map(|c| !c.saved).unwrap_or(false));
                        (server, watch, needs_setup)
                    })
                    .await;
                let running = server.is_running();
                let keep_going = this
                    .update(cx, |state, cx| {
                        state.server = server;
                        if let Some(needs) = needs_setup {
                            state.setup_checked = true;
                            if needs {
                                cx.defer(crate::window::open_onboarding);
                            }
                        }
                        match watch {
                            Some(Ok(summary)) => {
                                state.watch = Some(summary);
                                state.watch_error = None;
                            }
                            Some(Err(err)) => state.watch_error = Some(err.to_string()),
                            None => {}
                        }
                        cx.notify();
                    })
                    .is_ok();
                if !keep_going {
                    break;
                }
                // Check often while Watch is busy or the server is down, otherwise every 15 s.
                let busy = cx.update(|cx| {
                    AppState::entity(cx).read(cx).watch.as_ref().is_some_and(|w| w.state == "running")
                });
                let wait = if busy || !running { 4 } else { 15 };
                cx.background_executor().timer(Duration::from_secs(wait)).await;
            }
        })
    }

    /// Keeps the progress bar current: every second while there's something to show.
    fn watch_activity(&mut self, cx: &mut Context<Self>) -> Task<()> {
        cx.spawn(async move |this, cx| {
            loop {
                let client = cx.update(|cx| AppState::client(cx));
                let items = cx
                    .background_executor()
                    .spawn(async move { client.activity().map(|a| a.items).unwrap_or_default() })
                    .await;
                let busy = !items.is_empty();
                let shown = this.update(cx, |state, cx| state.show_activity(items, cx)).is_ok();
                if !shown {
                    break;
                }
                cx.background_executor().timer(Duration::from_millis(if busy { 800 } else { 2000 })).await;
            }
        })
    }

    fn show_activity(&mut self, items: Vec<Activity>, cx: &mut Context<Self>) {
        if self.activity != items {
            self.activity = items;
            cx.notify();
        }
    }

    /// Stop, resume or dismiss a job from the progress bar.
    pub fn act_on(id: String, what: &'static str, cx: &mut App) {
        let entity = AppState::entity(cx);
        let client = AppState::client(cx);
        let work = cx.background_executor().spawn(async move { client.act_on(&id, what) });
        cx.spawn(async move |cx| {
            let result = work.await;
            entity.update(cx, |state, cx| {
                state.activity_error = None;
                match result {
                    Ok(now) => state.show_activity(now.items, cx),
                    Err(err) => state.activity_error = Some(err.to_string()),
                }
                cx.notify();
            });
            cx.update(AppState::refresh);
        })
        .detach();
    }

    /// Checks again now, e.g. after a Watch run starts or the server address changes.
    pub fn refresh(cx: &mut App) {
        let entity = AppState::entity(cx);
        let client = AppState::client(cx);
        let settings = Settings::get(cx).clone();
        let task = cx.background_executor().spawn(async move {
            let server = server::ensure_running(&client, &settings);
            let watch = server.is_running().then(|| client.watch_summary());
            (server, watch)
        });
        cx.spawn(async move |cx| {
            let (server, watch) = task.await;
            entity.update(cx, |state, cx| {
                state.server = server;
                if let Some(Ok(summary)) = watch {
                    state.watch = Some(summary);
                    state.watch_error = None;
                }
                cx.notify();
            });
        })
        .detach();
    }
}
