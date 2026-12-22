//! Opening, hiding and finding the launcher and settings windows.

use gpui::{
    App, AppContext as _, Bounds, Global, Point, TitlebarOptions, WindowBackgroundAppearance, WindowBounds,
    WindowDecorations, WindowHandle, WindowKind, WindowOptions, point, px, size,
};

use crate::launcher::{self, Launcher};
use crate::settings_view::{Page, SettingsView};
use crate::state::AppState;

#[derive(Default)]
struct Windows {
    launcher: Option<WindowHandle<Launcher>>,
    settings: Option<WindowHandle<SettingsView>>,
    /// A file picker from the launcher is up, so losing focus shouldn't close it.
    dialog_open: bool,
    /// A window is being opened; a second shortcut press shouldn't open another.
    opening_launcher: bool,
    opening_settings: bool,
}

impl Global for Windows {}

fn windows(cx: &mut App) -> &mut Windows {
    cx.default_global::<Windows>()
}

pub fn set_dialog_open(open: bool, cx: &mut App) {
    windows(cx).dialog_open = open;
}

pub fn dialog_open(cx: &App) -> bool {
    cx.try_global::<Windows>().is_some_and(|w| w.dialog_open)
}

/// Whether the launcher is up and in front.
fn launcher_active(cx: &mut App) -> bool {
    let Some(handle) = windows(cx).launcher else { return false };
    handle.update(cx, |_, window, _| window.is_window_active()).unwrap_or(false)
}

/// Asks the server to load the model now, while you type, so the first search after a break
/// doesn't wait for it. It returns at once, and a server too old to know the call says 404.
fn warm_up(cx: &mut App) {
    let client = AppState::client(cx);
    cx.background_executor()
        .spawn(async move {
            let _ = client.warm();
        })
        .detach();
}

/// The shortcut and the menu bar's Open both come here: show the launcher, or hide it if it's
/// already in front.
pub fn toggle_launcher(cx: &mut App) {
    if launcher_active(cx) {
        if let Some(handle) = windows(cx).launcher {
            let _ = handle.update(cx, |launcher, window, cx| {
                launcher.remember_now(cx);
                hide_launcher(window, cx);
            });
        }
    } else {
        show_launcher(cx);
    }
}

pub fn show_launcher(cx: &mut App) {
    warm_up(cx);
    if let Some(handle) = windows(cx).launcher {
        if handle
            .update(cx, |_, window, cx| {
                window.activate_window();
                cx.activate(true);
            })
            .is_ok()
        {
            return;
        }
        windows(cx).launcher = None;
    }
    let size = size(px(launcher::WIDTH), px(launcher::HEIGHT));
    let mut bounds = Bounds::centered(None, size, cx);
    // A little above the middle, where launchers usually sit.
    if let Some(display) = cx.primary_display() {
        let area = display.bounds();
        let top = area.origin.y + (area.size.height - size.height) * 0.28;
        bounds.origin = point(bounds.origin.x, top);
    }
    let options = WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(bounds)),
        titlebar: None,
        focus: true,
        show: true,
        kind: launcher_kind(),
        is_movable: false,
        is_resizable: false,
        is_minimizable: false,
        window_background: if cfg!(target_os = "linux") {
            WindowBackgroundAppearance::Opaque
        } else {
            WindowBackgroundAppearance::Transparent
        },
        window_decorations: Some(WindowDecorations::Client),
        app_id: Some("evsearch-launcher".into()),
        ..Default::default()
    };
    if windows(cx).opening_launcher {
        return;
    }
    windows(cx).opening_launcher = true;
    let opening = cx.open_window(options, |window, cx| cx.new(|cx| Launcher::new(window, cx)));
    cx.spawn(async move |cx| {
        let opened = opening.await;
        cx.update(|cx| {
            windows(cx).opening_launcher = false;
            match opened {
                Ok(handle) => {
                    windows(cx).launcher = Some(handle);
                    let _ = handle.update(cx, |_, window, cx| {
                        window.activate_window();
                        cx.activate(true);
                    });
                }
                Err(err) => log::error!("couldn't open the launcher: {err:#}"),
            }
        });
    })
    .detach();
}

fn launcher_kind() -> WindowKind {
    // On X11 a pop-up window gets no keyboard focus, so Linux uses a plain undecorated window.
    if cfg!(target_os = "linux") { WindowKind::Normal } else { WindowKind::PopUp }
}

/// Closes the launcher. The next shortcut press opens a fresh one where you left off.
pub fn hide_launcher(window: &mut gpui::Window, cx: &mut App) {
    window.remove_window();
    windows(cx).launcher = None;
    let settings_open = windows(cx).settings.is_some();
    // Give focus back to whatever app was in front before.
    if cfg!(target_os = "macos") && !settings_open {
        cx.hide();
    }
}

pub fn open_settings(page: Option<Page>, cx: &mut App) {
    if let Some(handle) = windows(cx).settings {
        if handle
            .update(cx, |view, window, cx| {
                if let Some(page) = page {
                    view.show_page(page, cx);
                }
                window.activate_window();
                cx.activate(true);
            })
            .is_ok()
        {
            return;
        }
        windows(cx).settings = None;
    }
    let bounds = Bounds::centered(None, size(px(860.), px(620.)), cx);
    let options = WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(bounds)),
        titlebar: Some(TitlebarOptions {
            title: Some("evsearch Settings".into()),
            appears_transparent: false,
            traffic_light_position: Some(Point { x: px(12.), y: px(12.) }),
        }),
        focus: true,
        show: true,
        kind: WindowKind::Normal,
        is_resizable: true,
        window_min_size: Some(size(px(700.), px(480.))),
        app_id: Some("evsearch-launcher".into()),
        ..Default::default()
    };
    if windows(cx).opening_settings {
        return;
    }
    windows(cx).opening_settings = true;
    let opening =
        cx.open_window(options, move |window, cx| cx.new(|cx| SettingsView::new(page.unwrap_or(Page::General), window, cx)));
    cx.spawn(async move |cx| {
        let opened = opening.await;
        cx.update(|cx| {
            windows(cx).opening_settings = false;
            match opened {
                Ok(handle) => {
                    windows(cx).settings = Some(handle);
                    let _ = handle.update(cx, |_, window, cx| {
                        window.activate_window();
                        cx.activate(true);
                    });
                }
                Err(err) => log::error!("couldn't open Settings: {err:#}"),
            }
        });
    })
    .detach();
}

/// Called when the settings window closes.
pub fn settings_closed(cx: &mut App) {
    windows(cx).settings = None;
}
