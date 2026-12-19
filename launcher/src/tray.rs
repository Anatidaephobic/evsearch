//! The menu bar icon (macOS) / notification area icon (Windows). Linux has none in this version.
//!
//! On a Mac a click opens the menu, as menu bar icons do. On Windows a click opens the search window
//! and a right-click opens the menu, as tray icons do there; hovering shows what evsearch is doing.
//! The icon is the evsearch "Search e" from `assets/icon` (see its README).

use futures::channel::mpsc::UnboundedSender;

use crate::Command;

/// Keeps the icon alive and lets the status line be updated.
pub struct Tray {
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    icon: tray_icon::TrayIcon,
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    status: tray_icon::menu::MenuItem,
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    open: tray_icon::menu::MenuItem,
}

impl gpui::Global for Tray {}

impl Tray {
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    pub fn create(commands: UnboundedSender<Command>, shortcut: &str) -> anyhow::Result<Self> {
        use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
        use tray_icon::TrayIconBuilder;

        let status = MenuItem::with_id("status", "Checking your folders…", false, None);
        let open = MenuItem::with_id("open", open_label(shortcut), true, None);
        let settings = MenuItem::with_id("settings", "Settings…", true, None);
        let run = MenuItem::with_id("run", "Update Now", true, None);
        let quit = MenuItem::with_id("quit", "Quit evsearch", true, None);
        let menu = Menu::new();
        menu.append(&status)?;
        menu.append(&PredefinedMenuItem::separator())?;
        menu.append(&open)?;
        menu.append(&settings)?;
        menu.append(&run)?;
        menu.append(&PredefinedMenuItem::separator())?;
        menu.append(&quit)?;

        #[cfg(target_os = "windows")]
        let click_commands = commands.clone();
        MenuEvent::set_event_handler(Some(std::sync::Arc::new(move |event: MenuEvent| {
            let command = match event.id.0.as_str() {
                "open" => Command::ToggleLauncher,
                "settings" => Command::OpenSettings,
                "run" => Command::RunWatch,
                "quit" => Command::Quit,
                _ => return,
            };
            let _ = commands.unbounded_send(command);
        })));

        // Windows: a left click opens the search window; the menu is on the right button.
        #[cfg(target_os = "windows")]
        {
            use tray_icon::{MouseButton, MouseButtonState, TrayIconEvent};
            TrayIconEvent::set_event_handler(Some(move |event: TrayIconEvent| {
                if let TrayIconEvent::Click { button: MouseButton::Left, button_state: MouseButtonState::Up, .. } = event {
                    let _ = click_commands.unbounded_send(Command::ShowLauncher);
                }
            }));
        }

        let icon = tray_icon()?;
        let builder = TrayIconBuilder::new().with_id("evsearch").with_tooltip("evsearch");
        #[cfg(target_os = "macos")]
        let builder = builder.with_icon_templated(icon);
        #[cfg(not(target_os = "macos"))]
        let builder = builder.with_icon(icon);
        let built = builder
            .with_menu(Box::new(menu))
            .with_menu_on_left_click(cfg!(target_os = "macos"))
            .build()?;
        Ok(Self { icon: built, status, open })
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    pub fn create(_commands: UnboundedSender<Command>, _shortcut: &str) -> anyhow::Result<Self> {
        anyhow::bail!("no menu bar icon on this system yet")
    }

    /// Shows what evsearch is doing: the first line of the menu, and on Windows the hover text too.
    pub fn set_status(&self, _text: &str) {
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        self.status.set_text(_text);
        #[cfg(target_os = "windows")]
        if let Err(err) = self.icon.set_tooltip(Some(tooltip(_text))) {
            log::debug!("couldn't update the tray hover text: {err}");
        }
    }

    /// Keeps the shortcut shown next to Search Files in step with Settings.
    pub fn set_shortcut(&self, _shortcut: &str) {
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        self.open.set_text(open_label(_shortcut));
    }
}

#[cfg_attr(not(any(target_os = "macos", target_os = "windows")), allow(dead_code))]
fn open_label(shortcut: &str) -> String {
    if shortcut.is_empty() { "Search Files".into() } else { format!("Search Files\t{shortcut}") }
}

/// The Windows hover text: the app's name over its status. Windows shows at most 127 characters.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn tooltip(status: &str) -> String {
    const MAX: usize = 127;
    let full = if status.is_empty() { "evsearch".to_string() } else { format!("evsearch\n{status}") };
    if full.encode_utf16().count() <= MAX {
        return full;
    }
    let mut out = String::new();
    for ch in full.chars() {
        if out.encode_utf16().count() + ch.len_utf16() > MAX - 1 {
            break;
        }
        out.push(ch);
    }
    out.push('…');
    out
}

/// The Windows tray icon, in every size Windows may ask for (16 to 48 px, 100% to 300% scaling).
#[cfg(target_os = "windows")]
const TRAY_ICO: &[u8] = include_bytes!("../assets/icon/evsearch-tray.ico");
/// Used if the .ico can't be loaded.
#[cfg(target_os = "windows")]
const TRAY_PNG: &[u8] = include_bytes!("../assets/icon/evsearch-tray-32.png");
/// The menu bar icon at 2x: black, a template image that macOS tints to suit the menu bar.
#[cfg(target_os = "macos")]
const TRAY_PNG: &[u8] = include_bytes!("../assets/icon/evsearch-tray-template@2x.png");

#[cfg(any(target_os = "macos", target_os = "windows"))]
fn tray_icon() -> anyhow::Result<tray_icon::Icon> {
    use tray_icon::Icon;
    // Windows loads an icon only from a file, and picks the size that fits the screen's scaling.
    #[cfg(target_os = "windows")]
    {
        let path = crate::settings::data_dir().join("evsearch-tray.ico");
        let loaded = write_if_changed(&path, TRAY_ICO)
            .map_err(anyhow::Error::from)
            .and_then(|()| Icon::from_path(&path, None).map_err(anyhow::Error::from));
        match loaded {
            Ok(icon) => return Ok(icon),
            Err(err) => log::warn!("couldn't load the tray icon from {}: {err:#}", path.display()),
        }
    }
    let (rgba, width, height) = decode_png(TRAY_PNG)?;
    // The 36 px Mac image is drawn at 18 points.
    let scale = if cfg!(target_os = "macos") { 2.0 } else { 1.0 };
    Ok(Icon::from_rgba_with_scale(rgba, width, height, scale)?)
}

#[cfg(target_os = "windows")]
fn write_if_changed(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    if std::fs::read(path).is_ok_and(|old| old == bytes) {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, bytes)
}

/// Decodes an 8-bit RGBA PNG, as the icon files are, to RGBA pixels.
#[cfg_attr(not(any(target_os = "macos", target_os = "windows")), allow(dead_code))]
fn decode_png(bytes: &[u8]) -> anyhow::Result<(Vec<u8>, u32, u32)> {
    let mut reader = png::Decoder::new(std::io::Cursor::new(bytes)).read_info()?;
    let mut pixels = vec![0; reader.output_buffer_size().unwrap_or(0)];
    let info = reader.next_frame(&mut pixels)?;
    anyhow::ensure!(
        (info.color_type, info.bit_depth) == (png::ColorType::Rgba, png::BitDepth::Eight),
        "the icon isn't an 8-bit RGBA PNG"
    );
    pixels.truncate(info.buffer_size());
    Ok((pixels, info.width, info.height))
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_icon_files_decode_at_their_sizes() {
        for (bytes, size) in [
            (&include_bytes!("../assets/icon/evsearch-tray-32.png")[..], 32),
            (&include_bytes!("../assets/icon/evsearch-tray-template@2x.png")[..], 36),
        ] {
            let (pixels, width, height) = super::decode_png(bytes).unwrap();
            assert_eq!((width, height), (size, size));
            assert_eq!(pixels.len(), (size * size * 4) as usize);
            assert!(pixels.chunks(4).any(|p| p[3] > 200), "something is drawn");
            assert!(pixels.chunks(4).any(|p| p[3] == 0), "the background is clear");
        }
        let ico = include_bytes!("../assets/icon/evsearch-tray.ico");
        assert_eq!(&ico[..4], &[0, 0, 1, 0], "an .ico file");
    }

    #[test]
    fn the_menu_shows_the_shortcut_when_there_is_one() {
        assert_eq!(super::open_label("Ctrl+Alt+Space"), "Search Files\tCtrl+Alt+Space");
        assert_eq!(super::open_label(""), "Search Files");
    }

    #[test]
    fn the_hover_text_fits_in_what_windows_shows() {
        assert_eq!(super::tooltip("Up to date"), "evsearch\nUp to date");
        assert_eq!(super::tooltip(""), "evsearch");
        let long = super::tooltip(&"ü".repeat(300));
        assert!(long.encode_utf16().count() <= 127);
        assert!(long.ends_with('…'));
    }
}
