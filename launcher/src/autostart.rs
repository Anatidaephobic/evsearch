//! Opening the launcher app when you log in.

use anyhow::{Context as _, Result};
use auto_launch::{AutoLaunch, AutoLaunchBuilder};

fn auto_launch() -> Result<AutoLaunch> {
    let exe = std::env::current_exe().context("couldn't find this app's own path")?;
    // On a Mac, register the .app bundle when the program runs from inside one.
    let path = app_bundle(&exe).unwrap_or(exe);
    AutoLaunchBuilder::new()
        .set_app_name("evsearch Launcher")
        .set_app_path(&path.to_string_lossy())
        .set_macos_launch_mode(auto_launch::MacOSLaunchMode::LaunchAgent)
        .set_windows_enable_mode(auto_launch::WindowsEnableMode::CurrentUser)
        .set_args(&["--background"])
        .build()
        .context("couldn't set up opening at login")
}

fn app_bundle(exe: &std::path::Path) -> Option<std::path::PathBuf> {
    exe.ancestors().find(|p| p.extension().is_some_and(|e| e == "app")).map(|p| p.to_path_buf())
}

pub fn set(enabled: bool) -> Result<()> {
    let launcher = auto_launch()?;
    if enabled {
        launcher.enable().context("couldn't turn on opening at login")
    } else if launcher.is_enabled().unwrap_or(true) {
        launcher.disable().context("couldn't turn off opening at login")
    } else {
        Ok(())
    }
}

pub fn is_enabled() -> Option<bool> {
    auto_launch().ok()?.is_enabled().ok()
}
