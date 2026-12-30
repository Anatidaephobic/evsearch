//! Keeps `evsearch serve` running while the launcher is open. The server unloads the model by
//! itself after five idle minutes (`--idle-timeout 300`), so an always-on server costs little.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::api::{ApiError, Client, Health, uses_pipe};
use crate::settings::{Settings, data_dir};

/// The model unloads after this many idle seconds.
pub const IDLE_TIMEOUT_SECONDS: u32 = 300;

static CHILD: Mutex<Option<Child>> = Mutex::new(None);

#[derive(Clone, Debug)]
pub enum ServerState {
    Checking,
    Running(#[allow(dead_code)] Health),
    Starting,
    /// No `evsearch` program found to start.
    NotInstalled,
    /// Not running, and starting it is off in Settings (or the address isn't this computer).
    Stopped,
    Failed(String),
}

impl ServerState {
    pub fn is_running(&self) -> bool {
        matches!(self, ServerState::Running(_))
    }

    pub fn describe(&self) -> String {
        match self {
            ServerState::Checking => "Starting search…".into(),
            ServerState::Running(_) => "Search is running".into(),
            ServerState::Starting => "Starting search…".into(),
            ServerState::NotInstalled => {
                "The search engine isn't installed. Run the evsearch installer again.".into()
            }
            ServerState::Stopped => "Search isn't running. Turn on Start search automatically in Settings › Advanced.".into(),
            ServerState::Failed(why) => format!("Search didn't start: {why}"),
        }
    }
}

fn exe_name() -> &'static str {
    if cfg!(windows) { "evsearch.exe" } else { "evsearch" }
}

/// The engine that came with the app, in the download that needs no Python: `engine/` beside this
/// program, or in the Resources of a Mac app.
fn bundled_evsearch(app: &Path) -> Option<PathBuf> {
    let dir = app.parent()?;
    let mut engines = vec![dir.join("engine")];
    if cfg!(target_os = "macos")
        && let Some(contents) = dir.parent()
    {
        engines.push(contents.join("Resources").join("engine"));
    }
    engines.into_iter().map(|d| d.join(exe_name())).find(|p| p.is_file())
}

/// Where to look for `evsearch`: the path in Settings, then the engine that came with the app, then
/// PATH, then the usual install folders (apps opened from the Dock or Start menu don't get the
/// shell's PATH).
pub fn find_evsearch(configured: &str) -> Option<PathBuf> {
    let configured = configured.trim();
    if !configured.is_empty() {
        let path = PathBuf::from(configured);
        return path.is_file().then_some(path);
    }
    if let Some(bundled) = std::env::current_exe().ok().and_then(|app| bundled_evsearch(&app)) {
        return Some(bundled);
    }
    let mut dirs: Vec<PathBuf> = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
    if let Some(home) = dirs::home_dir() {
        dirs.push(home.join(".local").join("bin"));
        dirs.push(home.join(".cargo").join("bin"));
    }
    if cfg!(target_os = "macos") {
        dirs.push("/opt/homebrew/bin".into());
        dirs.push("/usr/local/bin".into());
    }
    if cfg!(windows)
        && let Some(appdata) = std::env::var_os("APPDATA")
    {
        dirs.push(Path::new(&appdata).join("Python").join("Scripts"));
    }
    dirs.into_iter().map(|d| d.join(exe_name())).find(|p| p.is_file())
}

/// Host and port of a local server URL, or None when it points at another computer.
pub fn local_port(url: &str) -> Option<u16> {
    let rest = url.strip_prefix("http://")?;
    let authority = rest.split('/').next()?;
    let (host, port) = match authority.rsplit_once(':') {
        Some((host, port)) => (host, port.parse().ok()?),
        None => (authority, 80),
    };
    matches!(host, "127.0.0.1" | "localhost" | "[::1]").then_some(port)
}

/// Checks the server and starts it if it's down and Settings allow. Blocks: call off the UI thread.
pub fn ensure_running(client: &Client, settings: &Settings) -> ServerState {
    match client.health() {
        Ok(health) => return ServerState::Running(health),
        // Starting another server wouldn't help: it couldn't take the name either.
        Err(err @ ApiError::Refused(_)) => return ServerState::Failed(err.to_string()),
        Err(_) => {}
    }
    if !settings.start_server {
        return ServerState::Stopped;
    }
    let Some(port) = local_port(client.base_url()) else {
        return ServerState::Stopped;
    };
    {
        let mut child = CHILD.lock().unwrap_or_else(|e| e.into_inner());
        let alive = child.as_mut().is_some_and(|c| matches!(c.try_wait(), Ok(None)));
        if !alive {
            let Some(program) = find_evsearch(&settings.evsearch_path) else {
                return ServerState::NotInstalled;
            };
            match spawn(&program, port, uses_pipe(client.base_url())) {
                Ok(started) => *child = Some(started),
                Err(err) => return ServerState::Failed(err.to_string()),
            }
        }
    }
    // The server answers /health well before any model is loaded.
    let deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(300));
        match client.health() {
            Ok(health) => return ServerState::Running(health),
            Err(err @ ApiError::Refused(_)) => return ServerState::Failed(err.to_string()),
            Err(_) => {}
        }
        let mut child = CHILD.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = child.as_mut()
            && let Ok(Some(status)) = c.try_wait()
        {
            *child = None;
            // An engine from before the pipe doesn't know `--pipe`, and exits with a usage error.
            if uses_pipe(client.base_url()) && status.code() == Some(2) {
                return ServerState::Failed(
                    "the search engine is older than this window. Run the evsearch installer again.".into(),
                );
            }
            return ServerState::Failed(format!("it stopped ({status}); see {}", log_path().display()));
        }
    }
    ServerState::Starting
}

pub fn log_path() -> PathBuf {
    data_dir().join("serve.log")
}

fn spawn(program: &Path, port: u16, private: bool) -> std::io::Result<Child> {
    let log_dir = data_dir();
    std::fs::create_dir_all(&log_dir)?;
    let log = std::fs::OpenOptions::new().create(true).append(true).open(log_path())?;
    let mut command = Command::new(program);
    command.arg("serve");
    if private {
        // Windows: the pipe only this account can open, and no network port.
        command.arg("--pipe");
    } else {
        command.args(["--host", "127.0.0.1", "--port", &port.to_string()]);
    }
    command
        .args(["--idle-timeout", &IDLE_TIMEOUT_SECONDS.to_string()])
        // The server stops by itself if this app goes away without stopping it.
        .env("EVSEARCH_PARENT_PID", std::process::id().to_string())
        .stdin(Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    log::info!("starting {} serve", program.display());
    command.spawn()
}

/// Whether the server running now is one this app started.
pub fn is_ours() -> bool {
    let mut child = CHILD.lock().unwrap_or_else(|e| e.into_inner());
    child.as_mut().is_some_and(|c| matches!(c.try_wait(), Ok(None)))
}

/// Stops the server if this app started it.
pub fn stop_ours() {
    let mut child = CHILD.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(mut c) = child.take() {
        let _ = c.kill();
        let _ = c.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_starts_servers_on_this_computer() {
        assert_eq!(local_port("http://127.0.0.1:8174"), Some(8174));
        assert_eq!(local_port("http://localhost:9000/"), Some(9000));
        assert_eq!(local_port("http://localhost"), Some(80));
        assert_eq!(local_port("http://192.168.1.4:8174"), None);
        assert_eq!(local_port("https://127.0.0.1:8174"), None);
    }

    #[test]
    fn finds_the_engine_that_came_with_the_app() {
        let dir = std::env::temp_dir().join(format!("evsearch-bundled-{}", std::process::id()));
        let app = dir.join("evsearch-launcher");
        assert_eq!(bundled_evsearch(&app), None);
        std::fs::create_dir_all(dir.join("engine")).unwrap();
        std::fs::write(dir.join("engine").join(exe_name()), "").unwrap();
        assert_eq!(bundled_evsearch(&app), Some(dir.join("engine").join(exe_name())));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_configured_path_must_exist() {
        assert!(find_evsearch("/definitely/not/here/evsearch").is_none());
    }
}
