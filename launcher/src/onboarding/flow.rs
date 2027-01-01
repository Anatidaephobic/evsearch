//! The choices setup makes and what happens with them. No UI code, so it's unit-tested directly.

use std::time::Duration;

use serde_json::Value;

use crate::api::{ApiError, Client, Runtime, WatchConfig};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Model,
    Engine,
    Rerank,
    Folders,
    Updates,
    Ready,
}

/// The setup screens for this computer. A Mac uses MLX, so it has no engine to pick and no
/// reranker yet, and your own model needs no engine either.
pub fn steps(mac: bool, own_model: bool, runtime: Option<&Runtime>) -> Vec<Step> {
    let mut steps = vec![Step::Model];
    if !mac && !own_model && runtime.is_none_or(|r| r.supported) {
        steps.push(Step::Engine);
    }
    if !mac {
        steps.push(Step::Rerank);
    }
    steps.extend([Step::Folders, Step::Updates, Step::Ready]);
    steps
}

/// PyTorch is offered beside llama.cpp only when it is this much faster.
const MIN_GAIN: i64 = 25;

/// How much faster PyTorch would index here, when that is worth a tile of its own.
pub fn torch_gain(runtime: &Runtime) -> Option<i64> {
    if runtime.pytorch.installed {
        return runtime.torch_gain_percent.filter(|g| *g >= MIN_GAIN);
    }
    let offered = runtime.offer.as_ref().and_then(|o| o.gain_percent).map(i64::from);
    offered.filter(|g| *g >= MIN_GAIN && runtime.pytorch.can_install)
}

/// The engine that's selected: the one picked on screen, else the one in use.
pub fn selected_engine(runtime: Option<&Runtime>, picked: Option<&str>) -> String {
    picked
        .map(str::to_string)
        .or_else(|| runtime.and_then(|r| r.engine.clone()))
        .unwrap_or_else(|| "llama-gpu".into())
}

/// Whether text typed into this server address leaves the computer.
pub fn is_remote(url: &str) -> bool {
    let url = url.trim();
    if url.is_empty() {
        return false;
    }
    let host = host_of(url);
    !(host == "localhost" || host.starts_with("127.") || host == "::1")
}

pub fn host_of(url: &str) -> String {
    let rest = url.trim().split_once("://").map_or(url.trim(), |(_, rest)| rest);
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let authority = authority.rsplit_once('@').map_or(authority, |(_, host)| host);
    if let Some(v6) = authority.strip_prefix('[') {
        return v6.split(']').next().unwrap_or_default().to_lowercase();
    }
    authority.split(':').next().unwrap_or_default().to_lowercase()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scan {
    #[default]
    Now,
    /// During the night, by the background schedule.
    Tonight,
}

/// Everything picked in setup that is applied at the end.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Choices {
    pub folders: Vec<String>,
    pub include: Vec<String>,
    pub scan: Scan,
    pub background: bool,
    pub on_battery: bool,
    pub max_minutes: f64,
    /// Turn the reranker on or off; None leaves it alone.
    pub rerank: Option<bool>,
    /// An engine picked by hand; None leaves the check's pick.
    pub engine: Option<String>,
}

impl Choices {
    /// A night scan is run by the background schedule, so it needs that on.
    pub fn wants_background(&self) -> bool {
        self.background || self.scan == Scan::Tonight
    }

    /// The saved Watch settings with these choices in them.
    pub fn watch_config(&self, mut base: WatchConfig) -> WatchConfig {
        base.folders = self.folders.clone();
        base.include = self.include.clone();
        base.on_battery = self.on_battery;
        base.max_minutes = self.max_minutes;
        if self.scan == Scan::Tonight {
            base.extra.insert("catch_up".into(), Value::String("overnight".into()));
        }
        base
    }
}

/// Saves what setup picked. This is the part that has to work before the window closes.
pub fn save(client: &Client, choices: &Choices) -> Result<(), String> {
    let current = client.watch_config().map_err(|e| format!("Couldn't read your folder settings: {e}"))?;
    client
        .save_watch_config(&choices.watch_config(current.config))
        .map_err(|e| format!("Couldn't save your folders: {e}"))?;
    let background = client.background().ok();
    if let Some(background) = background.filter(|b| b.supported && b.enabled != choices.wants_background()) {
        client
            .set_background(!background.enabled)
            .map_err(|e| format!("Couldn't change background updates: {e}"))?;
    }
    Ok(())
}

/// What the work after the window closes needs the app to do.
pub trait Host {
    /// Waits, without blocking the app's window.
    fn sleep(&self, time: Duration);
    /// Restarts the server this app runs, so that it loads another engine.
    fn restart_server(&self);
}

/// The rest, once setup is saved: wait for the speed check, switch or add the engine, turn the
/// reranker on, and start the first scan. Returns what went wrong, if anything, but carries on
/// past everything it can, so that the scan still happens.
pub fn follow_up(client: &Client, choices: &Choices, host: &dyn Host) -> Vec<String> {
    let mut problems = Vec::new();
    let mut runtime = idle_runtime(client, host);
    if let (Some(engine), Some(now)) = (choices.engine.as_deref(), runtime.as_ref())
        && now.supported
        && now.engine.as_deref() != Some(engine)
    {
        let changed = if engine == "torch" && !now.pytorch.installed {
            client.add_pytorch().map(|_| ()).map_err(|e| format!("Couldn't add PyTorch: {e}"))
        } else {
            client.set_engine(engine).map(|_| ()).map_err(|e| format!("Couldn't switch the engine: {e}"))
        };
        match changed {
            Ok(()) => {
                runtime = idle_runtime(client, host);
                if let Some(error) = runtime.as_ref().and_then(|r| r.pytorch.error.clone()) {
                    problems.push(format!("Couldn't add PyTorch: {error}"));
                }
            }
            Err(problem) => problems.push(problem),
        }
    }
    if runtime.is_some_and(|r| r.restart_needed) {
        host.restart_server();
    }
    if let Some(on) = choices.rerank
        && let Err(err) = client.set_rerank(on)
    {
        problems.push(format!("Couldn't change the result order: {err}"));
    }
    if choices.scan == Scan::Now {
        match client.start_watch(false) {
            // Already going is what we wanted.
            Ok(_) | Err(ApiError::Status { status: 409, .. }) => {}
            Err(err) => problems.push(format!("Couldn't start the first scan: {err}")),
        }
    }
    problems
}

/// The server's runtime report once no speed check or install is going and no check is on hold. None when it can't say
/// (an older server). A check takes about a minute and a PyTorch download can take much longer.
fn idle_runtime(client: &Client, host: &dyn Host) -> Option<Runtime> {
    let mut failures = 0;
    loop {
        match client.runtime() {
            // A check that was stopped holds things up until it's resumed or skipped: scanning now
            // would fetch the very model whose download was just stopped.
            Ok(runtime) if !runtime.running && !runtime.pytorch.installing && !runtime.stopped => return Some(runtime),
            Ok(_) => failures = 0,
            Err(ApiError::Status { status: 404, .. }) => return None,
            Err(_) => failures += 1,
        }
        if failures >= 30 {
            return None;
        }
        host.sleep(Duration::from_secs(2));
    }
}

/// Where the reranker's example is in its loop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Demo {
    /// Found fast, in a rough order.
    Found,
    /// Reading this row, this far along.
    Reading(usize, f32),
    /// In the new order, this far into moving there.
    Sorted(f32),
}

/// The rows of the reranker's example: name, what it says (none for the photo), and the place it
/// moves to.
pub const HITS: [(&str, Option<&str>, usize); 4] = [
    ("lease.pdf", Some("Rent is due monthly on the first."), 3),
    ("reminder.eml", Some("March rent is due on Friday."), 1),
    ("flat.jpg", None, 2),
    ("bank.txt", Some("Sent to your landlord on March 1."), 0),
];

pub fn demo(seconds: f32) -> Demo {
    const MOVE: f32 = 0.8;
    let t = seconds % 8.2;
    match t {
        t if t < 1.7 => Demo::Found,
        t if t < 2.4 => Demo::Reading(0, (t - 1.7) / 0.7),
        t if t < 3.1 => Demo::Reading(1, (t - 2.4) / 0.7),
        t if t < 4.0 => Demo::Reading(3, ((t - 3.1) / 0.7).min(1.0)),
        t => Demo::Sorted(((t - 4.0) / MOVE).min(1.0)),
    }
}

/// How far down a row is, in rows.
pub fn demo_position(row: usize, demo: Demo) -> f32 {
    match demo {
        Demo::Sorted(moved) => {
            let eased = 1.0 - (1.0 - moved).powi(3);
            row as f32 + (HITS[row].2 as f32 - row as f32) * eased
        }
        _ => row as f32,
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::io::{BufRead as _, BufReader, Read as _, Write as _};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::api::{PyTorch, RuntimeOffer};

    fn offered(gain: u32, can_install: bool) -> Runtime {
        Runtime {
            supported: true,
            offer: Some(RuntimeOffer { gain_percent: Some(gain), download_gb: Some(5.2) }),
            pytorch: PyTorch { can_install, ..Default::default() },
            ..Default::default()
        }
    }

    #[test]
    fn each_computer_gets_the_screens_that_apply() {
        use Step::*;
        let pc = Runtime { supported: true, ..Default::default() };
        assert_eq!(steps(false, false, Some(&pc)), [Model, Engine, Rerank, Folders, Updates, Ready]);
        assert_eq!(steps(false, true, Some(&pc)), [Model, Rerank, Folders, Updates, Ready]);
        assert_eq!(steps(true, false, None), [Model, Folders, Updates, Ready]);
        assert_eq!(steps(false, false, Some(&Runtime::default())), [Model, Rerank, Folders, Updates, Ready]);
    }

    #[test]
    fn pytorch_gets_a_tile_only_when_it_is_worth_it_and_can_be_had() {
        assert_eq!(torch_gain(&offered(32, true)), Some(32));
        assert_eq!(torch_gain(&offered(20, true)), None);
        assert_eq!(torch_gain(&offered(32, false)), None);
        let installed = Runtime {
            torch_gain_percent: Some(40),
            pytorch: PyTorch { installed: true, ..Default::default() },
            ..Default::default()
        };
        assert_eq!(torch_gain(&installed), Some(40));
        assert_eq!(torch_gain(&Runtime { torch_gain_percent: Some(-10), ..installed }), None);
    }

    #[test]
    fn only_addresses_on_this_computer_keep_text_here() {
        for url in ["", "http://localhost:11434", "127.0.0.1:8000/v1", "http://[::1]:11434", "LOCALHOST"] {
            assert!(!is_remote(url), "{url}");
        }
        for url in ["https://api.example.com/v1", "http://192.168.1.5:11434", "http://localhost@evil.example", "localhost.evil.example"] {
            assert!(is_remote(url), "{url}");
        }
        assert_eq!(host_of("https://user:pw@Api.Example.com:443/v1"), "api.example.com");
    }

    #[test]
    fn a_night_scan_turns_on_what_runs_it() {
        let choices = Choices { folders: vec!["/a".into()], scan: Scan::Tonight, max_minutes: 15.0, ..Default::default() };
        assert!(choices.wants_background());
        let config = choices.watch_config(WatchConfig { folders: vec!["/old".into()], ..Default::default() });
        assert_eq!(config.folders, ["/a"]);
        assert_eq!(config.max_minutes, 15.0);
        assert_eq!(config.extra.get("catch_up").and_then(Value::as_str), Some("overnight"));
        let now = Choices { scan: Scan::Now, ..choices };
        assert!(!now.wants_background());
        assert!(!now.watch_config(WatchConfig::default()).extra.contains_key("catch_up"));
    }

    #[test]
    fn the_example_ends_with_the_answer_on_top_and_the_photo_still() {
        assert_eq!(demo(0.0), Demo::Found);
        assert!(matches!(demo(2.0), Demo::Reading(0, _)));
        assert_eq!(demo(6.0), Demo::Sorted(1.0));
        assert_eq!(demo_position(3, demo(6.0)), 0.0);
        assert_eq!(demo_position(2, demo(6.0)), 2.0);
        assert_eq!(demo_position(3, demo(1.0)), 3.0);
    }

    struct Quick {
        sleeps: Cell<usize>,
        restarts: Cell<usize>,
    }

    impl Host for Quick {
        fn sleep(&self, _: Duration) {
            self.sleeps.set(self.sleeps.get() + 1);
        }
        fn restart_server(&self) {
            self.restarts.set(self.restarts.get() + 1);
        }
    }

    /// A server that answers from a script and writes down what it was asked.
    fn stand_in(answer: impl Fn(&str, usize) -> (u16, String) + Send + 'static) -> (Client, Arc<Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let log = seen.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut request = String::new();
                if reader.read_line(&mut request).is_err() {
                    continue;
                }
                let mut length = 0;
                loop {
                    let mut header = String::new();
                    if reader.read_line(&mut header).is_err() || header.trim().is_empty() {
                        break;
                    }
                    if let Some(n) = header.to_lowercase().strip_prefix("content-length:") {
                        length = n.trim().parse().unwrap_or(0);
                    }
                }
                let mut body = vec![0; length];
                let _ = reader.read_exact(&mut body);
                let mut words = request.split_whitespace();
                let call = format!("{} {}", words.next().unwrap_or(""), words.next().unwrap_or(""));
                let times = {
                    let mut log = log.lock().unwrap();
                    let times = log.iter().filter(|l| l.starts_with(&call)).count();
                    let body = serde_json::from_slice::<Value>(&body).map(|v| v.to_string()).unwrap_or_default();
                    log.push(format!("{call} {body}").trim_end().to_string());
                    times
                };
                let (status, text) = answer(&call, times);
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
                    text.len()
                );
            }
        });
        (Client::new(&address), seen)
    }

    fn quick() -> Quick {
        Quick { sleeps: Cell::new(0), restarts: Cell::new(0) }
    }

    #[test]
    fn setup_saves_folders_then_turns_on_the_schedule_for_a_night_scan() {
        let (client, seen) = stand_in(|call, _| match call {
            "GET /v1/watch/config" => (200, r#"{"config":{"folders":["/home/a/Documents"],"priority":"low"}}"#.into()),
            "PUT /v1/watch/config" => (200, r#"{"config":{}}"#.into()),
            _ => (200, format!(r#"{{"supported":true,"enabled":{}}}"#, call.starts_with("PUT"))),
        });
        let choices = Choices { folders: vec!["/x".into()], scan: Scan::Tonight, ..Default::default() };
        save(&client, &choices).unwrap();
        let seen = seen.lock().unwrap();
        assert!(seen[1].starts_with("PUT /v1/watch/config"), "{seen:?}");
        // Settings the screens don't show are kept.
        assert!(seen[1].contains(r#""priority":"low""#) && seen[1].contains(r#""catch_up":"overnight""#), "{seen:?}");
        assert_eq!(seen[3], r#"PUT /v1/watch/background {"enabled":true}"#);
    }

    #[test]
    fn a_night_scan_starts_nothing_now() {
        let (client, seen) = stand_in(|_, _| (200, r#"{"supported":true}"#.into()));
        let problems = follow_up(&client, &Choices { scan: Scan::Tonight, ..Default::default() }, &quick());
        assert!(problems.is_empty(), "{problems:?}");
        assert!(!seen.lock().unwrap().iter().any(|l| l.contains("/v1/watch/run")));
    }

    #[test]
    fn the_first_scan_waits_for_the_check_and_the_engine() {
        let (client, seen) = stand_in(|call, times| match call {
            // Checking, then idle with PyTorch not there; installing, then done.
            "GET /v1/runtime" => (
                200,
                match times {
                    0 => r#"{"supported":true,"running":true}"#,
                    1 => r#"{"supported":true,"engine":"llama-gpu","pytorch":{"can_install":true}}"#,
                    2 => r#"{"supported":true,"pytorch":{"installing":true}}"#,
                    _ => r#"{"supported":true,"engine":"torch","restart_needed":true,"pytorch":{"installed":true}}"#,
                }
                .into(),
            ),
            "POST /v1/watch/run" => (200, r#"{"job":null}"#.into()),
            _ => (200, "{}".into()),
        });
        let host = quick();
        let choices = Choices { engine: Some("torch".into()), rerank: Some(true), ..Default::default() };
        let problems = follow_up(&client, &choices, &host);
        assert!(problems.is_empty(), "{problems:?}");
        let calls: Vec<String> = seen.lock().unwrap().iter().filter(|l| !l.starts_with("GET")).cloned().collect();
        assert_eq!(
            calls,
            [
                "POST /v1/runtime/pytorch",
                r#"POST /v1/rerank/setup {"enabled":true}"#,
                r#"POST /v1/watch/run {"dry_run":false}"#
            ]
        );
        assert_eq!((host.sleeps.get(), host.restarts.get()), (2, 1));
    }

    #[test]
    fn a_stopped_speed_check_holds_the_first_scan_until_it_is_dealt_with() {
        let (client, seen) = stand_in(|call, times| match call {
            "GET /v1/runtime" => (200, format!(r#"{{"supported":true,"stopped":{}}}"#, times < 3)),
            _ => (200, r#"{"job":null}"#.into()),
        });
        let host = quick();
        assert!(follow_up(&client, &Choices::default(), &host).is_empty());
        assert_eq!(host.sleeps.get(), 3);
        assert!(seen.lock().unwrap().last().unwrap().starts_with("POST /v1/watch/run"));
    }

    #[test]
    fn a_failed_engine_switch_still_scans() {
        let (client, seen) = stand_in(|call, _| match call {
            "GET /v1/runtime" => (200, r#"{"supported":true,"engine":"llama-gpu"}"#.into()),
            "PUT /v1/runtime/engine" => (409, r#"{"detail":"no"}"#.into()),
            _ => (200, r#"{"job":null}"#.into()),
        });
        let problems = follow_up(&client, &Choices { engine: Some("llama-cpu".into()), ..Default::default() }, &quick());
        assert_eq!(problems, ["Couldn't switch the engine: no"]);
        assert!(seen.lock().unwrap().iter().any(|l| l.starts_with("POST /v1/watch/run")));
    }
}
