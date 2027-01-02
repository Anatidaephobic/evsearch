//! Client for `evsearch serve`. Blocking calls: run them off the UI thread.
#![allow(dead_code)] // Some API fields are kept for later use and for tests.

use std::collections::BTreeMap;
use std::time::Duration;

use anyhow::{Context as _, Result, anyhow};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The server on this computer. On Windows this address means its private pipe, not the port.
pub const DEFAULT_BASE_URL: &str = "http://127.0.0.1:8174";

/// Whether this address is reached over the private pipe. Any other address, typed into the
/// settings file, is still used as it is.
pub fn uses_pipe(base_url: &str) -> bool {
    cfg!(windows) && base_url.trim_end_matches('/') == DEFAULT_BASE_URL
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct SearchRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub query: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub formats: Option<Vec<String>>,
    pub scope: String,
    pub top_k: u32,
    pub group_by_file: bool,
    pub with_thumbnail_only: bool,
    /// Ask the server to re-sort text results with its rerank model. Without it the answer comes
    /// at once and says whether asking again would re-sort anything.
    pub rerank: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct SimilarRequest {
    pub path: String,
    pub chunk_index: i64,
    pub scope: String,
    pub top_k: u32,
    pub include_same_file: bool,
    pub with_thumbnail_only: bool,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct FolderNote {
    pub path_prefix: String,
    pub description: String,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct Hit {
    #[serde(default)]
    pub rank: u32,
    pub file_path: String,
    pub file_name: String,
    #[serde(default)]
    pub folder: String,
    #[serde(default = "yes")]
    pub exists: bool,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub centering_bucket: Option<String>,
    #[serde(default)]
    pub score: f64,
    /// Set on the results the rerank model put in order.
    #[serde(default)]
    pub rerank_score: Option<f64>,
    #[serde(default)]
    pub z: f64,
    #[serde(default)]
    pub weak: bool,
    #[serde(default)]
    pub chunk_index: Option<i64>,
    #[serde(default)]
    pub loc_start: Option<f64>,
    #[serde(default)]
    pub loc_end: Option<f64>,
    #[serde(default)]
    pub preview: String,
    #[serde(default)]
    pub contexts: Vec<FolderNote>,
    #[serde(default)]
    pub matched_terms: Vec<String>,
    #[serde(default)]
    pub thumbnail: Option<String>,
    #[serde(default)]
    pub thumbnail_url: Option<String>,
}

fn yes() -> bool {
    true
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct SearchResponse {
    #[serde(default)]
    pub count: u32,
    #[serde(default)]
    pub hits: Vec<Hit>,
    #[serde(default)]
    pub rerank_available: bool,
}

/// The "better result order" switch, as the server sees it.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct RerankSetup {
    #[serde(default)]
    pub supported: bool,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub downloaded: bool,
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub downloading: bool,
    /// Just downloaded, and being timed on this computer.
    #[serde(default)]
    pub timing: bool,
    /// About how much turning it on downloads.
    #[serde(default)]
    pub download_gb: Option<f64>,
    #[serde(default)]
    pub error: Option<String>,
    /// None from an older server.
    #[serde(default)]
    pub fit: Option<RerankFit>,
}

/// Whether the reranker is worth it on this computer, in the server's words.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct RerankFit {
    /// "recommended", "slow", "too_slow", "short" (of memory, for now), "no", "checking" or "unknown".
    #[serde(default)]
    pub verdict: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub detail: String,
}

/// Which model indexes and searches your text: the built-in one, or your own server's.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct ModelSetup {
    #[serde(default)]
    pub own: bool,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub host: Option<String>,
    /// Whether the server is on this computer, so nothing leaves it.
    #[serde(default)]
    pub local: bool,
    #[serde(default)]
    pub has_key: bool,
    #[serde(default)]
    pub warning: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Health {
    #[serde(default)]
    pub status: String,
    #[serde(default, alias = "model_id")]
    pub model: Option<String>,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub loaded: bool,
    #[serde(default, alias = "idle_timeout_seconds")]
    pub idle_unload_seconds: Option<f64>,
    #[serde(default)]
    pub api_version: Option<String>,
    #[serde(default)]
    pub db_path: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct LastRunSummary {
    #[serde(default)]
    pub state: Option<String>,
    #[serde(default)]
    pub started_at: Option<String>,
    #[serde(default)]
    pub finished_at: Option<String>,
    #[serde(default)]
    pub files_scanned: Option<u64>,
    #[serde(default)]
    pub chunks_embedded: Option<u64>,
    #[serde(default)]
    pub files_quarantined: Option<u64>,
    /// Full paths of the files set aside, as many as the engine listed.
    #[serde(default)]
    pub quarantined_files: Vec<String>,
    #[serde(default)]
    pub timed_out: Option<bool>,
    #[serde(default)]
    pub held: Option<bool>,
    #[serde(default)]
    pub hold_reason: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct WatchSummary {
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub files_indexed: Option<u64>,
    #[serde(default)]
    pub last_run: Option<LastRunSummary>,
    #[serde(default)]
    pub problems: Vec<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct WatchConfig {
    #[serde(default = "one")]
    pub version: u32,
    #[serde(default)]
    pub folders: Vec<String>,
    #[serde(default)]
    pub allow: Vec<String>,
    #[serde(default)]
    pub deny: Vec<String>,
    #[serde(default)]
    pub include: Vec<String>,
    #[serde(default = "personal")]
    pub scope: String,
    #[serde(default)]
    pub max_minutes: f64,
    #[serde(default)]
    pub on_battery: bool,
    /// Keys this client doesn't know about, kept so a save doesn't drop them.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

fn one() -> u32 {
    1
}

fn personal() -> String {
    "personal".into()
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct RuleEntry {
    pub flag: String,
    pub path: String,
    pub status: String,
}

/// Scheduled updates that run while the app is closed.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Background {
    #[serde(default)]
    pub supported: bool,
    #[serde(default)]
    pub enabled: bool,
}

/// PyTorch would be worth its download on this computer (`evsearch tune` found it faster).
#[derive(Clone, Debug, Default, Deserialize)]
pub struct RuntimeOffer {
    #[serde(default)]
    pub gain_percent: Option<u32>,
    #[serde(default)]
    pub download_gb: Option<f64>,
}

/// The runtime speed check (`evsearch tune`) and what it picked, in words ready to show.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Runtime {
    #[serde(default)]
    pub supported: bool,
    #[serde(default)]
    pub checked: bool,
    #[serde(default)]
    pub running: bool,
    #[serde(default)]
    pub summary: Option<String>,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub offer: Option<RuntimeOffer>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub restart_needed: bool,
    /// The engine in use: "llama-gpu", "llama-cpu" or "torch".
    #[serde(default)]
    pub engine: Option<String>,
    /// What can be picked by hand. Empty from an older server.
    #[serde(default)]
    pub engines: Vec<EngineOption>,
    /// How much faster PyTorch timed here, when it is installed and passed its check.
    #[serde(default)]
    pub torch_gain_percent: Option<i64>,
    #[serde(default)]
    pub pytorch: PyTorch,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct EngineOption {
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub recommended: bool,
    #[serde(default)]
    pub installed: bool,
}

/// Whether PyTorch is here, and whether the app can add it.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct PyTorch {
    #[serde(default)]
    pub installed: bool,
    #[serde(default)]
    pub can_install: bool,
    #[serde(default)]
    pub why_not: Option<String>,
    #[serde(default)]
    pub installing: bool,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub download_gb: Option<f64>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct WatchConfigPayload {
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub saved: bool,
    pub config: WatchConfig,
    #[serde(default)]
    pub rules: Vec<RuleEntry>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct IndexInfo {
    #[serde(default)]
    pub exists: bool,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub files: Option<u64>,
    #[serde(default)]
    pub chunks: Option<u64>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct FolderCount {
    pub path: String,
    #[serde(default)]
    pub exists: bool,
    #[serde(default)]
    pub files_indexed: u64,
    /// Which of "system" and "apps" this folder holds or sits inside, on this computer.
    #[serde(default)]
    pub reaches: Vec<String>,
}

/// What the last update (or preview) left out of the chosen folders because the System files
/// or Apps switch was off. Counts are items: a skipped folder counts once.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct LeftOut {
    #[serde(default)]
    pub system: u64,
    #[serde(default)]
    pub apps: u64,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Job {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub dry_run: bool,
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub result: Option<Value>,
    #[serde(default)]
    pub error: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct WatchStatus {
    #[serde(default)]
    pub running: bool,
    #[serde(default)]
    pub config_saved: bool,
    #[serde(default)]
    pub config: WatchConfig,
    #[serde(default)]
    pub rules: Vec<RuleEntry>,
    #[serde(default)]
    pub index: IndexInfo,
    #[serde(default)]
    pub folders: Vec<FolderCount>,
    #[serde(default)]
    pub last_run: Option<Value>,
    #[serde(default)]
    pub job: Option<Job>,
    #[serde(default)]
    pub problems: Vec<String>,
    #[serde(default)]
    pub left_out: LeftOut,
}

#[derive(Deserialize)]
struct JobEnvelope {
    job: Option<Job>,
}

/// An error the server answered with, or a failure to reach it.
#[derive(Debug)]
pub enum ApiError {
    /// Nothing answered: the server isn't running (or isn't reachable yet).
    Unreachable(String),
    /// The server answered with an error status and this `detail`.
    Status { status: u16, detail: String },
    /// Something else is standing in for the server, so nothing was sent.
    Refused(String),
    Other(anyhow::Error),
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ApiError::Unreachable(msg) => write!(f, "evsearch isn't running ({msg})"),
            ApiError::Status { detail, .. } => f.write_str(detail),
            ApiError::Refused(why) => f.write_str(why),
            ApiError::Other(err) => write!(f, "{err:#}"),
        }
    }
}

impl std::error::Error for ApiError {}

impl ApiError {
    pub fn is_unreachable(&self) -> bool {
        matches!(self, ApiError::Unreachable(_))
    }
}

/// Pulls a readable message out of FastAPI's `{"detail": ...}` error bodies.
pub fn error_detail(body: &str) -> String {
    match serde_json::from_str::<Value>(body) {
        Ok(Value::Object(map)) => match map.get("detail") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(items)) => items
                .iter()
                .filter_map(|item| item.get("msg").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("; "),
            Some(other) => other.to_string(),
            None => body.trim().to_string(),
        },
        _ => body.trim().chars().take(300).collect(),
    }
}

#[derive(Clone)]
pub struct Client {
    base: String,
    agent: ureq::Agent,
    slow_agent: ureq::Agent,
}

impl Client {
    pub fn new(base_url: &str) -> Self {
        Self {
            base: base_url.trim_end_matches('/').to_string(),
            agent: agent(base_url, Duration::from_secs(10)),
            // Searches can wait for the model to load after a break.
            slow_agent: agent(base_url, Duration::from_secs(180)),
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base, path)
    }

    pub fn health(&self) -> Result<Health, ApiError> {
        let quick = agent(&self.base, Duration::from_millis(1500));
        read_json(quick.get(&self.url("/health")).call())
    }

    pub fn search(&self, req: &SearchRequest) -> Result<SearchResponse, ApiError> {
        read_json(self.slow_agent.post(&self.url("/v1/search")).send_json(req))
    }

    pub fn similar(&self, req: &SimilarRequest) -> Result<SearchResponse, ApiError> {
        read_json(self.agent.post(&self.url("/v1/search/similar")).send_json(req))
    }

    /// JPEG bytes for a hit's `thumbnail_url` (a server-relative path), at most `size` px.
    pub fn thumbnail(&self, thumbnail_url: &str, size: u32) -> Result<Vec<u8>, ApiError> {
        if !thumbnail_url.starts_with("/v1/thumbnail?") {
            return Err(ApiError::Other(anyhow!("unexpected thumbnail URL")));
        }
        let url = format!("{}&size={size}", self.url(thumbnail_url));
        let response = self.agent.get(&url).call();
        let mut response = check(response)?;
        response
            .body_mut()
            .with_config()
            .limit(8 * 1024 * 1024)
            .read_to_vec()
            .map_err(|e| ApiError::Other(e.into()))
    }

    pub fn watch_summary(&self) -> Result<WatchSummary, ApiError> {
        read_json(self.agent.get(&self.url("/v1/watch/summary")).call())
    }

    pub fn watch_status(&self) -> Result<WatchStatus, ApiError> {
        read_json(self.agent.get(&self.url("/v1/watch/status")).call())
    }

    pub fn watch_config(&self) -> Result<WatchConfigPayload, ApiError> {
        read_json(self.agent.get(&self.url("/v1/watch/config")).call())
    }

    pub fn save_watch_config(&self, config: &WatchConfig) -> Result<WatchConfigPayload, ApiError> {
        read_json(self.agent.put(&self.url("/v1/watch/config")).send_json(config))
    }

    pub fn start_watch(&self, dry_run: bool) -> Result<Option<Job>, ApiError> {
        let body = serde_json::json!({ "dry_run": dry_run });
        let envelope: JobEnvelope = read_json(self.agent.post(&self.url("/v1/watch/run")).send_json(&body))?;
        Ok(envelope.job)
    }

    pub fn watch_job(&self) -> Result<Option<Job>, ApiError> {
        let envelope: JobEnvelope = read_json(self.agent.get(&self.url("/v1/watch/run")).call())?;
        Ok(envelope.job)
    }

    pub fn cancel_watch(&self) -> Result<Option<Job>, ApiError> {
        let envelope: JobEnvelope =
            read_json(self.agent.post(&self.url("/v1/watch/run/cancel")).send_empty())?;
        Ok(envelope.job)
    }

    pub fn background(&self) -> Result<Background, ApiError> {
        read_json(self.agent.get(&self.url("/v1/watch/background")).call())
    }

    pub fn set_background(&self, enabled: bool) -> Result<Background, ApiError> {
        let body = serde_json::json!({ "enabled": enabled });
        read_json(self.agent.put(&self.url("/v1/watch/background")).send_json(&body))
    }

    /// `engine` is one picked in setup that isn't in use yet; the answer is then for that one.
    pub fn rerank_setup(&self, engine: Option<&str>) -> Result<RerankSetup, ApiError> {
        let engine = engine.map(|e| format!("?engine={e}")).unwrap_or_default();
        // The first answer after a start can wait for PyTorch to load.
        read_json(self.slow_agent.get(&self.url(&format!("/v1/rerank/setup{engine}"))).call())
    }

    pub fn set_rerank(&self, enabled: bool) -> Result<RerankSetup, ApiError> {
        let body = serde_json::json!({ "enabled": enabled });
        read_json(self.slow_agent.post(&self.url("/v1/rerank/setup")).send_json(&body))
    }

    pub fn model_setup(&self) -> Result<ModelSetup, ApiError> {
        read_json(self.agent.get(&self.url("/v1/model")).call())
    }

    /// Tries the server and switches to it. `allow_remote` says the person saw that their text
    /// leaves this computer; without it such an address is refused with status 428.
    pub fn set_model(&self, base_url: &str, model: &str, api_key: &str, allow_remote: bool) -> Result<ModelSetup, ApiError> {
        let body = serde_json::json!({
            "base_url": base_url, "model": model, "api_key": api_key, "allow_remote": allow_remote,
        });
        read_json(self.slow_agent.put(&self.url("/v1/model")).send_json(&body))
    }

    pub fn reset_model(&self) -> Result<ModelSetup, ApiError> {
        read_json(self.slow_agent.delete(&self.url("/v1/model")).call())
    }

    pub fn warm(&self) -> Result<Value, ApiError> {
        read_json(self.agent.post(&self.url("/v1/warm")).send_empty())
    }

    pub fn runtime(&self) -> Result<Runtime, ApiError> {
        read_json(self.agent.get(&self.url("/v1/runtime")).call())
    }

    pub fn start_runtime_check(&self) -> Result<Runtime, ApiError> {
        read_json(self.agent.post(&self.url("/v1/runtime/check")).send_empty())
    }

    /// Picks an engine by hand; picking the check's own pick goes back to following it.
    pub fn set_engine(&self, engine: &str) -> Result<Runtime, ApiError> {
        let body = serde_json::json!({ "engine": engine });
        read_json(self.slow_agent.put(&self.url("/v1/runtime/engine")).send_json(&body))
    }

    /// Starts adding PyTorch to this install; `runtime` says how it is going.
    pub fn add_pytorch(&self) -> Result<Runtime, ApiError> {
        read_json(self.slow_agent.post(&self.url("/v1/runtime/pytorch")).send_empty())
    }

    pub fn unload(&self) -> Result<Value, ApiError> {
        read_json(self.agent.post(&self.url("/v1/unload")).send_empty())
    }
}

fn agent(base_url: &str, timeout: Duration) -> ureq::Agent {
    let config = ureq::config::Config::builder()
            .timeout_global(Some(timeout))
            .timeout_connect(Some(Duration::from_millis(1500)))
            .http_status_as_error(false)
            // Only ever talks to the local server; never route that through a proxy.
            .proxy(None)
            // Names this app in the server's log, next to each update it starts.
            .user_agent(concat!("evsearch-launcher/", env!("CARGO_PKG_VERSION")))
            .build();
    #[cfg(windows)]
    if uses_pipe(base_url) {
        let resolver = ureq::unversioned::resolver::DefaultResolver::default();
        return ureq::Agent::with_parts(config, crate::pipe::PipeConnector, resolver);
    }
    #[cfg(not(windows))]
    let _ = base_url;
    ureq::Agent::new_with_config(config)
}

type UreqResult = std::result::Result<ureq::http::Response<ureq::Body>, ureq::Error>;

fn check(result: UreqResult) -> Result<ureq::http::Response<ureq::Body>, ApiError> {
    let mut response = result.map_err(|err| match err {
        ureq::Error::Io(io) => ApiError::Unreachable(io.to_string()),
        // The only error of our own: the pipe belongs to another account.
        ureq::Error::Other(why) => ApiError::Refused(why.to_string()),
        ureq::Error::ConnectionFailed | ureq::Error::HostNotFound => ApiError::Unreachable(err.to_string()),
        ureq::Error::Timeout(_) => ApiError::Other(anyhow!("evsearch took too long to answer")),
        other => ApiError::Other(other.into()),
    })?;
    let status = response.status().as_u16();
    if status >= 400 {
        let body = response.body_mut().read_to_string().unwrap_or_default();
        return Err(ApiError::Status { status, detail: error_detail(&body) });
    }
    Ok(response)
}

fn read_json<T: for<'de> Deserialize<'de>>(result: UreqResult) -> Result<T, ApiError> {
    let mut response = check(result)?;
    let body = response
        .body_mut()
        .with_config()
        .limit(32 * 1024 * 1024)
        .read_to_string()
        .map_err(|e| ApiError::Other(e.into()))?;
    serde_json::from_str(&body)
        .context("the server's answer wasn't what this app expects")
        .map_err(ApiError::Other)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_search_hit() {
        let body = r#"{"query":"q","dim":768,"count":1,"hits":[{"rank":1,
            "file_path":"/Users/me/Documents/receipts/2025.pdf","file_name":"2025.pdf",
            "folder":"/Users/me/Documents/receipts","exists":true,"scope":"personal","kind":"pdf",
            "centering_bucket":"text","score":0.61,"z":4.2,"z_dir":4.0,"z_eff":4.2,"cov":1.0,"weak":false,
            "chunk_index":3,"loc_start":2,"loc_end":2,"preview":"text","contexts":[{"path_prefix":"/Users/me",
            "description":"Mine"}],"matched_terms":["tax"],"is_lookup":false,"metadata":{},
            "thumbnail":"pdf_page","thumbnail_url":"/v1/thumbnail?path=%2FUsers&chunk_index=3"}]}"#;
        let parsed: SearchResponse = serde_json::from_str(body).unwrap();
        let hit = &parsed.hits[0];
        assert_eq!(hit.kind, "pdf");
        assert_eq!(hit.chunk_index, Some(3));
        assert_eq!(hit.loc_start, Some(2.0));
        assert_eq!(hit.contexts[0].description, "Mine");
        assert_eq!(hit.thumbnail_url.as_deref(), Some("/v1/thumbnail?path=%2FUsers&chunk_index=3"));
    }

    #[test]
    fn watch_config_keeps_unknown_keys() {
        let body = r#"{"version":1,"folders":["/a"],"allow":[],"deny":[],"include":["system"],
            "scope":"personal","max_minutes":5,"on_battery":false,"future_key":[1,2]}"#;
        let config: WatchConfig = serde_json::from_str(body).unwrap();
        assert_eq!(config.include, vec!["system".to_string()]);
        let back = serde_json::to_value(&config).unwrap();
        assert_eq!(back["future_key"], serde_json::json!([1, 2]));
        assert_eq!(back["max_minutes"], serde_json::json!(5.0));
    }

    #[test]
    fn search_request_leaves_out_empty_fields() {
        let req = SearchRequest { query: Some("cats".into()), scope: "personal".into(), top_k: 10, ..Default::default() };
        let value = serde_json::to_value(&req).unwrap();
        assert!(value.get("image").is_none());
        assert!(value.get("formats").is_none());
        assert_eq!(value["query"], "cats");
    }

    #[test]
    fn reads_fastapi_error_details() {
        assert_eq!(error_detail(r#"{"detail":"No index at /x."}"#), "No index at /x.");
        assert_eq!(
            error_detail(r#"{"detail":[{"loc":["body","top_k"],"msg":"too big"},{"msg":"bad"}]}"#),
            "too big; bad"
        );
        assert_eq!(error_detail("plain text"), "plain text");
    }

    #[test]
    fn refuses_unexpected_thumbnail_urls() {
        let client = Client::new("http://127.0.0.1:1");
        assert!(client.thumbnail("http://elsewhere.example/x.jpg", 96).is_err());
    }

    #[test]
    fn parses_health_from_the_server() {
        let body = r#"{"model_id":"google/embeddinggemma-2","loaded":false,"backend":"torch",
            "status":"ok","idle_timeout_seconds":300,"api_version":"1","db_path":"/x/index_v2.db"}"#;
        let health: Health = serde_json::from_str(body).unwrap();
        assert_eq!(health.model.as_deref(), Some("google/embeddinggemma-2"));
        assert_eq!(health.idle_unload_seconds, Some(300.0));
        assert!(!health.loaded);
    }

    #[test]
    fn reads_whether_the_reranker_is_worth_it() {
        let body = r#"{"supported":true,"downloaded":false,"download_gb":0.6,"fit":{"verdict":"slow",
            "title":"Works, but slow","detail":"About 5 seconds a search.","card":"A card","seconds":5.1,"estimated":true}}"#;
        let fit = serde_json::from_str::<RerankSetup>(body).unwrap().fit.unwrap();
        assert_eq!((fit.verdict.as_str(), fit.title.as_str()), ("slow", "Works, but slow"));
        // An older server doesn't say.
        assert_eq!(serde_json::from_str::<RerankSetup>(r#"{"supported":true}"#).unwrap().fit, None);
    }

    /// Runs against a real `evsearch serve` on the test index from tests/fixture.py when
    /// EVSEARCH_LAUNCHER_LIVE_URL is set (CI does this on Linux). Skipped otherwise.
    #[test]
    fn live_server_round_trip() {
        let Ok(base) = std::env::var("EVSEARCH_LAUNCHER_LIVE_URL") else { return };
        let client = Client::new(&base);
        // A server's first answer can take a few seconds while it loads its libraries.
        let health = (0..120)
            .find_map(|_| client.health().map_err(|_| std::thread::sleep(Duration::from_millis(500))).ok())
            .expect("health");
        assert_eq!(health.status, "ok");

        let mut req = SearchRequest {
            query: Some("sync notes".into()),
            image: None,
            formats: None,
            scope: "personal".into(),
            top_k: 20,
            group_by_file: true,
            with_thumbnail_only: false,
            rerank: false,
        };
        let all = client.search(&req).expect("search");
        assert_eq!(all.hits.first().map(|h| h.file_name.as_str()), Some("sync-notes.md"));

        req.query = Some("red picture".into());
        req.formats = Some(vec!["image".into(), "screenshot".into()]);
        let images = client.search(&req).expect("image search");
        assert!(!images.hits.is_empty());
        assert!(images.hits.iter().all(|h| h.kind == "image" || h.kind == "screenshot"));
        let thumb_url = images.hits[0].thumbnail_url.clone().expect("thumbnail url");
        let jpeg = client.thumbnail(&thumb_url, 96).expect("thumbnail");
        assert_eq!(&jpeg[..2], &[0xff, 0xd8]);

        let status = client.watch_status().expect("watch status");
        assert!(!status.config.folders.is_empty());
        let saved = client.save_watch_config(&status.config).expect("save config");
        assert_eq!(saved.config, status.config);
        client.watch_summary().expect("watch summary");
    }
}
