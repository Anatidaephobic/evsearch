//! What the launcher shows for a set of hits: filter chips, groups, labels. No UI code, so it's
//! unit-tested directly.

use crate::api::{Hit, WatchSummary};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Filter {
    All,
    Documents,
    Images,
    Audio,
    Video,
    Code,
}

impl Filter {
    pub const ALL: [Filter; 6] = [Filter::All, Filter::Documents, Filter::Images, Filter::Audio, Filter::Video, Filter::Code];

    pub fn label(self) -> &'static str {
        match self {
            Filter::All => "All",
            Filter::Documents => "Documents",
            Filter::Images => "Pictures",
            Filter::Audio => "Audio",
            Filter::Video => "Video",
            Filter::Code => "Code",
        }
    }

    /// The `formats` the server filters by, or `None` for everything.
    pub fn formats(self) -> Option<Vec<String>> {
        let kinds: &[&str] = match self {
            Filter::All => return None,
            Filter::Documents => &["doc", "pdf", "html"],
            Filter::Images => &["image", "screenshot"],
            Filter::Audio => &["audio"],
            Filter::Video => &["video"],
            Filter::Code => &["code"],
        };
        Some(kinds.iter().map(|k| k.to_string()).collect())
    }

    pub fn matches(self, hit: &Hit) -> bool {
        match self {
            Filter::All => true,
            Filter::Documents => matches!(category(hit), Category::Documents),
            Filter::Images => matches!(category(hit), Category::Pictures),
            Filter::Audio => matches!(category(hit), Category::Audio),
            Filter::Video => matches!(category(hit), Category::Video),
            Filter::Code => matches!(category(hit), Category::Code),
        }
    }

    /// Images show as a grid of pictures; everything else as a list.
    pub fn shows_grid(self) -> bool {
        self == Filter::Images
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Category {
    Documents,
    Pictures,
    Audio,
    Video,
    Code,
    Folders,
    Other,
}

impl Category {
    pub fn label(self) -> &'static str {
        match self {
            Category::Documents => "Documents",
            Category::Pictures => "Pictures",
            Category::Audio => "Audio",
            Category::Video => "Video",
            Category::Code => "Code",
            Category::Folders => "Folders",
            Category::Other => "Other",
        }
    }
}

pub fn category(hit: &Hit) -> Category {
    match hit.kind.as_str() {
        "doc" | "pdf" | "html" => Category::Documents,
        "image" | "screenshot" => Category::Pictures,
        "audio" => Category::Audio,
        "video" => Category::Video,
        "code" => Category::Code,
        "folder" => Category::Folders,
        _ => Category::Other,
    }
}

/// One line of the results list.
#[derive(Clone, Debug, PartialEq)]
pub enum Row {
    Section(String),
    /// Index into the response's hits.
    Hit(usize),
    /// "Show N more results" / "Show fewer results".
    WeakToggle { count: usize, shown: bool },
}

impl Row {
    pub fn selectable(&self) -> bool {
        !matches!(self, Row::Section(_))
    }
}

/// Groups hits for the list: the top hit as "Top result", then one section per kind of file in
/// the order of each section's best hit. Weak hits wait behind a toggle row at the end.
pub fn group(hits: &[Hit], filter: Filter, show_weak: bool) -> Vec<Row> {
    let visible: Vec<usize> = (0..hits.len()).filter(|&i| filter.matches(&hits[i])).collect();
    let (strong, weak): (Vec<usize>, Vec<usize>) = visible.into_iter().partition(|&i| !hits[i].weak);
    let mut rows = Vec::new();
    let mut rest = strong.as_slice();
    if filter == Filter::All && strong.len() > 1 {
        rows.push(Row::Section("Top result".into()));
        rows.push(Row::Hit(strong[0]));
        rest = &strong[1..];
    }
    if filter == Filter::All {
        let mut sections: Vec<(Category, Vec<usize>)> = Vec::new();
        for &i in rest {
            let cat = category(&hits[i]);
            match sections.iter_mut().find(|(c, _)| *c == cat) {
                Some((_, members)) => members.push(i),
                None => sections.push((cat, vec![i])),
            }
        }
        for (cat, members) in sections {
            rows.push(Row::Section(cat.label().into()));
            rows.extend(members.into_iter().map(Row::Hit));
        }
    } else {
        if !rest.is_empty() {
            rows.push(Row::Section(filter.label().into()));
        }
        rows.extend(rest.iter().copied().map(Row::Hit));
    }
    if !weak.is_empty() {
        rows.push(Row::WeakToggle { count: weak.len(), shown: show_weak });
        if show_weak {
            rows.extend(weak.into_iter().map(Row::Hit));
        }
    }
    rows
}

/// For the grid: the hits in rank order, strong first, then weak if shown.
pub fn grid_hits(hits: &[Hit], filter: Filter, show_weak: bool) -> (Vec<usize>, usize) {
    let visible: Vec<usize> = (0..hits.len()).filter(|&i| filter.matches(&hits[i])).collect();
    let (mut strong, weak): (Vec<usize>, Vec<usize>) = visible.into_iter().partition(|&i| !hits[i].weak);
    let weak_count = weak.len();
    if show_weak {
        strong.extend(weak);
    }
    (strong, weak_count)
}

/// How many of the hits fall under each chip.
pub fn counts(hits: &[Hit]) -> Vec<(Filter, usize)> {
    Filter::ALL.iter().map(|&f| (f, hits.iter().filter(|h| f.matches(h)).count())).collect()
}

/// The bar's fill, 0..=1, relative to the best hit in the list so the top result fills it.
pub fn bar_fraction(score: f64, top_score: f64) -> f32 {
    if !score.is_finite() || !top_score.is_finite() || top_score <= 0.0 {
        return 0.0;
    }
    (score / top_score).clamp(0.04, 1.0) as f32
}

/// The score behind each hit's bar. The rerank model moves hits without changing their scores, so
/// the moved ones share their scores out again from the best down, and the bars still shrink down
/// the list.
pub fn bar_scores(hits: &[Hit]) -> Vec<f64> {
    let mut scores: Vec<f64> = hits.iter().map(|h| h.score).collect();
    let moved: Vec<usize> = (0..hits.len()).filter(|&i| hits[i].rerank_score.is_some()).collect();
    let mut shared: Vec<f64> = moved.iter().map(|&i| scores[i]).collect();
    shared.sort_by(|a, b| b.total_cmp(a));
    for (i, score) in moved.into_iter().zip(shared) {
        scores[i] = score;
    }
    scores
}

pub fn kind_label(kind: &str) -> String {
    match kind {
        "doc" => "Document".into(),
        "pdf" => "PDF".into(),
        "html" => "Web page".into(),
        "code" => "Code".into(),
        "image" => "Picture".into(),
        "screenshot" => "Screenshot".into(),
        "video" => "Video".into(),
        "audio" => "Audio".into(),
        "folder" => "Folder".into(),
        "" => "File".into(),
        other => {
            let mut chars = other.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => "File".into(),
            }
        }
    }
}

/// The short tag on a row's badge when there's no picture, from the file's extension.
pub fn badge_text(hit: &Hit) -> String {
    let ext = std::path::Path::new(&hit.file_name)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    let short = match ext.as_str() {
        "markdown" => "md".to_string(),
        "jpeg" => "jpg".to_string(),
        e if !e.is_empty() && e.len() <= 4 => e.to_string(),
        _ => match hit.kind.as_str() {
            "audio" => "aud".into(),
            "video" => "vid".into(),
            "image" | "screenshot" => "img".into(),
            "folder" => "dir".into(),
            _ => "doc".into(),
        },
    };
    short
}

/// The colour key for a badge: markdown files get their own, the rest go by kind.
pub fn badge_kind(hit: &Hit) -> &str {
    let lower = hit.file_name.to_lowercase();
    if lower.ends_with(".md") || lower.ends_with(".markdown") { "markdown" } else { hit.kind.as_str() }
}

/// "0:42" or "1:02:03".
pub fn format_timestamp(seconds: f64) -> String {
    let total = seconds.max(0.0).floor() as u64;
    let (h, m, s) = (total / 3600, (total % 3600) / 60, total % 60);
    if h > 0 { format!("{h}:{m:02}:{s:02}") } else { format!("{m}:{s:02}") }
}

/// Where in the file a hit is: "Page 3", "Pages 3–4", "0:42–1:05", "Lines 10–20", or nothing.
pub fn location(hit: &Hit) -> Option<String> {
    let start = hit.loc_start?;
    let end = hit.loc_end;
    let bucket = hit.centering_bucket.as_deref();
    let timed = hit.kind == "video" || hit.kind == "audio" || bucket == Some("audio");
    if timed {
        return Some(match end {
            Some(end) if end > start => format!("{}–{}", format_timestamp(start), format_timestamp(end)),
            _ => format_timestamp(start),
        });
    }
    if hit.kind == "pdf" {
        if start < 1.0 {
            return None;
        }
        return Some(match end {
            Some(end) if end > start => format!("Pages {}–{}", start as i64, end as i64),
            _ => format!("Page {}", start as i64),
        });
    }
    let text_kind = matches!(hit.kind.as_str(), "doc" | "code" | "html");
    if text_kind && matches!(bucket, None | Some("text")) && start >= 1.0 {
        let first = start.floor() as i64;
        let last = end.map(|e| e.floor() as i64).unwrap_or(first);
        return Some(if last > first { format!("Lines {first}–{last}") } else { format!("Line {first}") });
    }
    None
}

/// Puts "~" in place of the home folder.
pub fn shorten_path(path: &str, home: &str) -> String {
    let home = home.trim_end_matches(['/', '\\']);
    if home.is_empty() {
        return path.to_string();
    }
    if path == home {
        return "~".into();
    }
    for sep in ['/', '\\'] {
        if let Some(rest) = path.strip_prefix(home)
            && rest.starts_with(sep)
        {
            return format!("~{rest}");
        }
    }
    path.to_string()
}

pub fn home_dir() -> String {
    dirs::home_dir().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default()
}

/// The words in `text` that match one of `terms`, as byte ranges, for highlighting.
pub fn term_ranges(text: &str, terms: &[String]) -> Vec<std::ops::Range<usize>> {
    let lower = text.to_lowercase();
    if lower.len() != text.len() {
        // Lowercasing changed byte offsets (rare scripts); skip highlighting rather than guess.
        return Vec::new();
    }
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
    for term in terms {
        let term = term.trim().to_lowercase();
        if term.chars().count() < 2 {
            continue;
        }
        let mut from = 0;
        while let Some(pos) = lower[from..].find(&term) {
            let start = from + pos;
            let end = start + term.len();
            let before_ok = !lower[..start].chars().next_back().is_some_and(char::is_alphanumeric);
            let after_ok = !lower[end..].chars().next().is_some_and(char::is_alphanumeric);
            if before_ok && after_ok {
                ranges.push(start..end);
            }
            from = end;
        }
    }
    ranges.sort_by_key(|r| r.start);
    let mut merged: Vec<std::ops::Range<usize>> = Vec::new();
    for range in ranges {
        match merged.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => merged.push(range),
        }
    }
    merged
}

/// Width and height of a JPEG from its header, or None.
pub fn jpeg_size(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.get(..2)? != [0xFF, 0xD8] {
        return None;
    }
    let mut i = 2;
    while i + 4 <= bytes.len() {
        if bytes[i] != 0xFF {
            return None;
        }
        let marker = bytes[i + 1];
        if marker == 0xFF {
            i += 1;
            continue;
        }
        let len = u16::from_be_bytes([bytes[i + 2], bytes[i + 3]]) as usize;
        // Start-of-frame markers carry the size; C4, C8 and CC are other tables.
        if (0xC0..=0xCF).contains(&marker) && !matches!(marker, 0xC4 | 0xC8 | 0xCC) {
            let h = u16::from_be_bytes([*bytes.get(i + 5)?, *bytes.get(i + 6)?]) as u32;
            let w = u16::from_be_bytes([*bytes.get(i + 7)?, *bytes.get(i + 8)?]) as u32;
            return (w > 0 && h > 0).then_some((w, h));
        }
        i += 2 + len;
    }
    None
}

/// A picture so long or so wide that fitting all of it would leave a sliver.
pub fn extreme_shape((w, h): (u32, u32)) -> bool {
    let (w, h) = (w.max(1) as f32, h.max(1) as f32);
    w / h > 4.0 || h / w > 4.0
}

/// A preview cut to `max` characters on a character boundary, whitespace tidied.
pub fn clip_preview(text: &str, max: usize) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max {
        return collapsed;
    }
    let cut: String = collapsed.chars().take(max).collect();
    format!("{} …", cut.trim_end())
}

/// "just now", "5 min ago", "3 h ago", "2 days ago", or a date.
pub fn relative_time(iso: &str, now: jiff::Timestamp) -> Option<String> {
    let then: jiff::Timestamp = iso.parse().ok().or_else(|| {
        // Naive timestamps from older servers: treat as UTC.
        iso.parse::<jiff::civil::DateTime>().ok().and_then(|dt| dt.to_zoned(jiff::tz::TimeZone::UTC).ok()).map(|z| z.timestamp())
    })?;
    let seconds = now.as_second() - then.as_second();
    Some(if seconds < 45 {
        "just now".into()
    } else if seconds < 3600 {
        format!("{} min ago", (seconds as f64 / 60.0).round().max(1.0) as i64)
    } else if seconds < 86_400 {
        format!("{} h ago", (seconds as f64 / 3600.0).round() as i64)
    } else if seconds < 7 * 86_400 {
        let days = (seconds as f64 / 86_400.0).round() as i64;
        if days == 1 { "yesterday".into() } else { format!("{days} days ago") }
    } else {
        let zoned = then.to_zoned(jiff::tz::TimeZone::system());
        zoned.strftime("%b %-d").to_string()
    })
}

/// Thousands separators: 4644 → "4,644".
pub fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Watch's hold reasons ("thermal=…,low_power=…,on_battery=True,…") in plain words.
pub fn hold_reason_words(reason: &str) -> String {
    let flag = |key: &str| reason.split(',').any(|part| {
        let mut kv = part.splitn(2, '=');
        kv.next().map(str::trim) == Some(key) && kv.next().map(|v| v.trim().eq_ignore_ascii_case("true")) == Some(true)
    });
    if flag("on_battery") {
        "paused on battery".into()
    } else if flag("low_power") {
        "paused in Low Power Mode".into()
    } else if reason.contains("another Watch") {
        "waiting for another update to finish".into()
    } else if reason.contains("thermal=serious") || reason.contains("thermal=critical") {
        "paused while the computer cools down".into()
    } else if reason.contains("cpu_busy") {
        "waiting for the computer to be less busy".into()
    } else {
        "paused".into()
    }
}

/// How the footer's dot looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatchTone {
    Good,
    Busy,
    Waiting,
    Problem,
    Off,
}

/// The footer's status line, e.g. "4,644 files · updated 5 min ago".
pub fn watch_line(summary: &WatchSummary, now: jiff::Timestamp) -> (WatchTone, String) {
    let count = summary.files_indexed.map(|n| format!("{} file{}", thousands(n), if n == 1 { "" } else { "s" }));
    let files = count.as_ref().map(|c| format!(" · {c}")).unwrap_or_default();
    if summary.state == "running" {
        return (WatchTone::Busy, format!("Adding your files to search{files}"));
    }
    if summary.state == "never_run" || summary.last_run.is_none() {
        if summary.files_indexed.unwrap_or(0) == 0 {
            return (WatchTone::Off, "Nothing to search yet. Choose folders".into());
        }
        return (WatchTone::Off, format!("Not updated yet{files}"));
    }
    let run = summary.last_run.as_ref().expect("checked above");
    let when = run
        .finished_at
        .as_deref()
        .or(run.started_at.as_deref())
        .and_then(|t| relative_time(t, now))
        .map(|t| format!(" {t}"))
        .unwrap_or_default();
    if run.held == Some(true) {
        let why = hold_reason_words(run.hold_reason.as_deref().unwrap_or(""));
        return (WatchTone::Waiting, format!("Updates {why}{files}"));
    }
    if !summary.problems.is_empty() {
        let n = summary.problems.len();
        return (WatchTone::Problem, format!("{n} thing{} to look at in your folders{files}", if n == 1 { "" } else { "s" }));
    }
    if matches!(run.state.as_deref(), Some("failed") | Some("error")) {
        return (WatchTone::Problem, format!("The last update didn't finish{when}{files}"));
    }
    if run.timed_out == Some(true) {
        return (WatchTone::Waiting, format!("Partly updated{when}, more next time{files}"));
    }
    match count {
        Some(count) => (WatchTone::Good, format!("{count} · updated{when}")),
        None => (WatchTone::Good, format!("Updated{when}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::LastRunSummary;

    fn hit(name: &str, kind: &str, score: f64, weak: bool) -> Hit {
        Hit {
            file_path: format!("/home/me/{name}"),
            file_name: name.into(),
            kind: kind.into(),
            score,
            weak,
            ..Default::default()
        }
    }

    #[test]
    fn bars_still_shrink_after_reranking() {
        let mut hits = vec![
            hit("moved-up.md", "doc", 0.5, false),
            hit("photo.png", "image", 0.8, false),
            hit("moved-down.md", "doc", 0.9, false),
        ];
        assert_eq!(bar_scores(&hits), vec![0.5, 0.8, 0.9]);
        hits[0].rerank_score = Some(0.99);
        hits[2].rerank_score = Some(0.01);
        assert_eq!(bar_scores(&hits), vec![0.9, 0.8, 0.5]);
    }

    #[test]
    fn groups_best_match_then_sections_in_rank_order() {
        let hits = vec![
            hit("a.pdf", "pdf", 0.9, false),
            hit("clip.mp4", "video", 0.8, false),
            hit("b.md", "doc", 0.7, false),
            hit("c.png", "image", 0.6, false),
            hit("faint.txt", "doc", 0.2, true),
        ];
        let rows = group(&hits, Filter::All, false);
        assert_eq!(
            rows,
            vec![
                Row::Section("Top result".into()),
                Row::Hit(0),
                Row::Section("Video".into()),
                Row::Hit(1),
                Row::Section("Documents".into()),
                Row::Hit(2),
                Row::Section("Pictures".into()),
                Row::Hit(3),
                Row::WeakToggle { count: 1, shown: false },
            ]
        );
        let shown = group(&hits, Filter::All, true);
        assert_eq!(shown.last(), Some(&Row::Hit(4)));
    }

    #[test]
    fn a_single_hit_needs_no_best_match_heading() {
        let hits = vec![hit("a.pdf", "pdf", 0.9, false)];
        assert_eq!(group(&hits, Filter::All, false), vec![Row::Section("Documents".into()), Row::Hit(0)]);
    }

    #[test]
    fn filters_keep_their_own_kinds() {
        let hits = vec![
            hit("a.pdf", "pdf", 0.9, false),
            hit("s.png", "screenshot", 0.8, false),
            hit("q.py", "code", 0.7, false),
            hit("talk.m4a", "audio", 0.6, false),
        ];
        assert_eq!(group(&hits, Filter::Code, false), vec![Row::Section("Code".into()), Row::Hit(2)]);
        assert_eq!(grid_hits(&hits, Filter::Images, false), (vec![1], 0));
        let counted = counts(&hits);
        assert_eq!(counted[0], (Filter::All, 4));
        assert_eq!(counted[1], (Filter::Documents, 1));
        assert_eq!(counted[3], (Filter::Audio, 1));
        assert_eq!(counted[4], (Filter::Video, 0));
        assert_eq!(Filter::Images.formats().unwrap(), vec!["image", "screenshot"]);
        assert!(Filter::All.formats().is_none());
    }

    #[test]
    fn locations_match_the_kind() {
        let mut h = hit("talk.mp4", "video", 0.5, false);
        h.loc_start = Some(42.0);
        h.loc_end = Some(65.0);
        assert_eq!(location(&h).as_deref(), Some("0:42–1:05"));
        h.kind = "pdf".into();
        h.loc_start = Some(3.0);
        h.loc_end = Some(3.0);
        assert_eq!(location(&h).as_deref(), Some("Page 3"));
        h.loc_end = Some(4.0);
        assert_eq!(location(&h).as_deref(), Some("Pages 3–4"));
        h.kind = "code".into();
        h.loc_start = Some(10.0);
        h.loc_end = Some(20.0);
        assert_eq!(location(&h).as_deref(), Some("Lines 10–20"));
        h.centering_bucket = Some("composite_vision".into());
        assert_eq!(location(&h), None);
        h.kind = "image".into();
        h.centering_bucket = None;
        assert_eq!(location(&h), None);
        assert_eq!(format_timestamp(3723.0), "1:02:03");
    }

    #[test]
    fn shortens_home_on_both_kinds_of_path() {
        assert_eq!(shorten_path("/Users/me/Documents/a.pdf", "/Users/me"), "~/Documents/a.pdf");
        assert_eq!(shorten_path("C:\\Users\\me\\Desktop\\x.png", "C:\\Users\\me"), "~\\Desktop\\x.png");
        assert_eq!(shorten_path("/Users/meg/a", "/Users/me"), "/Users/meg/a");
        assert_eq!(shorten_path("/Users/me", "/Users/me/"), "~");
    }

    #[test]
    fn highlights_whole_words_only() {
        let text = "The sync queue syncs; Sync again.";
        let ranges = term_ranges(text, &["sync".into()]);
        let words: Vec<&str> = ranges.iter().map(|r| &text[r.clone()]).collect();
        assert_eq!(words, vec!["sync", "Sync"]);
        assert!(term_ranges("x", &["".into()]).is_empty());
    }

    #[test]
    fn bars_are_relative_to_the_top_hit() {
        assert_eq!(bar_fraction(0.5, 0.5), 1.0);
        assert!((bar_fraction(0.25, 0.5) - 0.5).abs() < 1e-6);
        assert_eq!(bar_fraction(0.5, 0.0), 0.0);
        assert_eq!(bar_fraction(-1.0, 0.5), 0.04);
    }

    #[test]
    fn badges_and_labels() {
        assert_eq!(badge_text(&hit("notes.markdown", "doc", 0.1, false)), "md");
        assert_eq!(badge_text(&hit("voice memo", "audio", 0.1, false)), "aud");
        assert_eq!(badge_kind(&hit("a.MD", "doc", 0.1, false)), "markdown");
        assert_eq!(kind_label("pdf"), "PDF");
        assert_eq!(kind_label("folder_gist"), "Folder_gist");
        assert_eq!(thousands(4644), "4,644");
        assert_eq!(thousands(1_234_567), "1,234,567");
        assert_eq!(thousands(12), "12");
        assert_eq!(clip_preview("a  b\n c", 10), "a b c");
        assert_eq!(clip_preview("abcdefghij", 4), "abcd …");
    }

    #[test]
    fn reads_jpeg_sizes() {
        // SOI, an APP0 segment, then SOF0 with height 300 and width 200.
        let mut bytes = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00];
        bytes.extend([0xFF, 0xC0, 0x00, 0x11, 0x08, 0x01, 0x2C, 0x00, 0xC8, 0x03]);
        assert_eq!(jpeg_size(&bytes), Some((200, 300)));
        assert_eq!(jpeg_size(b"not a jpeg"), None);
        assert!(extreme_shape((100, 500)) && extreme_shape((900, 100)));
        assert!(!extreme_shape((400, 300)) && !extreme_shape((100, 350)));
    }

    #[test]
    fn relative_times() {
        let now: jiff::Timestamp = "2026-12-14T12:00:00Z".parse().unwrap();
        assert_eq!(relative_time("2026-12-14T11:59:40+00:00", now).as_deref(), Some("just now"));
        assert_eq!(relative_time("2026-12-14T11:55:00+00:00", now).as_deref(), Some("5 min ago"));
        assert_eq!(relative_time("2026-12-14T09:00:00Z", now).as_deref(), Some("3 h ago"));
        assert_eq!(relative_time("2026-12-13T12:00:00Z", now).as_deref(), Some("yesterday"));
        assert_eq!(relative_time("2026-12-11T12:00:00", now).as_deref(), Some("3 days ago"));
        assert_eq!(relative_time("not a time", now), None);
        // The Mac test: the server wrote 05:15:30 UTC and the launcher read it at
        // 10:15 UTC (07:15 in São Paulo). The same moment written with any offset
        // gives the same answer.
        let mac_now: jiff::Timestamp = "2026-12-14T10:15:21Z".parse().unwrap();
        assert_eq!(relative_time("2026-12-14T05:15:30+00:00", mac_now).as_deref(), Some("5 h ago"));
        assert_eq!(relative_time("2026-12-14T02:15:30-03:00", mac_now).as_deref(), Some("5 h ago"));
        assert_eq!(relative_time("2026-12-14T07:14:51-03:00", mac_now).as_deref(), Some("just now"));
    }

    #[test]
    fn watch_lines() {
        let now: jiff::Timestamp = "2026-12-14T12:00:00Z".parse().unwrap();
        let mut summary = WatchSummary { state: "never_run".into(), files_indexed: Some(0), ..Default::default() };
        assert_eq!(watch_line(&summary, now), (WatchTone::Off, "Nothing to search yet. Choose folders".into()));
        summary.state = "idle".into();
        summary.files_indexed = Some(4644);
        summary.last_run = Some(LastRunSummary {
            state: Some("finished".into()),
            finished_at: Some("2026-12-14T11:55:00+00:00".into()),
            ..Default::default()
        });
        assert_eq!(watch_line(&summary, now), (WatchTone::Good, "4,644 files · updated 5 min ago".into()));
        summary.last_run.as_mut().unwrap().held = Some(true);
        summary.last_run.as_mut().unwrap().hold_reason =
            Some("thermal=nominal,low_power=False,on_battery=True,cpu_busy_fraction=0.1".into());
        assert_eq!(watch_line(&summary, now).0, WatchTone::Waiting);
        assert!(watch_line(&summary, now).1.starts_with("Updates paused on battery"));
        summary.state = "running".into();
        assert_eq!(watch_line(&summary, now).0, WatchTone::Busy);
        assert_eq!(hold_reason_words("another Watch slice is using this index"), "waiting for another update to finish");
        assert_eq!(hold_reason_words("thermal=serious,low_power=False,on_battery=False"), "paused while the computer cools down");
    }
}
