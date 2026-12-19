//! A longer look inside a text or code file for the preview pane.
//!
//! The index keeps only a short preview of each part of a file. For files that are plain text on
//! this computer (notes, Markdown, code), the launcher reads the lines around the match from the
//! file itself, so the preview shows the real contents with the matched lines marked.

use std::io::Read;
use std::path::Path;

use crate::api::Hit;

/// Read at most this much of a file.
const MAX_BYTES: u64 = 4 * 1024 * 1024;
/// Lines shown before the matched part.
const BEFORE: usize = 4;
/// Lines shown in all.
const MAX_LINES: usize = 120;
/// Longest line kept, in characters.
const MAX_LINE_CHARS: usize = 400;

#[derive(Clone, Debug, PartialEq)]
pub struct Excerpt {
    /// (line number from 1, text)
    pub lines: Vec<(usize, String)>,
    /// The matched lines, from 1, inclusive.
    pub hit_first: usize,
    pub hit_last: usize,
    /// There is more of the file after the last line shown.
    pub more_after: bool,
    /// Show it in a fixed-width font.
    pub code: bool,
}

impl Excerpt {
    pub fn is_hit_line(&self, line: usize) -> bool {
        line >= self.hit_first && line <= self.hit_last
    }
}

/// Whether a hit is a plain-text file the launcher can read itself.
pub fn readable(hit: &Hit) -> bool {
    let text_part = matches!(hit.centering_bucket.as_deref(), None | Some("text"));
    match hit.kind.as_str() {
        "code" => text_part,
        "doc" => text_part && is_plain_text_name(&hit.file_name),
        _ => false,
    }
}

fn is_plain_text_name(name: &str) -> bool {
    let ext = Path::new(name).extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    matches!(
        ext.as_str(),
        "txt" | "md" | "markdown" | "mdx" | "rst" | "org" | "tex" | "csv" | "tsv" | "json" | "jsonl" | "ndjson"
            | "yaml" | "yml" | "toml" | "ini" | "cfg" | "conf" | "log" | "xml" | "srt" | "vtt"
    )
}

/// Reads the lines around a hit, or None when the file isn't readable text.
pub fn read(hit: &Hit) -> Option<Excerpt> {
    if !readable(hit) {
        return None;
    }
    let file = std::fs::File::open(&hit.file_path).ok()?;
    let mut bytes = Vec::new();
    file.take(MAX_BYTES).read_to_end(&mut bytes).ok()?;
    let text = std::str::from_utf8(&bytes).ok().or_else(|| {
        // A cut in the middle of a character at the size limit is fine; anything else isn't text.
        let valid = std::str::from_utf8(&bytes).err()?.valid_up_to();
        (bytes.len() as u64 == MAX_BYTES && bytes.len() - valid < 4).then(|| std::str::from_utf8(&bytes[..valid]).ok())?
    })?;
    let first = hit.loc_start.filter(|v| *v >= 1.0).map(|v| v as usize).unwrap_or(1);
    let last = hit.loc_end.filter(|v| *v >= 1.0).map(|v| v as usize).unwrap_or(first).max(first);
    Some(cut(text, first, last, hit.kind == "code"))
}

/// The lines of `text` around lines `first..=last` (from 1).
pub fn cut(text: &str, first: usize, last: usize, code: bool) -> Excerpt {
    let start = first.saturating_sub(BEFORE).max(1);
    let mut lines = Vec::new();
    let mut more_after = false;
    for (i, line) in text.lines().enumerate() {
        let number = i + 1;
        if number < start {
            continue;
        }
        if lines.len() == MAX_LINES {
            more_after = true;
            break;
        }
        let line = line.trim_end_matches('\r');
        let kept = if line.chars().count() > MAX_LINE_CHARS {
            let mut short: String = line.chars().take(MAX_LINE_CHARS).collect();
            short.push('…');
            short
        } else {
            line.to_string()
        };
        lines.push((number, kept.replace('\t', "    ")));
    }
    Excerpt { lines, hit_first: first, hit_last: last, more_after, code }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit(name: &str, kind: &str, start: Option<f64>, end: Option<f64>) -> Hit {
        Hit {
            file_name: name.into(),
            file_path: format!("/nowhere/{name}"),
            kind: kind.into(),
            loc_start: start,
            loc_end: end,
            ..Default::default()
        }
    }

    #[test]
    fn only_plain_text_is_read() {
        assert!(readable(&hit("a.py", "code", None, None)));
        assert!(readable(&hit("notes.md", "doc", None, None)));
        assert!(!readable(&hit("report.docx", "doc", None, None)));
        assert!(!readable(&hit("paper.pdf", "pdf", None, None)));
        assert!(!readable(&hit("photo.jpg", "image", None, None)));
    }

    #[test]
    fn cuts_around_the_match() {
        let text: String = (1..=300).map(|n| format!("line {n}\n")).collect();
        let excerpt = cut(&text, 50, 52, true);
        assert_eq!(excerpt.lines.first().unwrap().0, 46);
        assert_eq!(excerpt.lines.len(), MAX_LINES);
        assert!(excerpt.more_after);
        assert!(excerpt.is_hit_line(51) && !excerpt.is_hit_line(53));
    }

    #[test]
    fn starts_at_the_top_near_the_start() {
        let excerpt = cut("a\nb\nc\n", 2, 2, false);
        assert_eq!(excerpt.lines, vec![(1, "a".into()), (2, "b".into()), (3, "c".into())]);
        assert!(!excerpt.more_after);
    }

    #[test]
    fn reads_a_real_file() {
        let dir = std::env::temp_dir().join(format!("evsearch-excerpt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("n.md");
        std::fs::write(&path, "# Title\n\nbody\r\nend").unwrap();
        let mut h = hit("n.md", "doc", Some(3.0), Some(3.0));
        h.file_path = path.to_string_lossy().into();
        let excerpt = read(&h).unwrap();
        assert_eq!(excerpt.lines[2], (3, "body".into()));
        std::fs::write(&path, [0xff, 0xfe, 0x00]).unwrap();
        assert!(read(&h).is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
