//! The progress bar: what the server is busy with, as a row of square pixels with a Stop button.
//! It takes the place of the status line while there is something to show.

use std::time::Duration;

use gpui::{
    Animation, AnimationExt as _, AnyElement, App, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, div, prelude::FluentBuilder as _, px,
};

use crate::api::Activity;
use crate::results::thousands;
use crate::state::AppState;
use crate::theme::Theme;

/// The squares lit when there's no telling how far along a job is.
const MARCHING: usize = 3;

/// The bar for the first job in the list, `cells` squares long. None when there is nothing to show.
/// `short` is for a crowded footer: the numbers stand without the job's name.
pub fn bar(cells: usize, short: bool, theme: &Theme, cx: &App) -> Option<AnyElement> {
    let state = AppState::entity(cx).read(cx);
    if !state.server.is_running() {
        return None;
    }
    let job = state.activity.first()?.clone();
    let more = state.activity.len() - 1;
    let stopped = job.state == "stopped";
    let words = match &state.activity_error {
        Some(error) => error.clone(),
        None => describe(&job, short),
    };
    let color = if stopped { theme.faint } else { theme.accent };
    let button = |what: &'static str, label: &'static str| {
        let id = job.id.clone();
        div()
            .id(SharedString::from(format!("activity-{what}")))
            .flex_none()
            .px(px(8.))
            .py(px(3.))
            .rounded(px(6.))
            .border_1()
            .border_color(theme.border)
            .cursor_pointer()
            .text_color(theme.text)
            .hover(|s| s.bg(theme.surface))
            .on_click(move |_, _, cx| AppState::act_on(id.clone(), what, cx))
            .child(label)
    };
    let track = track(cells, fraction(&job), stopped, color, theme, cx.reduce_motion());
    Some(
        div()
            .id("activity")
            .flex_1()
            .min_w_0()
            .flex()
            .items_center()
            .gap(px(10.))
            .child(track)
            .child(div().min_w_0().truncate().when(state.activity_error.is_some(), |d| d.text_color(theme.red)).child(words))
            .when(more > 0, |row| row.child(div().flex_none().text_color(theme.faint).child(format!("+{more}"))))
            .when(job.can_stop, |row| row.child(button("stop", "Stop")))
            .when(stopped, |row| {
                // Skipping the check lets what waits for it go ahead.
                let skip = if job.id == "check" { "Skip" } else { "✕" };
                row.child(button("resume", "Resume")).child(button("dismiss", skip))
            })
            .into_any_element(),
    )
}

/// A row of square pixels, filled as far as the job is. Without a total, a few march along it.
fn track(cells: usize, fraction: Option<f32>, stopped: bool, color: gpui::Hsla, theme: &Theme, still: bool) -> AnyElement {
    let empty = theme.surface;
    let cell = move |fill: gpui::Hsla| div().size(px(7.)).rounded(px(1.5)).bg(fill);
    let row = || div().flex().flex_none().gap(px(2.));
    match fraction {
        _ if stopped => row().children((0..cells).map(|_| cell(empty))).into_any_element(),
        Some(fraction) => {
            let filled = (fraction * cells as f32).floor() as usize;
            row()
                .children((0..cells).map(|i| {
                    // The square being filled shows half lit.
                    cell(if i < filled { color } else if i == filled { color.opacity(0.45) } else { empty })
                }))
                .into_any_element()
        }
        None if still => row().children((0..cells).map(|_| cell(color.opacity(0.45)))).into_any_element(),
        None => row()
            .with_animation("march", Animation::new(Duration::from_millis(1400)).repeat(), move |row, delta| {
                let head = (delta * (cells + MARCHING) as f32) as usize;
                row.children((0..cells).map(|i| cell(if i < head && i + MARCHING >= head { color } else { empty })))
            })
            .into_any_element(),
    }
}

fn fraction(job: &Activity) -> Option<f32> {
    let (done, total) = (job.done?, job.total?);
    (total > 0).then(|| (done as f32 / total as f32).clamp(0., 1.))
}

/// The job in words, with how far it is when that's known.
pub fn describe(job: &Activity, short: bool) -> String {
    let Some(done) = job.done else { return job.title.clone() };
    let far = match (job.unit.as_deref(), job.total) {
        (Some("bytes"), Some(total)) => format!("{} of {}", bytes(done), bytes(total)),
        (Some("bytes"), None) => bytes(done),
        (Some("files"), Some(total)) => format!("{} of {} files", thousands(done), thousands(total)),
        // Still looking through the folders, so the total isn't known yet.
        (Some("files"), None) if done > 0 => format!("{} files so far", thousands(done)),
        _ => return job.title.clone(),
    };
    if short { far } else { format!("{} · {far}", job.title) }
}

/// "420 MB" or "1.2 GB".
fn bytes(n: u64) -> String {
    let mb = n as f64 / 1e6;
    if mb >= 1000. { format!("{:.1} GB", mb / 1000.) } else { format!("{mb:.0} MB") }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(done: Option<u64>, total: Option<u64>, unit: &str) -> Activity {
        Activity { title: "Working".into(), done, total, unit: Some(unit.into()), ..Default::default() }
    }

    #[test]
    fn says_how_far_a_job_is() {
        assert_eq!(describe(&job(Some(420_000_000), Some(920_000_000), "bytes"), false), "Working · 420 MB of 920 MB");
        assert_eq!(describe(&job(Some(420_000_000), Some(920_000_000), "bytes"), true), "420 MB of 920 MB");
        assert_eq!(describe(&job(Some(1_200_000_000), None, "bytes"), false), "Working · 1.2 GB");
        assert_eq!(describe(&job(Some(1204), Some(3000), "files"), false), "Working · 1,204 of 3,000 files");
        assert_eq!(describe(&job(Some(12), None, "files"), false), "Working · 12 files so far");
        assert_eq!(describe(&job(Some(0), None, "files"), false), "Working");
        assert_eq!(describe(&job(None, None, "bytes"), false), "Working");
    }

    #[test]
    fn fills_only_when_the_total_is_known() {
        assert_eq!(fraction(&job(Some(5), Some(10), "bytes")), Some(0.5));
        assert_eq!(fraction(&job(Some(15), Some(10), "bytes")), Some(1.0));
        assert_eq!(fraction(&job(Some(5), None, "files")), None);
        assert_eq!(fraction(&job(Some(0), Some(0), "files")), None);
    }

    #[test]
    fn reads_the_servers_list() {
        let list: crate::api::Activities = serde_json::from_str(
            r#"{"items":[{"id":"index","state":"running","title":"Adding your files to search","done":3,"total":null,"unit":"files","can_stop":true}]}"#,
        )
        .unwrap();
        assert!(list.items[0].can_stop && list.items[0].total.is_none());
    }
}
