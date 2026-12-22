//! Colours. One Dark / One Light, the palette the approved mockups use.

use gpui::{App, Global, Hsla, Rgba, WindowAppearance, rgb, rgba};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThemeChoice {
    /// Follow the system's light or dark setting.
    #[default]
    System,
    Light,
    Dark,
}

#[derive(Clone, Debug)]
pub struct Theme {
    pub dark: bool,
    pub bg: Hsla,
    pub panel: Hsla,
    pub surface: Hsla,
    pub border: Hsla,
    pub border_soft: Hsla,
    pub text: Hsla,
    pub muted: Hsla,
    pub faint: Hsla,
    pub accent: Hsla,
    pub accent_bg: Hsla,
    pub green: Hsla,
    pub yellow: Hsla,
    pub red: Hsla,
    pub purple: Hsla,
    pub orange: Hsla,
    pub cyan: Hsla,
    /// Background of the selected row.
    pub selected: Hsla,
    /// Text selection in the search field.
    pub selection: Hsla,
    /// Matched words in previews.
    pub highlight: Hsla,
}

impl Global for Theme {}

fn c(hex: u32) -> Hsla {
    let color: Rgba = rgb(hex);
    color.into()
}

fn ca(hex: u32) -> Hsla {
    let color: Rgba = rgba(hex);
    color.into()
}

impl Theme {
    pub fn one_dark() -> Self {
        Self {
            dark: true,
            bg: c(0x282c33),
            panel: c(0x2f343e),
            surface: c(0x3b414d),
            border: c(0x464b57),
            border_soft: c(0x363c46),
            text: c(0xdce0e5),
            muted: c(0xbfc5d1),
            faint: c(0xa9adbb),
            accent: c(0x74ade8),
            accent_bg: c(0x2c3d55),
            green: c(0xa1c181),
            yellow: c(0xdec184),
            red: c(0xe59095),
            purple: c(0xb477cf),
            orange: c(0xd0965f),
            cyan: c(0x6eb4bf),
            selected: c(0x354253),
            selection: ca(0x74ade855),
            highlight: c(0x5b4f2a),
        }
    }

    pub fn one_light() -> Self {
        Self {
            dark: false,
            bg: c(0xfafafa),
            panel: c(0xebebec),
            surface: c(0xdcdcdd),
            border: c(0xc9c9ca),
            border_soft: c(0xdfdfe0),
            text: c(0x242529),
            muted: c(0x4c4c50),
            faint: c(0x66666c),
            accent: c(0x3f57bd),
            accent_bg: c(0xdfe5fa),
            green: c(0x417036),
            yellow: c(0x755c05),
            red: c(0xae3a2f),
            purple: c(0x9a44b4),
            orange: c(0xc0712c),
            cyan: c(0x3a8c9c),
            selected: c(0xdfe5fa),
            selection: ca(0x3f57bd44),
            highlight: c(0xf7e7a7),
        }
    }

    pub fn for_appearance(choice: ThemeChoice, appearance: WindowAppearance) -> Self {
        let dark = match choice {
            ThemeChoice::Dark => true,
            ThemeChoice::Light => false,
            ThemeChoice::System => matches!(appearance, WindowAppearance::Dark | WindowAppearance::VibrantDark),
        };
        if dark { Self::one_dark() } else { Self::one_light() }
    }

    pub fn get(cx: &App) -> &Theme {
        cx.global::<Theme>()
    }

    /// Picks the theme for the current system appearance. Returns true when it changed.
    pub fn sync(choice: ThemeChoice, cx: &mut App) -> bool {
        let next = Self::for_appearance(choice, cx.window_appearance());
        let changed = !cx.has_global::<Theme>() || cx.global::<Theme>().dark != next.dark;
        if changed {
            cx.set_global(next);
        }
        changed
    }

    /// The badge colour for a kind of file.
    pub fn kind_color(&self, kind: &str) -> Hsla {
        match kind {
            "pdf" => self.red,
            "doc" | "html" => self.orange,
            "image" | "screenshot" => self.green,
            "video" => self.purple,
            "audio" => self.yellow,
            "code" => self.cyan,
            "markdown" => self.accent,
            _ => self.muted,
        }
    }
}
