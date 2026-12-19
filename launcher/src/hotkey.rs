//! The system-wide shortcut that opens the launcher.
//!
//! Stored the way GPUI writes keystrokes ("alt-cmd-space"), shown the platform's way ("⌥⌘Space",
//! "Ctrl+Alt+Space"), registered with the system through `global-hotkey`.

use anyhow::{Result, anyhow, bail};
use global_hotkey::hotkey::{Code, HotKey, Modifiers};

pub fn default_shortcut() -> &'static str {
    if cfg!(target_os = "macos") { "alt-cmd-space" } else { "ctrl-alt-space" }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Shortcut {
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
    /// ⌘ on a Mac, the Windows key elsewhere.
    pub cmd: bool,
    /// GPUI's key name: "space", "a", "f5", "enter", …
    pub key: String,
}

impl Shortcut {
    pub fn parse(text: &str) -> Result<Self> {
        let text = text.trim().to_lowercase();
        if text.is_empty() {
            bail!("no shortcut");
        }
        // The key itself may be "-" ("ctrl--"), so split from the right once for the key.
        let (mods, key) = match text.rfind('-') {
            Some(pos) if pos + 1 == text.len() && pos > 0 => (&text[..pos.saturating_sub(1)], "-"),
            Some(pos) => (&text[..pos], &text[pos + 1..]),
            None => ("", text.as_str()),
        };
        let mut shortcut = Shortcut { key: key.to_string(), ..Default::default() };
        for part in mods.split('-').filter(|p| !p.is_empty()) {
            match part {
                "ctrl" | "control" => shortcut.ctrl = true,
                "alt" | "option" | "opt" => shortcut.alt = true,
                "shift" => shortcut.shift = true,
                "cmd" | "super" | "win" | "meta" | "platform" => shortcut.cmd = true,
                "secondary" => {
                    if cfg!(target_os = "macos") {
                        shortcut.cmd = true
                    } else {
                        shortcut.ctrl = true
                    }
                }
                other => bail!("unknown modifier {other:?}"),
            }
        }
        if !(shortcut.ctrl || shortcut.alt || shortcut.cmd) {
            bail!("a shortcut needs Ctrl, Alt/Option or {}", if cfg!(target_os = "macos") { "Command" } else { "the Windows key" });
        }
        key_code(&shortcut.key)?;
        Ok(shortcut)
    }

    /// From a key press GPUI reports, for the shortcut recorder.
    pub fn from_keystroke(keystroke: &gpui::Keystroke) -> Result<Self> {
        let m = &keystroke.modifiers;
        let shortcut = Shortcut {
            ctrl: m.control,
            alt: m.alt,
            shift: m.shift,
            cmd: m.platform,
            key: keystroke.key.to_lowercase(),
        };
        Shortcut::parse(&shortcut.to_storage())
    }

    pub fn to_storage(&self) -> String {
        let mut parts: Vec<&str> = Vec::new();
        if self.ctrl {
            parts.push("ctrl");
        }
        if self.alt {
            parts.push("alt");
        }
        if self.shift {
            parts.push("shift");
        }
        if self.cmd {
            parts.push("cmd");
        }
        parts.push(&self.key);
        parts.join("-")
    }

    pub fn display(&self) -> String {
        let key = display_key(&self.key);
        if cfg!(target_os = "macos") {
            let mut out = String::new();
            if self.ctrl {
                out.push('⌃');
            }
            if self.alt {
                out.push('⌥');
            }
            if self.shift {
                out.push('⇧');
            }
            if self.cmd {
                out.push('⌘');
            }
            out + &key
        } else {
            let mut parts: Vec<String> = Vec::new();
            if self.ctrl {
                parts.push("Ctrl".into());
            }
            if self.alt {
                parts.push("Alt".into());
            }
            if self.shift {
                parts.push("Shift".into());
            }
            if self.cmd {
                parts.push(if cfg!(target_os = "windows") { "Win" } else { "Super" }.into());
            }
            parts.push(key);
            parts.join("+")
        }
    }

    pub fn to_hotkey(&self) -> Result<HotKey> {
        let mut mods = Modifiers::empty();
        if self.ctrl {
            mods |= Modifiers::CONTROL;
        }
        if self.alt {
            mods |= Modifiers::ALT;
        }
        if self.shift {
            mods |= Modifiers::SHIFT;
        }
        if self.cmd {
            mods |= Modifiers::META;
        }
        Ok(HotKey::new(Some(mods), key_code(&self.key)?))
    }
}

fn display_key(key: &str) -> String {
    match key {
        "space" => "Space".into(),
        "enter" => "Return".into(),
        "tab" => "Tab".into(),
        "escape" => "Esc".into(),
        "backspace" => "Backspace".into(),
        "up" => "↑".into(),
        "down" => "↓".into(),
        "left" => "←".into(),
        "right" => "→".into(),
        k if k.len() == 1 => k.to_uppercase(),
        k => {
            let mut chars = k.chars();
            chars.next().map(|c| c.to_uppercase().collect::<String>() + chars.as_str()).unwrap_or_default()
        }
    }
}

fn key_code(key: &str) -> Result<Code> {
    use Code::*;
    let code = match key {
        "space" => Space,
        "enter" => Enter,
        "tab" => Tab,
        "backspace" => Backspace,
        "escape" => Escape,
        "up" => ArrowUp,
        "down" => ArrowDown,
        "left" => ArrowLeft,
        "right" => ArrowRight,
        "home" => Home,
        "end" => End,
        "pageup" => PageUp,
        "pagedown" => PageDown,
        "delete" => Delete,
        "-" => Minus,
        "=" => Equal,
        "," => Comma,
        "." => Period,
        "/" => Slash,
        ";" => Semicolon,
        "'" => Quote,
        "[" => BracketLeft,
        "]" => BracketRight,
        "\\" => Backslash,
        "`" => Backquote,
        k if k.len() == 1 && k.as_bytes()[0].is_ascii_lowercase() => letter(k.as_bytes()[0])?,
        k if k.len() == 1 && k.as_bytes()[0].is_ascii_digit() => digit(k.as_bytes()[0])?,
        k if k.starts_with('f') && k[1..].parse::<u8>().is_ok_and(|n| (1..=20).contains(&n)) => function_key(k[1..].parse().unwrap_or(1))?,
        other => return Err(anyhow!("{other:?} can't be used in a shortcut")),
    };
    Ok(code)
}

fn letter(b: u8) -> Result<Code> {
    use Code::*;
    const LETTERS: [Code; 26] = [
        KeyA, KeyB, KeyC, KeyD, KeyE, KeyF, KeyG, KeyH, KeyI, KeyJ, KeyK, KeyL, KeyM, KeyN, KeyO, KeyP, KeyQ, KeyR,
        KeyS, KeyT, KeyU, KeyV, KeyW, KeyX, KeyY, KeyZ,
    ];
    LETTERS.get((b - b'a') as usize).copied().ok_or_else(|| anyhow!("not a letter"))
}

fn digit(b: u8) -> Result<Code> {
    use Code::*;
    const DIGITS: [Code; 10] = [Digit0, Digit1, Digit2, Digit3, Digit4, Digit5, Digit6, Digit7, Digit8, Digit9];
    DIGITS.get((b - b'0') as usize).copied().ok_or_else(|| anyhow!("not a digit"))
}

fn function_key(n: u8) -> Result<Code> {
    use Code::*;
    const KEYS: [Code; 20] = [
        F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12, F13, F14, F15, F16, F17, F18, F19, F20,
    ];
    KEYS.get((n.max(1) - 1) as usize).copied().ok_or_else(|| anyhow!("no such function key"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_the_default() {
        let shortcut = Shortcut::parse("alt-cmd-space").unwrap();
        assert!(shortcut.alt && shortcut.cmd && !shortcut.ctrl);
        assert_eq!(shortcut.key, "space");
        assert_eq!(shortcut.to_storage(), "alt-cmd-space");
        let hotkey = shortcut.to_hotkey().unwrap();
        assert_eq!(hotkey.key, Code::Space);
        assert_eq!(hotkey.mods, Modifiers::ALT | Modifiers::META);
        Shortcut::parse(default_shortcut()).unwrap();
    }

    #[test]
    fn shows_the_platform_way() {
        let shortcut = Shortcut::parse("ctrl-shift-k").unwrap();
        if cfg!(target_os = "macos") {
            assert_eq!(shortcut.display(), "⌃⇧K");
        } else {
            assert_eq!(shortcut.display(), "Ctrl+Shift+K");
        }
        assert_eq!(Shortcut::parse("alt-f5").unwrap().to_hotkey().unwrap().key, Code::F5);
        assert_eq!(Shortcut::parse("ctrl--").unwrap().key, "-");
    }

    #[test]
    fn refuses_what_would_steal_typing() {
        assert!(Shortcut::parse("space").is_err());
        assert!(Shortcut::parse("shift-a").is_err());
        assert!(Shortcut::parse("ctrl-hyper").is_err());
        assert!(Shortcut::parse("").is_err());
    }
}
