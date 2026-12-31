//! The pixel field behind the tour: square pixels in which files about the same thing gather.
//! No UI code. [`Field::advance`] moves it on in sixtieths of a second and [`Field::draw`] says
//! which squares to paint, so the whole thing can be unit-tested.
//!
//! The files are made up and the matching is a short word list: it shows the idea, it doesn't
//! run a model.

/// The five tour screens: a title and one or two sentences.
pub const SCREENS: [(&str, &str); 5] = [
    (
        "Vector embeddings",
        "An embeddings engine turns files into abstract representations of their conceptual contents.",
    ),
    (
        "Vector similarity",
        "These representations are like points in a high-dimensional space. Files that are “about” similar things \
         are closer to each other on that space—the vector field.",
    ),
    ("Vector search", "Type something “conceptually similar” to a file, and you can find that file."),
    ("It takes all kinds", "Using our default settings, you can use images as inputs, or look for them using other formats."),
    ("All of this can happen in your computer", "No data centers, no telemetry, no data collection. Total privacy."),
];

/// The screen with a search field to type in.
pub const SEARCH_SCREEN: usize = 2;
/// The screen that searches by a picture.
pub const PICTURE_SCREEN: usize = 3;

/// Words to try on the search screen.
pub const CHIPS: [&str; 4] = ["grey wet commute", "flat monthly payment", "loud strings", "salt and sand"];

const TYPED: &str = "grey wet commute";
const TYPED_PICTURE: &str = "waves on warm sand";

/// Which colour a square takes. The view maps these to the theme.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Ink {
    /// One of the four subjects.
    Kind(usize),
    /// What you're searching with.
    Query,
    Dim,
    /// A colour of its own, for the pictures.
    Rgb(u32),
    /// A mix of subject colours and dim, as weights: four kinds, query, dim.
    Mix([f32; 6]),
}

#[derive(Clone, Copy, Debug)]
pub struct Square {
    /// Centre, in pixels from the stage's top left.
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub ink: Ink,
    pub alpha: f32,
    pub radius: f32,
    /// Only an outline, this many pixels wide.
    pub outline: f32,
}

#[derive(Clone, Debug)]
pub struct Tag {
    pub name: &'static str,
    pub kind: usize,
    pub x: f32,
    pub y: f32,
    pub opacity: f32,
    /// How far above the point the tag sits.
    pub lift: f32,
}

#[derive(Clone, Debug)]
pub struct Label {
    pub text: &'static str,
    pub x: f32,
    pub y: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Drawing {
    pub squares: Vec<Square>,
    pub tags: Vec<Tag>,
    pub labels: Vec<Label>,
    /// The closest file to what was typed, and its subject.
    pub hit: Option<(&'static str, usize)>,
}

struct Kind {
    at: [f32; 2],
    p3: [f32; 3],
    words: &'static str,
    files: [(&'static str, &'static str); 4],
}

const KINDS: [Kind; 4] = [
    Kind {
        at: [0.23, 0.29],
        p3: [-0.85, -0.62, 0.0],
        words: "rain rainy umbrella grey gray sky puddle storm cloud wet monsoon drizzle forecast weather commute",
        files: [
            ("IMG_2041.jpg", "grey wet commute umbrella rain puddle street morning"),
            ("monsoon.pdf", "monsoon season flood storm report climate"),
            ("drizzle.m4a", "drizzle sound window soft recording"),
            ("forecast.md", "forecast week cloud tomorrow plan"),
        ],
    },
    Kind {
        at: [0.77, 0.29],
        p3: [0.0, -0.2, 0.85],
        words: "tax taxes invoice receipt rent budget money paid bill bank total cost price",
        files: [
            ("taxes.xlsx", "tax taxes return year deductions"),
            ("invoice.pdf", "invoice client billed due"),
            ("rent.csv", "flat landlord monthly rent payment money home"),
            ("receipts.jpg", "receipt shop total paid groceries"),
        ],
    },
    Kind {
        at: [0.23, 0.71],
        p3: [0.0, 0.64, -0.85],
        words: "song guitar chord melody beat hum voice music gig band chorus lyrics piano",
        files: [
            ("chorus.m4a", "chorus hum melody voice singing"),
            ("setlist.md", "setlist gig order band tonight"),
            ("chords.pdf", "guitar strings practice loud chords"),
            ("gig.mp4", "crowd stage lights concert video"),
        ],
    },
    Kind {
        at: [0.77, 0.71],
        p3: [0.85, 0.22, 0.0],
        words: "beach sea sand flight hotel trip travel sun sunset summer wave passport holiday airport",
        files: [
            ("beach.jpg", "waves warm sand beach salt sea shore"),
            ("boarding.pdf", "flight airport gate boarding seat"),
            ("packing.md", "packing list suitcase passport towel"),
            ("sunset.mp4", "sunset evening horizon video orange"),
        ],
    },
];

const TRIP: usize = 3;
const DUST: usize = 230;
const OFF3: [[f32; 3]; 4] = [[-0.22, -0.16, 0.12], [0.22, -0.04, -0.2], [-0.14, 0.2, -0.1], [0.17, 0.19, 0.22]];

const SUNSET: [&str; 9] = [
    "pppppppppppp", "pppppyyppppp", "ppppyyyyppoo", "ooooyyyyoooo", "oooyyyyyyooo", "bbbbyyyybbbb", "bbbbbyybbbbb",
    "dbbdbbbbdbbd", "ddddddyddddd",
];
const BEACH: [&str; 9] = [
    "ssssssssssss", "sssssssssyys", "sssssssssyys", "ssssssssssss", "bbbbbbbbbbbb", "bbwwbbbbwwbb", "ddddwwddddww",
    "nnrrrnnnnnnn", "nnnrnnnnnnnn",
];

fn art_colour(c: u8) -> u32 {
    match c {
        b'p' => 0xc97b9b,
        b'o' => 0xe2946a,
        b'y' => 0xf3d37a,
        b'b' => 0x4f86b8,
        b'd' => 0x35628f,
        b's' => 0x9ccbea,
        b'w' => 0xeef6ff,
        b'n' => 0xe3c896,
        _ => 0xd9737a,
    }
}

/// Picture, document and sheet.
const ICONS: [[&str; 7]; 3] = [
    ["1111111", "1000001", "1001101", "1000001", "1010001", "1111111", "1111111"],
    ["1111110", "1000011", "1011101", "1000001", "1011101", "1000001", "1111111"],
    ["1111111", "1001001", "1111111", "1001001", "1111111", "1001001", "1111111"],
];
const LOCK: [&str; 7] = ["0011100", "0100010", "0100010", "1111111", "1110111", "1110111", "1111111"];
const VECTORS: [[f32; 12]; 3] = [
    [0.95, 0.2, 0.75, 0.1, 0.6, 0.85, 0.15, 0.5, 0.9, 0.3, 0.7, 0.2],
    [0.9, 0.25, 0.8, 0.15, 0.55, 0.9, 0.1, 0.45, 0.85, 0.35, 0.65, 0.25],
    [0.1, 0.85, 0.2, 0.95, 0.15, 0.3, 0.9, 0.2, 0.1, 0.8, 0.25, 0.9],
];

/// The same made-up "random" numbers every time.
fn rnd(i: f64) -> f32 {
    let x = (i * 91.7 + 13.1).sin() * 43758.5453;
    (x - x.floor()) as f32
}

fn gauss(i: f64) -> f32 {
    (-2.0 * rnd(i).max(1e-4).ln()).sqrt() * (std::f32::consts::TAU * rnd(i + 0.5)).cos()
}

fn clamp(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

fn smooth(v: f32) -> f32 {
    let v = clamp(v);
    v * v * (3.0 - 2.0 * v)
}

fn has_word(list: &str, word: &str, as_prefix: bool) -> bool {
    list.split(' ').any(|w| w == word || (as_prefix && word.len() >= 3 && w.starts_with(word)))
}

/// The made-up file closest to the words, and how sure the demo is.
pub fn closest(query: &str) -> Option<(&'static str, usize, f32)> {
    let words: Vec<String> =
        query.to_lowercase().split(|c: char| !c.is_ascii_lowercase()).filter(|w| !w.is_empty()).map(str::to_string).collect();
    let mut best = None;
    let mut top = 0.0;
    for (k, kind) in KINDS.iter().enumerate() {
        for (name, about) in kind.files {
            let mut score = 0.0;
            for (i, word) in words.iter().enumerate() {
                let last = i + 1 == words.len();
                if has_word(about, word, last) {
                    score += 1.0;
                } else if has_word(kind.words, word, last) {
                    score += 0.3;
                }
            }
            if score > top {
                top = score;
                best = Some((name, k, score));
            }
        }
    }
    best
}

/// What the screen types by itself after `age` seconds, if it types at all.
pub fn autotype(screen: usize, age: f32) -> Option<String> {
    let (text, since, speed) = match screen {
        SEARCH_SCREEN => (TYPED, age - 0.7, 11.0),
        PICTURE_SCREEN if picture_phase(age).0 == Phase::Words => (TYPED_PICTURE, picture_phase(age).1 - 5.9, 13.0),
        PICTURE_SCREEN => return Some(String::new()),
        _ => return None,
    };
    let chars = ((since.max(0.0) * speed) as usize).min(text.len());
    Some(text[..chars].to_string())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Searching by the picture.
    Picture,
    /// Then finding a picture with words.
    Words,
}

/// Where the picture screen is in its loop.
pub fn picture_phase(age: f32) -> (Phase, f32) {
    let t = age % 11.0;
    (if t < 5.4 { Phase::Picture } else { Phase::Words }, t)
}

#[derive(Clone, Copy, Default)]
struct Body {
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    a: f32,
    tx: f32,
    ty: f32,
    ta: f32,
    /// Named files only: how visible the name should be, and is.
    tag: f32,
    shown: f32,
    core: f32,
    /// Unnamed files only: how quickly they follow.
    follow: f32,
}

#[derive(Clone, Copy)]
struct Source {
    x: f32,
    y: f32,
    radius: f32,
    strength: f32,
    kind: Ink,
    pulses: bool,
}

#[derive(Clone, Copy)]
struct Ripple {
    x: f32,
    y: f32,
    ink: usize,
    amp: f32,
    at: f32,
}

#[derive(Clone, Copy, Default)]
struct Rect {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

struct Scene {
    sources: Vec<Source>,
    lines: Vec<(usize, f32, f32)>,
    query: f32,
    query_kind: usize,
    clip: Option<Rect>,
    spring: f32,
    ease: f32,
    turn: f32,
    picture: Option<(Phase, f32, f32)>,
}

const QUERY_INK: usize = 4;
const DIM_INK: usize = 5;

/// The whole field and where everything in it is.
pub struct Field {
    w: f32,
    h: f32,
    screen: usize,
    /// Seconds since this screen came up, and since the tour did.
    age: f32,
    now: f32,
    files: [Body; 16],
    dust: Vec<Body>,
    /// Eased light and colour of each grid cell: strength, then six ink weights.
    cells: Vec<[f32; 7]>,
    ripples: Vec<Ripple>,
    pub pointer: Option<(f32, f32)>,
    query: String,
    words: usize,
    picture_said: bool,
    /// No motion: everything is where it ends up.
    quiet: bool,
    started: bool,
}

const GRID: f32 = 12.0;
const STEP: f32 = 1.0 / 60.0;

fn kind_of(file: usize) -> usize {
    file / 4
}

fn file_index(name: &str) -> usize {
    (0..16).find(|&i| KINDS[i / 4].files[i % 4].0 == name).unwrap_or(0)
}

impl Field {
    pub fn new(quiet: bool) -> Self {
        Self {
            w: 848.0,
            h: 320.0,
            screen: 0,
            age: 0.0,
            now: 0.0,
            files: [Body::default(); 16],
            dust: vec![Body::default(); DUST],
            cells: Vec::new(),
            ripples: Vec::new(),
            pointer: None,
            query: String::new(),
            words: 0,
            picture_said: false,
            quiet,
            started: false,
        }
    }

    pub fn age(&self) -> f32 {
        self.age
    }

    pub fn set_size(&mut self, w: f32, h: f32) {
        if w > 1.0 && h > 1.0 && ((w - self.w).abs() > 0.5 || (h - self.h).abs() > 0.5) {
            self.w = w;
            self.h = h;
            self.cells.clear();
        }
    }

    pub fn show(&mut self, screen: usize) {
        self.screen = screen.min(SCREENS.len() - 1);
        self.age = 0.0;
        self.words = 0;
        self.picture_said = false;
        self.ripples.clear();
        self.pointer = None;
        self.query.clear();
    }

    /// The words in the search field. Each finished word sends a ripple out.
    pub fn set_query(&mut self, query: &str) {
        if self.query == query {
            return;
        }
        let words = query.split_whitespace().count() - usize::from(!query.ends_with(' ') && !query.is_empty() && query != TYPED && query != TYPED_PICTURE);
        if words > self.words {
            let ink = closest(query).map_or(0, |(_, kind, _)| kind);
            self.ripple(self.w / 2.0, self.h / 2.0, ink, 0.9);
        }
        self.words = words;
        self.query = query.to_string();
    }

    pub fn touch(&mut self, x: f32, y: f32) {
        self.pointer = Some((x, y));
        self.ripple(x, y, QUERY_INK, 0.7);
    }

    fn ripple(&mut self, x: f32, y: f32, ink: usize, amp: f32) {
        if !self.quiet {
            self.ripples.push(Ripple { x, y, ink, amp, at: self.now });
        }
    }

    fn start(&mut self) {
        // Everything falls in from above, in a shuffled order.
        const COLUMN: [usize; 16] = [0, 9, 6, 15, 11, 2, 13, 4, 7, 12, 1, 10, 14, 5, 8, 3];
        for (i, f) in self.files.iter_mut().enumerate() {
            f.x = ((COLUMN[i] % 4) as f32 + 0.5) / 4.0 * self.w;
            f.y = -20.0 - rnd(i as f64) * self.h * 0.6;
        }
        for (i, d) in self.dust.iter_mut().enumerate() {
            d.x = rnd(i as f64 + 200.0) * self.w;
            d.y = -10.0 - rnd(i as f64 + 2100.0) * self.h * 1.4;
        }
        self.started = true;
    }

    /// Moves the field on by `seconds`.
    pub fn advance(&mut self, seconds: f32) {
        if !self.started {
            self.start();
        }
        if self.quiet {
            self.age += seconds;
            self.now += seconds;
            self.settle();
            return;
        }
        let steps = ((seconds / STEP).round() as usize).clamp(1, 8);
        for _ in 0..steps {
            self.age += STEP;
            self.now += STEP;
            let scene = self.scene();
            for f in &mut self.files {
                if scene.ease > 0.0 {
                    f.x += (f.tx - f.x) * scene.ease;
                    f.y += (f.ty - f.y) * scene.ease;
                    f.vx = 0.0;
                    f.vy = 0.0;
                } else {
                    f.vx = (f.vx + (f.tx - f.x) * scene.spring) * 0.85;
                    f.vy = (f.vy + (f.ty - f.y) * scene.spring) * 0.85;
                    f.x += f.vx;
                    f.y += f.vy;
                }
                f.a += (f.ta - f.a) * 0.08;
                let want = f.tag * (f.a + 0.15).min(1.0);
                f.shown += (want - f.shown) * 0.1;
            }
            for (i, d) in self.dust.iter_mut().enumerate() {
                let k = d.follow + 0.02 * rnd(i as f64 + 2100.0);
                d.x += (d.tx - d.x) * k;
                d.y += (d.ty - d.y) * k;
                d.a += (d.ta - d.a) * 0.06;
            }
        }
        self.ripples.retain(|r| self.now - r.at < 1.5);
    }

    /// Puts everything where it is going, with no motion.
    fn settle(&mut self) {
        // Two passes: the lights follow where the files are.
        for _ in 0..2 {
            self.scene();
            for f in &mut self.files {
                (f.x, f.y, f.a) = (f.tx, f.ty, f.ta);
                f.shown = f.tag * (f.a + 0.15).min(1.0);
            }
            for d in &mut self.dust {
                (d.x, d.y, d.a) = (d.tx, d.ty, d.ta);
            }
        }
    }

    fn flat(&self, file: usize) -> (f32, f32) {
        let kind = &KINDS[kind_of(file)];
        let (ox, oy) = ((self.w * 0.105).min(92.0), 32.0);
        let off = [[-0.75, -1.15], [0.75, -0.35], [-0.75, 0.45], [0.75, 1.2]][file % 4];
        (kind.at[0] * self.w + off[0] * ox, kind.at[1] * self.h + off[1] * oy)
    }

    /// A point in the turning space, on the flat stage: x, y, nearness and depth.
    fn project(&self, p: [f32; 3], turn: f32) -> (f32, f32, f32, f32) {
        let x = p[0] * turn.cos() - p[2] * turn.sin();
        let z = p[0] * turn.sin() + p[2] * turn.cos();
        let k = 1.0 / (1.0 + z * 0.26);
        (self.w / 2.0 + x * self.w * 0.29 * k, self.h / 2.0 + p[1] * self.h * 0.36 * k, k, z)
    }

    fn laptop(&self) -> Rect {
        Rect { x: self.w * 0.21, y: self.h * 0.07, w: self.w * 0.58, h: self.h * 0.73 }
    }

    /// The middle and visibility of one subject's four files.
    fn middle(&self, kind: usize) -> (f32, f32, f32) {
        let mut m = (0.0, 0.0, 0.0);
        for f in &self.files[kind * 4..kind * 4 + 4] {
            m = (m.0 + f.x / 4.0, m.1 + f.y / 4.0, m.2 + f.a / 4.0);
        }
        m
    }

    fn islands(&self, scale: f32, alpha: f32, sources: &mut Vec<Source>) {
        for kind in 0..4 {
            let (x, y, a) = self.middle(kind);
            sources.push(Source { x, y, radius: 110.0 * scale, strength: alpha * a * a, kind: Ink::Kind(kind), pulses: false });
        }
    }

    /// Gathers the unnamed files around where their subject's files are going.
    fn hub(&mut self, spread: f32) {
        for kind in 0..4 {
            let group = &self.files[kind * 4..kind * 4 + 4];
            let cx = group.iter().map(|f| f.tx).sum::<f32>() / 4.0;
            let cy = group.iter().map(|f| f.ty).sum::<f32>() / 4.0;
            let ta = 0.8 * group[0].ta;
            for (i, d) in self.dust.iter_mut().enumerate() {
                if i % 4 == kind {
                    d.tx = cx + gauss(i as f64 + 900.0) * spread;
                    d.ty = cy + gauss(i as f64 + 1300.0) * spread * 0.78;
                    d.ta = ta;
                }
            }
        }
    }

    /// Says where everything is heading on this screen, and where the light comes from.
    fn scene(&mut self) -> Scene {
        let (w, h, age, quiet) = (self.w, self.h, self.age, self.quiet);
        let mut scene = Scene {
            sources: Vec::with_capacity(32),
            lines: Vec::new(),
            query: 0.0,
            query_kind: 0,
            clip: None,
            spring: 0.012,
            ease: 0.0,
            turn: 0.0,
            picture: None,
        };
        for f in &mut self.files {
            (f.tx, f.ty, f.ta, f.tag, f.core) = (w / 2.0, h / 2.0, 0.0, 0.0, 8.0);
        }
        for (i, d) in self.dust.iter_mut().enumerate() {
            (d.tx, d.ty, d.ta, d.follow) = (rnd(i as f64 + 200.0) * w, rnd(i as f64 + 600.0) * h, 0.0, 0.008);
        }
        match self.screen {
            0 => {
                scene.spring = 0.02;
                for (row, name) in ["IMG_2041.jpg", "monsoon.pdf", "taxes.xlsx"].into_iter().enumerate() {
                    let y = h * [0.27, 0.53, 0.79][row];
                    let i = file_index(name);
                    let f = &mut self.files[i];
                    (f.tx, f.ty, f.ta, f.tag, f.core) = (w * 0.16, y, 1.0, 1.0, 0.0);
                    scene.sources.push(Source {
                        x: w * 0.44,
                        y,
                        radius: 52.0,
                        strength: 0.55,
                        kind: Ink::Kind(kind_of(i)),
                        pulses: false,
                    });
                }
                scene.sources.push(Source { x: w * 0.44, y: h * 0.53, radius: 80.0, strength: 0.45, kind: Ink::Query, pulses: false });
            }
            1 => {
                scene.ease = 0.09;
                let turn = 0.6 + if quiet { 0.0 } else { age * 0.2 };
                scene.turn = turn;
                for i in 0..16 {
                    let c = KINDS[kind_of(i)].p3;
                    let o = OFF3[i % 4];
                    let (x, y, k, z) = self.project([c[0] + o[0], c[1] + o[1], c[2] + o[2]], turn);
                    let f = &mut self.files[i];
                    (f.tx, f.ty, f.ta, f.core) = (x, y, clamp(0.72 - z * 0.45) + 0.2, 8.0 * k * k);
                    f.tag = if age > 0.9 || quiet { clamp(0.35 - z * 1.1) } else { 0.0 };
                }
                for i in 0..self.dust.len() {
                    let c = KINDS[i % 4].p3;
                    let p = [
                        c[0] + gauss(i as f64 + 900.0) * 0.17,
                        c[1] + gauss(i as f64 + 1300.0) * 0.17,
                        c[2] + gauss(i as f64 + 1500.0) * 0.17,
                    ];
                    let (x, y, _, z) = self.project(p, turn);
                    let d = &mut self.dust[i];
                    (d.tx, d.ty, d.ta, d.follow) = (x, y, clamp(0.7 - z * 0.4), 0.06);
                }
                for (kind, k3) in KINDS.iter().enumerate() {
                    let (x, y, k, z) = self.project(k3.p3, turn);
                    scene.sources.push(Source {
                        x,
                        y,
                        radius: 70.0 * k * k,
                        strength: clamp(0.66 - z * 0.25),
                        kind: Ink::Kind(kind),
                        pulses: false,
                    });
                }
            }
            SEARCH_SCREEN => {
                let best = closest(&self.query);
                let p = best.map_or(0.0, |(_, _, score)| (0.4 + 0.3 * score).min(1.0));
                let found = best.map(|(name, _, _)| file_index(name));
                for i in 0..16 {
                    let (mut x, mut y) = self.flat(i);
                    let mut a = 1.0;
                    let mut tag = 0.9;
                    let mut core = 8.0;
                    if let Some(found) = found {
                        if i == found {
                            (x, y) = (x + (w / 2.0 - x) * p, y + (h / 2.0 - 52.0 - y) * p);
                            (tag, core) = (1.0, 8.0 + 6.0 * p);
                        } else if kind_of(i) == kind_of(found) {
                            let j = (kind_of(found) * 4..kind_of(found) * 4 + 4).filter(|&s| s != found).position(|s| s == i).unwrap_or(0);
                            let angle: f32 = [3.3, -0.1, 2.45][j];
                            let (rx, ry) = ((w * 0.3).min(170.0), (h * 0.26).min(80.0));
                            x += (w / 2.0 + angle.cos() * rx - x) * p * 0.9;
                            y += (h / 2.0 + angle.sin() * ry - y) * p * 0.9;
                            (a, tag) = (0.85, 0.6);
                        } else {
                            x += (x - w / 2.0) * 0.16 * p;
                            y += (y - h / 2.0) * 0.16 * p;
                            (a, tag) = (1.0 - 0.72 * p, 0.22);
                        }
                    }
                    let f = &mut self.files[i];
                    (f.tx, f.ty, f.ta, f.tag, f.core) = (x, y, a, tag, core);
                }
                if let Some((_, kind, _)) = best {
                    scene.query = p;
                    scene.query_kind = kind;
                    scene.sources.push(Source {
                        x: w / 2.0,
                        y: h / 2.0,
                        radius: 84.0 * (0.6 + 0.4 * p),
                        strength: 1.2 * p,
                        kind: Ink::Kind(kind),
                        pulses: true,
                    });
                    if let Some(found) = found {
                        scene.lines.push((found, 0.95, 3.0));
                        for i in (kind * 4..kind * 4 + 4).filter(|&i| i != found) {
                            scene.lines.push((i, 0.3, 2.0));
                        }
                    }
                } else {
                    self.islands(1.0, 0.75, &mut scene.sources);
                }
                self.hub(40.0);
            }
            PICTURE_SCREEN => {
                let (phase, t) = if quiet { (Phase::Picture, 4.0) } else { picture_phase(age) };
                let gathered = match phase {
                    Phase::Picture => smooth((t - 1.8) / 0.9),
                    Phase::Words => smooth((t - 6.6) / 0.9),
                };
                let beach = file_index("beach.jpg");
                let mut corner = 0;
                for i in 0..16 {
                    let (mut x, mut y) = self.flat(i);
                    let mut a = 1.0;
                    let mut tag = 0.9;
                    if phase == Phase::Picture && kind_of(i) == TRIP {
                        let (ox, oy): (f32, f32) = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)][corner % 4];
                        corner += 1;
                        x += (w / 2.0 + ox * (w * 0.26).min(150.0) - x) * gathered;
                        y += (h / 2.0 + oy * (h * 0.22).min(74.0) - y) * gathered;
                        if gathered > 0.1 {
                            tag = 1.0;
                        }
                    } else if phase == Phase::Words && i == beach {
                        x += (w / 2.0 - x) * gathered;
                        y += (h / 2.0 + 66.0 - y) * gathered;
                        tag = 1.0;
                    } else {
                        x += (x - w / 2.0) * 0.16 * gathered;
                        y += (y - h / 2.0) * 0.16 * gathered;
                        a = 1.0 - 0.72 * gathered;
                        tag *= 1.0 - 0.8 * gathered;
                    }
                    let f = &mut self.files[i];
                    (f.tx, f.ty, f.ta, f.tag) = (x, y, a, tag);
                }
                if gathered > 0.0 {
                    scene.query = if phase == Phase::Picture { gathered } else { 0.0 };
                    scene.query_kind = TRIP;
                    scene.sources.push(Source {
                        x: w / 2.0,
                        y: h / 2.0,
                        radius: 100.0,
                        strength: 1.2 * gathered,
                        kind: Ink::Kind(TRIP),
                        pulses: true,
                    });
                } else {
                    self.islands(1.0, 0.7, &mut scene.sources);
                }
                self.hub(40.0);
                scene.picture = Some((phase, t, gathered));
            }
            _ => {
                scene.spring = 0.01;
                let l = self.laptop();
                scene.clip = Some(l);
                for i in 0..16 {
                    let k = &KINDS[kind_of(i)];
                    let off = [[-0.55, -0.7], [0.55, -0.25], [-0.5, 0.3], [0.55, 0.75]][i % 4];
                    let f = &mut self.files[i];
                    f.tx = l.x + l.w * (0.5 + (k.at[0] - 0.5) * 1.08) + off[0] * l.w * 0.085;
                    f.ty = l.y + l.h * (0.5 + (k.at[1] - 0.5) * 1.02) + off[1] * l.h * 0.09;
                    (f.ta, f.tag) = (1.0, if i % 4 == 0 { 0.9 } else { 0.0 });
                }
                let now = self.now;
                for (i, d) in self.dust.iter_mut().enumerate() {
                    let k = &KINDS[i % 4];
                    let r = rnd(i as f64 + 2100.0);
                    let angle = rnd(i as f64 + 1700.0) * std::f32::consts::TAU + if quiet { 0.0 } else { now * (0.2 + 0.3 * r) };
                    let ring = 0.03 + 0.14 * r;
                    d.tx = l.x + l.w * (0.5 + (k.at[0] - 0.5) * 1.08 + angle.cos() * ring);
                    d.ty = l.y + l.h * (0.5 + (k.at[1] - 0.5) * 1.02 + angle.sin() * ring * 1.1);
                    (d.ta, d.follow) = (0.85, 0.02);
                }
                self.islands(0.9, 0.8, &mut scene.sources);
            }
        }
        scene
    }

    /// Everything to paint for this moment.
    pub fn draw(&mut self) -> Drawing {
        if !self.started {
            self.start();
            self.settle();
        }
        let scene = self.scene();
        let (w, h, t, age, quiet) = (self.w, self.h, self.now, self.age, self.quiet);
        let mut out = Drawing::default();
        let mut sources = scene.sources.clone();
        if self.screen != 0 {
            for (i, f) in self.files.iter().enumerate() {
                if f.a > 0.05 {
                    sources.push(Source { x: f.x, y: f.y, radius: 28.0, strength: 0.5 * f.a, kind: Ink::Kind(kind_of(i)), pulses: false });
                }
            }
        }
        if let Some((x, y)) = self.pointer {
            sources.push(Source { x, y, radius: 52.0, strength: 1.3, kind: Ink::Query, pulses: false });
        }
        self.grid(&sources, scene.clip, &mut out.squares);

        if self.screen == 1 {
            self.cube(scene.turn, &mut out.squares);
        }
        if self.screen == 0 {
            self.engine_drawing(&mut out);
        }
        for (i, d) in self.dust.iter().enumerate() {
            if d.a > 0.02 {
                let r = rnd(i as f64 + 2100.0);
                let flicker = if quiet { 0.3 } else { 0.35 * (t * 2.2 + rnd(i as f64 + 1700.0) * std::f32::consts::TAU).sin() };
                out.squares.push(square(d.x, d.y, 2.0 + (r * 2.0).round(), Ink::Kind(i % 4), d.a * (0.55 + flicker)));
            }
        }
        if scene.query > 0.0 {
            let march = if quiet { 0.0 } else { (t * 1000.0 / 55.0) % 9.0 };
            for &(file, alpha, size) in &scene.lines {
                let f = self.files[file];
                let (x1, y1, x2, y2) = (w / 2.0, h / 2.0, f.x, f.y);
                let length = (x2 - x1).hypot(y2 - y1);
                for n in 0..(length / 9.0) as usize {
                    let at = (n as f32 * 9.0 + march) / length;
                    if at < 1.0 {
                        out.squares.push(square(x1 + (x2 - x1) * at, y1 + (y2 - y1) * at, size, Ink::Kind(kind_of(file)), alpha * scene.query));
                    }
                }
            }
        }
        for (i, f) in self.files.iter().enumerate() {
            if f.core > 0.0 && f.a >= 0.03 {
                out.squares.push(square(f.x, f.y, f.core + 2.0, Ink::Kind(kind_of(i)), f.a));
                out.squares.push(square(f.x, f.y, f.core / 2.0, Ink::Query, f.a * 0.9));
            }
        }
        if scene.query > 0.02 {
            let size = 16.0 * (scene.query * 1.4).min(1.0);
            let beat = if quiet { 0.0 } else { (t * 3.0).sin() * 1.5 };
            out.squares.push(square(w / 2.0, h / 2.0, size, Ink::Query, 1.0));
            out.squares.push(ring(w / 2.0, h / 2.0, size + 14.0 + beat * 2.0, Ink::Query, 0.45));
            out.squares.push(ring(w / 2.0, h / 2.0, size + 32.0 - beat * 2.0, Ink::Query, 0.18));
        }
        if let Some((phase, at, gathered)) = scene.picture {
            if phase == Phase::Picture {
                if quiet {
                    art(&SUNSET, w / 2.0, h / 2.0, 10.0, 1.0, &mut out.squares);
                } else {
                    dissolve(&SUNSET, w, h, at, &mut out.squares);
                    if at > 1.55 && !self.picture_said {
                        self.picture_said = true;
                        self.ripple(w / 2.0, h / 2.0, TRIP, 1.1);
                    }
                }
            } else {
                self.picture_said = false;
                if gathered > 0.0 {
                    let px = 10.0 * (0.2 + 0.8 * gathered);
                    let beach = self.files[file_index("beach.jpg")];
                    art(&BEACH, beach.x, beach.y - 34.0 - BEACH.len() as f32 * px / 2.0, px, gathered, &mut out.squares);
                }
            }
        }
        if self.screen == 4 {
            self.computer(&mut out.squares);
        }
        if let Some((x, y)) = self.pointer {
            out.squares.push(square(x, y, 9.0, Ink::Query, 0.9));
        }

        for (i, f) in self.files.iter().enumerate() {
            let mut opacity = f.shown;
            if let Some((x, y)) = self.pointer
                && f.a > 0.2
                && (f.x - x).hypot(f.y - y) < 60.0
            {
                opacity = 1.0;
            }
            if opacity > 0.03 {
                out.tags.push(Tag {
                    name: KINDS[kind_of(i)].files[i % 4].0,
                    kind: kind_of(i),
                    x: f.x,
                    y: f.y,
                    opacity: opacity.min(1.0),
                    lift: if self.screen == 0 { 16.0 } else { 9.0 },
                });
            }
        }
        out.tags.sort_by(|a, b| a.opacity.total_cmp(&b.opacity));
        if self.screen == SEARCH_SCREEN && (age > 1.9 || quiet) {
            out.hit = closest(&self.query).map(|(name, kind, _)| (name, kind));
        }
        out
    }

    /// The grid of pixels: each takes light and colour from what is near.
    fn grid(&mut self, sources: &[Source], clip: Option<Rect>, out: &mut Vec<Square>) {
        let (cols, rows) = ((self.w / GRID).ceil() as usize, (self.h / GRID).ceil() as usize);
        if self.cells.len() != cols * rows {
            self.cells = vec![[0.0; 7]; cols * rows];
        }
        let (t, quiet) = (self.now, self.quiet);
        let ease = if quiet { 1.0 } else { 0.16 };
        for j in 0..rows {
            for i in 0..cols {
                let (x, y) = (i as f32 * GRID + GRID / 2.0, j as f32 * GRID + GRID / 2.0);
                let outside = clip.is_some_and(|l| x < l.x || x > l.x + l.w || y < l.y || y > l.y + l.h);
                let mut light = 0.0;
                let mut weights = [0.0f32; 6];
                if !outside {
                    for s in sources {
                        let (dx, dy) = (x - s.x, y - s.y);
                        let d2 = (dx * dx + dy * dy) / (s.radius * s.radius);
                        if d2 > 5.0 || d2.is_nan() {
                            continue;
                        }
                        let mut v = (-d2 * 1.4).exp() * s.strength;
                        if s.pulses && !quiet {
                            v *= 0.8 + 0.34 * ((dx * dx + dy * dy).sqrt() * 0.11 + t * 4.2).sin();
                        }
                        light += v;
                        let slot = match s.kind {
                            Ink::Kind(k) => k,
                            Ink::Query => QUERY_INK,
                            _ => DIM_INK,
                        };
                        weights[slot] += v * v;
                    }
                }
                let total: f32 = weights.iter().sum();
                if total > 1e-9 {
                    weights.iter_mut().for_each(|w| *w /= total);
                } else {
                    weights = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
                }
                if !outside {
                    for r in &self.ripples {
                        let age = t - r.at;
                        let d = (x - r.x).hypot(y - r.y);
                        let v = r.amp * (-((d - age * 420.0) / 20.0).powi(2)).exp() * (1.0 - age / 1.4).max(0.0);
                        if v > 0.03 {
                            let m = v / (v + light + 0.001);
                            weights.iter_mut().for_each(|w| *w *= 1.0 - m);
                            weights[r.ink] += m;
                            light += v * 0.8;
                        }
                    }
                }
                if !quiet {
                    light *= 1.0
                        + 0.09 * (t * 1.7 + i as f32 * 0.55 + j as f32 * 0.35).sin()
                        + 0.05 * (t * 2.6 - i as f32 * 0.23 + j as f32 * 0.71).sin();
                }
                light = light.min(1.0);
                let cell = &mut self.cells[j * cols + i];
                cell[0] += (light - cell[0]) * ease;
                for n in 0..6 {
                    cell[n + 1] += (weights[n] - cell[n + 1]) * ease;
                }
                let v = cell[0].max(0.0);
                let size = if outside { 1.2 } else { 1.6 } + v * v * (GRID - 4.0) + v * 0.6;
                let alpha = if outside { 0.08 } else { 0.17 } + 0.68 * v;
                let mix = [cell[1], cell[2], cell[3], cell[4], cell[5], cell[6]];
                out.push(square(x, y, size, Ink::Mix(mix), alpha));
            }
        }
    }

    /// The space itself: a turning cube drawn in dots.
    fn cube(&self, turn: f32, out: &mut Vec<Square>) {
        let fade = if self.quiet { 1.0 } else { clamp(self.age) };
        for a in [-1.0, 1.0] {
            for b in [-1.0, 1.0] {
                let edges: [([f32; 3], [f32; 3]); 3] =
                    [([-1.0, a, b], [1.0, a, b]), ([a, -1.0, b], [a, 1.0, b]), ([a, b, -1.0], [a, b, 1.0])];
                for (m, n) in edges {
                    for i in 0..=22 {
                        let u = i as f32 / 22.0;
                        let p = [m[0] + (n[0] - m[0]) * u, m[1] + (n[1] - m[1]) * u, m[2] + (n[2] - m[2]) * u];
                        let (x, y, k, z) = self.project(p, turn);
                        out.push(square(x, y, 2.2 * k, Ink::Dim, clamp(0.34 - z * 0.2) * fade));
                    }
                }
            }
        }
    }

    /// Files go through the engine and come out as rows of numbers.
    fn engine_drawing(&self, out: &mut Drawing) {
        let (w, h, age, quiet, t) = (self.w, self.h, self.age, self.quiet, self.now);
        let n = 12;
        let vx = w * 0.66;
        let gap = 4.0;
        let cell = ((w - vx - 14.0) / n as f32 - gap).min(16.0);
        let (x0, x1, mid) = (w * 0.16 + 20.0, vx - 10.0, w * 0.44);
        out.labels.push(Label { text: "files", x: x0 - 20.0, y: 16.0 });
        out.labels.push(Label { text: "engine", x: mid, y: 16.0 });
        out.labels.push(Label { text: "vectors", x: vx + n as f32 * (cell + gap) / 2.0, y: 16.0 });
        let bw = 62.0;
        out.squares.push(Square { x: mid, y: h * 0.53, w: bw, h: h * 0.8, ink: Ink::Query, alpha: 0.28, radius: 2.0, outline: 1.5 });
        for (row, name) in ["IMG_2041.jpg", "monsoon.pdf", "taxes.xlsx"].into_iter().enumerate() {
            let i = file_index(name);
            let f = self.files[i];
            let kind = Ink::Kind(kind_of(i));
            for (j, line) in ICONS[row].iter().enumerate() {
                for (col, c) in line.bytes().enumerate() {
                    if c == b'1' {
                        out.squares.push(square(f.x - 12.0 + col as f32 * 4.0, f.y - 8.0 + j as f32 * 4.0, 3.4, kind, f.a));
                    }
                }
            }
            let on = if quiet { 1.0 } else { clamp((age - 0.6 - row as f32 * 0.25) / 0.8) };
            for d in 0..46 {
                let seed = (d + row * 100) as f64;
                let u = if quiet { rnd(seed) } else { (age * 0.42 + rnd(seed)) % 1.0 };
                let x = x0 + (x1 - x0) * u;
                let near = (-((x - mid) / (bw * 0.75)).powi(2)).exp();
                let wobble = near * (t * 5.0 + d as f32 * 2.3 + row as f32).sin() * 19.0;
                let spread = (rnd((d * 7 + row) as f64) - 0.5) * (14.0 - 10.0 * u);
                out.squares.push(square(
                    x,
                    f.y + 4.0 + wobble + spread,
                    if near > 0.5 { 4.5 } else { 3.0 },
                    kind,
                    on * (0.25 + 0.65 * (u * std::f32::consts::PI).sin()),
                ));
            }
            for (col, value) in VECTORS[row].iter().enumerate() {
                let show = if quiet { 1.0 } else { smooth((age - 1.3 - row as f32 * 0.3 - col as f32 * 0.08) / 0.35) };
                if show <= 0.0 {
                    continue;
                }
                let beat = if quiet { 0.0 } else { (t * 2.4 + col as f32 * 0.9 + row as f32).sin() * 0.06 };
                let x = vx + col as f32 * (cell + gap) + cell / 2.0;
                let mut s = square(x, f.y + 4.0, cell * (0.5 + 0.5 * show), kind, (0.14 + 0.86 * value + beat) * show);
                s.radius = 3.0;
                out.squares.push(s);
            }
        }
    }

    /// A laptop around the files, with a lock on it.
    fn computer(&self, out: &mut Vec<Square>) {
        let l = self.laptop();
        let shown = if self.quiet { 1.0 } else { smooth(self.age / 0.9) };
        let dot = |x: f32, y: f32, w: f32, h: f32, alpha: f32| Square { x, y, w, h, ink: Ink::Query, alpha, radius: 0.0, outline: 0.0 };
        let across = (l.w / 9.0).round().max(1.0);
        for i in 0..=across as usize {
            let x = l.x + i as f32 * l.w / across;
            out.push(dot(x, l.y, 6.0, 6.0, 0.8 * shown));
            out.push(dot(x, l.y + l.h, 6.0, 6.0, 0.8 * shown));
        }
        let down = (l.h / 9.0).round().max(1.0);
        for i in 0..=down as usize {
            let y = l.y + i as f32 * l.h / down;
            out.push(dot(l.x, y, 6.0, 6.0, 0.8 * shown));
            out.push(dot(l.x + l.w, y, 6.0, 6.0, 0.8 * shown));
        }
        let base = l.y + l.h + 18.0;
        let mut x = l.x - 48.0;
        while x <= l.x + l.w + 48.0 {
            let notch = x > self.w / 2.0 - 30.0 && x < self.w / 2.0 + 30.0;
            let height = if notch { 4.0 } else { 9.0 };
            out.push(dot(x, base - 3.5 + height / 2.0, 7.0, height, 0.8 * shown));
            x += 9.0;
        }
        let px = 7.0;
        let (cx, cy) = (l.x + l.w / 2.0, l.y + l.h / 2.0);
        let k = if self.quiet { 1.0 } else { smooth((self.age - 0.9) / 0.6) };
        for (j, line) in LOCK.iter().enumerate() {
            for (i, c) in line.bytes().enumerate() {
                if c == b'1' {
                    out.push(dot(cx + (i as f32 - 3.0) * px, cy + (j as f32 - 3.0) * px - (1.0 - k) * 14.0, px - 1.0, px - 1.0, k));
                }
            }
        }
    }
}

fn square(x: f32, y: f32, size: f32, ink: Ink, alpha: f32) -> Square {
    Square { x, y, w: size, h: size, ink, alpha: clamp(alpha), radius: 0.0, outline: 0.0 }
}

fn ring(x: f32, y: f32, size: f32, ink: Ink, alpha: f32) -> Square {
    Square { outline: 1.5, ..square(x, y, size, ink, alpha) }
}

fn art(rows: &[&str], cx: f32, cy: f32, px: f32, alpha: f32, out: &mut Vec<Square>) {
    let (w, h) = (rows[0].len() as f32 * px, rows.len() as f32 * px);
    for (j, row) in rows.iter().enumerate() {
        for (i, c) in row.bytes().enumerate() {
            let (x, y) = (cx - w / 2.0 + (i as f32 + 0.5) * px, cy - h / 2.0 + (j as f32 + 0.5) * px);
            out.push(square(x, y, px + 0.4, Ink::Rgb(art_colour(c)), alpha));
        }
    }
}

/// Drops the picture, then breaks it into pixels that fly to the middle.
fn dissolve(rows: &[&str], w: f32, h: f32, age: f32, out: &mut Vec<Square>) {
    let px = 10.0;
    let (aw, ah) = (rows[0].len() as f32 * px, rows.len() as f32 * px);
    let fall = clamp(age / 0.8);
    let bounce = if fall < 1.0 {
        fall * fall
    } else {
        1.0 - 0.06 * (clamp((age - 0.8) / 0.35) * std::f32::consts::PI).sin()
    };
    let top = -ah + (h / 2.0 - ah / 2.0 + ah) * bounce;
    for (j, row) in rows.iter().enumerate() {
        for (i, c) in row.bytes().enumerate() {
            let go = clamp((age - 1.5 - rnd((i * 31 + j) as f64) * 0.6) / 0.8);
            if go >= 1.0 {
                continue;
            }
            let e = smooth(go);
            let (sx, sy) = (w / 2.0 - aw / 2.0 + i as f32 * px, top + j as f32 * px);
            let angle = rnd((i + j * 17) as f64) * std::f32::consts::TAU;
            let swing = (go * std::f32::consts::PI).sin() * 60.0;
            let x = sx + (w / 2.0 - sx) * e + angle.cos() * swing;
            let y = sy + (h / 2.0 - sy) * e + angle.sin() * swing;
            let s = px * (1.0 - 0.75 * e);
            out.push(square(x + s / 2.0, y + s / 2.0, s + 0.4, Ink::Rgb(art_colour(c)), 1.0 - go * go));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settled(screen: usize, query: &str) -> Drawing {
        let mut field = Field::new(true);
        field.show(screen);
        field.set_query(query);
        field.advance(2.5);
        field.draw()
    }

    #[test]
    fn the_words_find_the_file_that_is_about_them() {
        assert_eq!(closest("grey wet commute").map(|c| c.0), Some("IMG_2041.jpg"));
        assert_eq!(closest("flat monthly payment").map(|c| c.0), Some("rent.csv"));
        assert_eq!(closest("loud strings").map(|c| c.0), Some("chords.pdf"));
        assert_eq!(closest("salt and sand").map(|c| c.0), Some("beach.jpg"));
        assert_eq!(closest("xylophone"), None);
        assert_eq!(closest(""), None);
        // The word still being typed may be unfinished.
        assert_eq!(closest("umbrel").map(|c| c.1), Some(0));
    }

    #[test]
    fn screens_type_by_themselves_a_bit_at_a_time() {
        assert_eq!(autotype(0, 3.0), None);
        assert_eq!(autotype(SEARCH_SCREEN, 0.2).as_deref(), Some(""));
        assert_eq!(autotype(SEARCH_SCREEN, 30.0).as_deref(), Some(TYPED));
        assert_eq!(autotype(PICTURE_SCREEN, 2.0).as_deref(), Some(""));
        assert_eq!(autotype(PICTURE_SCREEN, 10.5).as_deref(), Some(TYPED_PICTURE));
        assert_eq!(picture_phase(1.0).0, Phase::Picture);
        assert_eq!(picture_phase(17.0).0, Phase::Words);
    }

    #[test]
    fn every_screen_draws_inside_reason_and_without_bad_numbers() {
        for screen in 0..SCREENS.len() {
            let mut field = Field::new(false);
            field.show(screen);
            field.touch(100.0, 80.0);
            for frame in 0..900 {
                field.advance(STEP);
                if let Some(text) = autotype(screen, field.age()) {
                    field.set_query(&text);
                }
                if frame % 45 == 0 {
                    let drawing = field.draw();
                    assert!(drawing.squares.len() > 1500 && drawing.squares.len() < 4500, "{screen}: {}", drawing.squares.len());
                    for s in &drawing.squares {
                        assert!(s.x.is_finite() && s.y.is_finite() && s.w.is_finite() && (0.0..=1.0).contains(&s.alpha), "{s:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn typing_on_the_search_screen_names_the_closest_file() {
        assert_eq!(settled(SEARCH_SCREEN, "flat monthly payment").hit, Some(("rent.csv", 1)));
        assert_eq!(settled(SEARCH_SCREEN, "").hit, None);
        assert_eq!(settled(0, "flat").hit, None);
    }

    #[test]
    fn with_no_motion_every_screen_is_already_settled() {
        let names = |d: &Drawing| d.tags.iter().map(|t| t.name).collect::<Vec<_>>();
        assert_eq!(names(&settled(0, "")).len(), 3);
        assert!(names(&settled(1, "")).contains(&"monsoon.pdf") || !names(&settled(1, "")).is_empty());
        assert!(names(&settled(3, "")).contains(&"beach.jpg"));
    }
}
