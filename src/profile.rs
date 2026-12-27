use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::percussion::{MetroPattern, PercOptions, PercPreset};
use crate::planner::{EnergyCurve, parse_duration_sec};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum OutputMode {
    /// Single continuous beat-aligned mixed MP3 (zero inter-track pauses).
    #[default]
    Continuous,
    /// Individual tempo-locked MP3 files + .m3u playlist in an output directory.
    Tracks,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WorkoutProfile {
    pub name: String,
    pub output: Option<PathBuf>,
    #[serde(default)]
    pub mode: OutputMode,
    #[serde(default = "default_crossfade_bars")]
    pub crossfade_bars: usize,
    #[serde(default = "default_segment_fade_sec")]
    pub segment_fade_sec: f64,
    #[serde(default = "default_lufs")]
    pub lufs: f64,
    #[serde(default = "default_true_peak")]
    pub true_peak_db: f64,
    #[serde(default = "default_bitrate")]
    pub bitrate: u32,
    #[serde(default = "default_artist_gap")]
    pub min_artist_gap: usize,
    #[serde(default = "default_max_stretch")]
    pub max_stretch: f64,
    #[serde(default)]
    pub approved_only: bool,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub percussion: ProfilePercussion,
    #[serde(default)]
    pub segments: Vec<SegmentSpec>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProfilePercussion {
    #[serde(default = "default_perc_preset")]
    pub preset: String,
    #[serde(default = "default_metro_pattern")]
    pub pattern: String,
    #[serde(default = "default_perc_db")]
    pub level_db: f32,
    #[serde(default = "default_true")]
    pub adaptive_rms: bool,
    #[serde(default = "default_true")]
    pub downbeat_accent: bool,
    #[serde(default = "default_true")]
    pub alternating: bool,
    #[serde(default)]
    pub continuous: bool,
    #[serde(default)]
    pub duck_db: f32,
}

impl Default for ProfilePercussion {
    fn default() -> Self {
        Self {
            preset: default_perc_preset(),
            pattern: default_metro_pattern(),
            level_db: default_perc_db(),
            adaptive_rms: true,
            downbeat_accent: true,
            alternating: true,
            continuous: true,
            duck_db: 0.0,
        }
    }
}

impl ProfilePercussion {
    pub fn to_options(
        &self,
        seg_preset: Option<&str>,
        seg_db: Option<f32>,
    ) -> Result<PercOptions> {
        let p_str = seg_preset.unwrap_or(&self.preset);
        let preset = PercPreset::from_name(p_str)
            .with_context(|| format!("Unknown percussion preset `{p_str}` in profile"))?;
        let pattern = match self.pattern.to_ascii_lowercase().as_str() {
            "auto" => MetroPattern::Auto,
            "even" => MetroPattern::Even,
            "subdivided" => MetroPattern::Subdivided,
            "musical" => MetroPattern::Musical,
            other => bail!("Unknown metro pattern `{other}` in profile"),
        };
        Ok(PercOptions {
            preset,
            pattern,
            level_db: seg_db.unwrap_or(self.level_db),
            adaptive_rms: self.adaptive_rms,
            downbeat_accent: self.downbeat_accent,
            alternating: self.alternating,
            continuous: self.continuous || preset.is_metronome_style(),
            duck_db: self.duck_db.clamp(0.0, 6.0),
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct SegmentSpec {
    pub name: String,
    /// Duration string like `"10m"`, `"35m"`, `"1h"`.
    pub duration: String,
    pub spm: f64,
    #[serde(default)]
    pub curve: EnergyCurve,
    #[serde(default)]
    pub genres: Vec<String>,
    #[serde(default)]
    pub exclude_genres: Vec<String>,
    #[serde(default)]
    pub chill_min: Option<f64>,
    #[serde(default)]
    pub chill_max: Option<f64>,
    #[serde(default)]
    pub half_time_only: bool,
    #[serde(default)]
    pub max_stretch: Option<f64>,
    #[serde(default)]
    pub perc: Option<String>,
    #[serde(default)]
    pub perc_db: Option<f32>,
    #[serde(default)]
    pub max_tracks: Option<usize>,
}

impl SegmentSpec {
    pub fn duration_sec(&self) -> Result<f64> {
        parse_duration_sec(&self.duration)
    }
}

pub fn load_profile(path: &Path) -> Result<WorkoutProfile> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read workout profile {}", path.display()))?;
    let profile: WorkoutProfile = toml::from_str(&raw)
        .with_context(|| format!("Failed to parse TOML profile {}", path.display()))?;
    if profile.segments.is_empty() {
        bail!("Workout profile {} must define at least one [[segments]] entry", path.display());
    }
    for seg in &profile.segments {
        seg.duration_sec()?;
        if seg.spm <= 40.0 || seg.spm > 240.0 {
            bail!("Invalid spm {} in segment `{}`", seg.spm, seg.name);
        }
    }
    Ok(profile)
}

pub fn write_example_profiles(dir: &Path) -> Result<Vec<PathBuf>> {
    std::fs::create_dir_all(dir)?;
    let files = [
        ("chill-zone2-45m.toml", EXAMPLE_CHILL_ZONE2),
        ("steady-168-60m.toml", EXAMPLE_STEADY_168),
        ("progression-55m.toml", EXAMPLE_PROGRESSION_55),
    ];
    let mut written = Vec::new();
    for (name, body) in files {
        let p = dir.join(name);
        std::fs::write(&p, body)?;
        written.push(p);
    }
    Ok(written)
}

fn default_crossfade_bars() -> usize {
    4
}
fn default_segment_fade_sec() -> f64 {
    4.0
}
fn default_lufs() -> f64 {
    -14.0
}
fn default_true_peak() -> f64 {
    -1.5
}
fn default_bitrate() -> u32 {
    256
}
fn default_artist_gap() -> usize {
    2
}
fn default_max_stretch() -> f64 {
    6.0
}
fn default_perc_preset() -> String {
    "metronome".to_string()
}
fn default_metro_pattern() -> String {
    "auto".to_string()
}
fn default_perc_db() -> f32 {
    -16.0
}
fn default_true() -> bool {
    true
}

const EXAMPLE_CHILL_ZONE2: &str = r#"# Zone-2 Chill Running Mix (45 min @ 168 spm)
# Prioritizes relaxed / lower-HR tracks with a wood clave metronome across the run.
name = "Zone-2 Chill 45m (168 spm)"
output = "out/zone2-chill-45m-168spm.mp3"
mode = "continuous"
crossfade_bars = 4
lufs = -14.0
bitrate = 256
min_artist_gap = 2
max_stretch = 6.0
approved_only = false

[percussion]
preset = "clave"
pattern = "auto"
level_db = -16.0
adaptive_rms = true
downbeat_accent = true
alternating = true
continuous = true
duck_db = 1.0

[[segments]]
name = "Zone-2 Chill Cruise"
duration = "45m"
spm = 168.0
curve = "chill"
chill_min = 45.0
"#;

const EXAMPLE_STEADY_168: &str = r#"# Steady Aerobic Run (60 min @ 168 spm)
name = "Steady Aerobic 60m (168 spm)"
output = "out/steady-60m-168spm.mp3"
mode = "continuous"
crossfade_bars = 4
lufs = -14.0
bitrate = 256
min_artist_gap = 2
max_stretch = 6.0
approved_only = false

[percussion]
preset = "metronome"
pattern = "auto"
level_db = -16.5
adaptive_rms = true
downbeat_accent = true
alternating = true
continuous = true
duck_db = 0.8

[[segments]]
name = "Steady 168"
duration = "60m"
spm = 168.0
curve = "peak"
"#;

const EXAMPLE_PROGRESSION_55: &str = r#"# Segmented Progression Run (55 min: 10m @ 162 -> 35m @ 168 -> 10m @ 172 spm)
name = "Progression 55m (162 -> 168 -> 172 spm)"
output = "out/progression-55m.mp3"
mode = "continuous"
crossfade_bars = 4
segment_fade_sec = 4.0
lufs = -14.0
bitrate = 256
min_artist_gap = 2
max_stretch = 6.0
approved_only = false

[percussion]
preset = "metronome"
pattern = "auto"
level_db = -16.0
adaptive_rms = true
downbeat_accent = true
alternating = true
continuous = true
duck_db = 1.0

[[segments]]
name = "Warm-up"
duration = "10m"
spm = 162.0
curve = "chill"
perc = "clave"

[[segments]]
name = "Main Aerobic"
duration = "35m"
spm = 168.0
curve = "build"

[[segments]]
name = "Fast Finish"
duration = "10m"
spm = 172.0
curve = "hype"
"#;
