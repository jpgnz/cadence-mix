use std::f32::consts::PI;

use clap::ValueEnum;

use crate::audio::AudioBuffer;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum PercPreset {
    /// No percussion/metronome backing.
    None,
    /// Crisp tick/tock running metronome (works well on half-time chill tracks).
    #[value(alias = "click", alias = "metro")]
    Metronome,
    /// Soft wood clave ping for longer easy runs.
    #[value(alias = "bell")]
    Clave,
    /// Very short high-passed tick.
    Invisible,
    /// Soft muted woodblock / brushed rimshot.
    Wood,
    /// Crisp short closed hi-hat / warm shaker.
    Air,
    /// Soft muted kick / rhythmic floor for sparse chill tracks.
    Pulse,
}

impl PercPreset {
    pub fn name(self) -> &'static str {
        match self {
            PercPreset::None => "none",
            PercPreset::Metronome => "metronome",
            PercPreset::Clave => "clave",
            PercPreset::Invisible => "invisible",
            PercPreset::Wood => "wood",
            PercPreset::Air => "air",
            PercPreset::Pulse => "pulse",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "none" => Some(PercPreset::None),
            "metronome" | "click" | "metro" => Some(PercPreset::Metronome),
            "clave" | "bell" => Some(PercPreset::Clave),
            "invisible" => Some(PercPreset::Invisible),
            "wood" => Some(PercPreset::Wood),
            "air" => Some(PercPreset::Air),
            "pulse" => Some(PercPreset::Pulse),
            _ => None,
        }
    }

    pub fn all_audible() -> &'static [PercPreset] {
        &[
            PercPreset::Metronome,
            PercPreset::Clave,
            PercPreset::Invisible,
            PercPreset::Wood,
            PercPreset::Air,
            PercPreset::Pulse,
        ]
    }

    pub fn cycle_next(self) -> Self {
        match self {
            PercPreset::Metronome => PercPreset::Clave,
            PercPreset::Clave => PercPreset::Air,
            PercPreset::Air => PercPreset::Wood,
            PercPreset::Wood => PercPreset::Pulse,
            PercPreset::Pulse => PercPreset::Invisible,
            PercPreset::Invisible => PercPreset::None,
            PercPreset::None => PercPreset::Metronome,
        }
    }

    /// Dedicated metronome presets stay continuously audible through quiet chill intros/breakdowns by default.
    pub fn is_metronome_style(self) -> bool {
        matches!(self, PercPreset::Metronome | PercPreset::Clave)
    }
}

/// Controls how the metronome/percussion subdivides footsteps relative to musical beats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum MetroPattern {
    /// Automatically accent musical beats + softer off-beat tock on 2x half-time tracks; steady on 1x.
    Auto,
    /// Equal-strength metronome pulse on every footstep (pure running cadence lock across half-time chill music).
    Even,
    /// Explicitly alternate accented main tick + lighter tock (TICK-tock-tick-tock) on every track.
    Subdivided,
    /// Hit only on main musical beats (e.g., 84 hits/min on an 84 BPM half-time track).
    Musical,
}

impl MetroPattern {
    pub fn name(self) -> &'static str {
        match self {
            MetroPattern::Auto => "auto",
            MetroPattern::Even => "even",
            MetroPattern::Subdivided => "subdivided",
            MetroPattern::Musical => "musical",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PercOptions {
    pub preset: PercPreset,
    pub pattern: MetroPattern,
    /// Base level relative to music median RMS in dB (typically -14 to -20 dB).
    pub level_db: f32,
    /// Adapt percussion gain slightly (+3 dB in quiet breakdowns, -4 dB in loud drops).
    pub adaptive_rms: bool,
    /// Gentle accent on Bar 1 downbeats.
    pub downbeat_accent: bool,
    /// Subtle left/right foot alternation (tiny stereo pan & velocity micro-variation).
    pub alternating: bool,
    /// Keep metronome pulsing across quiet intros and breakdowns.
    pub continuous: bool,
    /// Optional light sidechain ducking in dB (0.0 = off, 0.5-1.5 dB recommended for dense pads).
    pub duck_db: f32,
}

impl Default for PercOptions {
    fn default() -> Self {
        Self {
            preset: PercPreset::Air,
            pattern: MetroPattern::Auto,
            level_db: -16.0,
            adaptive_rms: true,
            downbeat_accent: true,
            alternating: true,
            continuous: false,
            duck_db: 0.0,
        }
    }
}

/// Timeline metadata for each track inside a compiled mix, allowing per-track half-time awareness
/// while keeping a single unbroken master cadence clock.
#[derive(Debug, Clone, Copy)]
pub struct TimelineSegment {
    pub start_frame: usize,
    pub end_frame: usize,
    pub is_half_time: bool,
    pub steps_per_bar: usize,
}

#[derive(Debug, Clone, Copy)]
enum HitKind {
    Downbeat,
    MainBeat,
    OffBeatSubdivision,
}

/// Synthesize a sample-accurate stereo metronome / percussion stem aligned to the global master
/// cadence clock across the entire track or compiled mix.
pub fn render_percussion_stem(
    music: &AudioBuffer,
    origin_frame: f64,
    target_spm: f64,
    segments: &[TimelineSegment],
    opts: PercOptions,
) -> AudioBuffer {
    let total_frames = music.frames();
    let mut stem = AudioBuffer::new_stereo(total_frames);
    if opts.preset == PercPreset::None || total_frames == 0 {
        return stem;
    }

    let sr = music.sample_rate as f64;
    let step_samples = sr * 60.0 / target_spm;
    let half_win = (music.sample_rate as usize * 150) / 1000; // +/- 150 ms window

    // 1. Estimate median audible RMS of the music track for level calibration
    let median_rms = estimate_median_rms(music, half_win).max(0.03);
    let base_gain = median_rms * 10.0f32.powf(opts.level_db / 20.0);

    // Determine active musical bounds so `continuous` runs across the entire track body
    // (including quiet ambient intros/breakdowns) without ticking into trailing dead air.
    let (active_first, active_last) = music.active_frame_bounds(-55.0);
    let keep_continuous = opts.continuous || opts.preset.is_metronome_style();

    // 2. Find starting integer footstep index `n_start` such that frame >= 0
    let n_start = (-origin_frame / step_samples).ceil() as i64;
    let n_end = ((total_frames as f64 - origin_frame) / step_samples).floor() as i64;

    let mut smoothed_adapt = 1.0f32;
    let mut rng = XorShift64::new(0x5EED_CAFE_1680_0001);

    let hit_down = synthesize_hit(opts.preset, HitKind::Downbeat, music.sample_rate, &mut rng);
    let hit_main = synthesize_hit(opts.preset, HitKind::MainBeat, music.sample_rate, &mut rng);
    let hit_sub = synthesize_hit(
        opts.preset,
        HitKind::OffBeatSubdivision,
        music.sample_rate,
        &mut rng,
    );

    for n in n_start..=n_end {
        let frame_f = origin_frame + (n as f64) * step_samples;
        if frame_f < 0.0 {
            continue;
        }
        let start_frame = frame_f.round() as usize;
        if start_frame >= total_frames {
            break;
        }

        // Look up active track segment at `start_frame` for per-track half-time & bar length
        let seg = segment_at(segments, start_frame);
        let spb = seg.steps_per_bar.max(1) as i64;

        // If `Musical` pattern is requested on a half-time track, skip the `&` off-beat steps
        if opts.pattern == MetroPattern::Musical && seg.is_half_time && n.rem_euclid(2) == 1 {
            continue;
        }

        let local_rms = music.window_rms(start_frame, half_win);
        if keep_continuous {
            // Keep ticking continuously across the whole track body (even silent/quiet intros),
            // only stopping past the final active audio tail.
            if start_frame > active_last + (music.sample_rate as usize / 2) {
                continue;
            }
            if active_first > (music.sample_rate as usize) * 3
                && start_frame + (music.sample_rate as usize) < active_first
            {
                continue;
            }
        } else if local_rms < 0.0015 {
            continue;
        }

        let target_adapt = if opts.adaptive_rms {
            let ratio = (local_rms / median_rms).clamp(0.18, 2.5);
            // Quiet breakdowns/intros: gently lift (+2.5..+3 dB); loud drops: ease off (-3.5 dB)
            let db_adj = (-4.0 * ratio.log2()).clamp(-3.5, 2.8);
            10.0f32.powf(db_adj / 20.0)
        } else {
            1.0
        };
        smoothed_adapt = smoothed_adapt * 0.75 + target_adapt * 0.25;

        let bar_pos = n.rem_euclid(spb);
        let is_downbeat = opts.downbeat_accent && bar_pos == 0;
        let use_subdivision = match opts.pattern {
            MetroPattern::Auto => seg.is_half_time,
            MetroPattern::Subdivided => true,
            MetroPattern::Even | MetroPattern::Musical => false,
        };
        let is_offbeat = use_subdivision && n.rem_euclid(2) == 1;

        let (hit, kind_gain) = if is_downbeat {
            (&hit_down, 1.25f32)
        } else if is_offbeat {
            let sub_gain = if opts.preset.is_metronome_style() {
                0.76f32 // Clearly audible tock for left/right foot cadence on half-time chill tracks
            } else {
                0.60f32
            };
            (&hit_sub, sub_gain)
        } else {
            (&hit_main, 1.0f32)
        };

        // Subtle left/right foot alternation
        let (gain_l, gain_r) = if opts.alternating {
            let right_foot = n.rem_euclid(2) == 1;
            let micro = if right_foot { 0.95f32 } else { 1.0f32 };
            let pan = if right_foot { 0.06f32 } else { -0.06f32 };
            (micro * (1.0 - pan), micro * (1.0 + pan))
        } else {
            (1.0, 1.0)
        };

        let g = base_gain * smoothed_adapt * kind_gain * 2.2;
        let gl = g * gain_l;
        let gr = g * gain_r;

        let end_frame = (start_frame + hit.len()).min(total_frames);
        for (i, &s) in hit[..(end_frame - start_frame)].iter().enumerate() {
            let idx = (start_frame + i) * 2;
            stem.samples[idx] += s * gl;
            stem.samples[idx + 1] += s * gr;
        }
    }

    stem
}

/// Mix `stem` additively into `music` in-place, optionally applying light sidechain ducking
/// (`duck_db`, e.g. 0.5-1.5 dB) around percussion hits so soft metronomes cut cleanly through dense pads.
pub fn mix_in_place_with_ducking(music: &mut AudioBuffer, stem: &AudioBuffer, duck_db: f32) {
    let frames = music.frames().min(stem.frames());
    if duck_db <= 0.01 {
        let n = frames * 2;
        for i in 0..n {
            music.samples[i] += stem.samples[i];
        }
        return;
    }

    let sr = music.sample_rate as f32;
    let duck_lin = 10.0f32.powf(-duck_db.clamp(0.0, 6.0) / 20.0);
    let max_reduction = 1.0 - duck_lin;
    let atk_coeff = (-1.0 / (0.002 * sr)).exp(); // 2 ms fast attack
    let rel_coeff = (-1.0 / (0.040 * sr)).exp(); // 40 ms smooth release
    let stem_peak = stem.peak().max(1e-4);

    let mut env = 0.0f32;
    for f in 0..frames {
        let idx = f * 2;
        let sl = stem.samples[idx];
        let sr_s = stem.samples[idx + 1];
        let level = (sl.abs().max(sr_s.abs()) / stem_peak).min(1.0);
        if level > env {
            env = atk_coeff * env + (1.0 - atk_coeff) * level;
        } else {
            env = rel_coeff * env + (1.0 - rel_coeff) * level;
        }
        let music_gain = 1.0 - max_reduction * env;
        music.samples[idx] = music.samples[idx] * music_gain + sl;
        music.samples[idx + 1] = music.samples[idx + 1] * music_gain + sr_s;
    }
}

/// Mix `stem` additively into `music` in-place without ducking.
pub fn mix_in_place(music: &mut AudioBuffer, stem: &AudioBuffer) {
    mix_in_place_with_ducking(music, stem, 0.0);
}

fn segment_at(segments: &[TimelineSegment], frame: usize) -> TimelineSegment {
    for &seg in segments {
        if frame >= seg.start_frame && frame < seg.end_frame {
            return seg;
        }
    }
    segments.last().copied().unwrap_or(TimelineSegment {
        start_frame: 0,
        end_frame: usize::MAX,
        is_half_time: false,
        steps_per_bar: 4,
    })
}

fn estimate_median_rms(music: &AudioBuffer, half_win: usize) -> f32 {
    let total = music.frames();
    let step = (music.sample_rate as usize / 2).max(1);
    let mut vals = Vec::new();
    let mut f = 0;
    while f < total {
        let r = music.window_rms(f, half_win);
        if r > 0.006 {
            vals.push(r);
        }
        f += step;
    }
    if vals.is_empty() {
        return 0.15;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
}

fn synthesize_hit(
    preset: PercPreset,
    kind: HitKind,
    sample_rate: u32,
    rng: &mut XorShift64,
) -> Vec<f32> {
    let sr = sample_rate as f32;
    let mut buf = match preset {
        PercPreset::None => Vec::new(),
        PercPreset::Metronome => {
            // Crisp, warm quartz/wooden running metronome tick-tock:
            // distinct Bar-1 high tick, clean main-beat tick, softer deeper off-beat tock
            let len = (sr * 0.036) as usize;
            let mut out = vec![0.0f32; len];
            let (f0, f_harm, dec) = match kind {
                HitKind::Downbeat => (1320.0f32, 2640.0f32, 0.0065f32),
                HitKind::MainBeat => (960.0f32, 1920.0f32, 0.0058f32),
                HitKind::OffBeatSubdivision => (720.0f32, 1440.0f32, 0.0052f32),
            };
            let mut hp = OnePoleHp::new(300.0, sr);
            let mut click_hp = OnePoleHp::new(2600.0, sr);
            for (i, sample) in out.iter_mut().enumerate() {
                let t = i as f32 / sr;
                let atk = (t / 0.0005).min(1.0);
                let env = atk * (-t / dec).exp();
                let tone = (2.0 * PI * f0 * t).sin() + 0.28 * (2.0 * PI * f_harm * t).sin() * (-t / (dec * 0.5)).exp();
                let transient = click_hp.process(rng.next_f32()) * (-t / 0.0014).exp() * 0.25;
                *sample = hp.process(tone * env + transient);
            }
            out
        }
        PercPreset::Clave => {
            // Soft wood clave ping
            let len = (sr * 0.068) as usize;
            let mut out = vec![0.0f32; len];
            let (f1, f2, dec) = match kind {
                HitKind::Downbeat => (1180.0f32, 2950.0f32, 0.016f32),
                HitKind::MainBeat => (940.0f32, 2350.0f32, 0.014f32),
                HitKind::OffBeatSubdivision => (780.0f32, 1950.0f32, 0.011f32),
            };
            let mut hp = OnePoleHp::new(280.0, sr);
            for (i, sample) in out.iter_mut().enumerate() {
                let t = i as f32 / sr;
                let atk = (t / 0.0012).min(1.0);
                let body = (2.0 * PI * f1 * t).sin() * (-t / dec).exp()
                    + 0.22 * (2.0 * PI * f2 * t).sin() * (-t / (dec * 0.40)).exp();
                *sample = hp.process(body * atk);
            }
            out
        }
        PercPreset::Invisible => {
            let len = (sr * 0.028) as usize;
            let mut out = vec![0.0f32; len];
            let mut hp = OnePoleHp::new(3400.0, sr);
            let decay = match kind {
                HitKind::Downbeat => 0.0055,
                HitKind::MainBeat => 0.0045,
                HitKind::OffBeatSubdivision => 0.0038,
            };
            for (i, sample) in out.iter_mut().enumerate() {
                let t = i as f32 / sr;
                let atk = (t / 0.0010).min(1.0);
                let env = atk * (-t / decay).exp();
                *sample = hp.process(rng.next_f32()) * env;
            }
            out
        }
        PercPreset::Wood => {
            let len = (sr * 0.055) as usize;
            let mut out = vec![0.0f32; len];
            let (f1, f2, dec) = match kind {
                HitKind::Downbeat => (860.0f32, 1580.0f32, 0.014f32),
                HitKind::MainBeat => (740.0f32, 1360.0f32, 0.012f32),
                HitKind::OffBeatSubdivision => (660.0f32, 1210.0f32, 0.009f32),
            };
            let mut hp = OnePoleHp::new(220.0, sr);
            let mut click_hp = OnePoleHp::new(2200.0, sr);
            for (i, sample) in out.iter_mut().enumerate() {
                let t = i as f32 / sr;
                let atk = (t / 0.0008).min(1.0);
                let tone = (2.0 * PI * f1 * t).sin() * (-t / dec).exp()
                    + 0.42 * (2.0 * PI * f2 * t).sin() * (-t / (dec * 0.65)).exp();
                let click = click_hp.process(rng.next_f32()) * (-t / 0.0022).exp() * 0.35;
                *sample = hp.process((tone + click) * atk);
            }
            out
        }
        PercPreset::Air => {
            let len = (sr * 0.075) as usize;
            let mut out = vec![0.0f32; len];
            let (hp_hz, lp_hz, atk_s, dec_s) = match kind {
                HitKind::Downbeat => (5200.0, 10500.0, 0.0015, 0.018),
                HitKind::MainBeat => (4600.0, 9500.0, 0.0022, 0.014),
                HitKind::OffBeatSubdivision => (4000.0, 8200.0, 0.0030, 0.016),
            };
            let mut hp1 = OnePoleHp::new(hp_hz, sr);
            let mut hp2 = OnePoleHp::new(hp_hz, sr);
            let mut lp = OnePoleLp::new(lp_hz, sr);
            for (i, sample) in out.iter_mut().enumerate() {
                let t = i as f32 / sr;
                let atk = (t / atk_s).min(1.0);
                let env = atk * (-t / dec_s).exp();
                let n = lp.process(hp2.process(hp1.process(rng.next_f32())));
                *sample = n * env;
            }
            out
        }
        PercPreset::Pulse => {
            let len = (sr * 0.130) as usize;
            let mut out = vec![0.0f32; len];
            let (f_start, f_end, body_dec) = match kind {
                HitKind::Downbeat => (130.0f32, 52.0f32, 0.036f32),
                HitKind::MainBeat => (115.0f32, 48.0f32, 0.032f32),
                HitKind::OffBeatSubdivision => (105.0f32, 56.0f32, 0.022f32),
            };
            let mut phase = 0.0f32;
            let mut click_lp = OnePoleLp::new(900.0, sr);
            for (i, sample) in out.iter_mut().enumerate() {
                let t = i as f32 / sr;
                let freq = f_end + (f_start - f_end) * (-t / 0.016).exp();
                phase += 2.0 * PI * freq / sr;
                let atk = (t / 0.0020).min(1.0);
                let body = phase.sin() * (-t / body_dec).exp();
                let thump_click = click_lp.process(rng.next_f32()) * (-t / 0.003).exp() * 0.18;
                *sample = (body + thump_click) * atk;
            }
            out
        }
    };

    let peak = buf.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    if peak > 1e-6 {
        let inv = 1.0 / peak;
        for s in &mut buf {
            *s *= inv;
        }
    }
    buf
}

struct OnePoleHp {
    alpha: f32,
    prev_x: f32,
    prev_y: f32,
}

impl OnePoleHp {
    fn new(cutoff_hz: f32, sr: f32) -> Self {
        let rc = 1.0 / (2.0 * PI * cutoff_hz);
        let dt = 1.0 / sr;
        let alpha = rc / (rc + dt);
        Self {
            alpha,
            prev_x: 0.0,
            prev_y: 0.0,
        }
    }

    fn process(&mut self, x: f32) -> f32 {
        let y = self.alpha * (self.prev_y + x - self.prev_x);
        self.prev_x = x;
        self.prev_y = y;
        y
    }
}

struct OnePoleLp {
    alpha: f32,
    prev_y: f32,
}

impl OnePoleLp {
    fn new(cutoff_hz: f32, sr: f32) -> Self {
        let rc = 1.0 / (2.0 * PI * cutoff_hz);
        let dt = 1.0 / sr;
        let alpha = dt / (rc + dt);
        Self { alpha, prev_y: 0.0 }
    }

    fn process(&mut self, x: f32) -> f32 {
        let y = self.prev_y + self.alpha * (x - self.prev_y);
        self.prev_y = y;
        y
    }
}

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self) -> f32 {
        let v = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        v * 2.0 - 1.0
    }
}
