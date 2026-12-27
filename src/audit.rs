use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use anyhow::{Context, Result, bail};
use crossterm::event::{self, Event, KeyCode, KeyModifiers};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use tempfile::TempDir;

use crate::audio::{AudioBuffer, SAMPLE_RATE};
use crate::db::{LibraryDb, ReviewStatus, TrackOverride, TrackRecord};
use crate::grid::BeatGrid;
use crate::percussion::{
    MetroPattern, PercOptions, PercPreset, TimelineSegment, mix_in_place, render_percussion_stem,
};

#[derive(Debug, Clone, Copy)]
pub struct AuditConfig {
    pub target_spm: f64,
    pub excerpt_sec: f64,
    pub default_perc: PercPreset,
    pub perc_db: f32,
    pub pattern: MetroPattern,
    pub warp_preview: bool,
}

#[derive(Debug, Clone, Copy)]
struct ExcerptSpec {
    label: &'static str,
    start_sec: f64,
}

/// Export 4 short click-mixed excerpts (intro, mid, breakdown/quiet, outro) for offline inspection.
pub fn render_audit_excerpts(
    rec: &TrackRecord,
    cfg: AuditConfig,
    out_dir: &Path,
) -> Result<Vec<PathBuf>> {
    std::fs::create_dir_all(out_dir)?;
    let full_buf = AudioBuffer::decode_file(Path::new(&rec.path))?;
    let eff_grid = rec.effective_grid();
    let fit = eff_grid.fit_cadence(cfg.target_spm, 6.0, rec.overrides.forced_mult);
    let specs = pick_excerpt_points(&full_buf, &eff_grid, cfg.excerpt_sec);

    let perc = rec
        .overrides
        .preferred_perc
        .as_deref()
        .and_then(PercPreset::from_name)
        .unwrap_or(cfg.default_perc);

    let opts = PercOptions {
        preset: perc,
        pattern: cfg.pattern,
        level_db: cfg.perc_db,
        adaptive_rms: true,
        downbeat_accent: true,
        alternating: true,
        continuous: true,
        duck_db: 0.0,
    };

    let mut written = Vec::new();
    for spec in &specs {
        let clip = build_excerpt_with_clicks(
            &full_buf,
            &eff_grid,
            fit.multiplier,
            fit.time_ratio,
            cfg.target_spm,
            spec.start_sec,
            cfg.excerpt_sec,
            cfg.warp_preview,
            opts,
        )?;
        let path = out_dir.join(format!(
            "{}-{}-{}.wav",
            rec.short_id(),
            spec.label,
            perc.name()
        ));
        clip.write_wav_f32(&path)?;
        written.push(path);
    }
    Ok(written)
}

/// Interactive 1-key terminal audition loop for one or more tracks.
///
/// Controls:
///   [1-4] jump to intro / mid / quiet / outro excerpt and play
///   [p] / [Space] replay current excerpt   [x] stop playback
///   [m] cycle multiplier (auto -> 0.5x -> 1x -> 2x)
///   [w] toggle original tempo vs warped to target spm
///   [<] / [>] nudge phase -5ms / +5ms      [b] shift downbeat +1 beat
///   [c] cycle metronome preset             [t] cycle pattern (auto/even/subdivided/musical)
///   [a] approve & save   [r] reject & save   [s] skip   [q] quit
pub fn run_interactive_audit(
    db: &LibraryDb,
    tracks: &[TrackRecord],
    cfg: AuditConfig,
) -> Result<()> {
    if tracks.is_empty() {
        println!("No tracks to audit.");
        return Ok(());
    }

    let player = detect_player().context(
        "No audio player found (checked pw-play, ffplay, paplay, aplay). Use --render-dir to export WAV excerpts instead.",
    )?;
    let tmp = TempDir::new()?;

    for (idx, rec) in tracks.iter().enumerate() {
        println!(
            "\n=== [{}/{}] {} ({}) ===",
            idx + 1,
            tracks.len(),
            rec.filename,
            rec.short_id()
        );
        let full_buf = AudioBuffer::decode_file(Path::new(&rec.path))?;
        let mut ov = rec.overrides.clone();
        let mut preset = ov
            .preferred_perc
            .as_deref()
            .and_then(PercPreset::from_name)
            .unwrap_or(cfg.default_perc);
        let mut pattern = cfg.pattern;
        let mut warp_on = cfg.warp_preview;
        let mut excerpt_idx = 1usize; // default to Mid (drop/groove)

        let base_grid = rec.grid.clone();
        let specs = pick_excerpt_points(&full_buf, &base_grid, cfg.excerpt_sec);
        let mut child: Option<Child> = None;

        // Helper to play current excerpt
        let play_current = |ov: &TrackOverride,
                                preset: PercPreset,
                                pattern: MetroPattern,
                                warp_on: bool,
                                excerpt_idx: usize,
                                child: &mut Option<Child>|
         -> Result<()> {
            stop_child(child);
            let mut tmp_rec = rec.clone();
            tmp_rec.overrides = ov.clone();
            let eff = tmp_rec.effective_grid();
            let fit = eff.fit_cadence(cfg.target_spm, 6.0, ov.forced_mult);
            let spec = specs[excerpt_idx.min(specs.len() - 1)];

            let opts = PercOptions {
                preset,
                pattern,
                level_db: cfg.perc_db,
                adaptive_rms: true,
                downbeat_accent: true,
                alternating: true,
                continuous: true,
                duck_db: 0.0,
            };
            let clip = build_excerpt_with_clicks(
                &full_buf,
                &eff,
                fit.multiplier,
                fit.time_ratio,
                cfg.target_spm,
                spec.start_sec,
                cfg.excerpt_sec,
                warp_on,
                opts,
            )?;
            let wav_path = tmp.path().join("audition.wav");
            clip.write_wav_f32(&wav_path)?;
            *child = Some(spawn_player(player, &wav_path)?);
            Ok(())
        };

        print_status_line(rec, &ov, cfg.target_spm, preset, pattern, warp_on, specs[excerpt_idx]);
        play_current(&ov, preset, pattern, warp_on, excerpt_idx, &mut child)?;

        let _raw_guard = RawModeGuard::enter()?;
        let mut quit_all = false;

        loop {
            if let Event::Key(key) = event::read()? {
                if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
                    quit_all = true;
                    break;
                }
                match key.code {
                    KeyCode::Char('1') => {
                        excerpt_idx = 0;
                        play_current(&ov, preset, pattern, warp_on, excerpt_idx, &mut child)?;
                    }
                    KeyCode::Char('2') => {
                        excerpt_idx = 1.min(specs.len() - 1);
                        play_current(&ov, preset, pattern, warp_on, excerpt_idx, &mut child)?;
                    }
                    KeyCode::Char('3') => {
                        excerpt_idx = 2.min(specs.len() - 1);
                        play_current(&ov, preset, pattern, warp_on, excerpt_idx, &mut child)?;
                    }
                    KeyCode::Char('4') => {
                        excerpt_idx = 3.min(specs.len() - 1);
                        play_current(&ov, preset, pattern, warp_on, excerpt_idx, &mut child)?;
                    }
                    KeyCode::Char('p') | KeyCode::Char(' ') => {
                        play_current(&ov, preset, pattern, warp_on, excerpt_idx, &mut child)?;
                    }
                    KeyCode::Char('x') => {
                        stop_child(&mut child);
                    }
                    KeyCode::Char('m') => {
                        ov.forced_mult = match ov.forced_mult {
                            None => Some(0.5),
                            Some(m) if (m - 0.5).abs() < 0.01 => Some(1.0),
                            Some(m) if (m - 1.0).abs() < 0.01 => Some(2.0),
                            _ => None,
                        };
                        play_current(&ov, preset, pattern, warp_on, excerpt_idx, &mut child)?;
                    }
                    KeyCode::Char('w') => {
                        warp_on = !warp_on;
                        play_current(&ov, preset, pattern, warp_on, excerpt_idx, &mut child)?;
                    }
                    KeyCode::Char('<') | KeyCode::Char(',') => {
                        ov.phase_nudge_ms -= 5.0;
                        play_current(&ov, preset, pattern, warp_on, excerpt_idx, &mut child)?;
                    }
                    KeyCode::Char('>') | KeyCode::Char('.') => {
                        ov.phase_nudge_ms += 5.0;
                        play_current(&ov, preset, pattern, warp_on, excerpt_idx, &mut child)?;
                    }
                    KeyCode::Char('b') => {
                        ov.downbeat_shift_beats =
                            (ov.downbeat_shift_beats + 1).rem_euclid(base_grid.beats_per_bar as i64);
                        play_current(&ov, preset, pattern, warp_on, excerpt_idx, &mut child)?;
                    }
                    KeyCode::Char('c') => {
                        preset = preset.cycle_next();
                        ov.preferred_perc = Some(preset.name().to_string());
                        play_current(&ov, preset, pattern, warp_on, excerpt_idx, &mut child)?;
                    }
                    KeyCode::Char('t') => {
                        pattern = match pattern {
                            MetroPattern::Auto => MetroPattern::Even,
                            MetroPattern::Even => MetroPattern::Subdivided,
                            MetroPattern::Subdivided => MetroPattern::Musical,
                            MetroPattern::Musical => MetroPattern::Auto,
                        };
                        play_current(&ov, preset, pattern, warp_on, excerpt_idx, &mut child)?;
                    }
                    KeyCode::Char('a') => {
                        stop_child(&mut child);
                        ov.review_status = ReviewStatus::Approved;
                        ov.preferred_perc = Some(preset.name().to_string());
                        db.set_override(&rec.content_hash, &ov)?;
                        print!("\r\nSaved: APPROVED ({})\r\n", rec.filename);
                        break;
                    }
                    KeyCode::Char('r') => {
                        stop_child(&mut child);
                        ov.review_status = ReviewStatus::Rejected;
                        db.set_override(&rec.content_hash, &ov)?;
                        print!("\r\nSaved: REJECTED ({})\r\n", rec.filename);
                        break;
                    }
                    KeyCode::Char('s') => {
                        stop_child(&mut child);
                        print!("\r\nSkipped ({})\r\n", rec.filename);
                        break;
                    }
                    KeyCode::Char('q') | KeyCode::Esc => {
                        stop_child(&mut child);
                        quit_all = true;
                        break;
                    }
                    _ => continue,
                }
                print_status_line(rec, &ov, cfg.target_spm, preset, pattern, warp_on, specs[excerpt_idx]);
            }
        }
        drop(_raw_guard);
        stop_child(&mut child);
        if quit_all {
            println!("\nAudit ended.");
            break;
        }
    }

    Ok(())
}

fn print_status_line(
    rec: &TrackRecord,
    ov: &TrackOverride,
    target_spm: f64,
    preset: PercPreset,
    pattern: MetroPattern,
    warp_on: bool,
    spec: ExcerptSpec,
) {
    let mut tmp = rec.clone();
    tmp.overrides = ov.clone();
    let eff = tmp.effective_grid();
    let fit = eff.fit_cadence(target_spm, 6.0, ov.forced_mult);
    let mult_str = if ov.forced_mult.is_some() {
        format!("*{:.1}x", fit.multiplier)
    } else {
        format!("{:.1}x", fit.multiplier)
    };
    print!(
        "\r\n  BPM:{:.2} ({} -> {:.1} spm, {:+.2}%) | mode:{} | sec:{}@{:.0}s | perc:{}({}) | nudge:{:+.0}ms db:+{} | [1-4/p/x/m/w/</>/b/c/t | a=approve r=reject s=skip q=quit] ",
        eff.source_bpm,
        mult_str,
        fit.effective_spm,
        fit.stretch_pct,
        if warp_on { "WARPED" } else { "ORIG" },
        spec.label,
        spec.start_sec,
        preset.name(),
        pattern.name(),
        ov.phase_nudge_ms,
        ov.downbeat_shift_beats
    );
    let _ = io::stdout().flush();
}

/// Pick 4 representative excerpt start points: intro, mid, quietest/breakdown, outro.
fn pick_excerpt_points(buf: &AudioBuffer, grid: &BeatGrid, excerpt_sec: f64) -> Vec<ExcerptSpec> {
    let dur = buf.duration_sec();
    let max_start = (dur - excerpt_sec).max(0.0);
    let (act_s, act_e) = buf.active_frame_bounds(-42.0);
    let act_start_sec = act_s as f64 / buf.sample_rate as f64;
    let act_end_sec = act_e as f64 / buf.sample_rate as f64;

    let intro = grid
        .first_downbeat_at_or_after(act_start_sec + 2.0)
        .min(max_start);
    let mid = grid
        .first_downbeat_at_or_after((dur * 0.35).min(max_start))
        .min(max_start);

    // Find quietest non-silent window in the middle 20%..80% (usually a breakdown)
    let mut best_quiet_sec = (dur * 0.58).min(max_start);
    let mut best_rms = f32::MAX;
    let half_win = buf.sample_rate as usize * 2;
    let mut probe = (dur * 0.22).max(intro + 8.0);
    let probe_end = (dur * 0.78).min(max_start);
    while probe < probe_end {
        let frame = (probe * buf.sample_rate as f64) as usize;
        let r = buf.window_rms(frame, half_win);
        if r > 0.008 && r < best_rms {
            best_rms = r;
            best_quiet_sec = probe;
        }
        probe += 4.0;
    }
    let breakdown = grid
        .first_downbeat_at_or_after(best_quiet_sec)
        .min(max_start);
    let outro = grid
        .last_downbeat_at_or_before((act_end_sec - excerpt_sec - 2.0).max(0.0))
        .min(max_start);

    vec![
        ExcerptSpec {
            label: "intro",
            start_sec: intro,
        },
        ExcerptSpec {
            label: "mid",
            start_sec: mid,
        },
        ExcerptSpec {
            label: "breakdown",
            start_sec: breakdown,
        },
        ExcerptSpec {
            label: "outro",
            start_sec: outro,
        },
    ]
}

#[allow(clippy::too_many_arguments)]
fn build_excerpt_with_clicks(
    full_buf: &AudioBuffer,
    grid: &BeatGrid,
    multiplier: f64,
    time_ratio: f64,
    target_spm: f64,
    start_sec: f64,
    excerpt_sec: f64,
    warp: bool,
    opts: PercOptions,
) -> Result<AudioBuffer> {
    let sr = full_buf.sample_rate as f64;
    let start_frame = ((start_sec * sr).round() as usize).min(full_buf.frames().saturating_sub(1));
    let len_frames = ((excerpt_sec * sr).round() as usize)
        .min(full_buf.frames().saturating_sub(start_frame))
        .max(1);

    let slice_samples = full_buf.samples[start_frame * 2..(start_frame + len_frames) * 2].to_vec();
    let mut clip = AudioBuffer {
        sample_rate: SAMPLE_RATE,
        channels: 2,
        samples: slice_samples,
    };

    // Distance from slice start to the next downbeat in source seconds
    let next_db_src = grid.first_downbeat_at_or_after(start_sec);
    let offset_src_sec = next_db_src - start_sec;

    let (click_spm, origin_frame) = if warp && (time_ratio - 1.0).abs() > 0.0004 {
        let tmp = TempDir::new()?;
        let in_wav = tmp.path().join("slice_in.wav");
        let out_wav = tmp.path().join("slice_out.wav");
        clip.write_wav_f32(&in_wav)?;
        let out = Command::new("rubberband-r3")
            .args([
                "-q",
                "-3",
                "--centre-focus",
                "-t",
                &format!("{time_ratio:.8}"),
            ])
            .arg(&in_wav)
            .arg(&out_wav)
            .output()
            .context("Failed to run rubberband-r3 on audit excerpt")?;
        if !out.status.success() {
            bail!(
                "rubberband-r3 failed on excerpt: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
        clip = AudioBuffer::read_wav(&out_wav)?;
        (target_spm, offset_src_sec * time_ratio * sr)
    } else {
        (grid.source_bpm * multiplier, offset_src_sec * sr)
    };

    let seg = TimelineSegment {
        start_frame: 0,
        end_frame: clip.frames(),
        is_half_time: (multiplier - 2.0).abs() < 0.01,
        steps_per_bar: (grid.beats_per_bar as f64 * multiplier).round().max(1.0) as usize,
    };

    let stem = render_percussion_stem(&clip, origin_frame, click_spm, &[seg], opts);
    mix_in_place(&mut clip, &stem);

    // Gentle peak safety
    let peak = clip.peak();
    if peak > 0.98 {
        let s = 0.98 / peak;
        for v in &mut clip.samples {
            *v *= s;
        }
    }
    Ok(clip)
}

#[derive(Clone, Copy)]
enum PlayerKind {
    PwPlay,
    Ffplay,
    Paplay,
    Aplay,
}

fn detect_player() -> Option<PlayerKind> {
    let candidates = [
        ("pw-play", PlayerKind::PwPlay),
        ("ffplay", PlayerKind::Ffplay),
        ("paplay", PlayerKind::Paplay),
        ("aplay", PlayerKind::Aplay),
    ];
    for (bin, kind) in candidates {
        if find_in_path(bin) {
            return Some(kind);
        }
    }
    None
}

fn find_in_path(bin: &str) -> bool {
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(bin);
        if candidate.is_file() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if let Ok(meta) = candidate.metadata()
                    && meta.permissions().mode() & 0o111 == 0
                {
                    continue;
                }
            }
            return true;
        }
    }
    false
}

fn spawn_player(kind: PlayerKind, wav_path: &Path) -> Result<Child> {
    let mut cmd = match kind {
        PlayerKind::PwPlay => {
            let mut c = Command::new("pw-play");
            c.arg(wav_path);
            c
        }
        PlayerKind::Ffplay => {
            let mut c = Command::new("ffplay");
            c.args(["-nodisp", "-autoexit", "-loglevel", "quiet"])
                .arg(wav_path);
            c
        }
        PlayerKind::Paplay => {
            let mut c = Command::new("paplay");
            c.arg(wav_path);
            c
        }
        PlayerKind::Aplay => {
            let mut c = Command::new("aplay");
            c.arg("-q").arg(wav_path);
            c
        }
    };
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("Failed to spawn audio player")
}

fn stop_child(child: &mut Option<Child>) {
    if let Some(mut c) = child.take() {
        let _ = c.kill();
        let _ = c.wait();
    }
}

struct RawModeGuard;

impl RawModeGuard {
    fn enter() -> Result<Self> {
        enable_raw_mode()?;
        Ok(Self)
    }
}

impl Drop for RawModeGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
    }
}
