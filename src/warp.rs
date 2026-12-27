use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use tempfile::TempDir;

use crate::analyzer::Analyzer;
use crate::audio::AudioBuffer;
use crate::grid::{BeatGrid, CadenceFit, WarpRecommendation};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum WarpMode {
    /// Uniform for low-drift tracks, bar-anchored timemap for drifting/live tracks.
    Auto,
    /// Single constant Rubber Band R3 time ratio.
    Uniform,
    /// Bar-anchored dynamic Rubber Band R3 `--timemap`.
    Timemap,
}

#[derive(Debug, Clone)]
pub struct WarpedTrack {
    pub name: String,
    pub buffer: AudioBuffer,
    pub pre_grid: BeatGrid,
    pub fit: CadenceFit,
    /// Actual post-warp verified grid (from re-running Beat This! BEFORE percussion),
    /// or analytical projection when `--skip-recheck` is enabled.
    pub post_grid: BeatGrid,
    pub used_mode: &'static str,
    pub post_effective_spm: f64,
    pub bpm_error: f64,
}

/// Warp an analyzed track without loading `BeatThis` (used when `--skip-recheck` is passed).
pub fn warp_only(
    name: String,
    src_buf: &AudioBuffer,
    pre_grid: BeatGrid,
    fit: CadenceFit,
    mode: WarpMode,
) -> Result<WarpedTrack> {
    let (warped_buf, used_mode) = run_warp_stage(src_buf, &pre_grid, &fit, mode)?;
    let post_grid = project_grid(&pre_grid, &fit);
    let post_effective_spm = post_grid.source_bpm * fit.multiplier;
    let bpm_error = (post_effective_spm - fit.target_spm).abs();
    Ok(WarpedTrack {
        name,
        buffer: warped_buf,
        pre_grid,
        fit,
        post_grid,
        used_mode,
        post_effective_spm,
        bpm_error,
    })
}

/// Warp an analyzed track to `fit.target_spm` using Rubber Band R3 Finer engine,
/// and optionally re-verify its beat grid via Beat This! before any percussion is added.
pub fn warp_and_verify(
    name: String,
    src_buf: &AudioBuffer,
    pre_grid: BeatGrid,
    fit: CadenceFit,
    mode: WarpMode,
    skip_recheck: bool,
    analyzer: &mut Analyzer,
) -> Result<WarpedTrack> {
    if skip_recheck {
        return warp_only(name, src_buf, pre_grid, fit, mode);
    }
    let (warped_buf, used_mode) = run_warp_stage(src_buf, &pre_grid, &fit, mode)?;
    let (_analysis, post_grid) = analyzer.analyze_buffer(&warped_buf)?;
    let post_effective_spm = post_grid.source_bpm * fit.multiplier;
    let bpm_error = (post_effective_spm - fit.target_spm).abs();

    Ok(WarpedTrack {
        name,
        buffer: warped_buf,
        pre_grid,
        fit,
        post_grid,
        used_mode,
        post_effective_spm,
        bpm_error,
    })
}

fn run_warp_stage(
    src_buf: &AudioBuffer,
    pre_grid: &BeatGrid,
    fit: &CadenceFit,
    mode: WarpMode,
) -> Result<(AudioBuffer, &'static str)> {
    let chosen_timemap = match mode {
        WarpMode::Uniform => false,
        WarpMode::Timemap => true,
        WarpMode::Auto => fit.warp_rec == WarpRecommendation::Timemap,
    };

    // Short-circuit if essentially already at target tempo and uniform mode
    if !chosen_timemap && fit.stretch_pct.abs() < 0.04 {
        return Ok((src_buf.clone(), "bypass"));
    }

    let tmp = TempDir::new().context("Failed to create temp dir for Rubber Band")?;
    let in_wav = tmp.path().join("in.wav");
    let out_wav = tmp.path().join("out.wav");
    src_buf.write_wav_f32(&in_wav)?;

    let timemap_path = if chosen_timemap {
        let map_path = tmp.path().join("timemap.txt");
        if write_bar_timemap(&map_path, src_buf, pre_grid, fit)? {
            Some(map_path)
        } else {
            None
        }
    } else {
        None
    };

    let used = if timemap_path.is_some() {
        "r3-timemap"
    } else {
        "r3-uniform"
    };

    run_rubberband_r3(&in_wav, &out_wav, fit.time_ratio, timemap_path.as_deref())?;
    let buf = AudioBuffer::read_wav(&out_wav)?;
    Ok((buf, used))
}

fn run_rubberband_r3(
    in_wav: &Path,
    out_wav: &Path,
    time_ratio: f64,
    timemap: Option<&Path>,
) -> Result<()> {
    let mut cmd = Command::new("rubberband-r3");
    cmd.args([
        "-q",
        "-3",
        "--centre-focus",
        "-t",
        &format!("{time_ratio:.8}"),
    ]);
    if let Some(map) = timemap {
        cmd.arg("--timemap").arg(map);
    }
    cmd.arg(in_wav).arg(out_wav);

    let output = cmd
        .output()
        .context("Failed to execute rubberband-r3 CLI")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("rubberband-r3 failed: {}", stderr.trim());
    }
    Ok(())
}

/// Build a smoothed bar-anchored key-frame map (`src_frame dst_frame`) for live/drifting tracks.
/// Pins 2-bar anchors where raw beats cleanly track local tempo drift, keeping local stretch
/// ratios strictly bounded to prevent warbling.
fn write_bar_timemap(
    path: &Path,
    src_buf: &AudioBuffer,
    grid: &BeatGrid,
    fit: &CadenceFit,
) -> Result<bool> {
    let sr = src_buf.sample_rate as f64;
    let total_src = src_buf.frames() as u64;
    let total_dst = ((total_src as f64) * fit.time_ratio).round() as u64;
    let target_beat_period = 60.0 / fit.target_musical_bpm;
    let anchor_beats = (grid.beats_per_bar * 2) as i64; // 2-bar anchors avoid jitter warbling

    if grid.raw_beats.len() < 16 {
        return Ok(false);
    }

    // Collect observed raw beat times grouped near every 2-bar boundary
    let first_idx = grid.nearest_beat_index(grid.raw_beats[0]);
    let last_idx = grid.nearest_beat_index(*grid.raw_beats.last().unwrap());
    let mut anchors: Vec<(u64, u64)> = vec![(0, 0)];

    // Find first usable anchor beat
    let mut base_idx: Option<i64> = None;
    let mut base_dst_sec = 0.0;

    let mut idx = first_idx;
    while idx <= last_idx {
        let expected_t = grid.beat_origin_sec + (idx as f64) * grid.beat_period_sec;
        // Find closest raw beat within +/- 30% of beat period
        if let Some(&obs_t) = grid.raw_beats.iter().min_by(|&&a, &&b| {
            (a - expected_t)
                .abs()
                .total_cmp(&(b - expected_t).abs())
        }) && (obs_t - expected_t).abs() <= grid.beat_period_sec * 0.30
        {
            let src_f = (obs_t * sr).round().max(1.0) as u64;
            let dst_f = if let Some(b_idx) = base_idx {
                let d_sec = base_dst_sec + ((idx - b_idx) as f64) * target_beat_period;
                (d_sec * sr).round().max(1.0) as u64
            } else {
                base_idx = Some(idx);
                base_dst_sec = obs_t * fit.time_ratio;
                (base_dst_sec * sr).round().max(1.0) as u64
            };

            let (prev_s, prev_d) = *anchors.last().unwrap();
            if src_f > prev_s + (sr as u64 / 2)
                && dst_f > prev_d + (sr as u64 / 2)
                && src_f + (sr as u64 / 2) < total_src
                && dst_f + (sr as u64 / 2) < total_dst
            {
                let local_ratio = (dst_f - prev_d) as f64 / (src_f - prev_s) as f64;
                if (0.85..=1.18).contains(&local_ratio) {
                    anchors.push((src_f, dst_f));
                }
            }
        }
        idx += anchor_beats;
    }

    if anchors.len() < 4 {
        return Ok(false);
    }
    anchors.push((total_src, total_dst));

    let mut content = String::new();
    for (s, d) in anchors {
        writeln!(&mut content, "{s} {d}")?;
    }
    std::fs::write(path, content)?;
    Ok(true)
}

/// Analytical projection of a pre-warp grid under a uniform `time_ratio`.
fn project_grid(pre: &BeatGrid, fit: &CadenceFit) -> BeatGrid {
    let target_period = 60.0 / fit.target_musical_bpm;
    let beat_origin = (pre.beat_origin_sec * fit.time_ratio).rem_euclid(target_period);
    let bar_period = target_period * pre.beats_per_bar as f64;
    let downbeat_origin = (pre.downbeat_origin_sec * fit.time_ratio).rem_euclid(bar_period);
    BeatGrid {
        source_bpm: fit.target_musical_bpm,
        beat_period_sec: target_period,
        beat_origin_sec: beat_origin,
        downbeat_origin_sec: downbeat_origin,
        beats_per_bar: pre.beats_per_bar,
        downbeat_confidence: pre.downbeat_confidence,
        num_beats: pre.num_beats,
        num_downbeats: pre.num_downbeats,
        grid_coverage: pre.grid_coverage,
        median_residual_ms: pre.median_residual_ms,
        p95_residual_ms: pre.p95_residual_ms,
        drift_std_ms: pre.drift_std_ms,
        raw_beats: pre
            .raw_beats
            .iter()
            .map(|&t| t * fit.time_ratio)
            .collect(),
        raw_downbeats: pre
            .raw_downbeats
            .iter()
            .map(|&t| t * fit.time_ratio)
            .collect(),
    }
}
