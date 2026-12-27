use std::f32::consts::FRAC_PI_2;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use tempfile::TempDir;

use crate::audio::{AudioBuffer, SAMPLE_RATE};
use crate::percussion::{
    PercOptions, TimelineSegment, mix_in_place_with_ducking, render_percussion_stem,
};
use crate::warp::WarpedTrack;

#[derive(Debug, Clone)]
pub struct MixConfig {
    pub target_spm: f64,
    pub crossfade_bars: usize,
    pub perc: PercOptions,
    pub target_lufs: f64,
    pub true_peak_db: f64,
    pub bitrate_kbps: u32,
    pub excerpt_sec: Option<f64>,
    pub title: String,
    pub segment_name: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct TrackExportMeta {
    pub artist: Option<String>,
    pub title: Option<String>,
    pub album: Option<String>,
    pub genre: Option<String>,
}

#[derive(Debug, Clone)]
pub struct TrackPlacement {
    pub segment: String,
    pub name: String,
    pub mix_start_sec: f64,
    pub mix_end_sec: f64,
    pub source_bpm: f64,
    pub multiplier: f64,
    pub stretch_pct: f64,
    pub post_effective_spm: f64,
    pub post_med_ms: f64,
    pub warp_mode: &'static str,
}

#[derive(Debug, Clone)]
pub struct CompiledMix {
    pub dry_music: AudioBuffer,
    pub perc_stem: AudioBuffer,
    pub final_mix: AudioBuffer,
    pub placements: Vec<TrackPlacement>,
}

#[derive(Debug, Clone)]
pub struct MasteringStats {
    pub input_i: String,
    pub input_tp: String,
    pub output_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct ExportedTrackInfo {
    pub path: PathBuf,
    pub duration_sec: f64,
    pub bytes: u64,
    pub target_spm: f64,
}

#[derive(Debug, Clone)]
pub struct PlaylistExport {
    pub out_dir: PathBuf,
    pub m3u_path: PathBuf,
    pub tracks: Vec<ExportedTrackInfo>,
}

/// Compile one or more warped tracks into a single continuous beat-aligned stereo buffer
/// with bar-aligned equal-power crossfades and an unbroken sample-accurate percussion stem.
pub fn compile_continuous_mix(tracks: &[WarpedTrack], cfg: &MixConfig) -> Result<CompiledMix> {
    if tracks.is_empty() {
        bail!("Cannot compile an empty track list");
    }

    let sr = SAMPLE_RATE as f64;
    let step_sec = 60.0 / cfg.target_spm;
    let any_half_time = tracks.iter().any(|t| (t.fit.multiplier - 2.0).abs() < 0.01);
    let steps_per_bar: usize = if any_half_time { 8 } else { 4 };
    let master_bar_sec = steps_per_bar as f64 * step_sec;

    struct SlicePlan<'a> {
        track: &'a WarpedTrack,
        src_start: usize,
        src_end: usize,
        entry_db_frame: f64,
        exit_db_frame: f64,
        fade_out_frames: usize,
    }

    let mut plans: Vec<SlicePlan<'_>> = Vec::with_capacity(tracks.len());

    for (idx, tr) in tracks.iter().enumerate() {
        let total = tr.buffer.frames();
        let (act_start, act_end) = tr.buffer.active_frame_bounds(-42.0);
        let bar_sec = tr.post_grid.beat_period_sec * tr.post_grid.beats_per_bar as f64;
        let fade_bars = if tracks.len() > 1 {
            cfg.crossfade_bars
        } else {
            0
        };
        let fade_sec = fade_bars as f64 * bar_sec;

        let (src_start_sec, entry_db_sec, exit_db_sec, src_end_sec) =
            if let Some(ex_sec) = cfg.excerpt_sec {
                let dur = tr.buffer.duration_sec();
                let desired_start = (dur * 0.25).min((dur - ex_sec - fade_sec - 2.0).max(0.0));
                let entry_db = tr.post_grid.first_downbeat_at_or_after(desired_start);
                let bars_in_excerpt = (ex_sec / bar_sec).round().max((fade_bars + 2) as f64);
                let exit_db = (entry_db + bars_in_excerpt * bar_sec).min(
                    tr.post_grid
                        .last_downbeat_at_or_before((dur - fade_sec - 0.5).max(entry_db)),
                );
                let s_start = if idx == 0 {
                    (entry_db - 0.05).max(0.0)
                } else {
                    entry_db
                };
                let s_end = (exit_db + fade_sec).min(dur);
                (s_start, entry_db, exit_db, s_end)
            } else {
                let act_start_sec = act_start as f64 / sr;
                let act_end_sec = act_end as f64 / sr;
                let first_db = tr.post_grid.first_downbeat_at_or_after(act_start_sec);
                let last_db_for_fade = tr
                    .post_grid
                    .last_downbeat_at_or_before((act_end_sec - fade_sec).max(first_db));

                let s_start = if idx == 0 {
                    (act_start_sec - 0.10).max(0.0)
                } else {
                    first_db
                };
                let s_end = if idx + 1 < tracks.len() {
                    (last_db_for_fade + fade_sec).min(tr.buffer.duration_sec())
                } else {
                    (act_end_sec + 0.25).min(tr.buffer.duration_sec())
                };
                (s_start, first_db, last_db_for_fade, s_end)
            };

        let src_start = ((src_start_sec * sr).round() as usize).min(total);
        let src_end = ((src_end_sec * sr).round() as usize).clamp(src_start + 1, total);
        let entry_db_frame = entry_db_sec * sr;
        let exit_db_frame = exit_db_sec * sr;
        let max_fade_frames = (src_end.saturating_sub(src_start)) / 3;
        let fade_out_frames = if idx + 1 < tracks.len() {
            ((fade_sec * sr).round() as usize).min(max_fade_frames)
        } else {
            0
        };

        plans.push(SlicePlan {
            track: tr,
            src_start,
            src_end,
            entry_db_frame,
            exit_db_frame,
            fade_out_frames,
        });
    }

    let master_downbeat_frame = plans[0].entry_db_frame - plans[0].src_start as f64;
    let master_bar_frames = master_bar_sec * sr;

    let mut slice_mix_starts: Vec<usize> = Vec::with_capacity(plans.len());
    let mut slice_fade_ins: Vec<usize> = vec![0; plans.len()];
    let mut total_mix_frames = 0usize;

    for i in 0..plans.len() {
        let mix_start = if i == 0 {
            0usize
        } else {
            let prev_start = slice_mix_starts[i - 1] as f64;
            let prev_exit_mix_frame =
                prev_start + (plans[i - 1].exit_db_frame - plans[i - 1].src_start as f64);
            let bar_num =
                ((prev_exit_mix_frame - master_downbeat_frame) / master_bar_frames).round();
            let snapped_db_frame = master_downbeat_frame + bar_num * master_bar_frames;
            let curr_entry_offset = plans[i].entry_db_frame - plans[i].src_start as f64;
            let start = (snapped_db_frame - curr_entry_offset).round().max(0.0) as usize;

            let prev_end =
                slice_mix_starts[i - 1] + (plans[i - 1].src_end - plans[i - 1].src_start);
            let overlap = prev_end
                .saturating_sub(start)
                .min(plans[i - 1].fade_out_frames);
            slice_fade_ins[i] = overlap;
            start
        };
        let slice_len = plans[i].src_end - plans[i].src_start;
        total_mix_frames = total_mix_frames.max(mix_start + slice_len);
        slice_mix_starts.push(mix_start);
    }

    let seg_label = cfg
        .segment_name
        .clone()
        .unwrap_or_else(|| format!("{:.0}spm", cfg.target_spm));

    let mut dry_music = AudioBuffer::new_stereo(total_mix_frames);
    let mut placements = Vec::with_capacity(plans.len());

    for (i, plan) in plans.iter().enumerate() {
        let mix_start = slice_mix_starts[i];
        let slice_len = plan.src_end - plan.src_start;
        let fade_in = slice_fade_ins[i];
        let fade_out = if i + 1 < plans.len() {
            slice_fade_ins[i + 1]
        } else {
            0
        };
        let fade_out_start = if i + 1 < plans.len() {
            slice_mix_starts[i + 1].saturating_sub(mix_start)
        } else {
            slice_len
        };

        let edge_fade = (SAMPLE_RATE as usize * 20) / 1000;

        for local_f in 0..slice_len {
            let mut gain = 1.0f32;
            if fade_in > 0 && local_f < fade_in {
                let u = local_f as f32 / fade_in as f32;
                gain *= (u * FRAC_PI_2).sin();
            } else if i == 0 && local_f < edge_fade {
                gain *= local_f as f32 / edge_fade as f32;
            }

            if fade_out > 0 && local_f >= fade_out_start {
                let pos = local_f - fade_out_start;
                if pos < fade_out {
                    let u = pos as f32 / fade_out as f32;
                    gain *= (u * FRAC_PI_2).cos();
                } else {
                    gain = 0.0;
                }
            } else if i + 1 == plans.len() && local_f + edge_fade >= slice_len {
                let rem = slice_len - local_f;
                gain *= rem as f32 / edge_fade as f32;
            }

            if gain <= 0.0 {
                continue;
            }

            let src_idx = (plan.src_start + local_f) * 2;
            let dst_idx = (mix_start + local_f) * 2;
            dry_music.samples[dst_idx] += plan.track.buffer.samples[src_idx] * gain;
            dry_music.samples[dst_idx + 1] += plan.track.buffer.samples[src_idx + 1] * gain;
        }

        placements.push(TrackPlacement {
            segment: seg_label.clone(),
            name: plan.track.name.clone(),
            mix_start_sec: mix_start as f64 / sr,
            mix_end_sec: (mix_start + slice_len) as f64 / sr,
            source_bpm: plan.track.pre_grid.source_bpm,
            multiplier: plan.track.fit.multiplier,
            stretch_pct: plan.track.fit.stretch_pct,
            post_effective_spm: plan.track.post_effective_spm,
            post_med_ms: plan.track.post_grid.median_residual_ms,
            warp_mode: plan.track.used_mode,
        });
    }

    let mut segments: Vec<TimelineSegment> = Vec::with_capacity(plans.len());
    for (i, plan) in plans.iter().enumerate() {
        let seg_start = slice_mix_starts[i];
        let seg_end = if i + 1 < plans.len() {
            slice_mix_starts[i + 1] + slice_fade_ins[i + 1] / 2
        } else {
            total_mix_frames
        };
        let is_half_time = (plan.track.fit.multiplier - 2.0).abs() < 0.01;
        let spb = (plan.track.post_grid.beats_per_bar as f64 * plan.track.fit.multiplier)
            .round()
            .max(1.0) as usize;
        segments.push(TimelineSegment {
            start_frame: seg_start,
            end_frame: seg_end.max(seg_start + 1),
            is_half_time,
            steps_per_bar: spb,
        });
    }

    let perc_stem = render_percussion_stem(
        &dry_music,
        master_downbeat_frame,
        cfg.target_spm,
        &segments,
        cfg.perc,
    );

    let mut final_mix = dry_music.clone();
    mix_in_place_with_ducking(&mut final_mix, &perc_stem, cfg.perc.duck_db);

    let peak = final_mix.peak();
    if peak > 0.98 {
        let scale = 0.98 / peak;
        for s in &mut final_mix.samples {
            *s *= scale;
        }
    }

    Ok(CompiledMix {
        dry_music,
        perc_stem,
        final_mix,
        placements,
    })
}

/// Stitch multiple compiled workout segments (e.g., Warm-up @ 162 spm -> Main @ 168 spm -> Finish @ 172 spm)
/// using smooth equal-power crossfades between segments.
pub fn stitch_segments(segments: &[CompiledMix], transition_fade_sec: f64) -> Result<CompiledMix> {
    if segments.is_empty() {
        bail!("Cannot stitch empty segment list");
    }
    if segments.len() == 1 {
        return Ok(segments[0].clone());
    }

    let sr = SAMPLE_RATE as f64;
    let desired_fade = ((transition_fade_sec.max(0.0)) * sr).round() as usize;

    let mut seg_starts = Vec::with_capacity(segments.len());
    let mut seg_fade_ins = vec![0usize; segments.len()];
    let mut total_frames = 0usize;

    for (i, seg) in segments.iter().enumerate() {
        let len = seg.final_mix.frames();
        if i == 0 {
            seg_starts.push(0);
            total_frames = len;
        } else {
            let prev_len = segments[i - 1].final_mix.frames();
            let fade = desired_fade.min(prev_len / 4).min(len / 4);
            let start = total_frames.saturating_sub(fade);
            seg_starts.push(start);
            seg_fade_ins[i] = fade;
            total_frames = total_frames.max(start + len);
        }
    }

    let mut final_mix = AudioBuffer::new_stereo(total_frames);
    let mut dry_music = AudioBuffer::new_stereo(total_frames);
    let mut perc_stem = AudioBuffer::new_stereo(total_frames);
    let mut placements = Vec::new();

    for (i, seg) in segments.iter().enumerate() {
        let start = seg_starts[i];
        let len = seg.final_mix.frames();
        let fade_in = seg_fade_ins[i];
        let fade_out = if i + 1 < segments.len() {
            seg_fade_ins[i + 1]
        } else {
            0
        };
        let fade_out_start = len.saturating_sub(fade_out);

        for f in 0..len {
            let mut g = 1.0f32;
            if fade_in > 0 && f < fade_in {
                g *= ((f as f32 / fade_in as f32) * FRAC_PI_2).sin();
            }
            if fade_out > 0 && f >= fade_out_start {
                let pos = f - fade_out_start;
                g *= ((pos as f32 / fade_out as f32) * FRAC_PI_2).cos();
            }
            let src = f * 2;
            let dst = (start + f) * 2;
            final_mix.samples[dst] += seg.final_mix.samples[src] * g;
            final_mix.samples[dst + 1] += seg.final_mix.samples[src + 1] * g;
            dry_music.samples[dst] += seg.dry_music.samples[src] * g;
            dry_music.samples[dst + 1] += seg.dry_music.samples[src + 1] * g;
            perc_stem.samples[dst] += seg.perc_stem.samples[src] * g;
            perc_stem.samples[dst + 1] += seg.perc_stem.samples[src + 1] * g;
        }

        let offset_sec = start as f64 / sr;
        for p in &seg.placements {
            let mut shifted = p.clone();
            shifted.mix_start_sec += offset_sec;
            shifted.mix_end_sec += offset_sec;
            placements.push(shifted);
        }
    }

    let peak = final_mix.peak();
    if peak > 0.98 {
        let s = 0.98 / peak;
        for v in &mut final_mix.samples {
            *v *= s;
        }
    }

    Ok(CompiledMix {
        dry_music,
        perc_stem,
        final_mix,
        placements,
    })
}

/// Export individual tempo-locked, percussion-layered, loudness-normalized MP3s + `#EXTM3U` playlist.
pub fn export_individual_tracks(
    items: &[(&WarpedTrack, TrackExportMeta, MixConfig)],
    out_dir: &Path,
    playlist_name: &str,
) -> Result<PlaylistExport> {
    std::fs::create_dir_all(out_dir)?;
    let mut exported = Vec::with_capacity(items.len());
    let mut m3u = String::from("#EXTM3U\n");
    writeln!(&mut m3u, "#PLAYLIST:{playlist_name}")?;

    for (idx, (wt, meta, cfg)) in items.iter().enumerate() {
        let mut single_cfg = cfg.clone();
        single_cfg.crossfade_bars = 0;
        let compiled = compile_continuous_mix(std::slice::from_ref(wt), &single_cfg)?;

        let num = idx + 1;
        let slug = sanitize_filename(&wt.name);
        let spm_int = cfg.target_spm.round() as u32;
        let file_name = format!("{num:02} - {slug} [{spm_int}spm].mp3");
        let file_path = out_dir.join(&file_name);

        let stats = master_to_mp3_with_tags(
            &compiled.final_mix,
            &file_path,
            &single_cfg,
            meta,
            Some((num, items.len())),
        )?;

        let dur_sec = compiled.final_mix.duration_sec();
        writeln!(&mut m3u, "#EXTINF:{},{}", dur_sec.round() as u64, wt.name)?;
        writeln!(&mut m3u, "{file_name}")?;

        exported.push(ExportedTrackInfo {
            path: file_path,
            duration_sec: dur_sec,
            bytes: stats.output_bytes,
            target_spm: cfg.target_spm,
        });
    }

    let m3u_slug = sanitize_filename(playlist_name);
    let m3u_path = out_dir.join(format!("{m3u_slug}.m3u"));
    std::fs::write(&m3u_path, m3u)?;

    Ok(PlaylistExport {
        out_dir: out_dir.to_path_buf(),
        m3u_path,
        tracks: exported,
    })
}

#[derive(Debug, Deserialize)]
struct LoudnormMeasure {
    input_i: String,
    input_tp: String,
    input_lra: String,
    input_thresh: String,
    target_offset: String,
}

/// Master `audio` via 2-pass EBU R128 `loudnorm` and encode stereo 44.1 kHz CBR MP3 with ID3v2.3 tags.
pub fn master_to_mp3(audio: &AudioBuffer, out_mp3: &Path, cfg: &MixConfig) -> Result<MasteringStats> {
    master_to_mp3_with_tags(audio, out_mp3, cfg, &TrackExportMeta::default(), None)
}

pub fn master_to_mp3_with_tags(
    audio: &AudioBuffer,
    out_mp3: &Path,
    cfg: &MixConfig,
    meta: &TrackExportMeta,
    track_num: Option<(usize, usize)>,
) -> Result<MasteringStats> {
    if let Some(parent) = out_mp3.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let tmp = TempDir::new().context("Failed to create temp dir for mastering")?;
    let wav_path = tmp.path().join("master_in.wav");
    audio.write_wav_f32(&wav_path)?;

    let filter_p1 = format!(
        "loudnorm=I={:.1}:TP={:.1}:LRA=11:print_format=json",
        cfg.target_lufs, cfg.true_peak_db
    );
    let out1 = Command::new("ffmpeg")
        .args(["-v", "info", "-nostdin", "-i"])
        .arg(&wav_path)
        .args(["-af", &filter_p1, "-f", "null", "-"])
        .output()
        .context("Failed to run ffmpeg loudnorm pass 1")?;

    if !out1.status.success() {
        let stderr = String::from_utf8_lossy(&out1.stderr);
        bail!("ffmpeg loudnorm pass 1 failed: {}", stderr.trim());
    }

    let stderr1 = String::from_utf8_lossy(&out1.stderr);
    let measured = parse_loudnorm_json(&stderr1)
        .context("Failed to parse JSON metrics from ffmpeg loudnorm pass 1")?;

    let filter_p2 = format!(
        "loudnorm=I={:.1}:TP={:.1}:LRA=11:measured_I={}:measured_TP={}:measured_LRA={}:measured_thresh={}:offset={}:linear=true",
        cfg.target_lufs,
        cfg.true_peak_db,
        measured.input_i,
        measured.input_tp,
        measured.input_lra,
        measured.input_thresh,
        measured.target_offset
    );

    let tbpm = format!("{}", cfg.target_spm.round() as u32);
    let bitrate = format!("{}k", cfg.bitrate_kbps);
    let title = meta.title.as_deref().unwrap_or(&cfg.title);
    let artist = meta.artist.as_deref().unwrap_or("cadence-mix");

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-y", "-nostdin", "-i"])
        .arg(&wav_path)
        .args([
            "-af",
            &filter_p2,
            "-ar",
            &SAMPLE_RATE.to_string(),
            "-ac",
            "2",
            "-c:a",
            "libmp3lame",
            "-b:a",
            &bitrate,
            "-id3v2_version",
            "3",
            "-metadata",
            &format!("title={title}"),
            "-metadata",
            &format!("artist={artist}"),
            "-metadata",
            &format!("TBPM={tbpm}"),
        ]);
    if let Some(ref album) = meta.album {
        cmd.args(["-metadata", &format!("album={album}")]);
    }
    if let Some(ref genre) = meta.genre {
        cmd.args(["-metadata", &format!("genre={genre}")]);
    }
    if let Some((n, total)) = track_num {
        cmd.args(["-metadata", &format!("track={n}/{total}")]);
    }
    cmd.arg(out_mp3);

    let out2 = cmd
        .output()
        .context("Failed to run ffmpeg loudnorm pass 2 / MP3 encode")?;

    if !out2.status.success() {
        let stderr = String::from_utf8_lossy(&out2.stderr);
        bail!("ffmpeg MP3 encode failed: {}", stderr.trim());
    }

    let output_bytes = std::fs::metadata(out_mp3)?.len();
    Ok(MasteringStats {
        input_i: measured.input_i,
        input_tp: measured.input_tp,
        output_bytes,
    })
}

fn parse_loudnorm_json(stderr: &str) -> Result<LoudnormMeasure> {
    let start = stderr
        .rfind('{')
        .context("No JSON object found in loudnorm stderr")?;
    let end = stderr[start..]
        .find('}')
        .context("Unterminated JSON object in loudnorm stderr")?;
    let json_str = &stderr[start..=(start + end)];
    let parsed: LoudnormMeasure = serde_json::from_str(json_str)?;
    Ok(parsed)
}

fn sanitize_filename(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '-',
            _ => c,
        })
        .collect();
    cleaned.trim().to_string()
}
