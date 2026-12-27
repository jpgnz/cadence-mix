use std::f32::consts::PI;
use std::path::Path;
use std::process::Command;

use rustfft::{FftPlanner, num_complex::Complex};
use serde::Serialize;

use crate::audio::AudioBuffer;

/// Embedded audio file tags extracted via `ffprobe` (ID3, Vorbis, MP4, etc.).
#[derive(Debug, Clone, Default, Serialize)]
pub struct TrackMetadata {
    pub artist: Option<String>,
    pub title: Option<String>,
    pub album: Option<String>,
    pub tag_genre: Option<String>,
}

/// Pure-Rust acoustic "chill vs hype" descriptors computed directly from decoded PCM.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct AcousticVibe {
    /// Median audible RMS in dBFS (e.g., -18 dB = dynamic/chill, -7 dB = loud/compressed).
    pub energy_db: f64,
    /// Spread between 90th and 10th percentile audible window RMS in dB (higher = more dynamic/chill).
    pub dynamic_range_db: f64,
    /// Mean spectral centroid in Hz (lower ~800-1700 Hz = warm/mellow; higher ~2400-4500 Hz = bright/intense).
    pub spectral_centroid_hz: f64,
    /// Estimated transient/onset peak rate per second (lower ~0.5-2.5 = sparse/chill; higher ~4.5-9 = busy drums).
    pub onset_density_hz: f64,
    /// Acoustic-only chill score (0 = intense/club banger, 100 = calm/ambient/chill).
    pub acoustic_chill_score: f64,
}

/// Extract embedded tags (`artist`, `title`, `album`, `genre`) using `ffprobe`.
/// Never fails the scan if tags are absent or malformed.
pub fn read_embedded_metadata(path: &Path) -> TrackMetadata {
    let output = match Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format_tags=artist,title,album,genre,TCON,album_artist",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
    {
        Ok(o) if o.status.success() => o,
        _ => return TrackMetadata::default(),
    };

    let val: serde_json::Value = match serde_json::from_slice(&output.stdout) {
        Ok(v) => v,
        Err(_) => return TrackMetadata::default(),
    };

    let Some(tags) = val.pointer("/format/tags").and_then(|v| v.as_object()) else {
        return TrackMetadata::default();
    };

    let find_ci = |keys: &[&str]| -> Option<String> {
        for &wanted in keys {
            for (k, v) in tags {
                if k.eq_ignore_ascii_case(wanted)
                    && let Some(s) = v.as_str()
                {
                    let trimmed = s.trim();
                    if !trimmed.is_empty() {
                        return Some(trimmed.to_string());
                    }
                }
            }
        }
        None
    };

    TrackMetadata {
        artist: find_ci(&["artist", "album_artist"]),
        title: find_ci(&["title"]),
        album: find_ci(&["album"]),
        tag_genre: find_ci(&["genre", "TCON"]),
    }
}

/// Compute pure-Rust acoustic descriptors (`energy_db`, `dynamic_range_db`,
/// `spectral_centroid_hz`, `onset_density_hz`, and `acoustic_chill_score`).
pub fn analyze_acoustic_vibe(buf: &AudioBuffer) -> AcousticVibe {
    let mono = buf.to_mono();
    let sr = buf.sample_rate as f64;
    if mono.len() < 4096 {
        return AcousticVibe {
            energy_db: -20.0,
            dynamic_range_db: 10.0,
            spectral_centroid_hz: 1500.0,
            onset_density_hz: 2.0,
            acoustic_chill_score: 50.0,
        };
    }

    // 1. Short-window (300 ms) RMS distribution for energy_db and dynamic_range_db
    let rms_win = (buf.sample_rate as usize * 300) / 1000;
    let rms_hop = rms_win / 2;
    let mut rms_dbs: Vec<f64> = Vec::new();
    let mut pos = 0usize;
    while pos + rms_win <= mono.len() {
        let mut sum_sq = 0.0f64;
        for &s in &mono[pos..pos + rms_win] {
            sum_sq += (s as f64) * (s as f64);
        }
        let rms = (sum_sq / rms_win as f64).sqrt();
        if rms > 0.005 {
            rms_dbs.push(20.0 * rms.log10());
        }
        pos += rms_hop;
    }
    let (energy_db, dynamic_range_db) = if rms_dbs.len() >= 5 {
        rms_dbs.sort_by(|a, b| a.total_cmp(b));
        let p10 = rms_dbs[(rms_dbs.len() as f64 * 0.10) as usize];
        let p50 = rms_dbs[rms_dbs.len() / 2];
        let p90 = rms_dbs[((rms_dbs.len() as f64 * 0.90) as usize).min(rms_dbs.len() - 1)];
        (p50, (p90 - p10).max(0.0))
    } else {
        (-18.0, 8.0)
    };

    // 2. STFT (n_fft=2048, hop=1024 -> ~23.2 ms frames @ 44.1 kHz) for spectral centroid & onset flux
    let n_fft = 2048usize;
    let hop = 1024usize;
    let half_bins = n_fft / 2 + 1;
    let bin_hz = sr / n_fft as f64;

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n_fft);
    let hann: Vec<f32> = (0..n_fft)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / n_fft as f32).cos()))
        .collect();

    let mut scratch = vec![Complex::new(0.0f32, 0.0); n_fft];
    let mut prev_mag = vec![0.0f32; half_bins];
    let mut flux_series: Vec<f32> = Vec::new();
    let mut centroid_sum = 0.0f64;
    let mut centroid_weight = 0.0f64;

    let mut frame_start = 0usize;
    while frame_start + n_fft <= mono.len() {
        for i in 0..n_fft {
            scratch[i] = Complex::new(mono[frame_start + i] * hann[i], 0.0);
        }
        fft.process(&mut scratch);

        let mut mag_sum = 0.0f64;
        let mut weighted_freq = 0.0f64;
        let mut flux = 0.0f32;

        for k in 1..half_bins {
            let m = scratch[k].norm();
            let diff = m - prev_mag[k];
            if diff > 0.0 {
                flux += diff;
            }
            prev_mag[k] = m;
            let md = m as f64;
            mag_sum += md;
            weighted_freq += md * (k as f64 * bin_hz);
        }

        if mag_sum > 1.5 {
            centroid_sum += weighted_freq / mag_sum;
            centroid_weight += 1.0;
        }
        flux_series.push(flux);
        frame_start += hop;
    }

    let spectral_centroid_hz = if centroid_weight > 0.0 {
        centroid_sum / centroid_weight
    } else {
        1800.0
    };

    // 3. Peak-pick spectral flux against local moving average (~0.7 s window) to estimate onset density
    let onset_density_hz = if flux_series.len() > 40 {
        let win = 15usize; // +/- 15 frames (~0.7s)
        let mut mean_flux = flux_series.iter().copied().sum::<f32>() / flux_series.len() as f32;
        if mean_flux < 1e-4 {
            mean_flux = 1e-4;
        }
        let mut onsets = 0usize;
        let mut last_peak = 0usize;
        let min_gap = 4usize; // >= 93 ms between distinct onsets
        for i in 1..(flux_series.len() - 1) {
            let v = flux_series[i];
            if v <= flux_series[i - 1] || v < flux_series[i + 1] {
                continue;
            }
            if i < last_peak + min_gap {
                continue;
            }
            let lo = i.saturating_sub(win);
            let hi = (i + win + 1).min(flux_series.len());
            let local_avg = flux_series[lo..hi].iter().copied().sum::<f32>() / (hi - lo) as f32;
            if v > local_avg * 1.45 && v > mean_flux * 0.65 {
                onsets += 1;
                last_peak = i;
            }
        }
        let dur = (flux_series.len() as f64) * (hop as f64 / sr);
        onsets as f64 / dur.max(1.0)
    } else {
        2.0
    };

    // 4. Composite acoustic chill score (0..100):
    //    - Lower loudness (-16..-8 dB -> chill..loud)
    //    - Wider dynamic range (4..14 dB -> slammed..dynamic)
    //    - Warmer spectral centroid (1100..3400 Hz -> warm..bright/harsh)
    //    - Lower onset density (1.0..5.5 Hz -> sparse..busy)
    let loudness_chill = ((-energy_db - 7.5) / 10.5).clamp(0.0, 1.0);
    let dyn_chill = ((dynamic_range_db - 3.5) / 10.5).clamp(0.0, 1.0);
    let warmth_chill = ((3400.0 - spectral_centroid_hz) / 2300.0).clamp(0.0, 1.0);
    let sparse_chill = ((5.5 - onset_density_hz) / 4.5).clamp(0.0, 1.0);

    let acoustic_chill_score =
        (0.30 * loudness_chill + 0.25 * dyn_chill + 0.25 * warmth_chill + 0.20 * sparse_chill)
            * 100.0;

    AcousticVibe {
        energy_db,
        dynamic_range_db,
        spectral_centroid_hz,
        onset_density_hz,
        acoustic_chill_score,
    }
}

/// Blend acoustic chill score (0..100) with neural Discogs-EffNet mood probabilities
/// (`mood_relaxed` and `mood_aggressive` in 0..1) into one unified Zone-2 chill score (0..100).
pub fn combine_chill_score(
    acoustic_chill: f64,
    mood_relaxed: Option<f64>,
    mood_aggressive: Option<f64>,
) -> f64 {
    match (mood_relaxed, mood_aggressive) {
        (Some(rel), Some(agg)) => {
            let neural_chill = (0.65 * rel + 0.35 * (1.0 - agg)).clamp(0.0, 1.0) * 100.0;
            (0.65 * neural_chill + 0.35 * acoustic_chill).clamp(0.0, 100.0)
        }
        (Some(rel), None) => (0.60 * (rel * 100.0) + 0.40 * acoustic_chill).clamp(0.0, 100.0),
        _ => acoustic_chill.clamp(0.0, 100.0),
    }
}
