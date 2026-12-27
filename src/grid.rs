use std::f64::consts::TAU;

use anyhow::{Result, bail};
use serde::Serialize;

/// QA classification for a track relative to a target running cadence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum QaStatus {
    /// Stretch <= 3%, p95 residual <= 20 ms, clean grid.
    Green,
    /// Stretch <= max_stretch (default 6%) or moderate drift (20-35 ms).
    Review,
    /// Requires > max_stretch (e.g., 126 BPM house vs 168 spm target).
    OutOfRange,
    /// Too noisy / unstable beat grid (> 35 ms p95 residual or low coverage).
    Unstable,
}

impl QaStatus {
    pub fn label(self) -> &'static str {
        match self {
            QaStatus::Green => "GREEN",
            QaStatus::Review => "REVIEW",
            QaStatus::OutOfRange => "OUT-OF-RANGE",
            QaStatus::Unstable => "UNSTABLE",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum WarpRecommendation {
    Uniform,
    Timemap,
}

impl WarpRecommendation {
    pub fn label(self) -> &'static str {
        match self {
            WarpRecommendation::Uniform => "uniform",
            WarpRecommendation::Timemap => "timemap",
        }
    }
}

/// Fitted constant-tempo musical beat grid and cadence compatibility metrics.
#[derive(Debug, Clone, Serialize)]
pub struct BeatGrid {
    pub source_bpm: f64,
    /// Musical beat period in seconds (60.0 / source_bpm).
    pub beat_period_sec: f64,
    /// Phase origin: timestamp (sec) of a musical beat closest to or >= 0.0.
    pub beat_origin_sec: f64,
    /// Timestamp (sec) of the first musical downbeat (Bar 1, Beat 1) >= 0.0.
    pub downbeat_origin_sec: f64,
    /// Estimated beats per bar (typically 4, occasionally 3).
    pub beats_per_bar: usize,
    /// Fraction of detected downbeats consistent with `downbeat_origin_sec` (0.0..=1.0).
    pub downbeat_confidence: f64,
    /// Number of raw beats detected by Beat This!
    pub num_beats: usize,
    /// Number of raw downbeats detected by Beat This!
    pub num_downbeats: usize,
    /// Fraction of raw beats falling within 35 ms of the fitted linear grid.
    pub grid_coverage: f64,
    /// Median absolute timing residual of inlier beats vs ideal grid (ms).
    pub median_residual_ms: f64,
    /// 95th-percentile absolute timing residual of all beats vs ideal grid (ms).
    pub p95_residual_ms: f64,
    /// Standard deviation of rolling 8-beat local phase drift (ms).
    /// Quantized electronic tracks are ~1-4 ms; live drummers are >12 ms.
    pub drift_std_ms: f64,
    /// Raw beat timestamps (seconds).
    #[serde(skip_serializing)]
    pub raw_beats: Vec<f64>,
    /// Raw downbeat timestamps (seconds).
    #[serde(skip_serializing)]
    pub raw_downbeats: Vec<f64>,
}

/// Cadence mapping of a `BeatGrid` onto a target running cadence (`target_spm`).
#[derive(Debug, Clone, Serialize)]
pub struct CadenceFit {
    pub target_spm: f64,
    /// Cadence multiplier in {0.5, 1.0, 2.0}: footsteps per musical beat.
    pub multiplier: f64,
    /// Source effective cadence = source_bpm * multiplier.
    pub effective_spm: f64,
    /// Target musical BPM after warping = target_spm / multiplier.
    pub target_musical_bpm: f64,
    /// Percentage speed change needed: (target_spm - effective_spm) / effective_spm * 100.
    /// Positive = speed up; negative = slow down.
    pub stretch_pct: f64,
    /// Rubber Band `-t` time ratio = source_bpm / target_musical_bpm.
    /// > 1.0 slows down (longer duration); < 1.0 speeds up (shorter duration).
    pub time_ratio: f64,
    pub warp_rec: WarpRecommendation,
    pub qa_status: QaStatus,
}

impl BeatGrid {
    /// Fit a robust constant-tempo beat grid to raw `beats` and `downbeats` (in seconds).
    ///
    /// Beat This! outputs beat timestamps quantized to 50 fps (20 ms frames), so single-beat
    /// medians quantize to multiples of 20 ms (e.g., 0.340 s = 176.47 BPM for a 174.00 BPM track).
    /// We solve this globally by:
    /// 1. Finding candidate periods via trimmed-mean IBIs across prominent IBI histogram modes.
    /// 2. Sweeping a circular phase-coherence objective `|sum exp(i 2pi t_k / p)|` globally
    ///    across the entire track (coarse + fine) to lock the true sub-millisecond period & phase,
    ///    immune to both 20 ms quantization and beatless breakdowns.
    /// 3. Polishing `(t0, period)` with two-pass trimmed OLS on `(beat_index, timestamp)`.
    pub fn fit(raw_beats_f32: &[f32], raw_downbeats_f32: &[f32]) -> Result<Self> {
        let beats: Vec<f64> = raw_beats_f32.iter().map(|&x| x as f64).collect();
        let downbeats: Vec<f64> = raw_downbeats_f32.iter().map(|&x| x as f64).collect();

        if beats.len() < 8 {
            bail!(
                "Too few beats detected ({}) to fit a reliable tempo grid",
                beats.len()
            );
        }

        // 1. Collect plausible consecutive IBIs (45..230 BPM => 0.26..1.35 s)
        let ibis: Vec<f64> = beats
            .windows(2)
            .map(|w| w[1] - w[0])
            .filter(|&d| (0.25..=1.40).contains(&d))
            .collect();
        if ibis.is_empty() {
            bail!("No plausible inter-beat intervals found");
        }

        // Build candidate period centers from histogram modes (40 ms bins) so even tracks with
        // a tempo switch or breakdown intro expose their dominant period center.
        let mut candidate_centers: Vec<f64> = Vec::new();
        {
            let mut sorted_ibis = ibis.clone();
            let med = median(&mut sorted_ibis);
            candidate_centers.push(trimmed_mean_around(&ibis, med, 0.14));

            // Also scan histogram peaks (20 ms bins, merged within +/- 40 ms)
            let mut bin_counts: Vec<(usize, usize)> = Vec::new();
            for &d in &ibis {
                let b = (d * 50.0).round() as usize; // 20 ms bins
                if let Some(entry) = bin_counts.iter_mut().find(|(k, _)| *k == b) {
                    entry.1 += 1;
                } else {
                    bin_counts.push((b, 1));
                }
            }
            bin_counts.sort_by_key(|a| std::cmp::Reverse(a.1));
            for (bin, count) in bin_counts.into_iter().take(6) {
                if count * 10 < ibis.len() {
                    break;
                }
                let center = bin as f64 * 0.020;
                let mean_c = trimmed_mean_around(&ibis, center, 0.14);
                if candidate_centers
                    .iter()
                    .all(|&existing| (existing - mean_c).abs() > 0.03)
                {
                    candidate_centers.push(mean_c);
                }
            }
        }

        // 2. Global circular phase-coherence sweep around each candidate period center
        let mut best_coh = -1.0f64;
        let mut best_period = candidate_centers[0];
        let mut best_phase = 0.0f64;

        for &center in &candidate_centers {
            // Coarse sweep +/- 6% around center in 0.00025 s steps
            let p_min = (center * 0.94).max(0.25);
            let p_max = (center * 1.06).min(1.40);
            let coarse_step = 0.00025;
            let mut local_best_coh = -1.0;
            let mut local_best_p = center;

            let mut p = p_min;
            while p <= p_max {
                let (coh, _) = circular_coherence(&beats, p);
                if coh > local_best_coh {
                    local_best_coh = coh;
                    local_best_p = p;
                }
                p += coarse_step;
            }

            // Medium sweep +/- 0.001 s in 0.00002 s steps
            let mut med_best_coh = local_best_coh;
            let mut med_best_p = local_best_p;
            let mut p = (local_best_p - 0.001).max(0.25);
            let p_end = (local_best_p + 0.001).min(1.40);
            while p <= p_end {
                let (coh, _) = circular_coherence(&beats, p);
                if coh > med_best_coh {
                    med_best_coh = coh;
                    med_best_p = p;
                }
                p += 0.00002;
            }

            // Fine sweep +/- 0.00006 s in 0.000002 s steps (~0.001 BPM precision)
            let mut fine_best_coh = med_best_coh;
            let mut fine_best_p = med_best_p;
            let mut fine_best_phase = 0.0;
            let mut p = (med_best_p - 0.00006).max(0.25);
            let p_end = (med_best_p + 0.00006).min(1.40);
            while p <= p_end {
                let (coh, ph) = circular_coherence(&beats, p);
                if coh > fine_best_coh {
                    fine_best_coh = coh;
                    fine_best_p = p;
                    fine_best_phase = ph;
                }
                p += 0.000002;
            }

            if fine_best_coh > best_coh {
                best_coh = fine_best_coh;
                best_period = fine_best_p;
                best_phase = fine_best_phase;
            }
        }

        // 3. Two-pass iterative trimmed OLS refinement on `(beat_index, timestamp)`
        let mut t0 = best_phase;
        let mut period = best_period;
        for tol in [0.045, 0.032] {
            let pairs: Vec<(f64, f64)> = beats
                .iter()
                .filter_map(|&t| {
                    let n = ((t - t0) / period).round();
                    let err = (t - (t0 + n * period)).abs();
                    if err <= tol { Some((n, t)) } else { None }
                })
                .collect();
            if pairs.len() >= 8
                && let Some((t0_new, p_new)) = ols_line(&pairs)
            {
                t0 = t0_new;
                period = p_new;
            }
        }

        // Normalize beat_origin_sec to the first grid beat >= 0.0
        let beat_origin_sec = t0 - (t0 / period).floor() * period;
        let source_bpm = 60.0 / period;

        // 4. Residual statistics (signed for drift, absolute for p95/median)
        let signed_residuals_ms: Vec<f64> = beats
            .iter()
            .map(|&t| {
                let n = ((t - beat_origin_sec) / period).round();
                (t - (beat_origin_sec + n * period)) * 1000.0
            })
            .collect();

        let mut all_abs_ms: Vec<f64> = signed_residuals_ms.iter().map(|r| r.abs()).collect();
        let inlier_count = all_abs_ms.iter().filter(|&&r| r <= 35.0).count();
        let grid_coverage = inlier_count as f64 / beats.len() as f64;

        let mut inlier_abs_ms: Vec<f64> = all_abs_ms.iter().copied().filter(|&r| r <= 35.0).collect();
        let median_residual_ms = if !inlier_abs_ms.is_empty() {
            median(&mut inlier_abs_ms)
        } else {
            median(&mut all_abs_ms)
        };
        let p95_residual_ms = percentile(&mut all_abs_ms, 95.0);

        // Compute rolling 8-beat local phase drift std (averages out 20ms frame quantization,
        // isolating genuine drummer tempo drift from quantized electronic grids)
        let inlier_signed: Vec<f64> = signed_residuals_ms
            .iter()
            .copied()
            .filter(|r| r.abs() <= 45.0)
            .collect();
        let drift_std_ms = if inlier_signed.len() >= 16 {
            let win_means: Vec<f64> = inlier_signed
                .windows(8)
                .step_by(4)
                .map(|w| w.iter().sum::<f64>() / w.len() as f64)
                .collect();
            let mean = win_means.iter().sum::<f64>() / win_means.len() as f64;
            let var = win_means.iter().map(|&v| (v - mean).powi(2)).sum::<f64>()
                / win_means.len() as f64;
            var.sqrt()
        } else {
            0.0
        };

        // 5. Estimate beats_per_bar and downbeat phase from downbeats[]
        let (beats_per_bar, downbeat_origin_sec, downbeat_confidence) =
            fit_downbeats(&downbeats, beat_origin_sec, period);

        Ok(Self {
            source_bpm,
            beat_period_sec: period,
            beat_origin_sec,
            downbeat_origin_sec,
            beats_per_bar,
            downbeat_confidence,
            num_beats: beats.len(),
            num_downbeats: downbeats.len(),
            grid_coverage,
            median_residual_ms,
            p95_residual_ms,
            drift_std_ms,
            raw_beats: beats,
            raw_downbeats: downbeats,
        })
    }

    /// Evaluate how well this track maps onto `target_spm`.
    /// If `forced_mult` is `Some(m)`, uses that multiplier instead of auto-selecting from {0.5, 1.0, 2.0}.
    pub fn fit_cadence(
        &self,
        target_spm: f64,
        max_stretch_pct: f64,
        forced_mult: Option<f64>,
    ) -> CadenceFit {
        let multiplier = if let Some(m) = forced_mult {
            m
        } else {
            let candidates = [0.5, 1.0, 2.0];
            *candidates
                .iter()
                .min_by(|&&a, &&b| {
                    let err_a = ((target_spm - self.source_bpm * a) / (self.source_bpm * a)).abs();
                    let err_b = ((target_spm - self.source_bpm * b) / (self.source_bpm * b)).abs();
                    err_a.total_cmp(&err_b)
                })
                .unwrap()
        };

        let effective_spm = self.source_bpm * multiplier;
        let target_musical_bpm = target_spm / multiplier;
        let stretch_pct = (target_spm - effective_spm) / effective_spm * 100.0;
        let time_ratio = self.source_bpm / target_musical_bpm;

        // Recommend dynamic timemap only when genuine sustained tempo drift is detected
        // (quantized electronic tracks at 50fps beat-this have median ~5-10ms, drift ~5-11ms).
        let warp_rec = if self.drift_std_ms > 14.0 || self.median_residual_ms > 14.0 {
            WarpRecommendation::Timemap
        } else {
            WarpRecommendation::Uniform
        };

        let abs_stretch = stretch_pct.abs();
        let qa_status = if abs_stretch > max_stretch_pct {
            QaStatus::OutOfRange
        } else if self.grid_coverage < 0.75 || self.median_residual_ms > 18.0 {
            QaStatus::Unstable
        } else if abs_stretch <= 3.0
            && self.grid_coverage >= 0.88
            && self.median_residual_ms <= 12.0
            && self.drift_std_ms <= 12.0
        {
            QaStatus::Green
        } else {
            QaStatus::Review
        };

        CadenceFit {
            target_spm,
            multiplier,
            effective_spm,
            target_musical_bpm,
            stretch_pct,
            time_ratio,
            warp_rec,
            qa_status,
        }
    }

    /// Return the integer beat index nearest to `t` (in seconds).
    pub fn nearest_beat_index(&self, t: f64) -> i64 {
        ((t - self.beat_origin_sec) / self.beat_period_sec).round() as i64
    }

    /// Return the first downbeat timestamp >= `min_sec`.
    pub fn first_downbeat_at_or_after(&self, min_sec: f64) -> f64 {
        let bar_sec = self.beat_period_sec * self.beats_per_bar as f64;
        if min_sec <= self.downbeat_origin_sec {
            return self.downbeat_origin_sec;
        }
        let k = ((min_sec - self.downbeat_origin_sec) / bar_sec).ceil();
        self.downbeat_origin_sec + k * bar_sec
    }

    /// Return the last downbeat timestamp <= `max_sec`.
    pub fn last_downbeat_at_or_before(&self, max_sec: f64) -> f64 {
        let bar_sec = self.beat_period_sec * self.beats_per_bar as f64;
        let k = ((max_sec - self.downbeat_origin_sec) / bar_sec).floor();
        self.downbeat_origin_sec + k.max(0.0) * bar_sec
    }
}

/// Circular phase coherence `(|Z(p)| / N, optimal_phase_sec)` for candidate period `p`.
fn circular_coherence(beats: &[f64], period: f64) -> (f64, f64) {
    let omega = TAU / period;
    let mut sum_cos = 0.0;
    let mut sum_sin = 0.0;
    for &t in beats {
        let angle = omega * t;
        sum_cos += angle.cos();
        sum_sin += angle.sin();
    }
    let mag = (sum_cos * sum_cos + sum_sin * sum_sin).sqrt() / beats.len() as f64;
    let mut angle = sum_sin.atan2(sum_cos);
    if angle < 0.0 {
        angle += TAU;
    }
    let phase_sec = angle / omega;
    (mag, phase_sec)
}

fn trimmed_mean_around(vals: &[f64], center: f64, rel_tol: f64) -> f64 {
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for &v in vals {
        if (v - center).abs() <= center * rel_tol {
            sum += v;
            cnt += 1;
        }
    }
    if cnt > 0 { sum / cnt as f64 } else { center }
}

fn fit_downbeats(downbeats: &[f64], beat_origin_sec: f64, period: f64) -> (usize, f64, f64) {
    if downbeats.len() < 2 {
        return (4, beat_origin_sec, 0.0);
    }

    // Filter downbeats to ones reasonably close to the fitted beat grid
    let db_indices: Vec<i64> = downbeats
        .iter()
        .filter_map(|&d| {
            let n = ((d - beat_origin_sec) / period).round();
            let err = (d - (beat_origin_sec + n * period)).abs();
            if err <= 0.045 {
                Some(n as i64)
            } else {
                None
            }
        })
        .collect();

    if db_indices.len() < 2 {
        return (4, beat_origin_sec, 0.0);
    }

    let mut diffs: Vec<i64> = db_indices
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|&d| (2..=8).contains(&d))
        .collect();
    let beats_per_bar = if !diffs.is_empty() {
        diffs.sort_unstable();
        let med = diffs[diffs.len() / 2];
        if med == 3 { 3 } else { 4 }
    } else {
        4
    };

    let mut counts = vec![0usize; beats_per_bar];
    for &idx in &db_indices {
        let r = idx.rem_euclid(beats_per_bar as i64) as usize;
        counts[r] += 1;
    }
    let (best_rem, &best_cnt) = counts
        .iter()
        .enumerate()
        .max_by_key(|&(_, c)| c)
        .unwrap();
    let confidence = best_cnt as f64 / db_indices.len() as f64;
    let downbeat_origin_sec = beat_origin_sec + (best_rem as f64) * period;

    (beats_per_bar, downbeat_origin_sec, confidence)
}

/// Ordinary least squares fit for `t = t0 + n * period`.
fn ols_line(pairs: &[(f64, f64)]) -> Option<(f64, f64)> {
    let m = pairs.len() as f64;
    if m < 2.0 {
        return None;
    }
    let mean_n = pairs.iter().map(|&(n, _)| n).sum::<f64>() / m;
    let mean_t = pairs.iter().map(|&(_, t)| t).sum::<f64>() / m;
    let mut num = 0.0;
    let mut den = 0.0;
    for &(n, t) in pairs {
        let dn = n - mean_n;
        num += dn * (t - mean_t);
        den += dn * dn;
    }
    if den <= 1e-12 {
        return None;
    }
    let slope = num / den;
    if !(0.20..=1.60).contains(&slope) {
        return None;
    }
    let intercept = mean_t - slope * mean_n;
    Some((intercept, slope))
}

fn median(vals: &mut [f64]) -> f64 {
    percentile(vals, 50.0)
}

fn percentile(vals: &mut [f64], p: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = ((p / 100.0) * (vals.len() - 1) as f64).round() as usize;
    vals[idx.min(vals.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fit_quantized_50fps_174bpm_with_breakdown() {
        // Reproduce Beat This! 20 ms frame quantization at 174.00 BPM
        let bpm = 174.0;
        let period = 60.0 / bpm;
        let phase = 0.123;
        let mut beats = Vec::new();
        let mut downbeats = Vec::new();
        for i in 0..600 {
            if (180..220).contains(&i) {
                continue; // 40-beat beatless breakdown
            }
            let exact_t = phase + i as f64 * period;
            // Quantize to 50 fps (20 ms grid)
            let q_t = ((exact_t * 50.0).round() / 50.0) as f32;
            beats.push(q_t);
            if i % 4 == 2 {
                downbeats.push(q_t);
            }
        }
        let grid = BeatGrid::fit(&beats, &downbeats).unwrap();
        assert!(
            (grid.source_bpm - 174.0).abs() < 0.01,
            "got bpm {}",
            grid.source_bpm
        );
        assert_eq!(grid.beats_per_bar, 4);
        assert!(grid.downbeat_confidence > 0.99);
        assert!(grid.p95_residual_ms <= 10.5, "got p95 {}", grid.p95_residual_ms);
        assert!(grid.drift_std_ms < 4.0, "got drift {}", grid.drift_std_ms);

        let fit = grid.fit_cadence(168.0, 6.0, None);
        assert_eq!(fit.multiplier, 1.0);
        assert_eq!(fit.warp_rec, WarpRecommendation::Uniform);
        assert_eq!(fit.qa_status, QaStatus::Review); // -3.45% stretch
    }

    #[test]
    fn test_half_time_84bpm_to_168spm() {
        let period = 60.0 / 84.0;
        let beats: Vec<f32> = (0..180)
            .map(|i| (((0.05 + i as f64 * period) * 50.0).round() / 50.0) as f32)
            .collect();
        let downbeats: Vec<f32> = beats.iter().step_by(4).copied().collect();
        let grid = BeatGrid::fit(&beats, &downbeats).unwrap();
        let fit = grid.fit_cadence(168.0, 6.0, None);
        assert_eq!(fit.multiplier, 2.0);
        assert!((fit.effective_spm - 168.0).abs() < 0.02);
        assert!(fit.stretch_pct.abs() < 0.05);
        assert_eq!(fit.qa_status, QaStatus::Green);
    }
}
