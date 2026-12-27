use std::collections::{HashSet, VecDeque};

use anyhow::{Result, bail};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::db::{ReviewStatus, TrackRecord};
use crate::grid::{BeatGrid, CadenceFit, QaStatus};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum EnergyCurve {
    /// Balanced mix prioritizing lowest stretch and artist/genre variety.
    #[default]
    Flat,
    /// Chillest Zone-2 tracks throughout (highest chill_score).
    Chill,
    /// Progressive ramp from calm/chill start to higher-energy finish.
    Build,
    /// Warm chill start -> intense middle peak -> calmer finish.
    Peak,
    /// Upbeat start gradually cooling down toward chillest tracks.
    Cooldown,
    /// Highest energy / lowest chill_score tracks throughout.
    Hype,
}

impl EnergyCurve {
    pub fn name(self) -> &'static str {
        match self {
            EnergyCurve::Flat => "flat",
            EnergyCurve::Chill => "chill",
            EnergyCurve::Build => "build",
            EnergyCurve::Peak => "peak",
            EnergyCurve::Cooldown => "cooldown",
            EnergyCurve::Hype => "hype",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SelectionCriteria {
    pub target_spm: f64,
    /// Desired segment/mix duration in seconds (None = use `max_tracks` or all matching).
    pub target_duration_sec: Option<f64>,
    pub max_tracks: Option<usize>,
    pub max_stretch: f64,
    pub approved_only: bool,
    pub half_time_only: bool,
    pub include_genres: Vec<String>,
    pub exclude_genres: Vec<String>,
    pub chill_min: Option<f64>,
    pub chill_max: Option<f64>,
    pub search: Option<String>,
    pub curve: EnergyCurve,
    pub min_artist_gap: usize,
    pub crossfade_bars: usize,
    pub seed: Option<u64>,
    pub forced_mult: Option<f64>,
    pub allow_unstable: bool,
}

#[derive(Debug, Clone)]
pub struct PlannedTrack {
    pub record: TrackRecord,
    pub grid: BeatGrid,
    pub fit: CadenceFit,
    pub artist_key: String,
    pub estimated_warped_sec: f64,
}

/// Parse human-friendly duration strings such as `"45m"`, `"1h15m"`, `"90s"`, `"30m30s"`, or `"45"` (minutes).
pub fn parse_duration_sec(raw: &str) -> Result<f64> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        bail!("Duration string cannot be empty");
    }
    // Bare number -> treat as minutes (e.g. "45" => 45m)
    if let Ok(mins) = s.parse::<f64>() {
        if mins <= 0.0 {
            bail!("Duration must be positive");
        }
        return Ok(mins * 60.0);
    }

    let mut total_sec = 0.0f64;
    let mut num_buf = String::new();
    let mut saw_unit = false;

    for ch in s.chars() {
        if ch.is_ascii_digit() || ch == '.' {
            num_buf.push(ch);
        } else if matches!(ch, 'h' | 'm' | 's') {
            if num_buf.is_empty() {
                bail!("Invalid duration `{raw}`: missing number before `{ch}`");
            }
            let val: f64 = num_buf
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid number `{num_buf}` in duration `{raw}`"))?;
            num_buf.clear();
            saw_unit = true;
            total_sec += match ch {
                'h' => val * 3600.0,
                'm' => val * 60.0,
                's' => val,
                _ => unreachable!(),
            };
        } else if ch.is_whitespace() {
            continue;
        } else {
            bail!("Unsupported character `{ch}` in duration `{raw}` (use e.g. 45m, 1h15m, 90s)");
        }
    }
    if !num_buf.is_empty() || !saw_unit || total_sec <= 0.0 {
        bail!("Invalid duration `{raw}` (examples: 45m, 1h10m, 90s)");
    }
    Ok(total_sec)
}

/// Normalize primary artist name for artist-separation rules (splits collaborations like
/// `"Sub Focus, Wilkinson"` -> `"sub focus"` so the same lead artist isn't played back-to-back).
pub fn primary_artist_key(rec: &TrackRecord) -> String {
    let raw = rec
        .artist
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            rec.filename
                .split_once(" - ")
                .map(|(a, _)| a.to_string())
                .unwrap_or_else(|| rec.filename.clone())
        });

    let lower = raw.to_ascii_lowercase();
    let mut primary = lower.as_str();
    for sep in [",", " feat.", " ft.", " featuring ", " & ", " x ", " vs ", ";", "/"] {
        if let Some((head, _)) = primary.split_once(sep)
            && !head.trim().is_empty()
        {
            primary = head;
        }
    }
    primary.trim().to_string()
}

/// Filter, select, and order tracks for a single workout segment (or fixed-cadence mix),
/// respecting target duration, artist separation (`min_artist_gap`), energy/chill curve,
/// and global cross-segment deduplication (`used_hashes`).
pub fn select_and_order_tracks(
    library: &[TrackRecord],
    criteria: &SelectionCriteria,
    used_hashes: &mut HashSet<String>,
    recent_artists_carryover: &[String],
) -> Vec<PlannedTrack> {
    let search_low = criteria.search.as_deref().map(|s| s.to_ascii_lowercase());
    let inc_genres: Vec<String> = criteria
        .include_genres
        .iter()
        .map(|g| g.trim().to_ascii_lowercase())
        .filter(|g| !g.is_empty())
        .collect();
    let exc_genres: Vec<String> = criteria
        .exclude_genres
        .iter()
        .map(|g| g.trim().to_ascii_lowercase())
        .filter(|g| !g.is_empty())
        .collect();

    // 1. Filter eligible tracks
    let mut pool: Vec<PlannedTrack> = library
        .iter()
        .filter_map(|rec| {
            if used_hashes.contains(&rec.content_hash) {
                return None;
            }
            if rec.overrides.review_status == ReviewStatus::Rejected {
                return None;
            }
            if criteria.approved_only && rec.overrides.review_status != ReviewStatus::Approved {
                return None;
            }
            if let Some(ref q) = search_low
                && !rec.filename.to_ascii_lowercase().contains(q)
                && !rec.short_id().starts_with(q)
            {
                return None;
            }
            if !inc_genres.is_empty() && !inc_genres.iter().any(|g| rec.matches_genre(g)) {
                return None;
            }
            if !exc_genres.is_empty() && exc_genres.iter().any(|g| rec.matches_genre(g)) {
                return None;
            }
            if let Some(cmin) = criteria.chill_min
                && rec.chill_score < cmin
            {
                return None;
            }
            if let Some(cmax) = criteria.chill_max
                && rec.chill_score > cmax
            {
                return None;
            }

            let grid = rec.effective_grid();
            let use_mult = criteria.forced_mult.or(rec.overrides.forced_mult);
            let fit = grid.fit_cadence(criteria.target_spm, criteria.max_stretch, use_mult);
            if criteria.half_time_only && (fit.multiplier - 2.0).abs() > 0.01 {
                return None;
            }
            if fit.stretch_pct.abs() > criteria.max_stretch {
                return None;
            }
            if !criteria.allow_unstable && fit.qa_status == QaStatus::Unstable {
                return None;
            }

            let estimated_warped_sec = (rec.duration_sec * fit.time_ratio).max(15.0);
            Some(PlannedTrack {
                artist_key: primary_artist_key(rec),
                record: rec.clone(),
                grid,
                fit,
                estimated_warped_sec,
            })
        })
        .collect();

    if pool.is_empty() {
        return Vec::new();
    }

    // 2. Rank pool by base fitness (approved bonus, quality/low stretch, curve affinity, optional seed jitter)
    let seed = criteria.seed.unwrap_or(0);
    pool.sort_by(|a, b| {
        let sa = base_rank_score(a, criteria.curve, seed);
        let sb = base_rank_score(b, criteria.curve, seed);
        sb.total_cmp(&sa)
    });

    // 3. Select subset sized to target_duration_sec / max_tracks while honoring artist diversity
    let crossfade_sec_est = if criteria.crossfade_bars > 0 {
        (criteria.crossfade_bars as f64) * 4.0 * (60.0 / criteria.target_spm)
    } else {
        0.0
    };

    let mut chosen: Vec<PlannedTrack> = Vec::new();
    let mut est_total_sec = 0.0f64;

    if criteria.target_duration_sec.is_some() || criteria.max_tracks.is_some() {
        let mut remaining = pool;
        let mut chosen_artist_counts: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();

        while !remaining.is_empty() {
            if let Some(max_n) = criteria.max_tracks
                && chosen.len() >= max_n
            {
                break;
            }
            if let Some(target_dur) = criteria.target_duration_sec
                && !chosen.is_empty()
                && est_total_sec >= target_dur - 15.0
            {
                break;
            }

            // Pick best remaining track penalizing artists already selected heavily
            let best_idx = remaining
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    let ca = *chosen_artist_counts.get(&a.artist_key).unwrap_or(&0) as f64;
                    let cb = *chosen_artist_counts.get(&b.artist_key).unwrap_or(&0) as f64;
                    let sa = base_rank_score(a, criteria.curve, seed) - ca * 25.0;
                    let sb = base_rank_score(b, criteria.curve, seed) - cb * 25.0;
                    sa.total_cmp(&sb)
                })
                .map(|(idx, _)| idx)
                .unwrap();

            let pick = remaining.remove(best_idx);
            *chosen_artist_counts
                .entry(pick.artist_key.clone())
                .or_insert(0) += 1;
            let added = if chosen.is_empty() {
                pick.estimated_warped_sec
            } else {
                (pick.estimated_warped_sec - crossfade_sec_est).max(10.0)
            };
            est_total_sec += added;
            chosen.push(pick);
        }
    } else {
        chosen = pool;
    }

    // 4. Order the chosen tracks along the requested EnergyCurve while enforcing `min_artist_gap`
    let ordered = order_by_curve_and_artist_gap(
        chosen,
        criteria.curve,
        criteria.min_artist_gap,
        recent_artists_carryover,
        seed,
    );

    for t in &ordered {
        used_hashes.insert(t.record.content_hash.clone());
    }
    ordered
}

fn base_rank_score(t: &PlannedTrack, curve: EnergyCurve, seed: u64) -> f64 {
    let approved_bonus = if t.record.overrides.review_status == ReviewStatus::Approved {
        18.0
    } else {
        0.0
    };
    let stretch_penalty = t.fit.stretch_pct.abs() * 2.5;
    let cov_bonus = t.grid.grid_coverage * 10.0;
    let curve_bonus = match curve {
        EnergyCurve::Chill => t.record.chill_score * 0.45,
        EnergyCurve::Hype => (100.0 - t.record.chill_score) * 0.45,
        _ => 0.0,
    };
    let jitter = if seed != 0 {
        deterministic_jitter(&t.record.content_hash, seed) * 14.0
    } else {
        0.0
    };
    approved_bonus + cov_bonus + curve_bonus + jitter - stretch_penalty
}

/// Greedy curve-matching scheduler with artist-separation constraint.
/// At each slot `i / (N-1)`, computes a target chill score based on `curve` and picks the
/// remaining track closest to that target that does not violate `min_artist_gap`.
fn order_by_curve_and_artist_gap(
    mut tracks: Vec<PlannedTrack>,
    curve: EnergyCurve,
    min_artist_gap: usize,
    recent_artists_carryover: &[String],
    seed: u64,
) -> Vec<PlannedTrack> {
    let n = tracks.len();
    if n <= 1 {
        return tracks;
    }

    let min_chill = tracks
        .iter()
        .map(|t| t.record.chill_score)
        .fold(f64::INFINITY, f64::min);
    let max_chill = tracks
        .iter()
        .map(|t| t.record.chill_score)
        .fold(f64::NEG_INFINITY, f64::max);

    let mut recent: VecDeque<String> = VecDeque::new();
    for a in recent_artists_carryover
        .iter()
        .rev()
        .take(min_artist_gap)
        .rev()
    {
        recent.push_back(a.clone());
    }

    let mut targets: Vec<Option<f64>> = Vec::with_capacity(n);
    for slot in 0..n {
        let progress = if n > 1 {
            slot as f64 / (n - 1) as f64
        } else {
            0.0
        };
        let target_chill: Option<f64> = match curve {
            EnergyCurve::Flat => None,
            EnergyCurve::Chill => Some(max_chill),
            EnergyCurve::Hype => Some(min_chill),
            EnergyCurve::Build => Some(max_chill - progress * (max_chill - min_chill)),
            EnergyCurve::Cooldown => Some(min_chill + progress * (max_chill - min_chill)),
            EnergyCurve::Peak => {
                let dist_from_peak = ((progress - 0.55) / 0.55).abs().min(1.0);
                Some(min_chill + dist_from_peak * (max_chill - min_chill))
            }
        };
        targets.push(target_chill);
    }

    let mut ordered = Vec::with_capacity(n);

    for (slot, &target_chill) in targets.iter().enumerate() {
        let best_idx = tracks
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let cost_a = slot_cost(a, target_chill, &recent, seed, slot);
                let cost_b = slot_cost(b, target_chill, &recent, seed, slot);
                cost_a.total_cmp(&cost_b)
            })
            .map(|(idx, _)| idx)
            .unwrap();

        let pick = tracks.remove(best_idx);
        if min_artist_gap > 0 {
            recent.push_back(pick.artist_key.clone());
            while recent.len() > min_artist_gap {
                recent.pop_front();
            }
        }
        ordered.push(pick);
    }

    // Global 2-opt pairwise swap polish: fixes greedy lookahead traps (e.g., leaving a chill track
    // stuck at the end of a Build curve) while preserving artist separation.
    if matches!(
        curve,
        EnergyCurve::Build | EnergyCurve::Peak | EnergyCurve::Cooldown
    ) && ordered.len() <= 120
    {
        let mut current_obj = sequence_objective(
            &ordered,
            &targets,
            min_artist_gap,
            recent_artists_carryover,
        );
        for _pass in 0..8 {
            let mut improved = false;
            for i in 0..ordered.len() {
                for j in (i + 1)..ordered.len() {
                    ordered.swap(i, j);
                    let cand_obj = sequence_objective(
                        &ordered,
                        &targets,
                        min_artist_gap,
                        recent_artists_carryover,
                    );
                    if cand_obj + 1e-6 < current_obj {
                        current_obj = cand_obj;
                        improved = true;
                    } else {
                        ordered.swap(i, j);
                    }
                }
            }
            if !improved {
                break;
            }
        }
    }

    ordered
}

fn sequence_objective(
    seq: &[PlannedTrack],
    targets: &[Option<f64>],
    min_artist_gap: usize,
    carryover: &[String],
) -> f64 {
    let mut total = 0.0;
    for (i, t) in seq.iter().enumerate() {
        if let Some(target) = targets[i] {
            let diff = t.record.chill_score - target;
            // Squared error penalizes large outliers at curve endpoints strongly
            total += diff * diff;
        }
        if min_artist_gap > 0 {
            for back in 1..=min_artist_gap {
                let prev_artist = if i >= back {
                    Some(seq[i - back].artist_key.as_str())
                } else {
                    let need = back - i;
                    if carryover.len() >= need {
                        Some(carryover[carryover.len() - need].as_str())
                    } else {
                        None
                    }
                };
                if prev_artist == Some(t.artist_key.as_str()) {
                    total += 1_000_000.0 / (back as f64);
                }
            }
        }
    }
    total
}

fn slot_cost(
    t: &PlannedTrack,
    target_chill: Option<f64>,
    recent_artists: &VecDeque<String>,
    seed: u64,
    slot: usize,
) -> f64 {
    // Huge penalty for violating artist separation (recency-weighted so even if forced,
    // we pick the artist heard longest ago)
    let artist_penalty = if let Some(pos) = recent_artists
        .iter()
        .rev()
        .position(|a| a == &t.artist_key)
    {
        10_000.0 / (pos as f64 + 1.0)
    } else {
        0.0
    };

    let curve_cost = match target_chill {
        Some(target) => (t.record.chill_score - target).abs(),
        None => {
            if seed != 0 {
                deterministic_jitter(&t.record.content_hash, seed.wrapping_add(slot as u64)) * 20.0
            } else {
                t.fit.stretch_pct.abs() * 2.0
            }
        }
    };

    artist_penalty + curve_cost
}

fn deterministic_jitter(hash_hex: &str, seed: u64) -> f64 {
    let mut h = seed ^ 0x9E37_79B9_7F4A_7C15;
    for b in hash_hex.bytes().take(16) {
        h ^= b as u64;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
    }
    ((h >> 11) as f64) / ((1u64 << 53) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::TrackOverride;

    fn mock_track(hash: &str, artist: &str, bpm: f64, dur: f64, chill: f64) -> TrackRecord {
        TrackRecord {
            content_hash: hash.to_string(),
            path: format!("music/{artist} - {hash}.mp3"),
            filename: format!("{artist} - {hash}"),
            artist: Some(artist.to_string()),
            title: Some(hash.to_string()),
            album: None,
            tag_genre: None,
            duration_sec: dur,
            energy_db: -10.0,
            dynamic_range_db: 8.0,
            spectral_centroid_hz: 1800.0,
            onset_density_hz: 3.0,
            acoustic_chill_score: chill,
            genre_primary: Some("Drum n Bass".to_string()),
            genre_parent: Some("Electronic".to_string()),
            genre_top: vec![("Electronic---Drum n Bass".to_string(), 0.9)],
            mood_relaxed: Some(chill / 100.0),
            mood_aggressive: Some(1.0 - chill / 100.0),
            chill_score: chill,
            grid: BeatGrid {
                source_bpm: bpm,
                beat_period_sec: 60.0 / bpm,
                beat_origin_sec: 0.0,
                downbeat_origin_sec: 0.0,
                beats_per_bar: 4,
                downbeat_confidence: 0.99,
                num_beats: 400,
                num_downbeats: 100,
                grid_coverage: 0.96,
                median_residual_ms: 6.0,
                p95_residual_ms: 14.0,
                drift_std_ms: 5.0,
                raw_beats: vec![],
                raw_downbeats: vec![],
            },
            overrides: TrackOverride::default(),
        }
    }

    #[test]
    fn test_parse_duration() {
        assert_eq!(parse_duration_sec("45m").unwrap(), 2700.0);
        assert_eq!(parse_duration_sec("1h15m").unwrap(), 4500.0);
        assert_eq!(parse_duration_sec("90s").unwrap(), 90.0);
        assert_eq!(parse_duration_sec("30").unwrap(), 1800.0);
    }

    #[test]
    fn test_artist_separation_and_build_curve() {
        let lib = vec![
            mock_track("a1", "Sub Focus", 174.0, 200.0, 80.0),
            mock_track("a2", "Sub Focus, Wilkinson", 174.0, 200.0, 75.0),
            mock_track("b1", "Luude", 172.0, 200.0, 50.0),
            mock_track("c1", "Chase & Status", 174.0, 200.0, 25.0),
        ];
        let mut used = HashSet::new();
        let criteria = SelectionCriteria {
            target_spm: 168.0,
            target_duration_sec: None,
            max_tracks: None,
            max_stretch: 6.0,
            approved_only: false,
            half_time_only: false,
            include_genres: vec![],
            exclude_genres: vec![],
            chill_min: None,
            chill_max: None,
            search: None,
            curve: EnergyCurve::Build,
            min_artist_gap: 1,
            crossfade_bars: 4,
            seed: None,
            forced_mult: None,
            allow_unstable: false,
        };

        let ordered = select_and_order_tracks(&lib, &criteria, &mut used, &[]);
        assert_eq!(ordered.len(), 4);
        // First track should be chillest (80.0), and no two Sub Focus tracks adjacent
        assert_eq!(ordered[0].record.content_hash, "a1");
        assert_ne!(ordered[1].artist_key, "sub focus");
        // Final track should be most intense (25.0)
        assert_eq!(ordered[3].record.content_hash, "c1");
    }
}
