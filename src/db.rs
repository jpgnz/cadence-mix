use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;

use crate::genre::GenrePrediction;
use crate::grid::BeatGrid;
use crate::vibe::{AcousticVibe, TrackMetadata, combine_chill_score};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ReviewStatus {
    Pending,
    Approved,
    Rejected,
}

impl ReviewStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            ReviewStatus::Pending => "pending",
            ReviewStatus::Approved => "approved",
            ReviewStatus::Rejected => "rejected",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ReviewStatus::Pending => "PENDING",
            ReviewStatus::Approved => "APPROVED",
            ReviewStatus::Rejected => "REJECTED",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "approved" => ReviewStatus::Approved,
            "rejected" => ReviewStatus::Rejected,
            _ => ReviewStatus::Pending,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TrackOverride {
    pub review_status: ReviewStatus,
    pub forced_mult: Option<f64>,
    pub phase_nudge_ms: f64,
    pub downbeat_shift_beats: i64,
    pub preferred_perc: Option<String>,
    pub notes: Option<String>,
}

impl Default for TrackOverride {
    fn default() -> Self {
        Self {
            review_status: ReviewStatus::Pending,
            forced_mult: None,
            phase_nudge_ms: 0.0,
            downbeat_shift_beats: 0,
            preferred_perc: None,
            notes: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TrackRecord {
    pub content_hash: String,
    pub path: String,
    pub filename: String,
    pub artist: Option<String>,
    pub title: Option<String>,
    pub album: Option<String>,
    pub tag_genre: Option<String>,
    pub duration_sec: f64,
    pub energy_db: f64,
    pub dynamic_range_db: f64,
    pub spectral_centroid_hz: f64,
    pub onset_density_hz: f64,
    pub acoustic_chill_score: f64,
    pub genre_primary: Option<String>,
    pub genre_parent: Option<String>,
    pub genre_top: Vec<(String, f32)>,
    pub mood_relaxed: Option<f64>,
    pub mood_aggressive: Option<f64>,
    /// Unified Zone-2 chill score (0..100), combining neural mood + acoustic descriptors.
    pub chill_score: f64,
    pub grid: BeatGrid,
    pub overrides: TrackOverride,
}

impl TrackRecord {
    pub fn short_id(&self) -> &str {
        &self.content_hash[..self.content_hash.len().min(8)]
    }

    /// Best human-readable genre label: neural Discogs primary subgenre if present, else embedded tag.
    pub fn display_genre(&self) -> &str {
        if let Some(ref g) = self.genre_primary
            && !g.is_empty()
        {
            return g.as_str();
        }
        if let Some(ref tg) = self.tag_genre
            && !tg.is_empty()
        {
            return tg.as_str();
        }
        "-"
    }

    /// Check if any detected or embedded genre label matches a case-insensitive substring query.
    pub fn matches_genre(&self, query_lower: &str) -> bool {
        if let Some(ref g) = self.genre_primary
            && g.to_ascii_lowercase().contains(query_lower)
        {
            return true;
        }
        if let Some(ref g) = self.genre_parent
            && g.to_ascii_lowercase().contains(query_lower)
        {
            return true;
        }
        if let Some(ref tg) = self.tag_genre
            && tg.to_ascii_lowercase().contains(query_lower)
        {
            return true;
        }
        self.genre_top
            .iter()
            .any(|(lbl, _)| lbl.to_ascii_lowercase().contains(query_lower))
    }

    /// Return a `BeatGrid` with user overrides (`phase_nudge_ms` and `downbeat_shift_beats`) applied.
    pub fn effective_grid(&self) -> BeatGrid {
        let mut g = self.grid.clone();
        let nudge_sec = self.overrides.phase_nudge_ms / 1000.0;
        let period = g.beat_period_sec;
        let bar_sec = period * g.beats_per_bar as f64;

        g.beat_origin_sec = (g.beat_origin_sec + nudge_sec).rem_euclid(period);
        let shift_sec = (self.overrides.downbeat_shift_beats as f64) * period;
        g.downbeat_origin_sec = (g.downbeat_origin_sec + nudge_sec + shift_sec).rem_euclid(bar_sec);
        g
    }
}

pub struct LibraryDb {
    conn: Connection,
}

impl LibraryDb {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)
            .with_context(|| format!("Failed to open SQLite library at {}", path.display()))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA foreign_keys = ON;
             CREATE TABLE IF NOT EXISTS tracks (
                 content_hash        TEXT PRIMARY KEY,
                 path                TEXT NOT NULL,
                 filename            TEXT NOT NULL,
                 duration_sec        REAL NOT NULL,
                 source_bpm          REAL NOT NULL,
                 beat_period_sec     REAL NOT NULL,
                 beat_origin_sec     REAL NOT NULL,
                 downbeat_origin_sec REAL NOT NULL,
                 beats_per_bar       INTEGER NOT NULL,
                 downbeat_confidence REAL NOT NULL,
                 num_beats           INTEGER NOT NULL,
                 num_downbeats       INTEGER NOT NULL,
                 grid_coverage       REAL NOT NULL,
                 median_residual_ms  REAL NOT NULL,
                 p95_residual_ms     REAL NOT NULL,
                 drift_std_ms        REAL NOT NULL,
                 energy_db           REAL NOT NULL,
                 raw_beats_json      TEXT NOT NULL,
                 raw_downbeats_json  TEXT NOT NULL,
                 analyzed_at         INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS overrides (
                 content_hash         TEXT PRIMARY KEY REFERENCES tracks(content_hash) ON DELETE CASCADE,
                 review_status        TEXT NOT NULL DEFAULT 'pending',
                 forced_mult          REAL,
                 phase_nudge_ms       REAL NOT NULL DEFAULT 0.0,
                 downbeat_shift_beats INTEGER NOT NULL DEFAULT 0,
                 preferred_perc       TEXT,
                 notes                TEXT,
                 updated_at           INTEGER NOT NULL
             );",
        )?;

        // Idempotent schema migrations for metadata, acoustic vibe, and neural genre/mood columns.
        let migrations = [
            "ALTER TABLE tracks ADD COLUMN artist TEXT",
            "ALTER TABLE tracks ADD COLUMN title TEXT",
            "ALTER TABLE tracks ADD COLUMN album TEXT",
            "ALTER TABLE tracks ADD COLUMN tag_genre TEXT",
            "ALTER TABLE tracks ADD COLUMN dynamic_range_db REAL NOT NULL DEFAULT 8.0",
            "ALTER TABLE tracks ADD COLUMN spectral_centroid_hz REAL NOT NULL DEFAULT 1800.0",
            "ALTER TABLE tracks ADD COLUMN onset_density_hz REAL NOT NULL DEFAULT 2.5",
            "ALTER TABLE tracks ADD COLUMN acoustic_chill_score REAL NOT NULL DEFAULT 50.0",
            "ALTER TABLE tracks ADD COLUMN genre_primary TEXT",
            "ALTER TABLE tracks ADD COLUMN genre_parent TEXT",
            "ALTER TABLE tracks ADD COLUMN genre_top_json TEXT",
            "ALTER TABLE tracks ADD COLUMN mood_relaxed REAL",
            "ALTER TABLE tracks ADD COLUMN mood_aggressive REAL",
            "ALTER TABLE tracks ADD COLUMN chill_score REAL NOT NULL DEFAULT 50.0",
        ];
        for sql in migrations {
            let _ = conn.execute(sql, []);
        }

        Ok(Self { conn })
    }

    pub fn has_hash(&self, content_hash: &str) -> Result<bool> {
        let found: Option<i64> = self
            .conn
            .query_row(
                "SELECT 1 FROM tracks WHERE content_hash = ?1",
                params![content_hash],
                |row| row.get(0),
            )
            .optional()?;
        Ok(found.is_some())
    }

    /// Update stored path if file moved/exists at a cleaner path.
    pub fn update_path_if_missing(&self, content_hash: &str, new_path: &Path) -> Result<()> {
        let existing: Option<String> = self
            .conn
            .query_row(
                "SELECT path FROM tracks WHERE content_hash = ?1",
                params![content_hash],
                |row| row.get(0),
            )
            .optional()?;
        if let Some(old) = existing
            && !Path::new(&old).exists()
            && new_path.exists()
        {
            let filename = new_path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| new_path.display().to_string());
            self.conn.execute(
                "UPDATE tracks SET path = ?1, filename = ?2 WHERE content_hash = ?3",
                params![new_path.display().to_string(), filename, content_hash],
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_track(
        &self,
        content_hash: &str,
        path: &Path,
        duration_sec: f64,
        meta: &TrackMetadata,
        vibe: &AcousticVibe,
        genre: Option<&GenrePrediction>,
        grid: &BeatGrid,
    ) -> Result<()> {
        let filename = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        let raw_beats_json = serde_json::to_string(&grid.raw_beats)?;
        let raw_downbeats_json = serde_json::to_string(&grid.raw_downbeats)?;
        let now = unix_now();

        let genre_primary = genre.map(|g| g.primary_genre.as_str());
        let genre_parent = genre.map(|g| g.parent_genre.as_str());
        let genre_top_json = genre
            .map(|g| serde_json::to_string(&g.top_genres))
            .transpose()?;
        let mood_relaxed = genre.map(|g| g.mood_relaxed);
        let mood_aggressive = genre.map(|g| g.mood_aggressive);
        let chill_score = combine_chill_score(
            vibe.acoustic_chill_score,
            mood_relaxed,
            mood_aggressive,
        );

        self.conn.execute(
            "INSERT INTO tracks (
                content_hash, path, filename, duration_sec,
                source_bpm, beat_period_sec, beat_origin_sec, downbeat_origin_sec,
                beats_per_bar, downbeat_confidence, num_beats, num_downbeats,
                grid_coverage, median_residual_ms, p95_residual_ms, drift_std_ms,
                energy_db, raw_beats_json, raw_downbeats_json, analyzed_at,
                artist, title, album, tag_genre,
                dynamic_range_db, spectral_centroid_hz, onset_density_hz, acoustic_chill_score,
                genre_primary, genre_parent, genre_top_json, mood_relaxed, mood_aggressive, chill_score
            ) VALUES (
                ?1, ?2, ?3, ?4,
                ?5, ?6, ?7, ?8,
                ?9, ?10, ?11, ?12,
                ?13, ?14, ?15, ?16,
                ?17, ?18, ?19, ?20,
                ?21, ?22, ?23, ?24,
                ?25, ?26, ?27, ?28,
                ?29, ?30, ?31, ?32, ?33, ?34
            )
            ON CONFLICT(content_hash) DO UPDATE SET
                path = excluded.path,
                filename = excluded.filename,
                duration_sec = excluded.duration_sec,
                source_bpm = excluded.source_bpm,
                beat_period_sec = excluded.beat_period_sec,
                beat_origin_sec = excluded.beat_origin_sec,
                downbeat_origin_sec = excluded.downbeat_origin_sec,
                beats_per_bar = excluded.beats_per_bar,
                downbeat_confidence = excluded.downbeat_confidence,
                num_beats = excluded.num_beats,
                num_downbeats = excluded.num_downbeats,
                grid_coverage = excluded.grid_coverage,
                median_residual_ms = excluded.median_residual_ms,
                p95_residual_ms = excluded.p95_residual_ms,
                drift_std_ms = excluded.drift_std_ms,
                energy_db = excluded.energy_db,
                raw_beats_json = excluded.raw_beats_json,
                raw_downbeats_json = excluded.raw_downbeats_json,
                analyzed_at = excluded.analyzed_at,
                artist = excluded.artist,
                title = excluded.title,
                album = excluded.album,
                tag_genre = excluded.tag_genre,
                dynamic_range_db = excluded.dynamic_range_db,
                spectral_centroid_hz = excluded.spectral_centroid_hz,
                onset_density_hz = excluded.onset_density_hz,
                acoustic_chill_score = excluded.acoustic_chill_score,
                genre_primary = excluded.genre_primary,
                genre_parent = excluded.genre_parent,
                genre_top_json = excluded.genre_top_json,
                mood_relaxed = excluded.mood_relaxed,
                mood_aggressive = excluded.mood_aggressive,
                chill_score = excluded.chill_score",
            params![
                content_hash,
                path.display().to_string(),
                filename,
                duration_sec,
                grid.source_bpm,
                grid.beat_period_sec,
                grid.beat_origin_sec,
                grid.downbeat_origin_sec,
                grid.beats_per_bar as i64,
                grid.downbeat_confidence,
                grid.num_beats as i64,
                grid.num_downbeats as i64,
                grid.grid_coverage,
                grid.median_residual_ms,
                grid.p95_residual_ms,
                grid.drift_std_ms,
                vibe.energy_db,
                raw_beats_json,
                raw_downbeats_json,
                now,
                meta.artist,
                meta.title,
                meta.album,
                meta.tag_genre,
                vibe.dynamic_range_db,
                vibe.spectral_centroid_hz,
                vibe.onset_density_hz,
                vibe.acoustic_chill_score,
                genre_primary,
                genre_parent,
                genre_top_json,
                mood_relaxed,
                mood_aggressive,
                chill_score,
            ],
        )?;
        Ok(())
    }

    /// Update only metadata, acoustic vibe, and neural genre/mood fields on an already-scanned track
    /// (avoids re-running Beat This!).
    pub fn update_vibe_and_genre(
        &self,
        content_hash: &str,
        meta: &TrackMetadata,
        vibe: &AcousticVibe,
        genre: Option<&GenrePrediction>,
    ) -> Result<()> {
        let genre_primary = genre.map(|g| g.primary_genre.as_str());
        let genre_parent = genre.map(|g| g.parent_genre.as_str());
        let genre_top_json = genre
            .map(|g| serde_json::to_string(&g.top_genres))
            .transpose()?;
        let mood_relaxed = genre.map(|g| g.mood_relaxed);
        let mood_aggressive = genre.map(|g| g.mood_aggressive);
        let chill_score = combine_chill_score(
            vibe.acoustic_chill_score,
            mood_relaxed,
            mood_aggressive,
        );

        self.conn.execute(
            "UPDATE tracks SET
                artist = ?1,
                title = ?2,
                album = ?3,
                tag_genre = ?4,
                energy_db = ?5,
                dynamic_range_db = ?6,
                spectral_centroid_hz = ?7,
                onset_density_hz = ?8,
                acoustic_chill_score = ?9,
                genre_primary = ?10,
                genre_parent = ?11,
                genre_top_json = ?12,
                mood_relaxed = ?13,
                mood_aggressive = ?14,
                chill_score = ?15
            WHERE content_hash = ?16",
            params![
                meta.artist,
                meta.title,
                meta.album,
                meta.tag_genre,
                vibe.energy_db,
                vibe.dynamic_range_db,
                vibe.spectral_centroid_hz,
                vibe.onset_density_hz,
                vibe.acoustic_chill_score,
                genre_primary,
                genre_parent,
                genre_top_json,
                mood_relaxed,
                mood_aggressive,
                chill_score,
                content_hash,
            ],
        )?;
        Ok(())
    }

    pub fn set_override(&self, content_hash: &str, ov: &TrackOverride) -> Result<()> {
        let now = unix_now();
        self.conn.execute(
            "INSERT INTO overrides (
                content_hash, review_status, forced_mult, phase_nudge_ms,
                downbeat_shift_beats, preferred_perc, notes, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
            ON CONFLICT(content_hash) DO UPDATE SET
                review_status = excluded.review_status,
                forced_mult = excluded.forced_mult,
                phase_nudge_ms = excluded.phase_nudge_ms,
                downbeat_shift_beats = excluded.downbeat_shift_beats,
                preferred_perc = excluded.preferred_perc,
                notes = excluded.notes,
                updated_at = excluded.updated_at",
            params![
                content_hash,
                ov.review_status.as_str(),
                ov.forced_mult,
                ov.phase_nudge_ms,
                ov.downbeat_shift_beats,
                ov.preferred_perc,
                ov.notes,
                now,
            ],
        )?;
        Ok(())
    }

    pub fn get_by_hash(&self, content_hash: &str) -> Result<Option<TrackRecord>> {
        let mut stmt = self
            .conn
            .prepare(&format!("{SELECT_JOIN_SQL} WHERE t.content_hash = ?1"))?;
        let rec = stmt.query_row(params![content_hash], row_to_record).optional()?;
        Ok(rec)
    }

    pub fn list_all(&self) -> Result<Vec<TrackRecord>> {
        let mut stmt = self
            .conn
            .prepare(&format!("{SELECT_JOIN_SQL} ORDER BY t.filename COLLATE NOCASE ASC"))?;
        let rows = stmt.query_map([], row_to_record)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Resolve a user track query by hash prefix, exact path, or case-insensitive filename substring.
    pub fn find_tracks(&self, query: &str) -> Result<Vec<TrackRecord>> {
        let all = self.list_all()?;
        let q_low = query.to_ascii_lowercase();

        let hash_matches: Vec<TrackRecord> = all
            .iter()
            .filter(|t| t.content_hash.starts_with(&q_low))
            .cloned()
            .collect();
        if !hash_matches.is_empty() {
            return Ok(hash_matches);
        }

        let path_matches: Vec<TrackRecord> = all
            .iter()
            .filter(|t| t.path == query)
            .cloned()
            .collect();
        if !path_matches.is_empty() {
            return Ok(path_matches);
        }

        let sub_matches: Vec<TrackRecord> = all
            .into_iter()
            .filter(|t| {
                t.filename.to_ascii_lowercase().contains(&q_low)
                    || t.path.to_ascii_lowercase().contains(&q_low)
            })
            .collect();
        Ok(sub_matches)
    }

    pub fn resolve_single(&self, query: &str) -> Result<TrackRecord> {
        let matches = self.find_tracks(query)?;
        match matches.len() {
            0 => bail!("No track in library matching `{query}` (run `cadence-mix scan` first)"),
            1 => Ok(matches.into_iter().next().unwrap()),
            n => {
                let preview: Vec<String> = matches
                    .iter()
                    .take(6)
                    .map(|t| format!("  {}  {}", t.short_id(), t.filename))
                    .collect();
                bail!(
                    "Query `{query}` matched {n} tracks; be more specific or use the 8-char ID:\n{}",
                    preview.join("\n")
                );
            }
        }
    }
}

const SELECT_JOIN_SQL: &str = "
SELECT
    t.content_hash, t.path, t.filename, t.duration_sec,
    t.source_bpm, t.beat_period_sec, t.beat_origin_sec, t.downbeat_origin_sec,
    t.beats_per_bar, t.downbeat_confidence, t.num_beats, t.num_downbeats,
    t.grid_coverage, t.median_residual_ms, t.p95_residual_ms, t.drift_std_ms,
    t.energy_db, t.raw_beats_json, t.raw_downbeats_json,
    COALESCE(o.review_status, 'pending'),
    o.forced_mult,
    COALESCE(o.phase_nudge_ms, 0.0),
    COALESCE(o.downbeat_shift_beats, 0),
    o.preferred_perc,
    o.notes,
    t.artist, t.title, t.album, t.tag_genre,
    t.dynamic_range_db, t.spectral_centroid_hz, t.onset_density_hz, t.acoustic_chill_score,
    t.genre_primary, t.genre_parent, t.genre_top_json, t.mood_relaxed, t.mood_aggressive, t.chill_score
FROM tracks t
LEFT JOIN overrides o ON o.content_hash = t.content_hash
";

fn row_to_record(row: &rusqlite::Row<'_>) -> rusqlite::Result<TrackRecord> {
    let raw_beats_json: String = row.get(17)?;
    let raw_downbeats_json: String = row.get(18)?;
    let raw_beats: Vec<f64> = serde_json::from_str(&raw_beats_json).unwrap_or_default();
    let raw_downbeats: Vec<f64> = serde_json::from_str(&raw_downbeats_json).unwrap_or_default();

    let grid = BeatGrid {
        source_bpm: row.get(4)?,
        beat_period_sec: row.get(5)?,
        beat_origin_sec: row.get(6)?,
        downbeat_origin_sec: row.get(7)?,
        beats_per_bar: row.get::<_, i64>(8)?.max(1) as usize,
        downbeat_confidence: row.get(9)?,
        num_beats: row.get::<_, i64>(10)?.max(0) as usize,
        num_downbeats: row.get::<_, i64>(11)?.max(0) as usize,
        grid_coverage: row.get(12)?,
        median_residual_ms: row.get(13)?,
        p95_residual_ms: row.get(14)?,
        drift_std_ms: row.get(15)?,
        raw_beats,
        raw_downbeats,
    };

    let review_str: String = row.get(19)?;
    let overrides = TrackOverride {
        review_status: ReviewStatus::parse(&review_str),
        forced_mult: row.get(20)?,
        phase_nudge_ms: row.get(21)?,
        downbeat_shift_beats: row.get(22)?,
        preferred_perc: row.get(23)?,
        notes: row.get(24)?,
    };

    let genre_top_json: Option<String> = row.get(35)?;
    let genre_top: Vec<(String, f32)> = genre_top_json
        .as_deref()
        .and_then(|s| serde_json::from_str(s).ok())
        .unwrap_or_default();

    Ok(TrackRecord {
        content_hash: row.get(0)?,
        path: row.get(1)?,
        filename: row.get(2)?,
        duration_sec: row.get(3)?,
        energy_db: row.get(16)?,
        artist: row.get(25)?,
        title: row.get(26)?,
        album: row.get(27)?,
        tag_genre: row.get(28)?,
        dynamic_range_db: row.get(29)?,
        spectral_centroid_hz: row.get(30)?,
        onset_density_hz: row.get(31)?,
        acoustic_chill_score: row.get(32)?,
        genre_primary: row.get(33)?,
        genre_parent: row.get(34)?,
        genre_top,
        mood_relaxed: row.get(36)?,
        mood_aggressive: row.get(37)?,
        chill_score: row.get(38)?,
        grid,
        overrides,
    })
}

pub fn default_db_path() -> PathBuf {
    PathBuf::from("library.db")
}

/// Fast streaming BLAKE3 content hash of an audio file.
pub fn hash_file(path: &Path) -> Result<String> {
    let f = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
    let mut reader = BufReader::with_capacity(64 * 1024, f);
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().to_hex().to_string())
}

fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn test_db_roundtrip_and_overrides() {
        let tmp = TempDir::new().unwrap();
        let db = LibraryDb::open(&tmp.path().join("test.db")).unwrap();

        let grid = BeatGrid {
            source_bpm: 84.0,
            beat_period_sec: 60.0 / 84.0,
            beat_origin_sec: 0.100,
            downbeat_origin_sec: 0.100,
            beats_per_bar: 4,
            downbeat_confidence: 0.98,
            num_beats: 160,
            num_downbeats: 40,
            grid_coverage: 0.96,
            median_residual_ms: 6.2,
            p95_residual_ms: 14.0,
            drift_std_ms: 4.5,
            raw_beats: vec![0.1, 0.814],
            raw_downbeats: vec![0.1],
        };
        let meta = TrackMetadata {
            artist: Some("Bonobo".into()),
            title: Some("Cirrus".into()),
            album: Some("The North Borders".into()),
            tag_genre: None,
        };
        let vibe = AcousticVibe {
            energy_db: -15.5,
            dynamic_range_db: 11.2,
            spectral_centroid_hz: 1350.0,
            onset_density_hz: 1.8,
            acoustic_chill_score: 76.0,
        };
        let genre = GenrePrediction {
            primary_genre: "Downtempo".into(),
            parent_genre: "Electronic".into(),
            top_genres: vec![("Electronic---Downtempo".into(), 0.82)],
            mood_relaxed: 0.88,
            mood_aggressive: 0.04,
        };

        db.upsert_track(
            "abcd1234deadbeef",
            Path::new("music/chill.mp3"),
            180.0,
            &meta,
            &vibe,
            Some(&genre),
            &grid,
        )
        .unwrap();
        assert!(db.has_hash("abcd1234deadbeef").unwrap());

        db.set_override(
            "abcd1234deadbeef",
            &TrackOverride {
                review_status: ReviewStatus::Approved,
                forced_mult: Some(2.0),
                phase_nudge_ms: 15.0,
                downbeat_shift_beats: 1,
                preferred_perc: Some("metronome".into()),
                notes: Some("great chill half-time".into()),
            },
        )
        .unwrap();

        let rec = db.resolve_single("abcd1234").unwrap();
        assert_eq!(rec.overrides.review_status, ReviewStatus::Approved);
        assert_eq!(rec.overrides.forced_mult, Some(2.0));
        assert_eq!(rec.display_genre(), "Downtempo");
        assert!(rec.matches_genre("downtempo"));
        assert!(rec.matches_genre("electronic"));
        assert!(rec.chill_score > 80.0);
        let eff = rec.effective_grid();
        assert!((eff.beat_origin_sec - 0.115).abs() < 1e-6);
        assert!((eff.downbeat_origin_sec - (0.115 + 60.0 / 84.0)).abs() < 1e-6);
    }
}
