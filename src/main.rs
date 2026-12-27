mod analyzer;
mod audio;
mod audit;
mod db;
mod genre;
mod grid;
mod mix;
mod percussion;
mod planner;
mod profile;
mod warp;
mod vibe;

use std::collections::{BTreeSet, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use walkdir::WalkDir;

use crate::analyzer::{Analyzer, check_external_tools, default_models_dir, download_models};
use crate::audio::AudioBuffer;
use crate::audit::{AuditConfig, render_audit_excerpts, run_interactive_audit};
use crate::db::{LibraryDb, ReviewStatus, TrackRecord, default_db_path, hash_file};
use crate::genre::{GenreClassifier, GenrePrediction, download_genre_models};
use crate::grid::{BeatGrid, CadenceFit, QaStatus};
use crate::mix::{
    CompiledMix, MixConfig, TrackExportMeta, compile_continuous_mix, export_individual_tracks,
    master_to_mp3, stitch_segments,
};
use crate::percussion::{MetroPattern, PercOptions, PercPreset};
use crate::planner::{
    EnergyCurve, PlannedTrack, SelectionCriteria, parse_duration_sec, select_and_order_tracks,
};
use crate::profile::{OutputMode, load_profile, write_example_profiles};
use crate::vibe::{
    AcousticVibe, TrackMetadata, analyze_acoustic_vibe, combine_chill_score, read_embedded_metadata,
};
use crate::warp::{WarpMode, WarpedTrack, warp_and_verify};

#[derive(Parser)]
#[command(
    name = "cadence-mix",
    version,
    about = "Analyze local audio, warp tracks to a target running cadence, and compile tempo-locked MP3 mixes"
)]
struct Cli {
    /// Directory containing Beat This! and Discogs-EffNet ONNX model files
    #[arg(long, global = true)]
    models_dir: Option<PathBuf>,

    /// Path to SQLite verified track library
    #[arg(long, global = true)]
    db: Option<PathBuf>,

    /// Use the smaller ~10 MB beat_this_small.onnx model instead of full FP32 beat_this.onnx
    #[arg(long, global = true, default_value_t = false)]
    small_model: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ReportFilter {
    All,
    Compatible,
    Green,
    Approved,
    Pending,
    Rejected,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ReportSort {
    Name,
    Bpm,
    Stretch,
    /// Lowest median RMS dBFS first
    Energy,
    /// Highest unified Zone-2 chill score (0..100) first
    Chill,
    Genre,
}

#[derive(Subcommand)]
enum ProfileSubcommand {
    /// Create example TOML workout profiles (Zone-2 Chill 45m, Steady 60m, Segmented Progression 55m)
    Init {
        /// Destination directory for example profiles
        #[arg(long, default_value = "profiles")]
        dir: PathBuf,
    },
}

#[derive(Subcommand)]
enum Commands {
    /// Download Beat This! and Discogs-EffNet genre/mood ONNX weights and check ffmpeg / rubberband-r3
    Init {
        /// Skip downloading Discogs-EffNet genre & mood ONNX models (~19 MB)
        #[arg(long, default_value_t = false)]
        no_genre_models: bool,
    },

    /// Recursively scan audio files, deduplicate by content hash, analyze beats + genre + chill vibe, and cache in SQLite
    Scan {
        /// Audio files or directories to scan recursively
        #[arg(required = true)]
        inputs: Vec<PathBuf>,

        /// Re-analyze tracks even if their content hash is already cached in SQLite
        #[arg(long, default_value_t = false)]
        rescan: bool,

        /// Skip neural genre/mood classification (still computes acoustic chill score & embedded tags)
        #[arg(long, default_value_t = false)]
        no_genre: bool,

        /// Optional max number of new tracks to analyze in this run
        #[arg(long)]
        limit: Option<usize>,

        /// Parallel worker threads (defaults to min(cpu_threads / 2, 8))
        #[arg(short = 'j', long)]
        jobs: Option<usize>,
    },

    /// Enrich already-scanned tracks in SQLite with embedded metadata, acoustic chill descriptors, and Discogs-EffNet genre/mood
    Tag {
        /// Re-tag all tracks even if genre_primary is already populated
        #[arg(long, default_value_t = false)]
        force: bool,

        /// Optional max number of tracks to tag in this run
        #[arg(long)]
        limit: Option<usize>,

        /// Parallel worker threads (defaults to min(cpu_threads / 2, 8))
        #[arg(short = 'j', long)]
        jobs: Option<usize>,
    },

    /// Print an instant QA, genre & chill-vibe report table from the SQLite library
    Report {
        /// Target running cadence in steps per minute (spm)
        #[arg(long, default_value_t = 168.0)]
        spm: f64,

        /// Maximum acceptable tempo stretch percentage
        #[arg(long, default_value_t = 6.0)]
        max_stretch: f64,

        /// Filter rows by QA or review status
        #[arg(long, value_enum, default_value_t = ReportFilter::All)]
        filter: ReportFilter,

        /// Show only half-time (2x) tracks (e.g., ~80-88 BPM chill tracks mapped to 160-176 spm)
        #[arg(long, default_value_t = false)]
        half_time_only: bool,

        /// Filter by detected or embedded genre substring (comma-separated allowed)
        #[arg(long)]
        genre: Option<String>,

        /// Minimum chill score (0..100)
        #[arg(long)]
        chill_min: Option<f64>,

        /// Maximum chill score (0..100)
        #[arg(long)]
        chill_max: Option<f64>,

        /// Sort order
        #[arg(long, value_enum, default_value_t = ReportSort::Stretch)]
        sort: ReportSort,

        /// Optional case-insensitive filename substring filter
        #[arg(long)]
        search: Option<String>,

        /// Optional JSON output path
        #[arg(long)]
        json: Option<PathBuf>,
    },

    /// Interactive 1-key click-audition workflow (or export audition excerpts with --render-dir)
    Audit {
        /// Optional track query (8-char hash ID or filename substring). Omit to audit all matching tracks.
        query: Option<String>,

        /// Target running cadence in steps per minute (spm)
        #[arg(long, default_value_t = 168.0)]
        spm: f64,

        /// Maximum acceptable stretch percentage when selecting tracks to audit
        #[arg(long, default_value_t = 6.0)]
        max_stretch: f64,

        /// Only audit tracks with status PENDING
        #[arg(long, default_value_t = false)]
        pending: bool,

        /// Include tracks outside --max-stretch as well
        #[arg(long, default_value_t = false)]
        all_bpm: bool,

        /// Metronome / percussion preset to audition with
        #[arg(long, value_enum, default_value_t = PercPreset::Metronome)]
        perc: PercPreset,

        /// Metronome subdivision pattern
        #[arg(long, value_enum, default_value_t = MetroPattern::Auto)]
        metro_pattern: MetroPattern,

        /// Metronome level relative to music RMS in dB
        #[arg(long, default_value_t = -15.0)]
        perc_db: f32,

        /// Excerpt duration in seconds
        #[arg(long, default_value_t = 12.0)]
        excerpt_sec: f64,

        /// Start with Rubber Band R3 warped preview enabled (can also toggle live with [w])
        #[arg(long, default_value_t = true)]
        warp: bool,

        /// Export 4 click-mixed WAV excerpts (intro/mid/breakdown/outro) to this directory instead of interactive playback
        #[arg(long)]
        render_dir: Option<PathBuf>,
    },

    /// Approve a track in SQLite with optional multiplier / phase / downbeat / preset overrides
    Approve {
        /// Track 8-char hash ID or filename substring
        query: String,

        /// Override cadence multiplier: 0.5, 1.0, 2.0 (omit to keep current, or pass --auto-mult to reset)
        #[arg(long)]
        mult: Option<f64>,

        /// Clear any forced multiplier override back to automatic
        #[arg(long, default_value_t = false)]
        auto_mult: bool,

        /// Phase nudge in milliseconds (positive delays beats/clicks, negative advances)
        #[arg(long)]
        nudge_ms: Option<f64>,

        /// Shift Bar-1 downbeat forward by N beats
        #[arg(long)]
        shift_downbeat: Option<i64>,

        /// Preferred metronome/percussion preset for this track
        #[arg(long, value_enum)]
        perc: Option<PercPreset>,

        /// Optional notes
        #[arg(long)]
        notes: Option<String>,
    },

    /// Mark a track as rejected in SQLite
    Reject {
        /// Track 8-char hash ID or filename substring
        query: String,

        /// Optional reason/notes
        #[arg(long)]
        notes: Option<String>,
    },

    /// Manage declarative TOML workout profiles
    Profile {
        #[command(subcommand)]
        action: ProfileSubcommand,
    },

    /// Compile a declarative TOML workout profile (fixed-cadence or segmented warm-up -> main -> finish)
    Compile {
        /// Path to TOML workout profile (create examples with `cadence-mix profile init`)
        profile: PathBuf,

        /// Print the planned workout timeline without warping or encoding audio
        #[arg(long, default_value_t = false)]
        dry_run: bool,

        /// Override output MP3 path (continuous mode) or directory (tracks mode)
        #[arg(short, long)]
        out: Option<PathBuf>,

        /// Override output mode (`continuous` or `tracks`)
        #[arg(long, value_enum)]
        output_mode: Option<OutputMode>,

        /// Deterministic shuffle seed for fresh track orderings
        #[arg(long)]
        seed: Option<u64>,

        /// Optional excerpt duration per track in seconds (for rapid auditioning of multi-segment profiles)
        #[arg(long)]
        excerpt_sec: Option<f64>,

        /// Skip post-warp Beat This! re-verification
        #[arg(long, default_value_t = false)]
        skip_recheck: bool,

        /// Optional directory to save dry_mix.wav and perc_stem.wav (continuous mode only)
        #[arg(long)]
        keep_stems: Option<PathBuf>,
    },

    /// Stateless one-off analysis of specific files without writing to SQLite
    Analyze {
        /// Audio files or directories to analyze
        #[arg(required = true)]
        inputs: Vec<PathBuf>,

        /// Target running cadence in steps per minute (spm)
        #[arg(long, default_value_t = 168.0)]
        spm: f64,

        /// Maximum acceptable tempo stretch percentage
        #[arg(long, default_value_t = 6.0)]
        max_stretch: f64,

        /// Limit number of files analyzed
        #[arg(long)]
        limit: Option<usize>,

        /// Optional JSON output path
        #[arg(long)]
        json: Option<PathBuf>,
    },

    /// Compile tracks (from files or SQLite library) into a continuous beat-locked MP3 or per-track MP3s + .m3u
    Mix(Box<MixArgs>),

    /// Warp a single track once and render all metronome & percussion presets for A/B listening
    AuditionPresets {
        /// Audio file path (or library track query if file does not exist on disk)
        track: String,

        /// Target running cadence in steps per minute (spm)
        #[arg(long, default_value_t = 168.0)]
        spm: f64,

        /// Output directory for preset MP3 renders
        #[arg(short, long, default_value = "out/presets")]
        out_dir: PathBuf,

        /// Excerpt duration in seconds (default 30s for fast A/B auditioning)
        #[arg(long, default_value_t = 30.0)]
        excerpt_sec: f64,

        /// Metronome pattern
        #[arg(long, value_enum, default_value_t = MetroPattern::Auto)]
        metro_pattern: MetroPattern,

        /// Metronome/percussion base level relative to music RMS in dB
        #[arg(long, default_value_t = -16.0)]
        perc_db: f32,

        /// Force a specific cadence multiplier (0.5, 1.0, or 2.0)
        #[arg(long)]
        mult: Option<f64>,

        /// Allow stretch beyond 6%
        #[arg(long, default_value_t = false)]
        force: bool,
    },
}

#[derive(clap::Args)]
struct MixArgs {
    /// Explicit audio files or directories (optional if --from-db is set)
    inputs: Vec<PathBuf>,

    /// Pull compatible tracks directly from the SQLite library using duration, curve, and genre filters
    #[arg(long, default_value_t = false)]
    from_db: bool,

    /// Target run duration (e.g., "45m", "1h15m", "20m") when selecting from DB
    #[arg(long)]
    duration: Option<String>,

    /// Energy / chill curve shaping (`flat`, `chill`, `build`, `peak`, `cooldown`, `hype`)
    #[arg(long, value_enum, default_value_t = EnergyCurve::Flat)]
    curve: EnergyCurve,

    /// Minimum number of tracks between songs by the same primary artist (default 2)
    #[arg(long, default_value_t = 2)]
    min_artist_gap: usize,

    /// Deterministic seed for varied track orderings from the same library pool
    #[arg(long)]
    seed: Option<u64>,

    /// With --from-db, include only APPROVED tracks
    #[arg(long, default_value_t = false)]
    approved_only: bool,

    /// With --from-db, include only half-time (2x) tracks (e.g. ~80-88 BPM chill music)
    #[arg(long, default_value_t = false)]
    half_time_only: bool,

    /// With --from-db, include only matching genres (comma-separated, e.g. "drum n bass,rock")
    #[arg(long)]
    genre: Option<String>,

    /// With --from-db, exclude matching genres (comma-separated, e.g. "hardstyle,dubstep")
    #[arg(long)]
    exclude_genre: Option<String>,

    /// With --from-db, require minimum chill score (0..100)
    #[arg(long)]
    chill_min: Option<f64>,

    /// With --from-db, require maximum chill score (0..100)
    #[arg(long)]
    chill_max: Option<f64>,

    /// Shortcut for `--curve chill` (sort chillest Zone-2 tracks first)
    #[arg(long, default_value_t = false)]
    chill_first: bool,

    /// With --from-db, filter filenames by case-insensitive substring
    #[arg(long)]
    search: Option<String>,

    /// Target running cadence in steps per minute (spm)
    #[arg(long, default_value_t = 168.0)]
    spm: f64,

    /// Output MP3 path (continuous mode) or output directory (`--output-mode tracks`)
    #[arg(short, long)]
    out: PathBuf,

    /// Output mode: `continuous` single mixed MP3 or `tracks` individual MP3s + .m3u
    #[arg(long, value_enum, default_value_t = OutputMode::Continuous)]
    output_mode: OutputMode,

    /// Print the planned tracklist without warping or encoding audio
    #[arg(long, default_value_t = false)]
    dry_run: bool,

    /// Metronome or percussion backing preset across the entire track/mix
    #[arg(long, value_enum, default_value_t = PercPreset::Metronome)]
    perc: PercPreset,

    /// Metronome subdivision pattern
    #[arg(long, value_enum, default_value_t = MetroPattern::Auto)]
    metro_pattern: MetroPattern,

    /// Keep metronome/percussion pulsing continuously across quiet ambient intros & breakdowns
    #[arg(long, default_value_t = false)]
    metro_continuous: bool,

    /// Metronome/percussion base level relative to music RMS in dB (e.g. -16)
    #[arg(long, default_value_t = -16.0)]
    perc_db: f32,

    /// Optional light sidechain ducking in dB around percussion hits (0 = off, 0.5-1.5 dB recommended for dense pads)
    #[arg(long, default_value_t = 0.0)]
    perc_duck_db: f32,

    /// Disable adaptive RMS leveling
    #[arg(long, default_value_t = false)]
    no_adaptive_perc: bool,

    /// Disable Bar-1 downbeat accent
    #[arg(long, default_value_t = false)]
    no_downbeat_accent: bool,

    /// Disable subtle left/right foot alternation
    #[arg(long, default_value_t = false)]
    no_alternating: bool,

    /// Bar-aligned equal-power crossfade length in bars (0 disables crossfade)
    #[arg(long, default_value_t = 4)]
    crossfade_bars: usize,

    /// Rubber Band R3 warp mode
    #[arg(long, value_enum, default_value_t = WarpMode::Auto)]
    warp_mode: WarpMode,

    /// Maximum stretch percentage allowed (unless --force is set)
    #[arg(long, default_value_t = 6.0)]
    max_stretch: f64,

    /// Include tracks even if stretch exceeds --max-stretch
    #[arg(long, default_value_t = false)]
    force: bool,

    /// Maximum number of tracks to include
    #[arg(long)]
    limit: Option<usize>,

    /// Force a specific cadence multiplier (0.5, 1.0, or 2.0) across all inputs
    #[arg(long)]
    mult: Option<f64>,

    /// Target integrated loudness (LUFS)
    #[arg(long, default_value_t = -14.0)]
    lufs: f64,

    /// MP3 constant bitrate (kbps)
    #[arg(long, default_value_t = 256)]
    bitrate: u32,

    /// Optional excerpt duration per track in seconds (fast auditioning of mixes/transitions)
    #[arg(long)]
    excerpt_sec: Option<f64>,

    /// Skip post-warp Beat This! re-verification (faster, analytical phase projection)
    #[arg(long, default_value_t = false)]
    skip_recheck: bool,

    /// Optional directory to also save dry_mix.wav and perc_stem.wav for inspection
    #[arg(long)]
    keep_stems: Option<PathBuf>,
}

#[derive(Serialize)]
struct AnalyzeRecord {
    path: String,
    duration_sec: f64,
    metadata: TrackMetadata,
    vibe: AcousticVibe,
    genre: Option<GenrePrediction>,
    chill_score: f64,
    grid: BeatGrid,
    fit: CadenceFit,
}

#[derive(Serialize)]
struct ReportRowJson {
    id: String,
    path: String,
    filename: String,
    artist: Option<String>,
    title: Option<String>,
    tag_genre: Option<String>,
    genre_primary: Option<String>,
    genre_parent: Option<String>,
    genre_top: Vec<(String, f32)>,
    mood_relaxed: Option<f64>,
    mood_aggressive: Option<f64>,
    chill_score: f64,
    duration_sec: f64,
    energy_db: f64,
    dynamic_range_db: f64,
    spectral_centroid_hz: f64,
    onset_density_hz: f64,
    review_status: ReviewStatus,
    forced_mult: Option<f64>,
    phase_nudge_ms: f64,
    downbeat_shift_beats: i64,
    grid: BeatGrid,
    fit: CadenceFit,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let models_dir = cli.models_dir.unwrap_or_else(default_models_dir);
    let db_path = cli.db.unwrap_or_else(default_db_path);

    match cli.command {
        Commands::Init { no_genre_models } => {
            check_external_tools()?;
            eprintln!("External tools verified: ffmpeg, rubberband-r3");
            download_models(&models_dir, cli.small_model)?;
            if !no_genre_models {
                download_genre_models(&models_dir)?;
            }
            eprintln!("Ready! Models cached in {}", models_dir.display());
            Ok(())
        }
        Commands::Profile { action } => match action {
            ProfileSubcommand::Init { dir } => {
                let files = write_example_profiles(&dir)?;
                println!("Created {} example workout profiles:", files.len());
                for f in files {
                    println!("  {}", f.display());
                }
                println!("\nPreview any profile with: cadence-mix compile <profile.toml> --dry-run");
                Ok(())
            }
        },
        Commands::Scan {
            inputs,
            rescan,
            no_genre,
            limit,
            jobs,
        } => {
            check_external_tools()?;
            let files = collect_audio_files_recursive(&inputs)?;
            if files.is_empty() {
                bail!("No audio files found in inputs");
            }
            let db = LibraryDb::open(&db_path)?;

            // Fast pre-pass: BLAKE3 hash files so we know exact new-work count & ETA up front
            let mut seen_hashes = BTreeSet::new();
            let mut skipped_cached = 0usize;
            let mut skipped_dupes = 0usize;
            let mut errors = 0usize;
            let mut to_analyze: Vec<(PathBuf, String)> = Vec::new();

            for path in &files {
                let hash = match hash_file(path) {
                    Ok(h) => h,
                    Err(e) => {
                        eprintln!("ERR hashing {}: {e:#}", path.display());
                        errors += 1;
                        continue;
                    }
                };
                if !seen_hashes.insert(hash.clone()) {
                    skipped_dupes += 1;
                    continue;
                }
                if !rescan && db.has_hash(&hash)? {
                    db.update_path_if_missing(&hash, path)?;
                    skipped_cached += 1;
                    continue;
                }
                to_analyze.push((path.clone(), hash));
            }

            if let Some(lim) = limit {
                to_analyze.truncate(lim);
            }

            let default_jobs = std::thread::available_parallelism()
                .map(|n| (n.get() / 2).clamp(1, 8))
                .unwrap_or(4);
            let num_workers = jobs.unwrap_or(default_jobs).clamp(1, to_analyze.len().max(1));

            eprintln!(
                "Found {} files ({} cached, {} duplicates, {} new to analyze, {} workers) -> {}",
                files.len(),
                skipped_cached,
                skipped_dupes,
                to_analyze.len(),
                num_workers,
                db_path.display()
            );

            let total_work = to_analyze.len();
            let mut scanned_new = 0usize;

            if total_work > 0 {
                // Verify models load once before spawning workers
                let has_genre_models = !no_genre
                    && models_dir.join("discogs-effnet-bsdynamic-1.onnx").exists()
                    && models_dir.join("discogs-effnet-bsdynamic-1.json").exists();
                if !no_genre && !has_genre_models {
                    eprintln!(
                        "Note: Discogs-EffNet models not found in {} (run `cadence-mix init` to enable neural genre/mood tagging).",
                        models_dir.display()
                    );
                }

                enum ScanResult {
                    Ok {
                        hash: String,
                        path: PathBuf,
                        dur: f64,
                        meta: Box<TrackMetadata>,
                        vibe: AcousticVibe,
                        genre: Option<GenrePrediction>,
                        grid: Box<BeatGrid>,
                    },
                    Err {
                        path: PathBuf,
                        msg: String,
                    },
                }

                let queue = Arc::new(Mutex::new(VecDeque::from(to_analyze)));
                let (tx, rx) = mpsc::channel::<ScanResult>();
                let t_start = Instant::now();

                std::thread::scope(|s| {
                    for _ in 0..num_workers {
                        let q = Arc::clone(&queue);
                        let tx = tx.clone();
                        let models_dir_ref = &models_dir;
                        let small_model = cli.small_model;
                        s.spawn(move || {
                            let mut az = match Analyzer::load(models_dir_ref, small_model) {
                                Ok(a) => a,
                                Err(e) => {
                                    eprintln!("Worker failed loading Beat This!: {e:#}");
                                    return;
                                }
                            };
                            let mut clf = if has_genre_models {
                                GenreClassifier::try_load(models_dir_ref).ok().flatten()
                            } else {
                                None
                            };

                            loop {
                                let item = {
                                    let mut guard = q.lock().unwrap();
                                    guard.pop_front()
                                };
                                let Some((path, hash)) = item else {
                                    break;
                                };

                                let meta = read_embedded_metadata(&path);
                                let res = AudioBuffer::decode_file(&path).and_then(|buf| {
                                    let dur = buf.duration_sec();
                                    let vibe = analyze_acoustic_vibe(&buf);
                                    let genre = clf
                                        .as_mut()
                                        .and_then(|c| c.classify_buffer(&buf).ok());
                                    let (_raw, grid) = az.analyze_buffer(&buf)?;
                                    Ok((dur, vibe, genre, grid))
                                });

                                let msg = match res {
                                    Ok((dur, vibe, genre, grid)) => ScanResult::Ok {
                                        hash,
                                        path,
                                        dur,
                                        meta: Box::new(meta),
                                        vibe,
                                        genre,
                                        grid: Box::new(grid),
                                    },
                                    Err(e) => ScanResult::Err {
                                        path,
                                        msg: format!("{e:#}"),
                                    },
                                };
                                if tx.send(msg).is_err() {
                                    break;
                                }
                            }
                        });
                    }
                    drop(tx);

                    let mut completed = 0usize;
                    for msg in rx {
                        completed += 1;
                        let eta_str = if completed >= 2 {
                            let secs_per = t_start.elapsed().as_secs_f64() / completed as f64;
                            let rem = secs_per * (total_work.saturating_sub(completed)) as f64;
                            format!(" ETA {}", fmt_mmss(rem))
                        } else {
                            String::new()
                        };

                        match msg {
                            ScanResult::Ok {
                                hash,
                                path,
                                dur,
                                meta,
                                vibe,
                                genre,
                                grid,
                            } => {
                                let name = track_display_name(&path);
                                let chill = combine_chill_score(
                                    vibe.acoustic_chill_score,
                                    genre.as_ref().map(|g| g.mood_relaxed),
                                    genre.as_ref().map(|g| g.mood_aggressive),
                                );
                                if let Err(e) = db.upsert_track(
                                    &hash,
                                    &path,
                                    dur,
                                    &meta,
                                    &vibe,
                                    genre.as_ref(),
                                    &grid,
                                ) {
                                    eprintln!("[{completed}/{total_work}] DB ERR {name}: {e:#}");
                                    errors += 1;
                                } else {
                                    let g_lbl = genre
                                        .as_ref()
                                        .map(|g| g.primary_genre.as_str())
                                        .or(meta.tag_genre.as_deref())
                                        .unwrap_or("-");
                                    eprintln!(
                                        "[{completed}/{total_work}{eta_str}] {:<36} | {:>6.2} BPM | {:<16} | chill {:>2.0} | cov {:>3.0}%",
                                        truncate(&name, 36),
                                        grid.source_bpm,
                                        truncate(g_lbl, 16),
                                        chill,
                                        grid.grid_coverage * 100.0
                                    );
                                    scanned_new += 1;
                                }
                            }
                            ScanResult::Err { path, msg } => {
                                eprintln!(
                                    "[{completed}/{total_work}{eta_str}] ERR {}: {msg}",
                                    truncate(&track_display_name(&path), 36)
                                );
                                errors += 1;
                            }
                        }
                    }
                });
            }

            let total_unique = db.list_all()?.len();
            println!(
                "\nScan complete: {scanned_new} newly analyzed, {skipped_cached} cached, {skipped_dupes} duplicates skipped, {errors} errors. Library holds {total_unique} unique tracks ({}).",
                db_path.display()
            );
            Ok(())
        }
        Commands::Tag { force, limit, jobs } => {
            check_external_tools()?;
            let db = LibraryDb::open(&db_path)?;
            let records = db.list_all()?;
            if records.is_empty() {
                bail!(
                    "Library {} is empty. Run `cadence-mix scan <dir>` first.",
                    db_path.display()
                );
            }

            let mut skipped = 0usize;
            let mut to_tag: Vec<TrackRecord> = Vec::new();
            for rec in records {
                if !force && rec.genre_primary.is_some() {
                    skipped += 1;
                    continue;
                }
                to_tag.push(rec);
            }
            if let Some(lim) = limit {
                to_tag.truncate(lim);
            }

            let default_jobs = std::thread::available_parallelism()
                .map(|n| (n.get() / 2).clamp(1, 8))
                .unwrap_or(4);
            let num_workers = jobs.unwrap_or(default_jobs).clamp(1, to_tag.len().max(1));
            let has_genre_models = models_dir.join("discogs-effnet-bsdynamic-1.onnx").exists()
                && models_dir.join("discogs-effnet-bsdynamic-1.json").exists();
            if !has_genre_models && !to_tag.is_empty() {
                eprintln!(
                    "Note: Discogs-EffNet models not found in {} (run `cadence-mix init` first). Updating metadata + acoustic chill descriptors only.",
                    models_dir.display()
                );
            }

            let total_work = to_tag.len();
            let mut tagged = 0usize;
            let mut errors = 0usize;

            if total_work > 0 {
                enum TagResult {
                    Ok {
                        hash: String,
                        filename: String,
                        meta: Box<TrackMetadata>,
                        vibe: AcousticVibe,
                        genre: Option<GenrePrediction>,
                    },
                    Err {
                        filename: String,
                        msg: String,
                    },
                }

                let queue = Arc::new(Mutex::new(VecDeque::from(to_tag)));
                let (tx, rx) = mpsc::channel::<TagResult>();

                std::thread::scope(|s| {
                    for _ in 0..num_workers {
                        let q = Arc::clone(&queue);
                        let tx = tx.clone();
                        let models_dir_ref = &models_dir;
                        s.spawn(move || {
                            let mut clf = if has_genre_models {
                                GenreClassifier::try_load(models_dir_ref).ok().flatten()
                            } else {
                                None
                            };
                            loop {
                                let item = {
                                    let mut guard = q.lock().unwrap();
                                    guard.pop_front()
                                };
                                let Some(rec) = item else {
                                    break;
                                };
                                let path = Path::new(&rec.path);
                                if !path.exists() {
                                    let _ = tx.send(TagResult::Err {
                                        filename: rec.filename,
                                        msg: format!("missing file {}", rec.path),
                                    });
                                    continue;
                                }
                                let meta = read_embedded_metadata(path);
                                let msg = match AudioBuffer::decode_file(path) {
                                    Ok(buf) => {
                                        let vibe = analyze_acoustic_vibe(&buf);
                                        let genre = clf
                                            .as_mut()
                                            .and_then(|c| c.classify_buffer(&buf).ok());
                                        TagResult::Ok {
                                            hash: rec.content_hash,
                                            filename: rec.filename,
                                            meta: Box::new(meta),
                                            vibe,
                                            genre,
                                        }
                                    }
                                    Err(e) => TagResult::Err {
                                        filename: rec.filename,
                                        msg: format!("{e:#}"),
                                    },
                                };
                                if tx.send(msg).is_err() {
                                    break;
                                }
                            }
                        });
                    }
                    drop(tx);

                    let mut done = 0usize;
                    for msg in rx {
                        done += 1;
                        match msg {
                            TagResult::Ok {
                                hash,
                                filename,
                                meta,
                                vibe,
                                genre,
                            } => {
                                if let Err(e) =
                                    db.update_vibe_and_genre(&hash, &meta, &vibe, genre.as_ref())
                                {
                                    eprintln!("[{done}/{total_work}] DB ERR {filename}: {e:#}");
                                    errors += 1;
                                } else {
                                    let chill = combine_chill_score(
                                        vibe.acoustic_chill_score,
                                        genre.as_ref().map(|g| g.mood_relaxed),
                                        genre.as_ref().map(|g| g.mood_aggressive),
                                    );
                                    let g_lbl = genre
                                        .as_ref()
                                        .map(|g| g.primary_genre.as_str())
                                        .or(meta.tag_genre.as_deref())
                                        .unwrap_or("-");
                                    eprintln!(
                                        "[{done}/{total_work}] {:<38} | {:<18} | chill {:>2.0}",
                                        truncate(&filename, 38),
                                        truncate(g_lbl, 18),
                                        chill
                                    );
                                    tagged += 1;
                                }
                            }
                            TagResult::Err { filename, msg } => {
                                eprintln!("[{done}/{total_work}] ERR {filename}: {msg}");
                                errors += 1;
                            }
                        }
                    }
                });
            }
            println!(
                "\nTagging complete: {tagged} updated, {skipped} already tagged, {errors} errors."
            );
            Ok(())
        }
        Commands::Report {
            spm,
            max_stretch,
            filter,
            half_time_only,
            genre,
            chill_min,
            chill_max,
            sort,
            search,
            json,
        } => {
            let db = LibraryDb::open(&db_path)?;
            let records = db.list_all()?;
            if records.is_empty() {
                bail!(
                    "Library {} is empty. Run `cadence-mix scan <dir>` first.",
                    db_path.display()
                );
            }

            let search_low = search.as_deref().map(|s| s.to_ascii_lowercase());
            let genre_filters = split_csv_lower(genre.as_deref());
            let mut rows: Vec<(TrackRecord, BeatGrid, CadenceFit)> = records
                .into_iter()
                .filter_map(|rec| {
                    if let Some(ref q) = search_low
                        && !rec.filename.to_ascii_lowercase().contains(q)
                        && !rec.short_id().starts_with(q)
                    {
                        return None;
                    }
                    if !genre_filters.is_empty()
                        && !genre_filters.iter().any(|g| rec.matches_genre(g))
                    {
                        return None;
                    }
                    if let Some(cmin) = chill_min
                        && rec.chill_score < cmin
                    {
                        return None;
                    }
                    if let Some(cmax) = chill_max
                        && rec.chill_score > cmax
                    {
                        return None;
                    }
                    let eff_grid = rec.effective_grid();
                    let fit = eff_grid.fit_cadence(spm, max_stretch, rec.overrides.forced_mult);
                    if half_time_only && (fit.multiplier - 2.0).abs() > 0.01 {
                        return None;
                    }
                    let keep = match filter {
                        ReportFilter::All => true,
                        ReportFilter::Compatible => {
                            fit.stretch_pct.abs() <= max_stretch
                                && rec.overrides.review_status != ReviewStatus::Rejected
                        }
                        ReportFilter::Green => fit.qa_status == QaStatus::Green,
                        ReportFilter::Approved => {
                            rec.overrides.review_status == ReviewStatus::Approved
                        }
                        ReportFilter::Pending => {
                            rec.overrides.review_status == ReviewStatus::Pending
                        }
                        ReportFilter::Rejected => {
                            rec.overrides.review_status == ReviewStatus::Rejected
                        }
                    };
                    if keep { Some((rec, eff_grid, fit)) } else { None }
                })
                .collect();

            match sort {
                ReportSort::Name => rows.sort_by(|a, b| {
                    a.0.filename
                        .to_ascii_lowercase()
                        .cmp(&b.0.filename.to_ascii_lowercase())
                }),
                ReportSort::Bpm => rows.sort_by(|a, b| a.1.source_bpm.total_cmp(&b.1.source_bpm)),
                ReportSort::Stretch => rows.sort_by(|a, b| {
                    a.2.stretch_pct
                        .abs()
                        .total_cmp(&b.2.stretch_pct.abs())
                }),
                ReportSort::Energy => {
                    rows.sort_by(|a, b| a.0.energy_db.total_cmp(&b.0.energy_db))
                }
                ReportSort::Chill => {
                    rows.sort_by(|a, b| b.0.chill_score.total_cmp(&a.0.chill_score))
                }
                ReportSort::Genre => rows.sort_by(|a, b| {
                    a.0.display_genre()
                        .to_ascii_lowercase()
                        .cmp(&b.0.display_genre().to_ascii_lowercase())
                        .then_with(|| b.0.chill_score.total_cmp(&a.0.chill_score))
                }),
            }

            println!(
                "{:<8} {:<32} {:<16} {:>5} {:>7} {:>5} {:>7} {:>5} {:>8} {:>12}",
                "ID", "Track", "Genre", "Chill", "SrcBPM", "Mult", "Str%", "Cov%", "Review", "QA"
            );
            println!("{}", "-".repeat(116));

            for (rec, grid, fit) in &rows {
                let mult_str = if rec.overrides.forced_mult.is_some() {
                    format!("*{:.1}x", fit.multiplier)
                } else {
                    format!("{:.1}x", fit.multiplier)
                };
                println!(
                    "{:<8} {:<32} {:<16} {:>5.0} {:>7.2} {:>5} {:>+6.2}% {:>4.0}% {:>8} {:>12}",
                    rec.short_id(),
                    truncate(&rec.filename, 32),
                    truncate(rec.display_genre(), 16),
                    rec.chill_score,
                    grid.source_bpm,
                    mult_str,
                    fit.stretch_pct,
                    grid.grid_coverage * 100.0,
                    rec.overrides.review_status.label(),
                    fit.qa_status.label(),
                );
            }

            let compat = rows
                .iter()
                .filter(|(r, _, f)| {
                    f.stretch_pct.abs() <= max_stretch
                        && r.overrides.review_status != ReviewStatus::Rejected
                })
                .count();
            let green = rows
                .iter()
                .filter(|(_, _, f)| f.qa_status == QaStatus::Green)
                .count();
            let half_time = rows
                .iter()
                .filter(|(_, _, f)| {
                    (f.multiplier - 2.0).abs() < 0.01 && f.stretch_pct.abs() <= max_stretch
                })
                .count();
            let approved = rows
                .iter()
                .filter(|(r, _, _)| r.overrides.review_status == ReviewStatus::Approved)
                .count();

            println!(
                "\nShowing {} tracks @ {:.1} spm (±{:.1}%): {} compatible ({} half-time 2x), {} GREEN, {} APPROVED",
                rows.len(),
                spm,
                max_stretch,
                compat,
                half_time,
                green,
                approved
            );

            if let Some(json_path) = json {
                let export: Vec<ReportRowJson> = rows
                    .into_iter()
                    .map(|(rec, grid, fit)| ReportRowJson {
                        id: rec.short_id().to_string(),
                        path: rec.path,
                        filename: rec.filename,
                        artist: rec.artist,
                        title: rec.title,
                        tag_genre: rec.tag_genre,
                        genre_primary: rec.genre_primary,
                        genre_parent: rec.genre_parent,
                        genre_top: rec.genre_top,
                        mood_relaxed: rec.mood_relaxed,
                        mood_aggressive: rec.mood_aggressive,
                        chill_score: rec.chill_score,
                        duration_sec: rec.duration_sec,
                        energy_db: rec.energy_db,
                        dynamic_range_db: rec.dynamic_range_db,
                        spectral_centroid_hz: rec.spectral_centroid_hz,
                        onset_density_hz: rec.onset_density_hz,
                        review_status: rec.overrides.review_status,
                        forced_mult: rec.overrides.forced_mult,
                        phase_nudge_ms: rec.overrides.phase_nudge_ms,
                        downbeat_shift_beats: rec.overrides.downbeat_shift_beats,
                        grid,
                        fit,
                    })
                    .collect();
                if let Some(p) = json_path.parent()
                    && !p.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(p)?;
                }
                std::fs::write(&json_path, serde_json::to_string_pretty(&export)?)?;
                println!("Wrote JSON report: {}", json_path.display());
            }
            Ok(())
        }
        Commands::Audit {
            query,
            spm,
            max_stretch,
            pending,
            all_bpm,
            perc,
            metro_pattern,
            perc_db,
            excerpt_sec,
            warp,
            render_dir,
        } => {
            check_external_tools()?;
            let db = LibraryDb::open(&db_path)?;
            let tracks: Vec<TrackRecord> = if let Some(q) = query {
                vec![db.resolve_single(&q)?]
            } else {
                let mut list: Vec<TrackRecord> = db
                    .list_all()?
                    .into_iter()
                    .filter(|rec| {
                        if pending && rec.overrides.review_status != ReviewStatus::Pending {
                            return false;
                        }
                        if !all_bpm {
                            let fit = rec
                                .effective_grid()
                                .fit_cadence(spm, max_stretch, rec.overrides.forced_mult);
                            if fit.stretch_pct.abs() > max_stretch {
                                return false;
                            }
                        }
                        true
                    })
                    .collect();
                list.sort_by(|a, b| {
                    let fa = a
                        .effective_grid()
                        .fit_cadence(spm, max_stretch, a.overrides.forced_mult);
                    let fb = b
                        .effective_grid()
                        .fit_cadence(spm, max_stretch, b.overrides.forced_mult);
                    fa.stretch_pct.abs().total_cmp(&fb.stretch_pct.abs())
                });
                list
            };

            let cfg = AuditConfig {
                target_spm: spm,
                excerpt_sec,
                default_perc: perc,
                perc_db,
                pattern: metro_pattern,
                warp_preview: warp,
            };

            if let Some(dir) = render_dir {
                for rec in &tracks {
                    let files = render_audit_excerpts(rec, cfg, &dir)?;
                    println!(
                        "Rendered {} audition excerpts for {}:",
                        files.len(),
                        rec.filename
                    );
                    for f in files {
                        println!("  {}", f.display());
                    }
                }
                Ok(())
            } else {
                run_interactive_audit(&db, &tracks, cfg)
            }
        }
        Commands::Approve {
            query,
            mult,
            auto_mult,
            nudge_ms,
            shift_downbeat,
            perc,
            notes,
        } => {
            let db = LibraryDb::open(&db_path)?;
            let rec = db.resolve_single(&query)?;
            let mut ov = rec.overrides.clone();
            ov.review_status = ReviewStatus::Approved;
            if auto_mult {
                ov.forced_mult = None;
            } else if let Some(m) = mult {
                ov.forced_mult = Some(m);
            }
            if let Some(n) = nudge_ms {
                ov.phase_nudge_ms = n;
            }
            if let Some(s) = shift_downbeat {
                ov.downbeat_shift_beats = s;
            }
            if let Some(p) = perc {
                ov.preferred_perc = Some(p.name().to_string());
            }
            if let Some(note) = notes {
                ov.notes = Some(note);
            }
            db.set_override(&rec.content_hash, &ov)?;
            println!(
                "APPROVED [{}] {} (mult={:?}, nudge={:+.1}ms, db_shift={:+}, perc={:?})",
                rec.short_id(),
                rec.filename,
                ov.forced_mult,
                ov.phase_nudge_ms,
                ov.downbeat_shift_beats,
                ov.preferred_perc
            );
            Ok(())
        }
        Commands::Reject { query, notes } => {
            let db = LibraryDb::open(&db_path)?;
            let rec = db.resolve_single(&query)?;
            let mut ov = rec.overrides.clone();
            ov.review_status = ReviewStatus::Rejected;
            if let Some(note) = notes {
                ov.notes = Some(note);
            }
            db.set_override(&rec.content_hash, &ov)?;
            println!("REJECTED [{}] {}", rec.short_id(), rec.filename);
            Ok(())
        }
        Commands::Compile {
            profile: profile_path,
            dry_run,
            out,
            output_mode,
            seed,
            excerpt_sec,
            skip_recheck,
            keep_stems,
        } => {
            check_external_tools()?;
            let prof = load_profile(&profile_path)?;
            let db = LibraryDb::open(&db_path)?;
            let library = db.list_all()?;
            if library.is_empty() {
                bail!(
                    "Library {} is empty. Run `cadence-mix scan <dir>` first.",
                    db_path.display()
                );
            }

            let effective_mode = output_mode.unwrap_or(prof.mode);
            let effective_out = out
                .or_else(|| prof.output.clone())
                .unwrap_or_else(|| match effective_mode {
                    OutputMode::Continuous => {
                        PathBuf::from(format!("out/{}.mp3", sanitize_slug(&prof.name)))
                    }
                    OutputMode::Tracks => {
                        PathBuf::from(format!("out/{}", sanitize_slug(&prof.name)))
                    }
                });
            let effective_seed = seed.or(prof.seed);

            // Plan every segment with global track deduplication and carryover artist separation
            let mut used_hashes = HashSet::new();
            let mut artist_carryover: Vec<String> = Vec::new();
            let mut planned_segments: Vec<(&profile::SegmentSpec, Vec<PlannedTrack>, PercOptions)> =
                Vec::new();

            for seg in &prof.segments {
                let dur_sec = seg.duration_sec()?;
                let perc_opts = prof
                    .percussion
                    .to_options(seg.perc.as_deref(), seg.perc_db)?;
                let criteria = SelectionCriteria {
                    target_spm: seg.spm,
                    target_duration_sec: Some(dur_sec),
                    max_tracks: seg.max_tracks,
                    max_stretch: seg.max_stretch.unwrap_or(prof.max_stretch),
                    approved_only: prof.approved_only,
                    half_time_only: seg.half_time_only,
                    include_genres: seg.genres.clone(),
                    exclude_genres: seg.exclude_genres.clone(),
                    chill_min: seg.chill_min,
                    chill_max: seg.chill_max,
                    search: None,
                    curve: seg.curve,
                    min_artist_gap: prof.min_artist_gap,
                    crossfade_bars: prof.crossfade_bars,
                    seed: effective_seed,
                    forced_mult: None,
                    allow_unstable: false,
                };
                let tracks = select_and_order_tracks(
                    &library,
                    &criteria,
                    &mut used_hashes,
                    &artist_carryover,
                );
                if tracks.is_empty() {
                    eprintln!(
                        "WARNING: Segment `{}` ({:.0} spm, {}) matched 0 available tracks - skipping segment",
                        seg.name, seg.spm, seg.duration
                    );
                    continue;
                }
                for t in &tracks {
                    artist_carryover.push(t.artist_key.clone());
                }
                planned_segments.push((seg, tracks, perc_opts));
            }

            if planned_segments.is_empty() {
                bail!("No segments in `{}` matched any compatible tracks", prof.name);
            }

            print_workout_plan(&prof.name, &planned_segments, prof.crossfade_bars, effective_mode, &effective_out);
            if dry_run {
                return Ok(());
            }

            let mut analyzer: Option<Analyzer> = None;

            match effective_mode {
                OutputMode::Continuous => {
                    let mut compiled_segs: Vec<CompiledMix> = Vec::new();
                    for (seg, tracks, perc_opts) in &planned_segments {
                        eprintln!(
                            "\n=== Building segment `{}` ({} tracks @ {:.1} spm, curve={}) ===",
                            seg.name,
                            tracks.len(),
                            seg.spm,
                            seg.curve.name()
                        );
                        let mut warped: Vec<WarpedTrack> = Vec::new();
                        for pt in tracks {
                            let wt = warp_planned_track(
                                pt,
                                WarpMode::Auto,
                                skip_recheck,
                                &mut analyzer,
                                &models_dir,
                                cli.small_model,
                            )?;
                            warped.push(wt);
                        }
                        let seg_cfg = MixConfig {
                            target_spm: seg.spm,
                            crossfade_bars: prof.crossfade_bars,
                            perc: *perc_opts,
                            target_lufs: prof.lufs,
                            true_peak_db: prof.true_peak_db,
                            bitrate_kbps: prof.bitrate,
                            excerpt_sec,
                            title: prof.name.clone(),
                            segment_name: Some(seg.name.clone()),
                        };
                        compiled_segs.push(compile_continuous_mix(&warped, &seg_cfg)?);
                    }

                    let stitched = stitch_segments(&compiled_segs, prof.segment_fade_sec)?;
                    if let Some(stem_dir) = keep_stems {
                        std::fs::create_dir_all(&stem_dir)?;
                        stitched.dry_music.write_wav_f32(&stem_dir.join("dry_mix.wav"))?;
                        stitched.perc_stem.write_wav_f32(&stem_dir.join("perc_stem.wav"))?;
                        eprintln!("Saved inspection stems in {}", stem_dir.display());
                    }

                    let main_spm = planned_segments
                        .iter()
                        .max_by_key(|(_, t, _)| t.len())
                        .map(|(s, _, _)| s.spm)
                        .unwrap_or(168.0);
                    let master_cfg = MixConfig {
                        target_spm: main_spm,
                        crossfade_bars: prof.crossfade_bars,
                        perc: planned_segments[0].2,
                        target_lufs: prof.lufs,
                        true_peak_db: prof.true_peak_db,
                        bitrate_kbps: prof.bitrate,
                        excerpt_sec,
                        title: prof.name.clone(),
                        segment_name: None,
                    };

                    eprintln!("\nMastering stitched workout to {} ...", effective_out.display());
                    let stats = master_to_mp3(&stitched.final_mix, &effective_out, &master_cfg)?;
                    print_compiled_report(
                        &effective_out,
                        &stitched,
                        &stats,
                        &master_cfg,
                        planned_segments.len() > 1,
                    );
                }
                OutputMode::Tracks => {
                    let mut all_warped: Vec<(WarpedTrack, TrackExportMeta, MixConfig)> = Vec::new();
                    for (seg, tracks, perc_opts) in &planned_segments {
                        for pt in tracks {
                            let wt = warp_planned_track(
                                pt,
                                WarpMode::Auto,
                                skip_recheck,
                                &mut analyzer,
                                &models_dir,
                                cli.small_model,
                            )?;
                            let meta = export_meta_from_record(&pt.record);
                            let cfg = MixConfig {
                                target_spm: seg.spm,
                                crossfade_bars: 0,
                                perc: *perc_opts,
                                target_lufs: prof.lufs,
                                true_peak_db: prof.true_peak_db,
                                bitrate_kbps: prof.bitrate,
                                excerpt_sec,
                                title: pt.record.title.clone().unwrap_or_else(|| pt.record.filename.clone()),
                                segment_name: Some(seg.name.clone()),
                            };
                            all_warped.push((wt, meta, cfg));
                        }
                    }
                    let refs: Vec<(&WarpedTrack, TrackExportMeta, MixConfig)> = all_warped
                        .iter()
                        .map(|(w, m, c)| (w, m.clone(), c.clone()))
                        .collect();
                    let exported = export_individual_tracks(&refs, &effective_out, &prof.name)?;
                    print_tracks_export_report(&exported);
                }
            }
            Ok(())
        }
        Commands::Analyze {
            inputs,
            spm,
            max_stretch,
            limit,
            json,
        } => {
            check_external_tools()?;
            let mut files = collect_audio_files_recursive(&inputs)?;
            if let Some(lim) = limit {
                files.truncate(lim);
            }
            if files.is_empty() {
                bail!("No audio files found in inputs");
            }

            let mut analyzer = Analyzer::load(&models_dir, cli.small_model)?;
            let mut genre_clf = GenreClassifier::try_load(&models_dir)?;
            let mut records = Vec::new();

            println!(
                "{:<34} {:<16} {:>5} {:>7} {:>5} {:>7} {:>5} {:>8} {:>12}",
                "Track", "Genre", "Chill", "SrcBPM", "Mult", "Str%", "Cov%", "Mode", "QA"
            );
            println!("{}", "-".repeat(109));

            for path in &files {
                let name = track_display_name(path);
                let meta = read_embedded_metadata(path);
                match analyze_single(&mut analyzer, path, spm, max_stretch, None) {
                    Ok((buf, grid, fit)) => {
                        let vibe = analyze_acoustic_vibe(&buf);
                        let genre_pred = genre_clf
                            .as_mut()
                            .and_then(|clf| clf.classify_buffer(&buf).ok());
                        let chill_score = combine_chill_score(
                            vibe.acoustic_chill_score,
                            genre_pred.as_ref().map(|g| g.mood_relaxed),
                            genre_pred.as_ref().map(|g| g.mood_aggressive),
                        );
                        let g_lbl = genre_pred
                            .as_ref()
                            .map(|g| g.primary_genre.as_str())
                            .or(meta.tag_genre.as_deref())
                            .unwrap_or("-");
                        println!(
                            "{:<34} {:<16} {:>5.0} {:>7.2} {:>4.1}x {:>+6.2}% {:>4.0}% {:>8} {:>12}",
                            truncate(&name, 34),
                            truncate(g_lbl, 16),
                            chill_score,
                            grid.source_bpm,
                            fit.multiplier,
                            fit.stretch_pct,
                            grid.grid_coverage * 100.0,
                            fit.warp_rec.label(),
                            fit.qa_status.label(),
                        );
                        records.push(AnalyzeRecord {
                            path: path.display().to_string(),
                            duration_sec: buf.duration_sec(),
                            metadata: meta,
                            vibe,
                            genre: genre_pred,
                            chill_score,
                            grid,
                            fit,
                        });
                    }
                    Err(e) => {
                        eprintln!("ERR {}: {e:#}", truncate(&name, 34));
                    }
                }
            }

            let green = records
                .iter()
                .filter(|r| r.fit.qa_status == QaStatus::Green)
                .count();
            let review = records
                .iter()
                .filter(|r| r.fit.qa_status == QaStatus::Review)
                .count();
            let oor = records
                .iter()
                .filter(|r| r.fit.qa_status == QaStatus::OutOfRange)
                .count();
            let unstable = records
                .iter()
                .filter(|r| r.fit.qa_status == QaStatus::Unstable)
                .count();
            println!(
                "\nSummary ({} tracks @ {:.1} spm, max ±{:.1}%): {} GREEN, {} REVIEW, {} OUT-OF-RANGE, {} UNSTABLE",
                records.len(),
                spm,
                max_stretch,
                green,
                review,
                oor,
                unstable
            );

            if let Some(json_path) = json {
                if let Some(p) = json_path.parent()
                    && !p.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(p)?;
                }
                std::fs::write(&json_path, serde_json::to_string_pretty(&records)?)?;
                println!("Wrote JSON report: {}", json_path.display());
            }
            Ok(())
        }
        Commands::Mix(args) => {
            let MixArgs {
                inputs,
                from_db,
                duration,
                curve,
                min_artist_gap,
                seed,
                approved_only,
                half_time_only,
                genre,
                exclude_genre,
                chill_min,
                chill_max,
                chill_first,
                search,
                spm,
                out,
                output_mode,
                dry_run,
                perc,
                metro_pattern,
                metro_continuous,
                perc_db,
                perc_duck_db,
                no_adaptive_perc,
                no_downbeat_accent,
                no_alternating,
                crossfade_bars,
                warp_mode,
                max_stretch,
                force,
                limit,
                mult,
                lufs,
                bitrate,
                excerpt_sec,
                skip_recheck,
                keep_stems,
            } = *args;
            check_external_tools()?;
            let db = if db_path.exists() || from_db {
                Some(LibraryDb::open(&db_path)?)
            } else {
                None
            };

            let effective_curve = if chill_first && curve == EnergyCurve::Flat {
                EnergyCurve::Chill
            } else {
                curve
            };
            let target_duration_sec = duration
                .as_deref()
                .map(parse_duration_sec)
                .transpose()?;

            let perc_opts = PercOptions {
                preset: perc,
                pattern: metro_pattern,
                level_db: perc_db,
                adaptive_rms: !no_adaptive_perc,
                downbeat_accent: !no_downbeat_accent,
                alternating: !no_alternating,
                continuous: metro_continuous || perc.is_metronome_style(),
                duck_db: perc_duck_db.clamp(0.0, 6.0),
            };

            let mut analyzer: Option<Analyzer> = None;
            let mut warped_tracks: Vec<(WarpedTrack, TrackExportMeta)> = Vec::new();

            if from_db {
                let db = db.as_ref().unwrap();
                let library = db.list_all()?;
                let criteria = SelectionCriteria {
                    target_spm: spm,
                    target_duration_sec,
                    max_tracks: limit,
                    max_stretch: if force { 50.0 } else { max_stretch },
                    approved_only,
                    half_time_only,
                    include_genres: split_csv_lower(genre.as_deref()),
                    exclude_genres: split_csv_lower(exclude_genre.as_deref()),
                    chill_min,
                    chill_max,
                    search,
                    curve: effective_curve,
                    min_artist_gap,
                    crossfade_bars,
                    seed,
                    forced_mult: mult,
                    allow_unstable: force,
                };

                let mut used = HashSet::new();
                let planned = select_and_order_tracks(&library, &criteria, &mut used, &[]);
                if planned.is_empty() {
                    bail!(
                        "No compatible tracks found in {} for {:.1} spm with the chosen filters",
                        db_path.display(),
                        spm
                    );
                }

                let dummy_seg = profile::SegmentSpec {
                    name: format!("{:.0}spm ({})", spm, effective_curve.name()),
                    duration: duration.clone().unwrap_or_else(|| "auto".into()),
                    spm,
                    curve: effective_curve,
                    genres: vec![],
                    exclude_genres: vec![],
                    chill_min,
                    chill_max,
                    half_time_only,
                    max_stretch: Some(max_stretch),
                    perc: None,
                    perc_db: None,
                    max_tracks: limit,
                };
                print_workout_plan(
                    &out.display().to_string(),
                    &[(&dummy_seg, planned.clone(), perc_opts)],
                    crossfade_bars,
                    output_mode,
                    &out,
                );
                if dry_run {
                    return Ok(());
                }

                for pt in &planned {
                    let wt = warp_planned_track(
                        pt,
                        warp_mode,
                        skip_recheck,
                        &mut analyzer,
                        &models_dir,
                        cli.small_model,
                    )?;
                    warped_tracks.push((wt, export_meta_from_record(&pt.record)));
                }
            } else {
                if inputs.is_empty() {
                    bail!(
                        "Provide input files/directories, or pass --from-db to compile from the SQLite library"
                    );
                }
                let files = collect_audio_files_recursive(&inputs)?;
                if files.is_empty() {
                    bail!("No audio files found in inputs");
                }

                for path in &files {
                    if let Some(lim) = limit
                        && warped_tracks.len() >= lim
                    {
                        break;
                    }
                    let name = track_display_name(path);
                    let buf = AudioBuffer::decode_file(path)?;

                    let cached = if let Some(ref d) = db {
                        hash_file(path)
                            .ok()
                            .and_then(|h| d.get_by_hash(&h).ok().flatten())
                    } else {
                        None
                    };

                    let (grid, fit, meta) = if let Some(rec) = cached {
                        let eff_grid = rec.effective_grid();
                        let use_mult = mult.or(rec.overrides.forced_mult);
                        let fit = eff_grid.fit_cadence(spm, max_stretch, use_mult);
                        let meta = export_meta_from_record(&rec);
                        eprintln!("[1/3] Loaded cached grid: {name}");
                        (eff_grid, fit, meta)
                    } else {
                        eprintln!("[1/3] Analyzing: {name}");
                        let az = load_analyzer_lazy(&mut analyzer, &models_dir, cli.small_model)?;
                        let (_raw, grid) = az.analyze_buffer(&buf)?;
                        let fit = grid.fit_cadence(spm, max_stretch, mult);
                        let raw_meta = read_embedded_metadata(path);
                        let meta = TrackExportMeta {
                            artist: raw_meta.artist,
                            title: raw_meta.title,
                            album: raw_meta.album,
                            genre: raw_meta.tag_genre,
                        };
                        (grid, fit, meta)
                    };

                    if !force && fit.stretch_pct.abs() > max_stretch {
                        eprintln!(
                            "  Skipping ({:.2} BPM x{:.1} = {:.2} spm, {:+.2}% exceeds ±{:.1}%; pass --force to include)",
                            grid.source_bpm, fit.multiplier, fit.effective_spm, fit.stretch_pct, max_stretch
                        );
                        continue;
                    }

                    if dry_run {
                        println!(
                            "  [PLAN] {} ({:.2} BPM x{:.1} -> {:+.2}%)",
                            name, grid.source_bpm, fit.multiplier, fit.stretch_pct
                        );
                        continue;
                    }

                    eprintln!(
                        "  Pre-warp: {:.2} BPM (x{:.1} -> {:.2} spm, stretch {:+.2}%, med {:.1} ms, cov {:.0}%, rec {})",
                        grid.source_bpm,
                        fit.multiplier,
                        fit.effective_spm,
                        fit.stretch_pct,
                        grid.median_residual_ms,
                        grid.grid_coverage * 100.0,
                        fit.warp_rec.label()
                    );

                    eprintln!(
                        "[2/3] Warping{} ...",
                        if skip_recheck { "" } else { " + post-warp re-checking" }
                    );
                    let wt = if skip_recheck {
                        warp::warp_only(name, &buf, grid, fit, warp_mode)?
                    } else {
                        let az = load_analyzer_lazy(&mut analyzer, &models_dir, cli.small_model)?;
                        warp_and_verify(name, &buf, grid, fit, warp_mode, false, az)?
                    };
                    eprintln!(
                        "  Post-warp [{}]: {:.2} spm (err {:.3} spm), med {:.1} ms, cov {:.0}%, downbeat conf {:.0}%",
                        wt.used_mode,
                        wt.post_effective_spm,
                        wt.bpm_error,
                        wt.post_grid.median_residual_ms,
                        wt.post_grid.grid_coverage * 100.0,
                        wt.post_grid.downbeat_confidence * 100.0
                    );
                    warped_tracks.push((wt, meta));
                }

                if dry_run {
                    return Ok(());
                }
            }

            if warped_tracks.is_empty() {
                bail!(
                    "No compatible tracks within ±{:.1}% of {:.1} spm (pass --force or raise --max-stretch)",
                    max_stretch,
                    spm
                );
            }

            let title = out
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| format!("{}spm-mix", spm.round() as u32));

            let cfg = MixConfig {
                target_spm: spm,
                crossfade_bars,
                perc: perc_opts,
                target_lufs: lufs,
                true_peak_db: -1.5,
                bitrate_kbps: bitrate,
                excerpt_sec,
                title: title.clone(),
                segment_name: None,
            };

            match output_mode {
                OutputMode::Continuous => {
                    let only_warped: Vec<WarpedTrack> =
                        warped_tracks.into_iter().map(|(w, _)| w).collect();
                    eprintln!(
                        "[3/3] Compiling continuous mix ({} tracks, {} bars crossfade, perc={}/{}, {:.1} dB, duck={:.1} dB, continuous={}) + mastering ...",
                        only_warped.len(),
                        crossfade_bars,
                        perc.name(),
                        metro_pattern.name(),
                        perc_db,
                        cfg.perc.duck_db,
                        cfg.perc.continuous
                    );
                    let compiled = compile_continuous_mix(&only_warped, &cfg)?;

                    if let Some(stem_dir) = keep_stems {
                        std::fs::create_dir_all(&stem_dir)?;
                        compiled.dry_music.write_wav_f32(&stem_dir.join("dry_mix.wav"))?;
                        compiled.perc_stem.write_wav_f32(&stem_dir.join("perc_stem.wav"))?;
                        eprintln!("Saved inspection stems in {}", stem_dir.display());
                    }

                    let stats = master_to_mp3(&compiled.final_mix, &out, &cfg)?;
                    print_compiled_report(&out, &compiled, &stats, &cfg, false);
                }
                OutputMode::Tracks => {
                    let items: Vec<(&WarpedTrack, TrackExportMeta, MixConfig)> = warped_tracks
                        .iter()
                        .map(|(w, m)| (w, m.clone(), cfg.clone()))
                        .collect();
                    let exported = export_individual_tracks(&items, &out, &title)?;
                    print_tracks_export_report(&exported);
                }
            }
            Ok(())
        }
        Commands::AuditionPresets {
            track,
            spm,
            out_dir,
            excerpt_sec,
            metro_pattern,
            perc_db,
            mult,
            force,
        } => {
            check_external_tools()?;
            let mut analyzer = Analyzer::load(&models_dir, cli.small_model)?;

            let path = if Path::new(&track).exists() {
                PathBuf::from(&track)
            } else {
                let db = LibraryDb::open(&db_path)?;
                let rec = db.resolve_single(&track)?;
                PathBuf::from(rec.path)
            };

            let name = track_display_name(&path);
            eprintln!("Analyzing & warping once: {name}");
            let (buf, grid, fit) = analyze_single(&mut analyzer, &path, spm, 6.0, mult)?;
            if !force && fit.stretch_pct.abs() > 6.0 {
                bail!(
                    "Track requires {:+.2}% stretch ({:.2} BPM x{:.1} vs {:.1} spm); pass --force to audition anyway",
                    fit.stretch_pct,
                    grid.source_bpm,
                    fit.multiplier,
                    spm
                );
            }
            let wt = warp_and_verify(
                name.clone(),
                &buf,
                grid,
                fit,
                WarpMode::Auto,
                false,
                &mut analyzer,
            )?;
            eprintln!(
                "Verified post-warp: {:.2} spm (err {:.3} spm), med {:.1} ms [{}]",
                wt.post_effective_spm, wt.bpm_error, wt.post_grid.median_residual_ms, wt.used_mode
            );

            std::fs::create_dir_all(&out_dir)?;
            let slug = sanitize_slug(&name);
            let mut presets = vec![PercPreset::None];
            presets.extend_from_slice(PercPreset::all_audible());

            for preset in presets {
                let out_path = out_dir.join(format!(
                    "{slug}-{}spm-{}.mp3",
                    spm.round() as u32,
                    preset.name()
                ));
                let cfg = MixConfig {
                    target_spm: spm,
                    crossfade_bars: 0,
                    perc: PercOptions {
                        preset,
                        pattern: metro_pattern,
                        level_db: perc_db,
                        adaptive_rms: true,
                        downbeat_accent: true,
                        alternating: true,
                        continuous: preset.is_metronome_style(),
                        duck_db: 0.0,
                    },
                    target_lufs: -14.0,
                    true_peak_db: -1.5,
                    bitrate_kbps: 256,
                    excerpt_sec: Some(excerpt_sec),
                    title: format!("{name} ({} spm - {})", spm.round() as u32, preset.name()),
                    segment_name: None,
                };
                let compiled = compile_continuous_mix(std::slice::from_ref(&wt), &cfg)?;
                let stats = master_to_mp3(&compiled.final_mix, &out_path, &cfg)?;
                println!(
                    "Rendered {:<10} -> {} ({:.2} MB)",
                    preset.name(),
                    out_path.display(),
                    stats.output_bytes as f64 / (1024.0 * 1024.0)
                );
            }
            Ok(())
        }
    }
}

fn warp_planned_track(
    pt: &PlannedTrack,
    warp_mode: WarpMode,
    skip_recheck: bool,
    analyzer: &mut Option<Analyzer>,
    models_dir: &Path,
    small_model: bool,
) -> Result<WarpedTrack> {
    eprintln!(
        "[1/2] Loaded: {} ({:.2} BPM x{:.1} -> {:+.2}%, {}, chill {:.0})",
        pt.record.filename,
        pt.grid.source_bpm,
        pt.fit.multiplier,
        pt.fit.stretch_pct,
        pt.record.display_genre(),
        pt.record.chill_score
    );
    let buf = AudioBuffer::decode_file(Path::new(&pt.record.path))?;
    eprintln!(
        "[2/2] Warping{} ...",
        if skip_recheck { "" } else { " + post-warp re-checking" }
    );
    let wt = if skip_recheck {
        warp::warp_only(
            pt.record.filename.clone(),
            &buf,
            pt.grid.clone(),
            pt.fit.clone(),
            warp_mode,
        )?
    } else {
        let az = load_analyzer_lazy(analyzer, models_dir, small_model)?;
        warp_and_verify(
            pt.record.filename.clone(),
            &buf,
            pt.grid.clone(),
            pt.fit.clone(),
            warp_mode,
            false,
            az,
        )?
    };
    eprintln!(
        "  Post-warp [{}]: {:.2} spm (err {:.3} spm), med {:.1} ms, downbeat conf {:.0}%",
        wt.used_mode,
        wt.post_effective_spm,
        wt.bpm_error,
        wt.post_grid.median_residual_ms,
        wt.post_grid.downbeat_confidence * 100.0
    );
    Ok(wt)
}

fn export_meta_from_record(rec: &TrackRecord) -> TrackExportMeta {
    TrackExportMeta {
        artist: rec.artist.clone(),
        title: rec.title.clone().or_else(|| Some(rec.filename.clone())),
        album: rec.album.clone(),
        genre: Some(rec.display_genre().to_string()).filter(|s| s != "-"),
    }
}

fn print_workout_plan(
    title: &str,
    segments: &[(&profile::SegmentSpec, Vec<PlannedTrack>, PercOptions)],
    crossfade_bars: usize,
    mode: OutputMode,
    out: &Path,
) {
    println!("\n=== Workout Plan: {title} ===");
    println!(
        "Output: {} ({})",
        out.display(),
        match mode {
            OutputMode::Continuous => "continuous mixed MP3",
            OutputMode::Tracks => "individual tempo-locked MP3s + .m3u",
        }
    );

    let mut grand_sec = 0.0f64;
    let mut total_tracks = 0usize;

    for (seg, tracks, perc) in segments {
        let fade_est = if crossfade_bars > 0 && mode == OutputMode::Continuous {
            crossfade_bars as f64 * 4.0 * (60.0 / seg.spm)
        } else {
            0.0
        };
        let mut seg_sec = 0.0f64;
        for (i, t) in tracks.iter().enumerate() {
            seg_sec += if i == 0 {
                t.estimated_warped_sec
            } else {
                (t.estimated_warped_sec - fade_est).max(10.0)
            };
        }
        grand_sec += seg_sec;
        total_tracks += tracks.len();

        println!(
            "\n--- Segment: {} | Target: {:.1} spm | Curve: {} | Est: {} (goal {}) | Perc: {}/{} ({:+.1} dB, duck {:.1} dB) ---",
            seg.name,
            seg.spm,
            seg.curve.name(),
            fmt_mmss(seg_sec),
            seg.duration,
            perc.preset.name(),
            perc.pattern.name(),
            perc.level_db,
            perc.duck_db
        );
        println!(
            "{:<3} {:<36} {:<15} {:>5} {:>7} {:>5} {:>7} {:>6}",
            "#", "Track", "Genre", "Chill", "SrcBPM", "Mult", "Str%", "Dur"
        );
        println!("{}", "-".repeat(92));
        for (i, t) in tracks.iter().enumerate() {
            println!(
                "{:<3} {:<36} {:<15} {:>5.0} {:>7.2} {:>4.1}x {:>+6.2}% {:>6}",
                i + 1,
                truncate(&t.record.filename, 36),
                truncate(t.record.display_genre(), 15),
                t.record.chill_score,
                t.grid.source_bpm,
                t.fit.multiplier,
                t.fit.stretch_pct,
                fmt_mmss(t.estimated_warped_sec)
            );
        }
    }

    println!(
        "\nTotal planned: {total_tracks} unique tracks, estimated duration ~{}",
        fmt_mmss(grand_sec)
    );
}

fn print_compiled_report(
    out: &Path,
    compiled: &CompiledMix,
    stats: &mix::MasteringStats,
    cfg: &MixConfig,
    show_segment: bool,
) {
    println!("\n=== Compiled Mix Report ===");
    println!(
        "Output:   {} ({:.2} MB, {} kbps CBR, {:.1} LUFS target, pre-norm {} LUFS / {} dBTP)",
        out.display(),
        stats.output_bytes as f64 / (1024.0 * 1024.0),
        cfg.bitrate_kbps,
        cfg.target_lufs,
        stats.input_i,
        stats.input_tp
    );
    println!(
        "Duration: {}  |  Metronome/Perc: {} ({}, {:+.1} dB, duck {:.1} dB, continuous={})",
        fmt_mmss(compiled.final_mix.duration_sec()),
        cfg.perc.preset.name(),
        cfg.perc.pattern.name(),
        cfg.perc.level_db,
        cfg.perc.duck_db,
        cfg.perc.continuous
    );
    if show_segment {
        println!(
            "\n{:<13} {:<12} {:<34} {:>7} {:>5} {:>7} {:>8} {:>6}",
            "Timeline", "Segment", "Track", "SrcBPM", "Mult", "Str%", "PostSPM", "Medms"
        );
        println!("{}", "-".repeat(100));
        for p in &compiled.placements {
            println!(
                "{}-{} {:<12} {:<34} {:>7.2} {:>4.1}x {:>+6.2}% {:>8.2} {:>6.1}",
                fmt_mmss(p.mix_start_sec),
                fmt_mmss(p.mix_end_sec),
                truncate(&p.segment, 12),
                truncate(&p.name, 34),
                p.source_bpm,
                p.multiplier,
                p.stretch_pct,
                p.post_effective_spm,
                p.post_med_ms,
            );
        }
    } else {
        println!(
            "\n{:<13} {:<42} {:>7} {:>5} {:>7} {:>8} {:>6} {:>10}",
            "Timeline", "Track", "SrcBPM", "Mult", "Str%", "PostSPM", "Medms", "Warp"
        );
        println!("{}", "-".repeat(104));
        for p in &compiled.placements {
            println!(
                "{}-{} {:<42} {:>7.2} {:>4.1}x {:>+6.2}% {:>8.2} {:>6.1} {:>10}",
                fmt_mmss(p.mix_start_sec),
                fmt_mmss(p.mix_end_sec),
                truncate(&p.name, 42),
                p.source_bpm,
                p.multiplier,
                p.stretch_pct,
                p.post_effective_spm,
                p.post_med_ms,
                p.warp_mode
            );
        }
    }
}

fn print_tracks_export_report(exported: &mix::PlaylistExport) {
    let total_dur: f64 = exported.tracks.iter().map(|t| t.duration_sec).sum();
    let total_mb: f64 = exported.tracks.iter().map(|t| t.bytes as f64).sum::<f64>() / (1024.0 * 1024.0);
    println!("\n=== Exported Per-Track Playlist ===");
    println!("Directory: {}", exported.out_dir.display());
    println!("Playlist:  {}", exported.m3u_path.display());
    println!(
        "Tracks:    {} ({} total, {:.2} MB)",
        exported.tracks.len(),
        fmt_mmss(total_dur),
        total_mb
    );
    for t in &exported.tracks {
        println!(
            "  [{:.0} spm | {} | {:.2} MB] {}",
            t.target_spm,
            fmt_mmss(t.duration_sec),
            t.bytes as f64 / (1024.0 * 1024.0),
            t.path.display()
        );
    }
}

fn split_csv_lower(raw: Option<&str>) -> Vec<String> {
    raw.map(|s| {
        s.split(',')
            .map(|p| p.trim().to_ascii_lowercase())
            .filter(|p| !p.is_empty())
            .collect()
    })
    .unwrap_or_default()
}

fn load_analyzer_lazy<'a>(
    slot: &'a mut Option<Analyzer>,
    models_dir: &Path,
    use_small: bool,
) -> Result<&'a mut Analyzer> {
    if slot.is_none() {
        *slot = Some(Analyzer::load(models_dir, use_small)?);
    }
    Ok(slot.as_mut().unwrap())
}

fn analyze_single(
    analyzer: &mut Analyzer,
    path: &Path,
    target_spm: f64,
    max_stretch: f64,
    forced_mult: Option<f64>,
) -> Result<(AudioBuffer, BeatGrid, CadenceFit)> {
    let buf = AudioBuffer::decode_file(path)?;
    let (_raw, grid) = analyzer.analyze_buffer(&buf)?;
    let fit = grid.fit_cadence(target_spm, max_stretch, forced_mult);
    Ok((buf, grid, fit))
}

fn collect_audio_files_recursive(inputs: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for inp in inputs {
        if !inp.exists() {
            bail!("Input path does not exist: {}", inp.display());
        }
        if inp.is_file() {
            let canon = std::fs::canonicalize(inp).unwrap_or_else(|_| inp.clone());
            if seen.insert(canon) {
                out.push(inp.clone());
            }
        } else if inp.is_dir() {
            let mut entries: Vec<PathBuf> = WalkDir::new(inp)
                .into_iter()
                .filter_map(|e| e.ok())
                .filter(|e| e.file_type().is_file() && is_audio_ext(e.path()))
                .map(|e| e.into_path())
                .collect();
            entries.sort();
            for p in entries {
                let canon = std::fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
                if seen.insert(canon) {
                    out.push(p);
                }
            }
        }
    }
    Ok(out)
}

fn is_audio_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| {
            matches!(
                e.to_ascii_lowercase().as_str(),
                "mp3" | "wav" | "flac" | "ogg" | "m4a" | "aac" | "aiff"
            )
        })
        .unwrap_or(false)
}

fn track_display_name(path: &Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string())
}

fn truncate(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else {
        let mut t: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        t.push('…');
        t
    }
}

fn fmt_mmss(sec: f64) -> String {
    let total = sec.round().max(0.0) as u64;
    format!("{:02}:{:02}", total / 60, total % 60)
}

fn sanitize_slug(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect::<String>()
        .split('-')
        .filter(|p| !p.is_empty())
        .take(5)
        .collect::<Vec<_>>()
        .join("-")
}
