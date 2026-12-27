# cadence-mix

A local CLI tool that analyzes audio files (MP3, WAV, FLAC, OGG, M4A, AAC, AIFF), warps them to a target running cadence, and compiles them into either a single continuous crossfaded MP3 or a folder of tempo-locked tracks + `.m3u` playlist.

I built this because running at a steady cadence can be hard and streaming apps' so-called assistance modes for this functionality are average at best. Equally, some tracks don't always have enough percussive attack to hold your stride through quiet breakdowns. Cadence-mix measures the actual beat grid, warps cleanly with Rubber Band R3, verifies the tempo locked before adding clicks, and renders CBR MP3s that play cleanly on any device you might be running with.

## Requirements

- Rust toolchain (2024 edition)
- `ffmpeg` and `ffprobe` on `PATH`
- `rubberband-r3` on `PATH` (Rubber Band v4 CLI; `ffmpeg`'s built-in filter doesn't expose the R3 Finer engine or `--timemap`, so we call `rubberband-r3` directly)
- `curl` (only needed once for `cadence-mix init`)
- Optional for interactive `audit`: one of `pw-play`, `ffplay`, `paplay`, or `aplay`

## Quick start

Build the release binary and download the ONNX models into `./models`:

```bash
git clone https://github.com/jpgnz/cadence-mix
cd cadence-mix
cargo build --release
./target/release/cadence-mix init
```

If you don't want the optional Discogs-EffNet genre and mood models (~19 MB, non-commercial license - see below), pass `--no-genre-models`.

Scan a folder of local audio into `library.db` (files are keyed by BLAKE3 content hash, so re-running skips anything already scanned and ignores duplicates):

```bash
cadence-mix scan ./music
```

Check what fits a target cadence (default 168 spm, ±6% max stretch):

```bash
cadence-mix report --spm 168 --filter compatible --sort chill
```

Audition tricky tracks with a click track before putting them in a mix:

```bash
cadence-mix audit --spm 168 --pending
```

Compile a continuous 45-minute mix straight from the library, or from one of the TOML profiles in `profiles/`:

```bash
cadence-mix mix --from-db --spm 168 --duration 45m --curve chill --perc clave -o out/chill-45m.mp3
cadence-mix compile profiles/progression-55m.toml --dry-run
cadence-mix compile profiles/progression-55m.toml
```

## How the pipeline works

Beat and grid fitting - Each track is decoded to 44.1 kHz stereo PCM via `ffmpeg` and analyzed with `Beat This!` (`beat-this-rs` running on `rten`, no Python needed). Raw model output is quantized to 50 fps (20 ms frames), which is too coarse for single-beat BPM estimates over a 5-minute song. To get sub-millisecond tempo and phase, we run a circular phase-coherence sweep across the whole track and polish it with two-pass trimmed OLS, then fit downbeats and measure rolling 8-beat drift.

Cadence folding - Tracks map onto your target spm via `0.5x`, `1x`, or `2x`. An 84 BPM chill track folds at `2x` to 168 spm (two footsteps per musical beat), and you can override the multiplier, phase nudge, or downbeat per track during `audit` or with `approve`.

Genre and chill scoring - Every scan computes pure-Rust acoustic descriptors (median RMS, dynamic range, spectral centroid, onset density) and reads embedded tags via `ffprobe`. If the Discogs-EffNet models are present, `scan` (or `tag` on an existing DB) also classifies 400 Discogs subgenres plus `mood_relaxed` / `mood_aggressive` and blends everything into a 0-100 `chill_score`. I think it's pretty handy for keeping Zone-2 runs calm instead of accidentally dropping peak-hour DnB into a recovery jog.

Warping and post-warp re-check - Steady electronic tracks get a uniform Rubber Band R3 ratio. Tracks with real tempo drift (eg live drummers) get a 2-bar `--timemap` so Rubber Band corrects drift without warbling on noisy single-beat predictions. By default we re-run `Beat This!` on the warped audio *before* adding percussion, so the reported post-warp spm and residuals aren't biased by our own click track. Pass `--skip-recheck` if you'd rather project the grid analytically and save time.

Metronome / percussion stems - Optional synthesized backing locked to the exact post-warp footstep grid (`round(origin + n * sr * 60 / spm)`), with adaptive RMS leveling and optional light sidechain ducking (`--perc-duck-db`). Presets are `metronome`, `clave`, `air`, `wood`, `pulse`, `invisible`, and `none`; patterns are `auto`, `even`, `subdivided`, and `musical`. You can A/B all of them on a single track with `cadence-mix audition-presets <track> --spm 168`.

Mastering and output - `continuous` mode stitches tracks with bar-aligned equal-power crossfades and an unbroken cadence clock. `tracks` mode exports individual tempo-locked MP3s plus an `#EXTM3U` playlist. Both paths run 2-pass EBU R128 `loudnorm` (default `-14 LUFS`, `-1.5 dBTP`) and encode 44.1 kHz stereo 256 kbps CBR MP3 with ID3v2.3 tags including `TBPM`. CBR avoids the occasional seek and duration bugs you get with VBR on watches and dedicated players.

## Workout profiles

Three example TOML profiles live in `profiles/` (or generate fresh copies anywhere with `cadence-mix profile init --dir <dir>`):

- `profiles/chill-zone2-45m.toml` - 45 min @ 168 spm, chill curve, `chill_min = 45`, wood clave backing
- `profiles/steady-168-60m.toml` - 60 min @ 168 spm, peak energy curve, metronome backing
- `profiles/progression-55m.toml` - 10 min @ 162 spm -> 35 min @ 168 spm -> 10 min @ 172 spm, stitched with crossfades between segments

Run `cadence-mix compile <profile.toml> --dry-run` first to inspect the selected tracklist, artist spacing, and stretch percentages before rendering audio. You can also pass `--output-mode tracks` or `--seed <n>` to shuffle from the same library pool.

## Interactive audit

`cadence-mix audit` plays four short click-mixed excerpts (intro / mid / breakdown / outro) per track in the terminal and saves approvals or overrides back to SQLite:

- `1`-`4` - jump to intro, mid, breakdown, or outro excerpt
- `p` / `Space` - replay current excerpt; `x` - stop playback
- `m` - cycle cadence multiplier (`auto` -> `0.5x` -> `1x` -> `2x`)
- `w` - toggle warped vs original tempo
- `<` / `>` - nudge phase `-5 ms` / `+5 ms`
- `b` - shift Bar-1 downbeat forward by 1 beat
- `c` / `t` - cycle percussion preset / subdivision pattern
- `a` / `r` / `s` / `q` - approve, reject, skip, or quit

If you're running headless or don't have a supported CLI audio player installed, pass `--render-dir <dir>` to write the 4 click-mixed WAV excerpts to disk instead.

## Licenses and model credits

- This repository's source code is licensed under the MIT License (see `LICENSE`).
- Beat tracking uses [`beat-this-rs`](https://github.com/danigb/beat-this-rs) and the [`Beat This!`](https://github.com/CPJKU/beat_this) ONNX weights (MIT).
- Optional genre and mood classification downloads [Essentia Discogs-EffNet](https://essentia.upf.edu/models.html) weights from MTG-UPF, which are licensed under CC BY-NC-SA 4.0 (non-commercial use). Nothing in this repo bundles those weights; `cadence-mix init --no-genre-models` skips them.
