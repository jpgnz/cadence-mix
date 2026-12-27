use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use beat_this::{BeatAnalysis, BeatThis, RtenRuntime};

use crate::audio::AudioBuffer;
use crate::grid::BeatGrid;

const MEL_MODEL_URL: &str =
    "https://raw.githubusercontent.com/danigb/beat-this-rs/main/models/mel_spectrogram.onnx";
const FULL_BEAT_MODEL_URL: &str =
    "https://github.com/danigb/beat-this-rs/releases/download/model-large/beat_this.onnx";
const SMALL_BEAT_MODEL_URL: &str =
    "https://raw.githubusercontent.com/danigb/beat-this-rs/main/models/beat_this_small.onnx";

pub struct Analyzer {
    bt: BeatThis<<RtenRuntime as beat_this::Runtime>::Model>,
}

impl Analyzer {
    /// Load `mel_spectrogram.onnx` and `beat_this.onnx` (or `beat_this_small.onnx`) from `models_dir`.
    pub fn load(models_dir: &Path, use_small: bool) -> Result<Self> {
        let mel_path = models_dir.join("mel_spectrogram.onnx");
        let beat_name = if use_small {
            "beat_this_small.onnx"
        } else {
            "beat_this.onnx"
        };
        let beat_path = models_dir.join(beat_name);

        if !mel_path.exists() || !beat_path.exists() {
            bail!(
                "Missing ONNX models in {} (expected {} and {}). Run `cadence-mix init` first.",
                models_dir.display(),
                mel_path.display(),
                beat_path.display()
            );
        }

        let bt = BeatThis::new(&RtenRuntime, &mel_path, &beat_path).with_context(|| {
            format!(
                "Failed to load Beat This! ONNX models from {}",
                models_dir.display()
            )
        })?;
        Ok(Self { bt })
    }

    /// Analyze a canonical AudioBuffer directly so timestamps share the exact PCM frame origin
    /// (zero MP3 encoder-delay mismatch between decoding and analysis).
    pub fn analyze_buffer(&mut self, buf: &AudioBuffer) -> Result<(BeatAnalysis, BeatGrid)> {
        let mono = buf.to_mono();
        let analysis = self
            .bt
            .analyze_owned(mono, buf.sample_rate)
            .context("Beat This! inference failed")?;
        let grid = BeatGrid::fit(&analysis.beats, &analysis.downbeats)?;
        Ok((analysis, grid))
    }
}

/// Default model directory (`./models`).
pub fn default_models_dir() -> PathBuf {
    PathBuf::from("models")
}

/// Download `mel_spectrogram.onnx` and `beat_this.onnx` (or small model) using `curl`.
pub fn download_models(models_dir: &Path, use_small: bool) -> Result<()> {
    std::fs::create_dir_all(models_dir)
        .with_context(|| format!("Failed to create {}", models_dir.display()))?;

    let mel_dst = models_dir.join("mel_spectrogram.onnx");
    if !mel_dst.exists() {
        eprintln!("Downloading mel_spectrogram.onnx ...");
        curl_download(MEL_MODEL_URL, &mel_dst)?;
    } else {
        eprintln!("Already present: {}", mel_dst.display());
    }

    let (beat_url, beat_name) = if use_small {
        (SMALL_BEAT_MODEL_URL, "beat_this_small.onnx")
    } else {
        (FULL_BEAT_MODEL_URL, "beat_this.onnx")
    };
    let beat_dst = models_dir.join(beat_name);
    if !beat_dst.exists() {
        eprintln!("Downloading {beat_name} ...");
        curl_download(beat_url, &beat_dst)?;
    } else {
        eprintln!("Already present: {}", beat_dst.display());
    }

    Ok(())
}

fn curl_download(url: &str, dest: &Path) -> Result<()> {
    let tmp = dest.with_extension("onnx.part");
    let status = Command::new("curl")
        .args(["-fL", "--progress-bar", "-o"])
        .arg(&tmp)
        .arg(url)
        .status()
        .with_context(|| format!("Failed to invoke curl for {url}"))?;
    if !status.success() {
        let _ = std::fs::remove_file(&tmp);
        bail!("curl failed downloading {url} (exit {status})");
    }
    std::fs::rename(&tmp, dest)?;
    Ok(())
}

/// Verify required external CLI tools (`ffmpeg`, `rubberband-r3`) are on PATH.
pub fn check_external_tools() -> Result<()> {
    let checks = [("ffmpeg", "-version"), ("rubberband-r3", "--version")];
    for (tool, flag) in checks {
        let ok = Command::new(tool)
            .arg(flag)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !ok {
            bail!("Required external tool `{tool}` not found or failed version check");
        }
    }
    Ok(())
}
