use std::path::Path;
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};

pub const SAMPLE_RATE: u32 = 44_100;
pub const CHANNELS: u16 = 2;

/// Canonical stereo f32 audio buffer at 44,100 Hz.
/// Interleaved layout: `[L0, R0, L1, R1, ...]`.
#[derive(Debug, Clone)]
pub struct AudioBuffer {
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

impl AudioBuffer {
    pub fn new_stereo(frames: usize) -> Self {
        Self {
            sample_rate: SAMPLE_RATE,
            channels: CHANNELS,
            samples: vec![0.0; frames * CHANNELS as usize],
        }
    }

    pub fn frames(&self) -> usize {
        self.samples.len() / self.channels as usize
    }

    pub fn duration_sec(&self) -> f64 {
        self.frames() as f64 / self.sample_rate as f64
    }

    /// Downmix to mono f32 for beat-this neural analysis.
    pub fn to_mono(&self) -> Vec<f32> {
        let ch = self.channels as usize;
        if ch == 1 {
            return self.samples.clone();
        }
        let frames = self.frames();
        let mut mono = Vec::with_capacity(frames);
        let inv = 1.0 / ch as f32;
        for f in 0..frames {
            let base = f * ch;
            let mut sum = 0.0f32;
            for c in 0..ch {
                sum += self.samples[base + c];
            }
            mono.push(sum * inv);
        }
        mono
    }

    /// Decode any audio file (MP3, WAV, FLAC, OGG, M4A) to canonical 44.1 kHz stereo f32 via FFmpeg.
    /// Explicitly selects the first audio stream (`-map 0:a:0`) so embedded album art (`mjpeg`)
    /// never interferes with decoding.
    pub fn decode_file(path: &Path) -> Result<Self> {
        let output = Command::new("ffmpeg")
            .args(["-v", "error", "-nostdin", "-i"])
            .arg(path)
            .args([
                "-map",
                "0:a:0",
                "-vn",
                "-ac",
                "2",
                "-ar",
                &SAMPLE_RATE.to_string(),
                "-f",
                "f32le",
                "pipe:1",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .with_context(|| format!("Failed to invoke ffmpeg to decode {}", path.display()))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!(
                "ffmpeg decode failed for {}: {}",
                path.display(),
                stderr.trim()
            );
        }

        let bytes = output.stdout;
        if bytes.len() % 4 != 0 {
            bail!(
                "ffmpeg produced non-4-byte-aligned f32le stream ({} bytes) for {}",
                bytes.len(),
                path.display()
            );
        }
        let mut samples = Vec::with_capacity(bytes.len() / 4);
        for &chunk in bytes.as_chunks::<4>().0 {
            samples.push(f32::from_le_bytes(chunk));
        }
        if samples.is_empty() {
            bail!("Decoded audio is empty for {}", path.display());
        }

        Ok(Self {
            sample_rate: SAMPLE_RATE,
            channels: CHANNELS,
            samples,
        })
    }

    /// Write buffer to a 32-bit float WAV file (lossless intermediate for Rubber Band / FFmpeg).
    pub fn write_wav_f32(&self, path: &Path) -> Result<()> {
        let spec = WavSpec {
            channels: self.channels,
            sample_rate: self.sample_rate,
            bits_per_sample: 32,
            sample_format: SampleFormat::Float,
        };
        let mut writer = WavWriter::create(path, spec)
            .with_context(|| format!("Failed to create WAV {}", path.display()))?;
        for &s in &self.samples {
            writer.write_sample(s)?;
        }
        writer.finalize()?;
        Ok(())
    }

    /// Read a WAV file (float or int) into an AudioBuffer.
    pub fn read_wav(path: &Path) -> Result<Self> {
        let mut reader = WavReader::open(path)
            .with_context(|| format!("Failed to open WAV {}", path.display()))?;
        let spec = reader.spec();
        let samples: Vec<f32> = match spec.sample_format {
            SampleFormat::Float => reader
                .samples::<f32>()
                .collect::<std::result::Result<Vec<_>, _>>()?,
            SampleFormat::Int => {
                let max_val = (1i64 << (spec.bits_per_sample - 1)) as f32;
                reader
                    .samples::<i32>()
                    .map(|r| r.map(|v| v as f32 / max_val))
                    .collect::<std::result::Result<Vec<_>, _>>()?
            }
        };
        Ok(Self {
            sample_rate: spec.sample_rate,
            channels: spec.channels,
            samples,
        })
    }

    /// Compute windowed RMS around a center frame (half_window frames on each side).
    pub fn window_rms(&self, center_frame: usize, half_window: usize) -> f32 {
        let total = self.frames();
        if total == 0 {
            return 0.0;
        }
        let start = center_frame.saturating_sub(half_window).min(total);
        let end = (center_frame + half_window).min(total);
        if start >= end {
            return 0.0;
        }
        let ch = self.channels as usize;
        let mut sum_sq = 0.0f64;
        let count = (end - start) * ch;
        for f in start..end {
            let base = f * ch;
            for c in 0..ch {
                let s = self.samples[base + c] as f64;
                sum_sq += s * s;
            }
        }
        (sum_sq / count as f64).sqrt() as f32
    }

    /// Find first and last frame where short-window RMS exceeds `threshold_db` (e.g., -45 dB).
    pub fn active_frame_bounds(&self, threshold_db: f32) -> (usize, usize) {
        let total = self.frames();
        if total == 0 {
            return (0, 0);
        }
        let thresh_lin = 10.0f32.powf(threshold_db / 20.0);
        let step = (self.sample_rate as usize / 20).max(1); // 50 ms hops
        let half = step;

        let mut first = 0usize;
        let mut f = 0usize;
        while f < total {
            if self.window_rms(f, half) >= thresh_lin {
                first = f;
                break;
            }
            f += step;
        }

        let mut last = total;
        let mut r = total;
        while r > first {
            let probe = r.saturating_sub(step / 2);
            if self.window_rms(probe, half) >= thresh_lin {
                last = r;
                break;
            }
            r = r.saturating_sub(step);
        }
        (first, last.max(first))
    }

    /// Peak absolute sample amplitude.
    pub fn peak(&self) -> f32 {
        self.samples
            .iter()
            .fold(0.0f32, |acc, &s| acc.max(s.abs()))
    }
}
