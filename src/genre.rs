use std::f32::consts::PI;
use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail};
use beat_this::{Model, RtenRuntime, Runtime, Tensor};
use rustfft::{FftPlanner, num_complex::Complex};
use serde::{Deserialize, Serialize};

use crate::audio::AudioBuffer;

const EFFNET_MODEL_URL: &str =
    "https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs-effnet-bsdynamic-1.onnx";
const EFFNET_META_URL: &str =
    "https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs-effnet-bsdynamic-1.json";
const MOOD_RELAXED_URL: &str =
    "https://essentia.upf.edu/models/classification-heads/mood_relaxed/mood_relaxed-discogs-effnet-1.onnx";
const MOOD_AGGRESSIVE_URL: &str =
    "https://essentia.upf.edu/models/classification-heads/mood_aggressive/mood_aggressive-discogs-effnet-1.onnx";

const EFFNET_SR: usize = 16_000;
const N_FFT: usize = 512;
const HOP: usize = 256;
const N_MELS: usize = 96;
const PATCH_FRAMES: usize = 128; // ~2.05s per patch

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenrePrediction {
    /// Clean human-readable primary subgenre (e.g. "Drum n Bass", "Deep House", "Ambient").
    pub primary_genre: String,
    /// Broad parent genre (e.g. "Electronic", "Hip Hop", "Rock").
    pub parent_genre: String,
    /// Top-3 Discogs labels with confidence scores (0..1).
    pub top_genres: Vec<(String, f32)>,
    /// Neural `mood_relaxed` probability (0..1).
    pub mood_relaxed: f64,
    /// Neural `mood_aggressive` probability (0..1).
    pub mood_aggressive: f64,
}

#[derive(Deserialize)]
struct EffnetMetadata {
    classes: Vec<String>,
}

pub struct GenreClassifier {
    effnet: <RtenRuntime as Runtime>::Model,
    relaxed_head: Option<<RtenRuntime as Runtime>::Model>,
    aggressive_head: Option<<RtenRuntime as Runtime>::Model>,
    classes: Vec<String>,
    mel_filters: Vec<Vec<(usize, f32)>>,
    hann: Vec<f32>,
}

impl GenreClassifier {
    /// Load Discogs-EffNet ONNX model + optional mood heads from `models_dir`.
    /// Returns `Ok(None)` if the models haven't been downloaded yet (graceful degradation).
    pub fn try_load(models_dir: &Path) -> Result<Option<Self>> {
        let effnet_path = models_dir.join("discogs-effnet-bsdynamic-1.onnx");
        let meta_path = models_dir.join("discogs-effnet-bsdynamic-1.json");
        if !effnet_path.exists() || !meta_path.exists() {
            return Ok(None);
        }

        let meta_str = std::fs::read_to_string(&meta_path)
            .with_context(|| format!("Failed to read {}", meta_path.display()))?;
        let meta: EffnetMetadata = serde_json::from_str(&meta_str)
            .with_context(|| format!("Failed to parse {}", meta_path.display()))?;

        let effnet = RtenRuntime
            .load_model(&effnet_path)
            .with_context(|| format!("Failed to load {}", effnet_path.display()))?;

        let relaxed_path = models_dir.join("mood_relaxed-discogs-effnet-1.onnx");
        let relaxed_head = if relaxed_path.exists() {
            Some(
                RtenRuntime
                    .load_model(&relaxed_path)
                    .with_context(|| format!("Failed to load {}", relaxed_path.display()))?,
            )
        } else {
            None
        };

        let aggressive_path = models_dir.join("mood_aggressive-discogs-effnet-1.onnx");
        let aggressive_head = if aggressive_path.exists() {
            Some(
                RtenRuntime
                    .load_model(&aggressive_path)
                    .with_context(|| format!("Failed to load {}", aggressive_path.display()))?,
            )
        } else {
            None
        };

        let mel_filters = build_slaney_mel_filterbank(EFFNET_SR, N_FFT, N_MELS, 0.0, 8000.0);
        let hann: Vec<f32> = (0..N_FFT)
            .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / N_FFT as f32).cos()))
            .collect();

        Ok(Some(Self {
            effnet,
            relaxed_head,
            aggressive_head,
            classes: meta.classes,
            mel_filters,
            hann,
        }))
    }

    /// Classify a decoded canonical AudioBuffer into top Discogs subgenres + relaxed/aggressive moods.
    pub fn classify_buffer(&mut self, buf: &AudioBuffer) -> Result<GenrePrediction> {
        let mono_44k = buf.to_mono();
        let mono_16k = resample_sinc_lowpass(&mono_44k, buf.sample_rate as usize, EFFNET_SR);

        // Compute Essentia-compatible 96-band log-mel spectrogram: log10(10000 * power_mel + 1)
        let frames = self.compute_log_mel(&mono_16k);
        if frames.len() < PATCH_FRAMES {
            bail!(
                "Track too short ({} mel frames < {}) for Discogs-EffNet",
                frames.len(),
                PATCH_FRAMES
            );
        }

        // Sample up to 24 evenly spaced 2.05-second patches across the full track (~49s coverage)
        // to keep per-track inference fast (~0.3-0.6s) while capturing intro/drop/breakdown/outro.
        let total_patches = frames.len() / PATCH_FRAMES;
        let max_patches = 24usize;
        let step = (total_patches / max_patches).max(1);
        let patch_indices: Vec<usize> = (0..total_patches).step_by(step).take(max_patches).collect();
        let batch = patch_indices.len();

        let mut input_data = Vec::with_capacity(batch * PATCH_FRAMES * N_MELS);
        for &p_idx in &patch_indices {
            let start = p_idx * PATCH_FRAMES;
            for f in 0..PATCH_FRAMES {
                input_data.extend_from_slice(&frames[start + f]);
            }
        }

        let input_tensor = Tensor {
            shape: vec![batch, PATCH_FRAMES, N_MELS],
            data: input_data,
        };

        let outputs = self
            .effnet
            .run(&[("melspectrogram", &input_tensor)])
            .context("Discogs-EffNet ONNX inference failed")?;

        // PartitionedCall:0 -> [batch, 400] genre probabilities
        // PartitionedCall:1 -> [batch, 1280] embeddings
        let genre_tensor = outputs
            .get("PartitionedCall:0")
            .or_else(|| outputs.values().find(|t| t.shape.last() == Some(&400)))
            .context("Missing 400-class genre output from Discogs-EffNet")?;

        let num_classes = self.classes.len().min(400);
        let mut avg_probs = vec![0.0f32; num_classes];
        for b in 0..batch {
            let row = &genre_tensor.data[b * 400..b * 400 + num_classes];
            for c in 0..num_classes {
                avg_probs[c] += row[c];
            }
        }
        for p in &mut avg_probs {
            *p /= batch as f32;
        }

        let mut ranked: Vec<(usize, f32)> = avg_probs.into_iter().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        let top_genres: Vec<(String, f32)> = ranked
            .iter()
            .take(3)
            .map(|&(idx, prob)| (self.classes[idx].clone(), prob))
            .collect();

        let (parent_genre, primary_genre) = if let Some((top_label, _)) = top_genres.first() {
            split_discogs_label(top_label)
        } else {
            ("Unknown".to_string(), "Unknown".to_string())
        };

        // Run mood classification heads on the [batch, 1280] embeddings
        let (mut mood_relaxed, mut mood_aggressive) = (0.5f64, 0.5f64);
        if let Some(emb_tensor) = outputs
            .get("PartitionedCall:1")
            .or_else(|| outputs.values().find(|t| t.shape.last() == Some(&1280)))
        {
            if let Some(ref mut rel_model) = self.relaxed_head {
                // classes: ["non_relaxed", "relaxed"] => index 1
                if let Ok(p) = run_mood_head(rel_model, emb_tensor, batch, 1) {
                    mood_relaxed = p;
                }
            }
            if let Some(ref mut agg_model) = self.aggressive_head {
                // classes: ["aggressive", "not_aggressive"] => index 0
                if let Ok(p) = run_mood_head(agg_model, emb_tensor, batch, 0) {
                    mood_aggressive = p;
                }
            }
        }

        Ok(GenrePrediction {
            primary_genre,
            parent_genre,
            top_genres,
            mood_relaxed,
            mood_aggressive,
        })
    }

    fn compute_log_mel(&self, samples_16k: &[f32]) -> Vec<[f32; N_MELS]> {
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(N_FFT);
        let half = N_FFT / 2 + 1;
        let mut buf = vec![Complex::new(0.0f32, 0.0); N_FFT];
        let mut power = vec![0.0f32; half];

        let num_frames = samples_16k.len().saturating_sub(N_FFT) / HOP + 1;
        let mut frames = Vec::with_capacity(num_frames);

        // Matches Essentia `Windowing(normalized=false) -> Spectrum -> MelBands(type=power, normalize=unit_tri)`
        // and `librosa.feature.melspectrogram(n_fft=512, hop_length=256, n_mels=96, power=2.0, norm="slaney")`:
        // unscaled FFT power `|X|^2`.
        let mut start = 0usize;
        while start + N_FFT <= samples_16k.len() {
            for i in 0..N_FFT {
                buf[i] = Complex::new(samples_16k[start + i] * self.hann[i], 0.0);
            }
            fft.process(&mut buf);

            for k in 0..half {
                let re = buf[k].re;
                let im = buf[k].im;
                power[k] = re * re + im * im;
            }

            let mut mel_frame = [0.0f32; N_MELS];
            for (m, weights) in self.mel_filters.iter().enumerate() {
                let mut sum = 0.0f32;
                for &(bin, w) in weights {
                    sum += power[bin] * w;
                }
                // Essentia TensorflowInputMusiCNN / EffnetDiscogs log compression:
                // log10(10000 * energy + 1)
                mel_frame[m] = (10_000.0 * sum + 1.0).log10();
            }
            frames.push(mel_frame);
            start += HOP;
        }
        frames
    }
}

fn run_mood_head(
    model: &mut <RtenRuntime as Runtime>::Model,
    emb_tensor: &Tensor,
    batch: usize,
    target_class_idx: usize,
) -> Result<f64> {
    let input = Tensor {
        shape: vec![batch, 1280],
        data: emb_tensor.data.clone(),
    };
    let out = model.run(&[("embeddings", &input)])?;
    let probs = out
        .get("model/Softmax")
        .or_else(|| out.values().find(|t| t.shape.last() == Some(&2)))
        .context("Missing 2-class softmax output from mood head")?;

    let mut sum = 0.0f64;
    for b in 0..batch {
        sum += probs.data[b * 2 + target_class_idx] as f64;
    }
    Ok((sum / batch as f64).clamp(0.0, 1.0))
}

fn split_discogs_label(label: &str) -> (String, String) {
    if let Some((parent, sub)) = label.split_once("---") {
        (parent.trim().to_string(), sub.trim().to_string())
    } else {
        (label.trim().to_string(), label.trim().to_string())
    }
}

/// Download Discogs-EffNet + class metadata + mood_relaxed & mood_aggressive ONNX weights.
pub fn download_genre_models(models_dir: &Path) -> Result<()> {
    std::fs::create_dir_all(models_dir)?;
    let assets = [
        ("discogs-effnet-bsdynamic-1.onnx", EFFNET_MODEL_URL),
        ("discogs-effnet-bsdynamic-1.json", EFFNET_META_URL),
        ("mood_relaxed-discogs-effnet-1.onnx", MOOD_RELAXED_URL),
        ("mood_aggressive-discogs-effnet-1.onnx", MOOD_AGGRESSIVE_URL),
    ];

    for (name, url) in assets {
        let dest = models_dir.join(name);
        if dest.exists() {
            eprintln!("Already present: {}", dest.display());
            continue;
        }
        eprintln!("Downloading {name} ...");
        let tmp = dest.with_extension("part");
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
        std::fs::rename(&tmp, &dest)?;
    }
    Ok(())
}

/// Anti-aliased downsampling from `src_sr` (eg 44100 Hz) to `dst_sr` (16000 Hz)
/// using a Hann-windowed sinc low-pass kernel below Nyquist (`dst_sr / 2`).
fn resample_sinc_lowpass(input: &[f32], src_sr: usize, dst_sr: usize) -> Vec<f32> {
    if src_sr == dst_sr || input.is_empty() {
        return input.to_vec();
    }
    let ratio = src_sr as f64 / dst_sr as f64;
    let out_len = ((input.len() as f64) / ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);

    // 13-tap windowed-sinc kernel centered at fractional input position
    let half_taps = 6isize;
    let cutoff = 0.90 / ratio.max(1.0); // slight guard below 8 kHz Nyquist

    for i in 0..out_len {
        let center = i as f64 * ratio;
        let c_idx = center.floor() as isize;
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;

        for k in -half_taps..=half_taps {
            let idx = c_idx + k;
            if idx < 0 || idx >= input.len() as isize {
                continue;
            }
            let x = (idx as f64) - center;
            let sinc = if x.abs() < 1e-9 {
                1.0
            } else {
                let px = std::f64::consts::PI * cutoff * x;
                px.sin() / px
            };
            let win = 0.5
                * (1.0
                    + (std::f64::consts::PI * x / (half_taps as f64 + 1.0)).cos());
            let w = sinc * win;
            acc += (input[idx as usize] as f64) * w;
            wsum += w;
        }
        out.push(if wsum.abs() > 1e-9 {
            (acc / wsum) as f32
        } else {
            0.0
        });
    }
    out
}

/// Slaney-scale triangular Mel filterbank matching librosa (`htk=False`) / Essentia (`unit_tri`).
fn build_slaney_mel_filterbank(
    sr: usize,
    n_fft: usize,
    n_mels: usize,
    fmin: f64,
    fmax: f64,
) -> Vec<Vec<(usize, f32)>> {
    let half_bins = n_fft / 2 + 1;
    let mel_min = hz_to_mel_slaney(fmin);
    let mel_max = hz_to_mel_slaney(fmax);

    let mel_points: Vec<f64> = (0..=(n_mels + 1))
        .map(|i| mel_min + (mel_max - mel_min) * (i as f64) / ((n_mels + 1) as f64))
        .collect();
    let hz_points: Vec<f64> = mel_points.iter().map(|&m| mel_to_hz_slaney(m)).collect();
    let fft_freqs: Vec<f64> = (0..half_bins)
        .map(|k| (k as f64) * (sr as f64) / (n_fft as f64))
        .collect();

    let mut filters = Vec::with_capacity(n_mels);
    for m in 0..n_mels {
        let f_left = hz_points[m];
        let f_center = hz_points[m + 1];
        let f_right = hz_points[m + 2];
        // Slaney area normalization (2 / (f_right - f_left))
        let enorm = 2.0 / (f_right - f_left).max(1e-9);
        let mut band = Vec::new();
        for (k, &f) in fft_freqs.iter().enumerate() {
            let w = if f > f_left && f <= f_center {
                (f - f_left) / (f_center - f_left).max(1e-9)
            } else if f > f_center && f < f_right {
                (f_right - f) / (f_right - f_center).max(1e-9)
            } else {
                0.0
            };
            if w > 0.0 {
                band.push((k, (w * enorm) as f32));
            }
        }
        filters.push(band);
    }
    filters
}

fn hz_to_mel_slaney(f: f64) -> f64 {
    let f_min = 0.0;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if f >= min_log_hz {
        min_log_mel + (f / min_log_hz).ln() / logstep
    } else {
        (f - f_min) / f_sp
    }
}

fn mel_to_hz_slaney(m: f64) -> f64 {
    let f_min = 0.0;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if m >= min_log_mel {
        min_log_hz * (logstep * (m - min_log_mel)).exp()
    } else {
        f_min + f_sp * m
    }
}
