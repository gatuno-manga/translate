//! PP-OCRv5 mobile (PaddlePaddle, Apache-2.0): a DB text-line detector followed by a CTC
//! line recogniser. Recognition models exist per script family (`en`, `latin`, `korean`);
//! the detector is shared.

use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use image::imageops::{FilterType, resize};
use image::{GrayImage, Luma, Rgb, RgbImage};
use imageproc::region_labelling::{Connectivity, connected_components};
use ndarray::Array4;
use ort::environment::Environment;
use ort::inputs;
use ort::session::Session;
use ort::value::TensorRef;
use yaml_rust2::YamlLoader;

use super::{Ocr, Script, is_plausible};
use crate::geometry::Rect;
use crate::onnx::load_session;

/// White margin added around the crop; the detector misses lines that touch the border.
const CROP_MARGIN: u32 = 8;
/// The detector works on sides that are multiples of 32.
const DET_STRIDE: u32 = 32;
/// Crops are scaled so their long side approaches this, without enlarging more than 2×.
const DET_TARGET_LONG_SIDE: f32 = 960.0;
const DET_MAX_UPSCALE: f32 = 2.0;
/// Values from the model's `inference.yml` (DBPostProcess).
const DET_PIXEL_THRESHOLD: f32 = 0.3;
const DET_BOX_THRESHOLD: f32 = 0.6;
const DET_UNCLIP_RATIO: f32 = 1.5;
/// ImageNet statistics, applied to BGR channels as PaddleOCR does.
const DET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const DET_STD: [f32; 3] = [0.229, 0.224, 0.225];

const REC_HEIGHT: u32 = 48;
const REC_MAX_WIDTH: u32 = 3200;
/// Lines read with lower mean confidence are dropped as noise.
const REC_MIN_SCORE: f32 = 0.5;

pub struct PaddleOcr {
    detector: Session,
    recognizer: Session,
    charset: Vec<char>,
    script: Script,
}

impl PaddleOcr {
    pub fn new(
        env: &Environment,
        detector_model: &Path,
        recognizer_dir: &Path,
        script: Script,
        intra_threads: usize,
    ) -> Result<Self> {
        Ok(Self {
            detector: load_session(env, detector_model, intra_threads)?,
            recognizer: load_session(env, &recognizer_dir.join("inference.onnx"), intra_threads)?,
            charset: load_charset(&recognizer_dir.join("inference.yml"))?,
            script,
        })
    }

    fn detect_lines(&mut self, image: &RgbImage) -> Result<Vec<Rect>> {
        let (width, height) = image.dimensions();
        let long = width.max(height) as f32;
        let scale = (DET_TARGET_LONG_SIDE / long).min(DET_MAX_UPSCALE);
        let to_stride =
            |v: u32| (((v as f32 * scale) / DET_STRIDE as f32).round() as u32).max(1) * DET_STRIDE;
        let (dw, dh) = (to_stride(width), to_stride(height));
        let resized = resize(image, dw, dh, FilterType::Triangle);

        let mut tensor = Array4::<f32>::zeros((1, 3, dh as usize, dw as usize));
        for (x, y, Rgb([r, g, b])) in resized.enumerate_pixels() {
            for (c, v) in [*b, *g, *r].into_iter().enumerate() {
                tensor[[0, c, y as usize, x as usize]] =
                    (v as f32 / 255.0 - DET_MEAN[c]) / DET_STD[c];
            }
        }
        let outputs = self
            .detector
            .run(inputs! { "x" => TensorRef::from_array_view(tensor.view())? })
            .context("text line detection failed")?;
        let probability = outputs[0].try_extract_array::<f32>()?;
        let prob = |x: u32, y: u32| probability[[0, 0, y as usize, x as usize]];

        let binary = GrayImage::from_fn(dw, dh, |x, y| {
            Luma([if prob(x, y) > DET_PIXEL_THRESHOLD {
                255
            } else {
                0
            }])
        });
        let labels = connected_components(&binary, Connectivity::Eight, Luma([0]));
        let mut components: Vec<Component> = Vec::new();
        for (x, y, label) in labels.enumerate_pixels() {
            let l = label[0] as usize;
            if l == 0 {
                continue;
            }
            if components.len() < l {
                components.resize(l, Component::default());
            }
            components[l - 1].add(x, y, prob(x, y));
        }

        let (sx, sy) = (dw as f32 / width as f32, dh as f32 / height as f32);
        Ok(components
            .into_iter()
            .filter(|c| c.pixels > 0 && c.score() >= DET_BOX_THRESHOLD)
            .filter_map(|c| {
                let (x0, y0, x1, y1) = c.unclipped();
                let rect =
                    Rect::from_f32_clamped(x0 / sx, y0 / sy, x1 / sx, y1 / sy, width, height);
                (rect.width() >= 3 && rect.height() >= 3).then_some(rect)
            })
            .collect())
    }

    fn recognize_line(&mut self, line: &RgbImage) -> Result<(String, f32)> {
        let (width, height) = line.dimensions();
        let target_width = ((REC_HEIGHT as f32 * width as f32 / height as f32).ceil() as u32)
            .clamp(REC_HEIGHT / 3, REC_MAX_WIDTH);
        let resized = resize(line, target_width, REC_HEIGHT, FilterType::Triangle);

        let mut tensor = Array4::<f32>::zeros((1, 3, REC_HEIGHT as usize, target_width as usize));
        for (x, y, Rgb([r, g, b])) in resized.enumerate_pixels() {
            for (c, v) in [*b, *g, *r].into_iter().enumerate() {
                tensor[[0, c, y as usize, x as usize]] = v as f32 / 127.5 - 1.0;
            }
        }
        let outputs = self
            .recognizer
            .run(inputs! { "x" => TensorRef::from_array_view(tensor.view())? })
            .context("text line recognition failed")?;
        let probabilities = outputs[0].try_extract_array::<f32>()?;
        let shape = probabilities.shape();
        if shape.len() != 3 {
            bail!("unexpected recogniser output shape {shape:?}");
        }
        let steps = (0..shape[1]).map(|t| {
            (0..shape[2])
                .map(|c| (c, probabilities[[0, t, c]]))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap_or((0, 0.0))
        });
        Ok(ctc_greedy_decode(steps, &self.charset))
    }
}

impl Ocr for PaddleOcr {
    fn read(&mut self, crop: &RgbImage) -> Result<Option<String>> {
        let padded = with_margin(crop, CROP_MARGIN);
        let mut lines = self.detect_lines(&padded)?;
        sort_lines(&mut lines);

        let mut parts = Vec::with_capacity(lines.len());
        for line in lines {
            let image =
                image::imageops::crop_imm(&padded, line.x0, line.y0, line.width(), line.height())
                    .to_image();
            let (text, score) = self.recognize_line(&image)?;
            let text = text.trim();
            if score >= REC_MIN_SCORE && !text.is_empty() {
                parts.push(text.to_owned());
            }
        }
        let text = parts.join(" ");
        Ok(is_plausible(&text, self.script).then_some(text))
    }

    fn separator(&self) -> &'static str {
        " "
    }
}

#[derive(Debug, Clone, Default)]
struct Component {
    pixels: u32,
    probability: f32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
}

impl Component {
    fn add(&mut self, x: u32, y: u32, probability: f32) {
        if self.pixels == 0 {
            (self.x0, self.y0, self.x1, self.y1) = (x, y, x + 1, y + 1);
        } else {
            self.x0 = self.x0.min(x);
            self.y0 = self.y0.min(y);
            self.x1 = self.x1.max(x + 1);
            self.y1 = self.y1.max(y + 1);
        }
        self.pixels += 1;
        self.probability += probability;
    }

    fn score(&self) -> f32 {
        self.probability / self.pixels as f32
    }

    /// DB is trained on text regions shrunk by `area * (1 - r²) / perimeter`; the box is
    /// grown back by `area * ratio / perimeter`, applied here to the axis-aligned box.
    fn unclipped(&self) -> (f32, f32, f32, f32) {
        let (w, h) = ((self.x1 - self.x0) as f32, (self.y1 - self.y0) as f32);
        let d = w * h * DET_UNCLIP_RATIO / (2.0 * (w + h));
        (
            self.x0 as f32 - d,
            self.y0 as f32 - d,
            self.x1 as f32 + d,
            self.y1 as f32 + d,
        )
    }
}

/// Collapses repeats and drops the blank (index 0). Index `i` maps to `charset[i - 1]`;
/// the class after the charset is the space PaddleOCR appends.
fn ctc_greedy_decode(steps: impl Iterator<Item = (usize, f32)>, charset: &[char]) -> (String, f32) {
    let mut text = String::new();
    let mut scores = Vec::new();
    let mut previous = 0;
    for (class, probability) in steps {
        if class != 0 && class != previous {
            text.push(charset.get(class - 1).copied().unwrap_or(' '));
            scores.push(probability);
        }
        previous = class;
    }
    let score = if scores.is_empty() {
        0.0
    } else {
        scores.iter().sum::<f32>() / scores.len() as f32
    };
    (text, score)
}

/// Top-to-bottom rows of boxes that overlap vertically, each row read left to right.
fn sort_lines(lines: &mut Vec<Rect>) {
    lines.sort_by_key(|r| r.y0);
    let mut rows: Vec<Vec<Rect>> = Vec::new();
    for line in lines.drain(..) {
        let joins = rows.last().is_some_and(|row| {
            let first = row[0];
            let overlap = first.y1.min(line.y1).saturating_sub(first.y0.max(line.y0));
            overlap * 2 > first.height().min(line.height())
        });
        if joins {
            rows.last_mut().unwrap().push(line);
        } else {
            rows.push(vec![line]);
        }
    }
    for mut row in rows {
        row.sort_by_key(|r| r.x0);
        lines.extend(row);
    }
}

fn with_margin(image: &RgbImage, margin: u32) -> RgbImage {
    let (w, h) = image.dimensions();
    let mut out = RgbImage::from_pixel(w + 2 * margin, h + 2 * margin, Rgb([255, 255, 255]));
    image::imageops::replace(&mut out, image, margin as i64, margin as i64);
    out
}

fn load_charset(path: &Path) -> Result<Vec<char>> {
    let source = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;
    let docs = YamlLoader::load_from_str(&source)
        .with_context(|| format!("{} is not valid YAML", path.display()))?;
    let entries = docs
        .first()
        .and_then(|doc| doc["PostProcess"]["character_dict"].as_vec())
        .ok_or_else(|| anyhow!("{} has no PostProcess.character_dict", path.display()))?;
    entries
        .iter()
        .map(|entry| {
            let s = entry
                .as_str()
                .ok_or_else(|| anyhow!("non-string entry {entry:?} in character_dict"))?;
            let mut chars = s.chars();
            match (chars.next(), chars.next()) {
                (Some(c), None) => Ok(c),
                _ => Err(anyhow!("character_dict entry {s:?} is not one character")),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctc_collapses_repeats_and_skips_blanks() {
        let charset = ['H', 'I'];
        // H H blank H I I <space>
        let steps = [
            (1, 0.9),
            (1, 0.9),
            (0, 0.9),
            (1, 0.8),
            (2, 0.7),
            (2, 0.7),
            (3, 0.6),
        ];
        let (text, score) = ctc_greedy_decode(steps.into_iter(), &charset);
        assert_eq!(text, "HHI ");
        assert!((score - (0.9 + 0.8 + 0.7 + 0.6) / 4.0).abs() < 1e-6);
    }

    #[test]
    fn lines_are_read_by_rows_then_left_to_right() {
        let mut lines = vec![
            Rect::new(60, 40, 100, 60),
            Rect::new(0, 0, 50, 20),
            Rect::new(0, 42, 50, 62),
            Rect::new(55, 2, 90, 21),
        ];
        sort_lines(&mut lines);
        let order: Vec<(u32, u32)> = lines.iter().map(|r| (r.x0, r.y0)).collect();
        assert_eq!(order, vec![(0, 0), (55, 2), (0, 42), (60, 40)]);
    }

    #[test]
    fn charset_is_read_from_the_inference_config() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models/PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx/inference.yml");
        if !path.exists() {
            eprintln!("skipped: run scripts/download-models.sh first");
            return;
        }
        let charset = load_charset(&path).unwrap();
        assert_eq!(charset.len(), 436);
        assert_eq!(charset[0], '0');
    }
}
