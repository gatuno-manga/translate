//! Text and speech-balloon detection with the RT-DETR-v2 model
//! `ogkalu/comic-text-and-bubble-detector` (Apache-2.0).
//!
//! The exported graph already contains the RT-DETR post-processing: it receives the
//! original image size and returns the top-300 boxes in original pixel coordinates.

use std::path::Path;

use anyhow::{Context, Result};
use image::RgbImage;
use image::imageops::{FilterType, resize};
use ndarray::{Array2, Array4};
use ort::environment::Environment;
use ort::inputs;
use ort::session::Session;
use ort::value::TensorRef;
use serde::Serialize;

use crate::geometry::Rect;
use crate::onnx::load_session;

const INPUT_SIZE: u32 = 640;
const DUPLICATE_IOU: f32 = 0.5;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectionKind {
    Bubble,
    TextBubble,
    TextFree,
}

impl DetectionKind {
    fn from_label(label: i64) -> Option<Self> {
        match label {
            0 => Some(Self::Bubble),
            1 => Some(Self::TextBubble),
            2 => Some(Self::TextFree),
            _ => None,
        }
    }

    pub fn is_text(self) -> bool {
        matches!(self, Self::TextBubble | Self::TextFree)
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Detection {
    pub kind: DetectionKind,
    pub rect: Rect,
    pub score: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct DetectorThresholds {
    pub bubble: f32,
    pub text_bubble: f32,
    /// Text over artwork is held to a higher bar: a false positive here paints over the art.
    pub text_free: f32,
}

impl Default for DetectorThresholds {
    fn default() -> Self {
        Self {
            bubble: 0.35,
            text_bubble: 0.35,
            text_free: 0.5,
        }
    }
}

impl DetectorThresholds {
    fn for_kind(&self, kind: DetectionKind) -> f32 {
        match kind {
            DetectionKind::Bubble => self.bubble,
            DetectionKind::TextBubble => self.text_bubble,
            DetectionKind::TextFree => self.text_free,
        }
    }
}

pub struct Detector {
    session: Session,
    thresholds: DetectorThresholds,
}

impl Detector {
    pub fn new(
        env: &Environment,
        model: &Path,
        intra_threads: usize,
        thresholds: DetectorThresholds,
    ) -> Result<Self> {
        Ok(Self {
            session: load_session(env, model, intra_threads)?,
            thresholds,
        })
    }

    pub fn detect(&mut self, image: &RgbImage) -> Result<Vec<Detection>> {
        let (width, height) = image.dimensions();
        let pixels = preprocess(image);
        let sizes = Array2::from_shape_vec((1, 2), vec![width as i64, height as i64])?;

        let outputs = self
            .session
            .run(inputs! {
                "images" => TensorRef::from_array_view(pixels.view())?,
                "orig_target_sizes" => TensorRef::from_array_view(sizes.view())?,
            })
            .context("detector inference failed")?;

        let labels = outputs["labels"].try_extract_array::<i64>()?;
        let boxes = outputs["boxes"].try_extract_array::<f32>()?;
        let scores = outputs["scores"].try_extract_array::<f32>()?;

        let mut detections = Vec::new();
        for (i, (&label, &score)) in labels.iter().zip(scores.iter()).enumerate() {
            let Some(kind) = DetectionKind::from_label(label) else {
                continue;
            };
            if score < self.thresholds.for_kind(kind) {
                continue;
            }
            let rect = Rect::from_f32_clamped(
                boxes[[0, i, 0]],
                boxes[[0, i, 1]],
                boxes[[0, i, 2]],
                boxes[[0, i, 3]],
                width,
                height,
            );
            if !rect.is_empty() {
                detections.push(Detection { kind, rect, score });
            }
        }
        Ok(suppress_duplicates(detections))
    }
}

/// Resize to 640×640 and scale to `[0, 1]`, as the model's preprocessor config prescribes
/// (`do_rescale` only, no mean/std normalisation).
fn preprocess(image: &RgbImage) -> Array4<f32> {
    let resized = resize(image, INPUT_SIZE, INPUT_SIZE, FilterType::Triangle);
    let side = INPUT_SIZE as usize;
    let mut tensor = Array4::<f32>::zeros((1, 3, side, side));
    for (x, y, pixel) in resized.enumerate_pixels() {
        for c in 0..3 {
            tensor[[0, c, y as usize, x as usize]] = pixel[c] as f32 / 255.0;
        }
    }
    tensor
}

/// Drops same-kind boxes that overlap a higher-scored one.
fn suppress_duplicates(mut detections: Vec<Detection>) -> Vec<Detection> {
    detections.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Detection> = Vec::with_capacity(detections.len());
    for candidate in detections {
        let duplicate = kept
            .iter()
            .any(|k| k.kind == candidate.kind && k.rect.iou(&candidate.rect) > DUPLICATE_IOU);
        if !duplicate {
            kept.push(candidate);
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(kind: DetectionKind, rect: Rect, score: f32) -> Detection {
        Detection { kind, rect, score }
    }

    #[test]
    fn duplicates_of_same_kind_keep_highest_score() {
        let kept = suppress_duplicates(vec![
            det(DetectionKind::TextBubble, Rect::new(0, 0, 10, 10), 0.6),
            det(DetectionKind::TextBubble, Rect::new(1, 1, 10, 10), 0.9),
        ]);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].score, 0.9);
    }

    #[test]
    fn overlapping_boxes_of_different_kinds_are_kept() {
        let kept = suppress_duplicates(vec![
            det(DetectionKind::Bubble, Rect::new(0, 0, 10, 10), 0.6),
            det(DetectionKind::TextBubble, Rect::new(0, 0, 10, 10), 0.9),
        ]);
        assert_eq!(kept.len(), 2);
    }
}
