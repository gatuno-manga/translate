//! Japanese OCR with manga-ocr (`kha-white/manga-ocr-base`, Apache-2.0) exported to ONNX
//! as an encoder plus a decoder without KV cache (`mayocream/manga-ocr-onnx`).

use std::path::Path;

use anyhow::{Context, Result, bail};
use image::imageops::{FilterType, resize};
use image::{DynamicImage, RgbImage};
use ndarray::{Array2, Array4, s};
use ort::environment::Environment;
use ort::inputs;
use ort::session::Session;
use ort::value::TensorRef;

use super::{Ocr, Script, is_plausible};
use crate::onnx::load_session;

const INPUT_SIZE: u32 = 224;
const START_TOKEN: i64 = 2;
const END_TOKEN: i64 = 3;
/// Ids below this are special tokens ([PAD], [UNK], [CLS], [SEP], [MASK]).
const FIRST_TEXT_TOKEN: i64 = 5;
const MAX_TOKENS: usize = 300;

pub struct MangaOcr {
    encoder: Session,
    decoder: Session,
    vocab: Vec<String>,
}

impl MangaOcr {
    pub fn new(env: &Environment, model_dir: &Path, intra_threads: usize) -> Result<Self> {
        let vocab_path = model_dir.join("vocab.txt");
        let vocab = std::fs::read_to_string(&vocab_path)
            .with_context(|| format!("failed to read {}", vocab_path.display()))?
            .lines()
            .map(str::to_owned)
            .collect();
        Ok(Self {
            encoder: load_session(env, &model_dir.join("encoder_model.onnx"), intra_threads)?,
            decoder: load_session(env, &model_dir.join("decoder_model.onnx"), intra_threads)?,
            vocab,
        })
    }

    pub fn recognize(&mut self, crop: &RgbImage) -> Result<String> {
        let pixels = preprocess(crop);
        let encoded = self
            .encoder
            .run(inputs! { "pixel_values" => TensorRef::from_array_view(pixels.view())? })
            .context("OCR encoder inference failed")?;
        let hidden = encoded["last_hidden_state"].try_extract_array::<f32>()?;

        let mut tokens = vec![START_TOKEN];
        while tokens.len() < MAX_TOKENS {
            let ids = Array2::from_shape_vec((1, tokens.len()), tokens.clone())?;
            let decoded = self
                .decoder
                .run(inputs! {
                    "input_ids" => TensorRef::from_array_view(ids.view())?,
                    "encoder_hidden_states" => TensorRef::from_array_view(hidden.view())?,
                })
                .context("OCR decoder inference failed")?;
            let logits = decoded["logits"].try_extract_array::<f32>()?;
            let last = logits.slice(s![0, -1, ..]);
            let Some((next, _)) = last.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)) else {
                bail!("OCR decoder returned empty logits");
            };
            let next = next as i64;
            if next == END_TOKEN {
                break;
            }
            tokens.push(next);
        }
        drop(encoded);
        Ok(self.detokenize(&tokens))
    }

    fn detokenize(&self, tokens: &[i64]) -> String {
        let text: String = tokens
            .iter()
            .filter(|&&id| id >= FIRST_TEXT_TOKEN)
            .filter_map(|&id| self.vocab.get(id as usize))
            .map(|token| token.trim_start_matches("##"))
            .collect();
        normalize_ellipsis(&text)
    }
}

impl Ocr for MangaOcr {
    fn read(&mut self, crop: &RgbImage) -> Result<Option<String>> {
        let text = self.recognize(crop)?;
        // manga-ocr reads Japanese out of anything it is given, including logos and art.
        Ok(is_plausible(&text, Script::Japanese).then_some(text))
    }

    fn separator(&self) -> &'static str {
        ""
    }
}

/// manga-ocr expects grayscale replicated to RGB, resized to 224×224, scaled to [-1, 1].
fn preprocess(crop: &RgbImage) -> Array4<f32> {
    let gray = DynamicImage::ImageRgb8(crop.clone()).grayscale().to_rgb8();
    let resized = resize(&gray, INPUT_SIZE, INPUT_SIZE, FilterType::Triangle);
    let side = INPUT_SIZE as usize;
    let mut tensor = Array4::<f32>::zeros((1, 3, side, side));
    for (x, y, pixel) in resized.enumerate_pixels() {
        for c in 0..3 {
            tensor[[0, c, y as usize, x as usize]] = pixel[c] as f32 / 127.5 - 1.0;
        }
    }
    tensor
}

/// manga-ocr writes ellipses as runs of dots; translation prompts read better with a
/// single "…". A lone dot is kept: "・" separates words in katakana names.
fn normalize_ellipsis(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut run = String::new();
    let flush = |run: &mut String, out: &mut String| {
        if run.chars().count() > 1 || run == "…" {
            out.push('…');
        } else {
            out.push_str(run);
        }
        run.clear();
    };
    for ch in text.chars() {
        if matches!(ch, '.' | '・' | '…' | '．') {
            run.push(ch);
        } else {
            flush(&mut run, &mut out);
            out.push(ch);
        }
    }
    flush(&mut run, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_of_dots_collapse_into_one_ellipsis() {
        assert_eq!(normalize_ellipsis("み、皆さん．．．"), "み、皆さん…");
        assert_eq!(normalize_ellipsis("……"), "…");
        assert_eq!(normalize_ellipsis("はーい！"), "はーい！");
        assert_eq!(normalize_ellipsis("ジョン・スミス"), "ジョン・スミス");
    }
}
