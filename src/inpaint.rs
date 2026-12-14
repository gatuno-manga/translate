//! Removes the original text. Cheap first: when the paper around the text is uniform the
//! hole is filled with its median colour; only the rest goes to LaMa
//! (`ogkalu/lama-manga-onnx-dynamic`, manga fine-tune of Big-LaMa).

use std::path::Path;

use anyhow::{Context, Result};
use image::{GrayImage, Luma, Rgb, RgbImage};
use ndarray::Array4;
use ort::environment::Environment;
use ort::inputs;
use ort::session::Session;
use ort::value::TensorRef;
use serde::Serialize;

use crate::geometry::Rect;
use crate::layout::Region;
use crate::onnx::load_session;

/// Margin added around detected text boxes so anti-aliased glyph edges are removed too.
const TEXT_PADDING: u32 = 4;
/// Pixels kept between the hole and the balloon outline.
const OUTLINE_GUARD: u8 = 2;
/// Width of the band around the hole whose colour decides between fill and LaMa.
const RING_WIDTH: u32 = 6;
/// Max spread (5th to 95th percentile, per channel) for the ring to count as uniform.
const UNIFORM_SPREAD: u8 = 30;
/// LaMa's FFT blocks need sides divisible by 8.
const LAMA_MULTIPLE: u32 = 8;
const HOLE: u8 = 255;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EraseMethod {
    Fill,
    Lama,
}

pub struct Eraser {
    lama: Session,
    context: u32,
}

impl Eraser {
    pub fn new(
        env: &Environment,
        model: &Path,
        intra_threads: usize,
        context: u32,
    ) -> Result<Self> {
        Ok(Self {
            lama: load_session(env, model, intra_threads)?,
            context,
        })
    }

    pub fn erase(&mut self, image: &mut RgbImage, region: &Region) -> Result<EraseMethod> {
        let (width, height) = image.dimensions();
        let area = region
            .text_bounds()
            .expand(TEXT_PADDING + RING_WIDTH, width, height);
        let hole = hole_mask(region, area, width, height);

        if let Some(color) = uniform_ring_color(image, region, area, &hole) {
            fill(image, area, &hole, color);
            return Ok(EraseMethod::Fill);
        }
        self.inpaint(image, area, &hole)?;
        Ok(EraseMethod::Lama)
    }

    fn inpaint(&mut self, image: &mut RgbImage, area: Rect, hole: &GrayImage) -> Result<()> {
        let (width, height) = image.dimensions();
        let window = area.expand(self.context, width, height);
        let (w, h) = (
            window.width().next_multiple_of(LAMA_MULTIPLE),
            window.height().next_multiple_of(LAMA_MULTIPLE),
        );

        let mut pixels = Array4::<f32>::zeros((1, 3, h as usize, w as usize));
        let mut mask = Array4::<f32>::zeros((1, 1, h as usize, w as usize));
        for y in 0..h {
            for x in 0..w {
                // Padding repeats the window's last row/column.
                let gx = (window.x0 + x).min(window.x1 - 1);
                let gy = (window.y0 + y).min(window.y1 - 1);
                let p = image.get_pixel(gx, gy);
                for c in 0..3 {
                    pixels[[0, c, y as usize, x as usize]] = p[c] as f32 / 255.0;
                }
                if in_hole(hole, area, gx, gy) {
                    mask[[0, 0, y as usize, x as usize]] = 1.0;
                }
            }
        }

        let outputs = self
            .lama
            .run(inputs! {
                "image" => TensorRef::from_array_view(pixels.view())?,
                "mask" => TensorRef::from_array_view(mask.view())?,
            })
            .context("LaMa inference failed")?;
        let result = outputs[0].try_extract_array::<f32>()?;

        for y in area.y0..area.y1 {
            for x in area.x0..area.x1 {
                if !in_hole(hole, area, x, y) {
                    continue;
                }
                let (lx, ly) = ((x - window.x0) as usize, (y - window.y0) as usize);
                let mut out = [0u8; 3];
                for (c, v) in out.iter_mut().enumerate() {
                    *v = (result[[0, c, ly, lx]] * 255.0).round().clamp(0.0, 255.0) as u8;
                }
                image.put_pixel(x, y, Rgb(out));
            }
        }
        Ok(())
    }
}

/// Text boxes plus padding, kept inside the balloon interior (away from its outline)
/// when the balloon could be segmented. Local to `area`.
fn hole_mask(region: &Region, area: Rect, width: u32, height: u32) -> GrayImage {
    let interior = region.interior.as_ref().map(|m| m.eroded(OUTLINE_GUARD));
    let boxes: Vec<Rect> = region
        .texts
        .iter()
        .map(|t| t.expand(TEXT_PADDING, width, height))
        .collect();
    GrayImage::from_fn(area.width(), area.height(), |x, y| {
        let (gx, gy) = (area.x0 + x, area.y0 + y);
        let in_text = boxes.iter().any(|b| b.contains_point(gx as f32, gy as f32));
        let allowed = interior.as_ref().is_none_or(|m| m.contains(gx, gy));
        Luma([if in_text && allowed { HOLE } else { 0 }])
    })
}

fn in_hole(hole: &GrayImage, area: Rect, x: u32, y: u32) -> bool {
    area.contains_point(x as f32, y as f32) && hole.get_pixel(x - area.x0, y - area.y0)[0] == HOLE
}

/// Median colour of the pixels around the hole, if they are uniform enough to fill with.
fn uniform_ring_color(
    image: &RgbImage,
    region: &Region,
    area: Rect,
    hole: &GrayImage,
) -> Option<Rgb<u8>> {
    let mut channels: [Vec<u8>; 3] = Default::default();
    for y in area.y0..area.y1 {
        for x in area.x0..area.x1 {
            if in_hole(hole, area, x, y) {
                continue;
            }
            if region.interior.as_ref().is_some_and(|m| !m.contains(x, y)) {
                continue;
            }
            let p = image.get_pixel(x, y);
            for c in 0..3 {
                channels[c].push(p[c]);
            }
        }
    }
    if channels[0].is_empty() {
        return None;
    }
    let mut median = [0u8; 3];
    for (c, values) in channels.iter_mut().enumerate() {
        values.sort_unstable();
        let at = |p: f32| values[((values.len() - 1) as f32 * p) as usize];
        if at(0.95) - at(0.05) > UNIFORM_SPREAD {
            return None;
        }
        median[c] = at(0.5);
    }
    Some(Rgb(median))
}

fn fill(image: &mut RgbImage, area: Rect, hole: &GrayImage, color: Rgb<u8>) {
    for y in area.y0..area.y1 {
        for x in area.x0..area.x1 {
            if in_hole(hole, area, x, y) {
                image.put_pixel(x, y, color);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::RegionKind;
    use crate::mask::balloon_interior;

    fn region(texts: Vec<Rect>, interior: Option<crate::mask::Mask>) -> Region {
        Region {
            kind: RegionKind::Dialogue,
            balloon: None,
            interior,
            texts,
        }
    }

    #[test]
    fn text_on_flat_paper_is_filled_with_the_paper_colour() {
        let mut img = RgbImage::from_pixel(60, 60, Rgb([240, 238, 230]));
        for y in 25..35 {
            for x in 20..40 {
                img.put_pixel(x, y, Rgb([0, 0, 0]));
            }
        }
        let r = region(vec![Rect::new(20, 25, 40, 35)], None);
        let area = r.text_bounds().expand(TEXT_PADDING + RING_WIDTH, 60, 60);
        let hole = hole_mask(&r, area, 60, 60);
        let color = uniform_ring_color(&img, &r, area, &hole).expect("paper is uniform");
        fill(&mut img, area, &hole, color);
        assert_eq!(*img.get_pixel(30, 30), Rgb([240, 238, 230]));
    }

    #[test]
    fn text_on_textured_art_is_not_uniform() {
        let img = RgbImage::from_fn(60, 60, |x, y| {
            if (x / 3 + y / 3) % 2 == 0 {
                Rgb([0, 0, 0])
            } else {
                Rgb([255, 255, 255])
            }
        });
        let r = region(vec![Rect::new(20, 25, 40, 35)], None);
        let area = r.text_bounds().expand(TEXT_PADDING + RING_WIDTH, 60, 60);
        let hole = hole_mask(&r, area, 60, 60);
        assert!(uniform_ring_color(&img, &r, area, &hole).is_none());
    }

    #[test]
    fn hole_never_reaches_the_balloon_outline() {
        let mut img = RgbImage::from_pixel(80, 80, Rgb([255, 255, 255]));
        for i in 0..80 {
            for t in 0..3 {
                img.put_pixel(i, 10 + t, Rgb([0, 0, 0]));
                img.put_pixel(i, 67 + t, Rgb([0, 0, 0]));
                img.put_pixel(10 + t, i, Rgb([0, 0, 0]));
                img.put_pixel(67 + t, i, Rgb([0, 0, 0]));
            }
        }
        let balloon = Rect::new(8, 8, 72, 72);
        let interior = balloon_interior(&img, balloon);
        assert!(interior.is_some());
        // A text box that overruns the outline on the left.
        let r = region(vec![Rect::new(5, 30, 40, 40)], interior);
        let area = r.text_bounds().expand(TEXT_PADDING + RING_WIDTH, 80, 80);
        let hole = hole_mask(&r, area, 80, 80);
        assert!(!in_hole(&hole, area, 11, 35), "outline pixel must survive");
        assert!(in_hole(&hole, area, 30, 35));
    }
}
