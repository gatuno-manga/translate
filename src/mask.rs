use std::collections::VecDeque;

use image::{GrayImage, Luma, RgbImage};
use imageproc::distance_transform::Norm;
use imageproc::morphology::erode;
use imageproc::region_labelling::{Connectivity, connected_components};

use crate::geometry::Rect;

const INSIDE: u8 = 255;
/// Luminance above which a pixel counts as balloon paper.
const PAPER_LUMINANCE: u8 = 200;
/// The paper component must fill this share of the balloon box, or the balloon is not
/// a light, closed shape and the mask is not trusted.
const MIN_PAPER_SHARE: f32 = 0.3;

/// Binary mask stored in the local coordinates of `origin`.
#[derive(Debug, Clone)]
pub struct Mask {
    pub origin: Rect,
    pub data: GrayImage,
}

impl Mask {
    pub fn contains(&self, x: u32, y: u32) -> bool {
        self.origin.contains_point(x as f32, y as f32)
            && self.data.get_pixel(x - self.origin.x0, y - self.origin.y0)[0] == INSIDE
    }

    pub fn eroded(&self, radius: u8) -> Mask {
        Mask {
            origin: self.origin,
            data: erode(&self.data, Norm::LInf, radius),
        }
    }

    /// True when the whole outline of `rect` lies inside the mask; for the near-convex
    /// shapes of balloons that means the rectangle does too.
    pub fn contains_rect(&self, rect: Rect) -> bool {
        if rect.is_empty() {
            return false;
        }
        let (right, bottom) = (rect.x1 - 1, rect.y1 - 1);
        (rect.x0..rect.x1).all(|x| self.contains(x, rect.y0) && self.contains(x, bottom))
            && (rect.y0..rect.y1).all(|y| self.contains(rect.x0, y) && self.contains(right, y))
    }

    /// Approximate largest axis-aligned rectangle inside the mask. For each candidate
    /// vertical trim, the rectangle spans the rows of the band and the horizontal range
    /// every one of those rows covers; the trim with the largest area wins. Exact for
    /// convex balloons, conservative for others.
    pub fn inscribed_rect(&self) -> Option<Rect> {
        let (w, h) = self.data.dimensions();
        let rows: Vec<(u32, u32, u32)> = (0..h)
            .filter_map(|y| {
                let mut xs = (0..w).filter(|&x| self.data.get_pixel(x, y)[0] == INSIDE);
                let first = xs.next()?;
                let last = xs.next_back().unwrap_or(first);
                Some((y, first, last + 1))
            })
            .collect();
        let span = rows.len();
        if span == 0 {
            return None;
        }

        let mut best: Option<(u64, Rect)> = None;
        for step in 0..=8 {
            let trim = span * step / 20;
            let band = &rows[trim..span - trim];
            if band.is_empty() {
                break;
            }
            let left = band.iter().map(|r| r.1).max()?;
            let right = band.iter().map(|r| r.2).min()?;
            if left >= right {
                continue;
            }
            let rect = Rect::new(
                self.origin.x0 + left,
                self.origin.y0 + band[0].0,
                self.origin.x0 + right,
                self.origin.y0 + band[band.len() - 1].0 + 1,
            );
            if best.is_none_or(|(area, _)| rect.area() > area) {
                best = Some((rect.area(), rect));
            }
        }
        best.map(|(_, rect)| rect)
    }
}

pub fn luminance(pixel: &image::Rgb<u8>) -> u8 {
    let [r, g, b] = pixel.0;
    ((r as u32 * 299 + g as u32 * 587 + b as u32 * 114) / 1000) as u8
}

/// Interior of a light speech balloon, text strokes included. Returns `None` for dark,
/// coloured or open balloons, where thresholding cannot isolate the paper.
pub fn balloon_interior(image: &RgbImage, balloon: Rect) -> Option<Mask> {
    let (w, h) = (balloon.width(), balloon.height());
    let paper = GrayImage::from_fn(w, h, |x, y| {
        let pixel = image.get_pixel(balloon.x0 + x, balloon.y0 + y);
        Luma([if luminance(pixel) >= PAPER_LUMINANCE {
            INSIDE
        } else {
            0
        }])
    });

    let labels = connected_components(&paper, Connectivity::Four, Luma([0]));
    let mut areas: Vec<u64> = Vec::new();
    for label in labels.pixels() {
        let l = label[0] as usize;
        if l == 0 {
            continue;
        }
        if areas.len() <= l {
            areas.resize(l + 1, 0);
        }
        areas[l] += 1;
    }
    let (best, &area) = areas.iter().enumerate().max_by_key(|(_, a)| **a)?;
    if (area as f32) < balloon.area() as f32 * MIN_PAPER_SHARE {
        return None;
    }

    let mut data = GrayImage::from_fn(w, h, |x, y| {
        Luma([if labels.get_pixel(x, y)[0] as usize == best {
            INSIDE
        } else {
            0
        }])
    });
    fill_holes(&mut data);
    Some(Mask {
        origin: balloon,
        data,
    })
}

/// Marks as inside every outside pixel that cannot reach the border, which turns the
/// paper component into the full balloon interior (the glyphs are the holes).
fn fill_holes(mask: &mut GrayImage) {
    let (w, h) = mask.dimensions();
    let mut reachable = vec![false; (w * h) as usize];
    let mut queue = VecDeque::new();
    let idx = |x: u32, y: u32| (y * w + x) as usize;

    for x in 0..w {
        for y in [0, h - 1] {
            queue.push_back((x, y));
        }
    }
    for y in 0..h {
        for x in [0, w - 1] {
            queue.push_back((x, y));
        }
    }
    while let Some((x, y)) = queue.pop_front() {
        if mask.get_pixel(x, y)[0] == INSIDE || reachable[idx(x, y)] {
            continue;
        }
        reachable[idx(x, y)] = true;
        if x > 0 {
            queue.push_back((x - 1, y));
        }
        if y > 0 {
            queue.push_back((x, y - 1));
        }
        if x + 1 < w {
            queue.push_back((x + 1, y));
        }
        if y + 1 < h {
            queue.push_back((x, y + 1));
        }
    }
    for y in 0..h {
        for x in 0..w {
            if !reachable[idx(x, y)] {
                mask.put_pixel(x, y, Luma([INSIDE]));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    /// White disc with a black outline and a black "glyph" in the middle.
    fn balloon_page() -> (RgbImage, Rect) {
        let mut img = RgbImage::from_pixel(100, 100, Rgb([90, 90, 90]));
        for y in 0..100 {
            for x in 0..100 {
                let d = ((x as f32 - 50.0).powi(2) + (y as f32 - 50.0).powi(2)).sqrt();
                if d < 40.0 {
                    img.put_pixel(x, y, Rgb([255, 255, 255]));
                } else if d < 43.0 {
                    img.put_pixel(x, y, Rgb([0, 0, 0]));
                }
            }
        }
        for y in 45..55 {
            for x in 45..55 {
                img.put_pixel(x, y, Rgb([0, 0, 0]));
            }
        }
        (img, Rect::new(5, 5, 95, 95))
    }

    #[test]
    fn interior_includes_the_glyph_holes_but_not_the_outline() {
        let (img, balloon) = balloon_page();
        let interior = balloon_interior(&img, balloon).expect("light balloon");
        assert!(
            interior.contains(50, 50),
            "glyph pixels belong to the interior"
        );
        assert!(interior.contains(20, 50));
        assert!(!interior.contains(8, 8), "outside the outline");
    }

    #[test]
    fn dark_balloon_has_no_interior() {
        let img = RgbImage::from_pixel(50, 50, Rgb([30, 30, 30]));
        assert!(balloon_interior(&img, Rect::new(0, 0, 50, 50)).is_none());
    }

    #[test]
    fn inscribed_rect_stays_inside_the_disc() {
        let (img, balloon) = balloon_page();
        let interior = balloon_interior(&img, balloon).unwrap();
        let r = interior.inscribed_rect().unwrap();
        assert!(
            r.area() > 40 * 40,
            "rectangle {r:?} is too small for an r=40 disc"
        );
        for (x, y) in [
            (r.x0, r.y0),
            (r.x1 - 1, r.y0),
            (r.x0, r.y1 - 1),
            (r.x1 - 1, r.y1 - 1),
        ] {
            assert!(
                interior.contains(x, y),
                "corner ({x},{y}) outside the balloon"
            );
        }
    }
}
