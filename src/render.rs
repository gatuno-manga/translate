//! Typesets translated text into the space the original text occupied.

use std::path::Path;

use anyhow::{Context, Result};
use cosmic_text::fontdb;
use cosmic_text::{
    Align, Attrs, Buffer, Color, Family, FontSystem, Metrics, Shaping, SwashCache, Wrap,
};
use image::{Rgb, RgbImage};
use serde::Serialize;

use crate::geometry::Rect;
use crate::layout::{Region, RegionKind};
use crate::mask::Mask;

const LINE_HEIGHT: f32 = 1.15;
const MIN_FONT_SIZE: f32 = 11.0;
/// Inner margin kept between the text and the edge of its box, as a share of each side.
const BOX_MARGIN: f32 = 0.08;
/// Without a segmented interior the balloon box includes the outline and the corners
/// outside the oval, so more of it is given up.
const BALLOON_BOX_MARGIN: f32 = 0.18;
/// Clearance kept between the translation and the balloon outline, as a share of the
/// balloon's shorter side.
const EDGE_CLEARANCE: f32 = 0.06;
const MIN_EDGE_CLEARANCE: u8 = 4;
/// Steps tried, each giving up this share of every side, to pull the lettering box away
/// from the outline.
const CLEARANCE_STEPS: usize = 10;
const CLEARANCE_STEP_SHARE: f32 = 0.025;
/// Keeps one oversized balloon from shouting next to its neighbours.
const PAGE_SIZE_SPREAD: f32 = 1.3;
const SIZE_SEARCH_STEPS: usize = 10;

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Placement {
    pub rect: Rect,
    pub font_size: f32,
    pub lines: usize,
    pub fits: bool,
}

pub struct Renderer {
    font_system: FontSystem,
    cache: SwashCache,
    family: String,
}

impl Renderer {
    pub fn new(font: &Path, locale: &str) -> Result<Self> {
        let data =
            std::fs::read(font).with_context(|| format!("failed to read {}", font.display()))?;
        let mut db = fontdb::Database::new();
        db.load_font_data(data);
        let family = db
            .faces()
            .next()
            .and_then(|face| face.families.first())
            .map(|(name, _)| name.clone())
            .with_context(|| format!("{} holds no usable font", font.display()))?;
        Ok(Self {
            font_system: FontSystem::new_with_locale_and_db(locale.to_owned(), db),
            cache: SwashCache::new(),
            family,
        })
    }

    /// Candidate boxes for the translation: the largest rectangle inside the balloon and
    /// the area the original lettering occupied, which in oval balloons is often wider.
    /// Balloons without an outline can overlap, so each box is kept clear of the
    /// original text of every other region.
    pub fn text_boxes(region: &Region, others: &[Rect], width: u32, height: u32) -> Vec<Rect> {
        let own = region.text_bounds();
        let inside = if let Some(rect) = region.interior.as_ref().and_then(|m| m.inscribed_rect()) {
            shrink(rect, BOX_MARGIN)
        } else {
            match region.balloon {
                Some(balloon) => shrink(balloon, BALLOON_BOX_MARGIN),
                None => own.expand(2, width, height),
            }
        };
        let lettering = match (&region.interior, region.balloon) {
            (Some(interior), _) => clear_of_outline(own, interior),
            (None, Some(balloon)) => own.intersection(&shrink(balloon, BALLOON_BOX_MARGIN)),
            (None, None) => Some(own),
        };
        [Some(inside), lettering]
            .into_iter()
            .flatten()
            .map(|rect| keep_clear(rect, own, others))
            .filter(|rect| !rect.is_empty())
            .collect()
    }

    /// Fits `text` in each candidate box and keeps the one that allows the largest font.
    pub fn place(&mut self, text: &str, candidates: &[Rect], max_size: f32) -> Option<Placement> {
        candidates
            .iter()
            .map(|rect| self.fit(text, *rect, max_size))
            .max_by(|a, b| {
                (a.fits, a.font_size)
                    .partial_cmp(&(b.fits, b.font_size))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    }

    /// Largest font size, up to `max_size`, at which `text` fits `rect` without breaking
    /// words.
    pub fn fit(&mut self, text: &str, rect: Rect, max_size: f32) -> Placement {
        let mut best = None;
        let (mut lo, mut hi) = (MIN_FONT_SIZE, max_size.max(MIN_FONT_SIZE));
        for _ in 0..SIZE_SEARCH_STEPS {
            let size = (lo + hi) / 2.0;
            let (lines, fits) = self.measure(text, rect, size);
            if fits {
                best = Some((size, lines));
                lo = size;
            } else {
                hi = size;
            }
        }
        match best {
            Some((font_size, lines)) => Placement {
                rect,
                font_size,
                lines,
                fits: true,
            },
            None => {
                let (lines, _) = self.measure(text, rect, MIN_FONT_SIZE);
                Placement {
                    rect,
                    font_size: MIN_FONT_SIZE,
                    lines,
                    fits: false,
                }
            }
        }
    }

    fn measure(&mut self, text: &str, rect: Rect, size: f32) -> (usize, bool) {
        let width = rect.width() as f32;
        let mut buffer = self.layout(text, width, size);
        let mut buffer = buffer.borrow_with(&mut self.font_system);
        let mut lines = 0;
        let mut widest: f32 = 0.0;
        for run in buffer.layout_runs() {
            lines += 1;
            widest = widest.max(run.line_w);
        }
        let tall = lines as f32 * size * LINE_HEIGHT;
        (lines, widest <= width && tall <= rect.height() as f32)
    }

    fn layout(&mut self, text: &str, width: f32, size: f32) -> Buffer {
        let mut buffer = Buffer::new(
            &mut self.font_system,
            Metrics::new(size, size * LINE_HEIGHT),
        );
        {
            let mut b = buffer.borrow_with(&mut self.font_system);
            b.set_wrap(Wrap::Word);
            b.set_size(Some(width), None);
            let attrs = Attrs::new().family(Family::Name(&self.family));
            b.set_text(text, &attrs, Shaping::Advanced, Some(Align::Center));
        }
        buffer
    }

    pub fn draw(
        &mut self,
        image: &mut RgbImage,
        text: &str,
        placement: &Placement,
        kind: RegionKind,
    ) {
        let Placement {
            rect,
            font_size,
            lines,
            ..
        } = *placement;
        let mut buffer = self.layout(text, rect.width() as f32, font_size);
        let block = lines as f32 * font_size * LINE_HEIGHT;
        let origin_x = rect.x0 as i32;
        let origin_y = rect.y0 as i32 + ((rect.height() as f32 - block) / 2.0).round() as i32;

        let mut paint =
            |dx: i32, dy: i32, color: Rgb<u8>, buffer: &mut Buffer, image: &mut RgbImage| {
                buffer.borrow_with(&mut self.font_system).draw(
                    &mut self.cache,
                    Color::rgb(color[0], color[1], color[2]),
                    |x, y, w, h, c| {
                        for py in 0..h as i32 {
                            for px in 0..w as i32 {
                                blend(
                                    image,
                                    origin_x + x + px + dx,
                                    origin_y + y + py + dy,
                                    color,
                                    c.a(),
                                );
                            }
                        }
                    },
                );
            };

        // Text over artwork gets a white halo so it stays legible on any background.
        if kind == RegionKind::Free {
            let radius = (font_size / 8.0).round().max(2.0) as i32;
            for dy in -radius..=radius {
                for dx in -radius..=radius {
                    if dx * dx + dy * dy <= radius * radius && (dx, dy) != (0, 0) {
                        paint(dx, dy, Rgb([255, 255, 255]), &mut buffer, image);
                    }
                }
            }
        }
        paint(0, 0, Rgb([0, 0, 0]), &mut buffer, image);
    }
}

/// Letter case of the rendered translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LetterCase {
    /// Upper case when the source lettering is upper case, as is usual in comics.
    Auto,
    Upper,
    /// Whatever the translator returned.
    Preserve,
}

impl LetterCase {
    pub fn apply(self, source: &str, translation: &str) -> String {
        let upper = match self {
            Self::Upper => true,
            Self::Preserve => false,
            Self::Auto => is_upper_case_lettering(source),
        };
        if upper {
            translation.to_uppercase()
        } else {
            translation.to_owned()
        }
    }
}

/// True when at least 80% of the cased letters are capitals. Scripts without case
/// (Japanese, Korean) never count as upper case.
fn is_upper_case_lettering(text: &str) -> bool {
    let upper = text.chars().filter(|c| c.is_uppercase()).count();
    let lower = text.chars().filter(|c| c.is_lowercase()).count();
    upper >= 2 && upper * 5 >= (upper + lower) * 4
}

/// Shrinks `rect` until it keeps a clearance from the balloon outline; `None` when even
/// the smallest step still touches it.
fn clear_of_outline(rect: Rect, interior: &Mask) -> Option<Rect> {
    let shorter = interior.origin.width().min(interior.origin.height()) as f32;
    let clearance = ((shorter * EDGE_CLEARANCE).round() as u8).max(MIN_EDGE_CLEARANCE);
    let safe = interior.eroded(clearance);
    (0..=CLEARANCE_STEPS)
        .map(|step| shrink(rect, step as f32 * CLEARANCE_STEP_SHARE))
        .find(|candidate| safe.contains_rect(*candidate))
}

/// Cuts `rect` away from each obstacle it overlaps, keeping the largest remainder that
/// still holds the centre of the region's own text.
fn keep_clear(mut rect: Rect, own: Rect, obstacles: &[Rect]) -> Rect {
    let (cx, cy) = own.center();
    for obstacle in obstacles {
        if rect.intersection(obstacle).is_none() {
            continue;
        }
        let candidates = [
            Rect::new(rect.x0, rect.y0, rect.x1.min(obstacle.x0), rect.y1),
            Rect::new(rect.x0.max(obstacle.x1), rect.y0, rect.x1, rect.y1),
            Rect::new(rect.x0, rect.y0, rect.x1, rect.y1.min(obstacle.y0)),
            Rect::new(rect.x0, rect.y0.max(obstacle.y1), rect.x1, rect.y1),
        ];
        if let Some(best) = candidates
            .into_iter()
            .filter(|c| !c.is_empty() && c.contains_point(cx, cy))
            .max_by_key(Rect::area)
        {
            rect = best;
        }
    }
    rect
}

/// Swaps CJK punctuation and symbols that LLMs copy from the source for Latin
/// equivalents the comic font has; anything else would render as a missing glyph.
pub fn latinize_punctuation(text: &str) -> String {
    text.chars()
        .filter_map(|c| match c {
            '☆' | '★' => Some('*'),
            '・' => Some(' '),
            '～' | '〜' => Some('~'),
            '「' | '」' | '『' | '』' => Some('"'),
            '、' => Some(','),
            '。' => Some('.'),
            '！' => Some('!'),
            '？' => Some('?'),
            '♡' | '♥' | '♪' => None,
            '\u{3000}' => Some(' '),
            other => Some(other),
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Caps every size at `PAGE_SIZE_SPREAD` times the page median so balloons look like
/// they belong to the same page.
pub fn harmonize_sizes(placements: &mut [Placement]) {
    if placements.len() < 3 {
        return;
    }
    let mut sizes: Vec<f32> = placements.iter().map(|p| p.font_size).collect();
    sizes.sort_by(f32::total_cmp);
    let cap = sizes[sizes.len() / 2] * PAGE_SIZE_SPREAD;
    for p in placements.iter_mut() {
        p.font_size = p.font_size.min(cap);
    }
}

fn shrink(rect: Rect, share: f32) -> Rect {
    let dx = (rect.width() as f32 * share).round() as u32;
    let dy = (rect.height() as f32 * share).round() as u32;
    Rect::new(rect.x0 + dx, rect.y0 + dy, rect.x1 - dx, rect.y1 - dy)
}

fn blend(image: &mut RgbImage, x: i32, y: i32, color: Rgb<u8>, alpha: u8) {
    if x < 0 || y < 0 || x as u32 >= image.width() || y as u32 >= image.height() || alpha == 0 {
        return;
    }
    let pixel = image.get_pixel_mut(x as u32, y as u32);
    let a = alpha as u32;
    for c in 0..3 {
        pixel[c] = ((color[c] as u32 * a + pixel[c] as u32 * (255 - a)) / 255) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_case_follows_upper_case_source_lettering() {
        let case = LetterCase::Auto;
        assert_eq!(
            case.apply("THE REWARD'S 400 GRAND.", "A recompensa é 400 mil."),
            "A RECOMPENSA É 400 MIL."
        );
        assert_eq!(
            case.apply("You can read this", "Você pode ler"),
            "Você pode ler"
        );
        assert_eq!(
            case.apply("치마 길이가 너무 짧아!!", "A saia tá curta!!"),
            "A saia tá curta!!"
        );
        assert_eq!(LetterCase::Upper.apply("치마", "ação"), "AÇÃO");
    }

    #[test]
    fn wider_lettering_area_wins_over_a_narrow_balloon_rectangle() {
        let Some(mut r) = renderer() else {
            eprintln!("skipped: run scripts/download-models.sh first");
            return;
        };
        let text = "A RECOMPENSA É 400 MIL.";
        let narrow = Rect::new(0, 0, 90, 150);
        let wide = Rect::new(0, 0, 160, 95);
        let placement = r.place(text, &[narrow, wide], 40.0).unwrap();
        assert_eq!(placement.rect, wide);
        assert!(placement.font_size > r.fit(text, narrow, 40.0).font_size);
    }

    fn disc(radius: u32) -> Mask {
        let side = radius * 2;
        let data = image::GrayImage::from_fn(side, side, |x, y| {
            let (dx, dy) = (
                x as f32 + 0.5 - radius as f32,
                y as f32 + 0.5 - radius as f32,
            );
            image::Luma([if dx * dx + dy * dy <= (radius * radius) as f32 {
                255
            } else {
                0
            }])
        });
        Mask {
            origin: Rect::new(0, 0, side, side),
            data,
        }
    }

    #[test]
    fn lettering_box_keeps_clear_of_an_oval_outline() {
        let balloon = disc(100);
        let lettering = Rect::new(20, 60, 180, 140);
        let rect = clear_of_outline(lettering, &balloon).unwrap();
        let clearance = 6;
        let (cx, cy) = (100.0, 100.0);
        for (x, y) in [
            (rect.x0, rect.y0),
            (rect.x1, rect.y0),
            (rect.x0, rect.y1),
            (rect.x1, rect.y1),
        ] {
            let distance = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
            assert!(
                distance <= (100 - clearance) as f32,
                "corner ({x}, {y}) too close to the outline"
            );
        }
        assert!(
            rect.width() > 120,
            "gave up more width than needed: {rect:?}"
        );
    }

    #[test]
    fn lettering_box_is_dropped_when_it_cannot_clear_the_outline() {
        assert_eq!(clear_of_outline(Rect::new(0, 0, 60, 60), &disc(100)), None);
    }

    #[test]
    fn box_is_cut_away_from_a_neighbours_text() {
        let own = Rect::new(140, 90, 300, 110);
        let neighbour = Rect::new(90, 100, 130, 180);
        let rect = keep_clear(Rect::new(80, 50, 300, 200), own, &[neighbour]);
        assert!(rect.intersection(&neighbour).is_none());
        assert!(rect.contains_point(own.center().0, own.center().1));
        assert_eq!(rect, Rect::new(130, 50, 300, 200));
    }

    #[test]
    fn box_without_overlap_is_unchanged() {
        let rect = Rect::new(0, 0, 100, 100);
        let own = Rect::new(10, 10, 90, 90);
        assert_eq!(
            keep_clear(rect, own, &[Rect::new(200, 200, 250, 250)]),
            rect
        );
    }

    #[test]
    fn cjk_symbols_become_latin_punctuation() {
        assert_eq!(latinize_punctuation("escola☆idol～？"), "escola*idol~?");
        assert_eq!(latinize_punctuation("・Hoshino"), "Hoshino");
        assert_eq!(latinize_punctuation("「Ayane」♡"), "\"Ayane\"");
    }

    #[test]
    fn harmonize_caps_outliers_at_the_page_median() {
        let rect = Rect::new(0, 0, 10, 10);
        let p = |font_size| Placement {
            rect,
            font_size,
            lines: 1,
            fits: true,
        };
        let mut placements = vec![p(20.0), p(22.0), p(60.0)];
        harmonize_sizes(&mut placements);
        assert_eq!(placements[2].font_size, 22.0 * PAGE_SIZE_SPREAD);
        assert_eq!(placements[0].font_size, 20.0);
    }

    fn renderer() -> Option<Renderer> {
        let font = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/fonts/ComicNeue-Bold.ttf");
        font.exists()
            .then(|| Renderer::new(&font, "pt-BR").unwrap())
    }

    #[test]
    fn longer_text_gets_a_smaller_font_in_the_same_box() {
        let Some(mut r) = renderer() else {
            eprintln!("skipped: run scripts/download-models.sh first");
            return;
        };
        let rect = Rect::new(0, 0, 160, 120);
        let short = r.fit("Oi!", rect, 60.0);
        let long = r.fit(
            "Vamos começar a reunião para impedir o fechamento da Escola Abydos!",
            rect,
            60.0,
        );
        assert!(short.fits && long.fits);
        assert!(long.font_size < short.font_size);
        assert!(long.lines > 1);
    }

    #[test]
    fn text_that_cannot_fit_is_reported() {
        let Some(mut r) = renderer() else {
            eprintln!("skipped: run scripts/download-models.sh first");
            return;
        };
        let placement = r.fit("Inconstitucionalissimamente", Rect::new(0, 0, 30, 20), 40.0);
        assert!(!placement.fits);
    }
}
