//! Turns raw detections into page regions (one per balloon or free-floating text) and
//! orders them for reading.

use image::RgbImage;
use serde::Serialize;

use crate::detect::{Detection, DetectionKind};
use crate::geometry::Rect;
use crate::mask::{Mask, balloon_interior};

/// A text belongs to a balloon when at least this share of it lies inside the balloon.
const MIN_TEXT_IN_BALLOON: f32 = 0.5;
/// Two regions share a visual row when they overlap vertically by this share of the
/// shorter one.
const MIN_ROW_OVERLAP: f32 = 0.5;

/// Order panels and balloons are read in. It follows the work's original format, not the
/// language of the text: a Japanese manga translated into English is still read right to
/// left.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadingDirection {
    /// Manga: rows top to bottom, right to left inside a row.
    RightToLeft,
    /// Manhwa and Western comics.
    LeftToRight,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadingOrder {
    pub page: ReadingDirection,
    /// Japanese is typeset in vertical columns; one balloon may hold several.
    pub vertical_text: bool,
}

impl ReadingOrder {
    /// Japanese pages read right to left unless told otherwise; other languages default to
    /// left to right, but translated manga keep the original layout and need `page`.
    pub fn for_source(language: &str, page: Option<ReadingDirection>) -> Self {
        let japanese = language == "ja";
        Self {
            page: page.unwrap_or(if japanese {
                ReadingDirection::RightToLeft
            } else {
                ReadingDirection::LeftToRight
            }),
            vertical_text: japanese,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RegionKind {
    Dialogue,
    Free,
}

#[derive(Debug, Clone)]
pub struct Region {
    pub kind: RegionKind,
    pub balloon: Option<Rect>,
    /// Interior of the balloon when it is light enough to be segmented by threshold.
    pub interior: Option<Mask>,
    /// Text boxes in reading order.
    pub texts: Vec<Rect>,
}

impl Region {
    pub fn text_bounds(&self) -> Rect {
        self.texts
            .iter()
            .skip(1)
            .fold(self.texts[0], |acc, r| acc.union(r))
    }
}

pub fn build_regions(
    image: &RgbImage,
    detections: &[Detection],
    order: ReadingOrder,
) -> Vec<Region> {
    let balloons: Vec<Rect> = detections
        .iter()
        .filter(|d| d.kind == DetectionKind::Bubble)
        .map(|d| d.rect)
        .collect();

    let mut by_balloon: Vec<Vec<Rect>> = vec![Vec::new(); balloons.len()];
    let mut free = Vec::new();
    for text in detections.iter().filter(|d| d.kind.is_text()) {
        match parent_balloon(&text.rect, &balloons) {
            Some(i) => by_balloon[i].push(text.rect),
            None => free.push(*text),
        }
    }

    let mut regions = Vec::new();
    for (balloon, mut texts) in balloons.into_iter().zip(by_balloon) {
        if texts.is_empty() {
            continue;
        }
        sort_texts_in_balloon(&mut texts, order);
        regions.push(Region {
            kind: RegionKind::Dialogue,
            interior: balloon_interior(image, balloon),
            balloon: Some(balloon),
            texts,
        });
    }
    for text in free {
        regions.push(Region {
            kind: match text.kind {
                DetectionKind::TextBubble => RegionKind::Dialogue,
                _ => RegionKind::Free,
            },
            balloon: None,
            interior: None,
            texts: vec![text.rect],
        });
    }

    sort_reading_order(&mut regions, order.page);
    regions
}

/// The smallest balloon that holds most of the text.
fn parent_balloon(text: &Rect, balloons: &[Rect]) -> Option<usize> {
    balloons
        .iter()
        .enumerate()
        .filter(|(_, b)| text.coverage_by(b) >= MIN_TEXT_IN_BALLOON)
        .min_by_key(|(_, b)| b.area())
        .map(|(i, _)| i)
}

fn sort_texts_in_balloon(texts: &mut [Rect], order: ReadingOrder) {
    match (order.vertical_text, order.page) {
        (true, ReadingDirection::RightToLeft) => {
            texts.sort_by_key(|r| (std::cmp::Reverse(r.x1), r.y0))
        }
        (true, ReadingDirection::LeftToRight) => texts.sort_by_key(|r| (r.x0, r.y0)),
        (false, _) => texts.sort_by_key(|r| (r.y0, r.x0)),
    }
}

fn sort_reading_order(regions: &mut Vec<Region>, direction: ReadingDirection) {
    let bounds = |r: &Region| r.balloon.unwrap_or_else(|| r.text_bounds());
    regions.sort_by_key(|r| bounds(r).y0);

    let mut rows: Vec<Vec<Region>> = Vec::new();
    for region in regions.drain(..) {
        let b = bounds(&region);
        let joins_last_row = rows.last().is_some_and(|row| {
            let first = bounds(&row[0]);
            let overlap = first.y1.min(b.y1).saturating_sub(first.y0.max(b.y0));
            overlap as f32 >= MIN_ROW_OVERLAP * first.height().min(b.height()) as f32
        });
        if joins_last_row {
            rows.last_mut().unwrap().push(region);
        } else {
            rows.push(vec![region]);
        }
    }
    for mut row in rows {
        match direction {
            ReadingDirection::RightToLeft => row.sort_by_key(|r| std::cmp::Reverse(bounds(r).x1)),
            ReadingDirection::LeftToRight => row.sort_by_key(|r| bounds(r).x0),
        }
        regions.extend(row);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MANGA: ReadingOrder = ReadingOrder {
        page: ReadingDirection::RightToLeft,
        vertical_text: true,
    };
    const COMIC: ReadingOrder = ReadingOrder {
        page: ReadingDirection::LeftToRight,
        vertical_text: false,
    };

    fn det(kind: DetectionKind, rect: Rect) -> Detection {
        Detection {
            kind,
            rect,
            score: 1.0,
        }
    }

    fn page() -> RgbImage {
        RgbImage::from_pixel(400, 400, image::Rgb([255, 255, 255]))
    }

    #[test]
    fn texts_inside_a_balloon_become_one_region() {
        let detections = [
            det(DetectionKind::Bubble, Rect::new(10, 10, 110, 110)),
            det(DetectionKind::TextBubble, Rect::new(70, 20, 90, 100)),
            det(DetectionKind::TextBubble, Rect::new(30, 20, 50, 100)),
        ];
        let regions = build_regions(&page(), &detections, MANGA);
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].texts[0].x0, 70, "right column is read first");
    }

    #[test]
    fn horizontal_lines_in_a_translated_manga_balloon_read_top_down() {
        let translated = ReadingOrder {
            page: ReadingDirection::RightToLeft,
            vertical_text: false,
        };
        let detections = [
            det(DetectionKind::Bubble, Rect::new(10, 10, 110, 110)),
            det(DetectionKind::TextBubble, Rect::new(30, 60, 90, 80)),
            det(DetectionKind::TextBubble, Rect::new(20, 20, 100, 40)),
        ];
        let regions = build_regions(&page(), &detections, translated);
        assert_eq!(regions[0].texts[0].y0, 20);
    }

    #[test]
    fn balloons_without_text_are_ignored() {
        let detections = [det(DetectionKind::Bubble, Rect::new(10, 10, 110, 110))];
        assert!(build_regions(&page(), &detections, MANGA).is_empty());
    }

    #[test]
    fn manga_rows_read_right_to_left_then_down() {
        let detections = [
            det(DetectionKind::TextFree, Rect::new(10, 10, 50, 60)),
            det(DetectionKind::TextFree, Rect::new(300, 20, 340, 70)),
            det(DetectionKind::TextFree, Rect::new(150, 300, 190, 350)),
        ];
        let regions = build_regions(&page(), &detections, MANGA);
        let order: Vec<u32> = regions.iter().map(|r| r.texts[0].x0).collect();
        assert_eq!(order, vec![300, 10, 150]);
    }

    #[test]
    fn western_rows_read_left_to_right() {
        let detections = [
            det(DetectionKind::TextFree, Rect::new(300, 20, 340, 70)),
            det(DetectionKind::TextFree, Rect::new(10, 10, 50, 60)),
        ];
        let regions = build_regions(&page(), &detections, COMIC);
        assert_eq!(regions[0].texts[0].x0, 10);
    }
}
