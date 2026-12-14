use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Result;
use image::RgbImage;
use image::imageops::crop_imm;
use serde::Serialize;

use crate::detect::{Detection, Detector, DetectorThresholds};
use crate::geometry::Rect;
use crate::inpaint::{EraseMethod, Eraser};
use crate::layout::{ReadingOrder, Region, RegionKind, build_regions};
use crate::ocr::Ocr;
use crate::render::{LetterCase, Placement, Renderer, harmonize_sizes, latinize_punctuation};
use crate::translator::Translator;

/// Upper bound for the font size, as a fraction of the page height: close to the lettering
/// size of typical scans, so translations do not outgrow the original text.
const MAX_FONT_SHARE_OF_PAGE: f32 = 1.0 / 40.0;
const MIN_MAX_FONT_SIZE: f32 = 16.0;

/// Models every chapter uses, whatever its languages; loaded once.
pub struct Pipeline {
    pub detector: Detector,
    pub eraser: Eraser,
}

/// What changes from one chapter to the next: the source language picks the OCR and the
/// reading order, the target language the translator and the typesetting.
pub struct Chapter<'a> {
    pub ocr: &'a mut dyn Ocr,
    pub translator: &'a mut dyn Translator,
    pub renderer: &'a mut Renderer,
    pub reading: ReadingOrder,
    pub case: LetterCase,
}

pub const DEFAULT_DETECTOR: &str = "detector.onnx";

pub fn default_font(models: &Path) -> PathBuf {
    models.join("fonts/ComicNeue-Bold.ttf")
}

#[derive(Debug, Default, Clone, Copy, Serialize)]
pub struct StageTimings {
    pub detect_ms: f64,
    pub layout_ms: f64,
    pub ocr_ms: f64,
    pub translate_ms: f64,
    pub erase_ms: f64,
    pub render_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Serialize)]
pub struct RegionReport {
    pub kind: RegionKind,
    pub balloon: Option<Rect>,
    pub texts: Vec<Rect>,
    pub source: String,
    pub translation: String,
    pub erase: EraseMethod,
    pub placement: Placement,
}

#[derive(Debug, Serialize)]
pub struct PageReport {
    pub width: u32,
    pub height: u32,
    pub timings: StageTimings,
    pub detections: Vec<Detection>,
    pub regions: Vec<RegionReport>,
}

impl Pipeline {
    /// `detector` names the weights file inside the detector model directory.
    pub fn load(
        env: &ort::environment::Environment,
        models: &Path,
        detector: &str,
        threads: usize,
        lama_context: u32,
    ) -> Result<Self> {
        Ok(Self {
            detector: Detector::new(
                env,
                &models
                    .join("ogkalu/comic-text-and-bubble-detector")
                    .join(detector),
                threads,
                DetectorThresholds::default(),
            )?,
            eraser: Eraser::new(
                env,
                &models.join("ogkalu/lama-manga-onnx-dynamic/lama-manga-dynamic.onnx"),
                threads,
                lama_context,
            )?,
        })
    }

    pub fn process(
        &mut self,
        page: &RgbImage,
        chapter: &mut Chapter,
    ) -> Result<(RgbImage, PageReport)> {
        let started = Instant::now();
        let mut timings = StageTimings::default();
        let (width, height) = page.dimensions();

        let detections = timed(&mut timings.detect_ms, || self.detector.detect(page))?;
        let regions = timed(&mut timings.layout_ms, || {
            build_regions(page, &detections, chapter.reading)
        });

        let (regions, sources) = timed(&mut timings.ocr_ms, || {
            Self::recognize(chapter.ocr, page, regions)
        })?;
        let translations: Vec<String> = timed(&mut timings.translate_ms, || {
            chapter.translator.translate_page(&sources)
        })?
        .iter()
        .zip(&sources)
        .map(|(translation, source)| {
            chapter
                .case
                .apply(source, &latinize_punctuation(translation))
        })
        .collect();

        let mut output = page.clone();
        let erase_methods = timed(&mut timings.erase_ms, || {
            regions
                .iter()
                .map(|r| self.eraser.erase(&mut output, r))
                .collect::<Result<Vec<_>>>()
        })?;

        let placements = timed(&mut timings.render_ms, || {
            let max_size = (height as f32 * MAX_FONT_SHARE_OF_PAGE).max(MIN_MAX_FONT_SIZE);
            let bounds: Vec<Rect> = regions.iter().map(Region::text_bounds).collect();
            let mut placements: Vec<Placement> = regions
                .iter()
                .zip(&translations)
                .enumerate()
                .map(|(i, (region, text))| {
                    let others: Vec<Rect> = bounds
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| *j != i)
                        .map(|(_, b)| *b)
                        .collect();
                    let candidates = Renderer::text_boxes(region, &others, width, height);
                    chapter
                        .renderer
                        .place(text, &candidates, max_size)
                        .unwrap_or_else(|| {
                            chapter.renderer.fit(text, region.text_bounds(), max_size)
                        })
                })
                .collect();
            harmonize_sizes(&mut placements);
            for ((region, text), placement) in regions.iter().zip(&translations).zip(&placements) {
                chapter
                    .renderer
                    .draw(&mut output, text, placement, region.kind);
            }
            placements
        });

        timings.total_ms = started.elapsed().as_secs_f64() * 1000.0;
        let reports = regions
            .into_iter()
            .zip(sources)
            .zip(translations)
            .zip(erase_methods.into_iter().zip(placements))
            .map(
                |(((region, source), translation), (erase, placement))| RegionReport {
                    kind: region.kind,
                    balloon: region.balloon,
                    texts: region.texts,
                    source,
                    translation,
                    erase,
                    placement,
                },
            )
            .collect();
        Ok((
            output,
            PageReport {
                width,
                height,
                timings,
                detections,
                regions: reports,
            },
        ))
    }

    /// OCRs every text box; regions where nothing plausible was read are dropped so that
    /// detector false positives on artwork are left untouched.
    fn recognize(
        ocr: &mut dyn Ocr,
        page: &RgbImage,
        regions: Vec<Region>,
    ) -> Result<(Vec<Region>, Vec<String>)> {
        let mut kept = Vec::with_capacity(regions.len());
        let mut sources = Vec::with_capacity(regions.len());
        for region in regions {
            let mut parts = Vec::with_capacity(region.texts.len());
            for text in &region.texts {
                let crop = crop_imm(page, text.x0, text.y0, text.width(), text.height()).to_image();
                if let Some(read) = ocr.read(&crop)? {
                    parts.push(read);
                }
            }
            if parts.is_empty() {
                continue;
            }
            let joiner = ocr.separator();
            sources.push(parts.join(joiner));
            kept.push(region);
        }
        Ok((kept, sources))
    }
}

fn timed<T>(slot: &mut f64, f: impl FnOnce() -> T) -> T {
    let started = Instant::now();
    let out = f();
    *slot = started.elapsed().as_secs_f64() * 1000.0;
    out
}
