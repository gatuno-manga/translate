//! Translates one chapter request: download, translate and upload every page.

use std::collections::HashMap;
use std::io::Cursor;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use image::ImageFormat;
use ort::environment::Environment;
use uuid::Uuid;

use super::config::{LlmSettings, ModelConfig, StorageConfig};
use super::contract::{
    ChapterRequested, ImageProcessingRequested, TranslatedPage, object_key, page_keys,
};
use super::health::{PAGES, STAGE_SECONDS};
use super::storage::Storage;
use crate::layout::ReadingOrder;
use crate::ocr::{Engine, Ocr};
use crate::onnx::init_environment;
use crate::pipeline::{Chapter, PageReport, Pipeline, default_font};
use crate::render::Renderer;
use crate::translator::{LlmConfig, LlmTranslator};

/// An error retrying will not fix: the message goes straight to the dead-letter topic.
#[derive(Debug)]
pub struct Permanent(pub String);

impl std::fmt::Display for Permanent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Permanent {}

/// Shutdown was requested mid-chapter; the message stays uncommitted and is redelivered.
#[derive(Debug)]
pub struct Interrupted;

impl std::fmt::Display for Interrupted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("interrupted by shutdown")
    }
}

impl std::error::Error for Interrupted {}

/// A chapter whose pages are uploaded but not yet announced on Kafka.
pub struct TranslatedChapter {
    pub pages: Vec<TranslatedPage>,
    pub image_requests: Vec<ImageProcessingRequested>,
}

pub struct Worker {
    env: Environment,
    pipeline: Pipeline,
    /// OCR models load on first use: a deployment that only sees English never pays for
    /// the 450 MB Japanese model.
    ocrs: HashMap<Engine, Box<dyn Ocr>>,
    models: ModelConfig,
    llm: LlmSettings,
    buckets: StorageConfig,
    storage: Storage,
}

impl Worker {
    pub fn load(
        models: ModelConfig,
        llm: LlmSettings,
        buckets: StorageConfig,
        storage: Storage,
    ) -> Result<Self> {
        let env = init_environment()?;
        let pipeline = Pipeline::load(
            &env,
            &models.dir,
            &models.detector,
            models.threads,
            models.lama_context,
        )?;
        Ok(Self {
            env,
            pipeline,
            ocrs: HashMap::new(),
            models,
            llm,
            buckets,
            storage,
        })
    }

    /// Translates every page in index order, so earlier pages are context for later ones.
    /// Pages uploaded before a failure are deleted, so retries leave no orphans behind.
    pub fn translate(
        &mut self,
        request: &ChapterRequested,
        deadline: Instant,
        stop: &AtomicBool,
    ) -> Result<TranslatedChapter> {
        let mut uploaded = Vec::new();
        let result = self.translate_pages(request, deadline, stop, &mut uploaded);
        if result.is_err() {
            for key in &uploaded {
                if let Err(e) = self.storage.delete(&self.buckets.upload_bucket, key) {
                    tracing::warn!(error = %e, key, "failed to delete a partial upload");
                }
            }
        }
        result
    }

    fn translate_pages(
        &mut self,
        request: &ChapterRequested,
        deadline: Instant,
        stop: &AtomicBool,
        uploaded: &mut Vec<String>,
    ) -> Result<TranslatedChapter> {
        let engine = Engine::for_language(&request.source_language);
        if !self.ocrs.contains_key(&engine) {
            tracing::info!(?engine, "loading OCR model");
            let ocr = engine.load(&self.env, &self.models.dir, self.models.threads)?;
            self.ocrs.insert(engine, ocr);
        }
        let ocr = self.ocrs.get_mut(&engine).expect("inserted above");
        let mut translator = LlmTranslator::new(LlmConfig {
            base_url: self.llm.base_url.clone(),
            model: self.llm.model.clone(),
            api_key: self.llm.api_key.clone(),
            source_language: request.source_language.clone(),
            target_language: request.target_language.clone(),
            timeout: self.llm.timeout,
            max_attempts: 3,
            history_pages: self.llm.history_pages,
            temperature: self.llm.temperature,
        })?;
        let font = self
            .models
            .font
            .clone()
            .unwrap_or_else(|| default_font(&self.models.dir));
        let mut renderer = Renderer::new(&font, &request.target_language)?;
        let mut chapter = Chapter {
            ocr: ocr.as_mut(),
            translator: &mut translator,
            renderer: &mut renderer,
            reading: ReadingOrder::for_source(
                &request.source_language,
                request.reading_direction.map(Into::into),
            ),
            case: self.models.case,
        };

        let mut pages = request.pages.clone();
        pages.sort_by_key(|p| p.index);
        // Every page is fetched before any is translated, so a missing page fails the
        // chapter before LLM time is spent on the others.
        let source_bucket = &self.buckets.source_bucket;
        let mut sources = Vec::with_capacity(pages.len());
        for page in &pages {
            let started = Instant::now();
            sources.push(
                self.storage
                    .get(source_bucket, object_key(source_bucket, &page.path))?,
            );
            STAGE_SECONDS
                .with_label_values(&["download"])
                .observe(started.elapsed().as_secs_f64());
        }

        let mut translated = TranslatedChapter {
            pages: Vec::with_capacity(pages.len()),
            image_requests: Vec::with_capacity(pages.len()),
        };
        for (page, bytes) in pages.iter().zip(sources) {
            if stop.load(Ordering::Relaxed) {
                return Err(Interrupted.into());
            }
            if Instant::now() > deadline {
                return Err(anyhow!(
                    "timed out after {} of {} pages",
                    translated.pages.len(),
                    pages.len()
                ));
            }

            let image = image::load_from_memory(&bytes)
                .map_err(|e| {
                    Permanent(format!("page {} is not a readable image: {e}", page.index))
                })?
                .to_rgb8();

            let (output, report) = self
                .pipeline
                .process(&image, &mut chapter)
                .with_context(|| format!("failed to translate page {}", page.index))?;
            observe(&report);

            let mut png = Vec::new();
            output.write_to(&mut Cursor::new(&mut png), ImageFormat::Png)?;
            let (raw_key, target_key) = page_keys(Uuid::now_v7());
            let started = Instant::now();
            self.storage
                .put(&self.buckets.upload_bucket, &raw_key, png, "image/png")?;
            STAGE_SECONDS
                .with_label_values(&["upload"])
                .observe(started.elapsed().as_secs_f64());
            uploaded.push(raw_key.clone());
            PAGES
                .with_label_values(&[&request.source_language, &request.target_language])
                .inc();
            tracing::info!(
                job_id = %request.job_id,
                page = page.index,
                regions = report.regions.len(),
                total_ms = report.timings.total_ms as u64,
                "page translated"
            );

            let raw_path = format!("{}/{raw_key}", self.buckets.upload_bucket);
            translated.image_requests.push(ImageProcessingRequested {
                raw_path: raw_path.clone(),
                target_bucket: self.buckets.processed_bucket.clone(),
                target_path: target_key,
                is_backfill: false,
            });
            translated.pages.push(TranslatedPage {
                index: page.index,
                source_path: page.path.clone(),
                path: raw_path,
            });
        }
        Ok(translated)
    }
}

fn observe(report: &PageReport) {
    let t = &report.timings;
    for (stage, ms) in [
        ("detect", t.detect_ms),
        ("ocr", t.ocr_ms),
        ("translate", t.translate_ms),
        ("erase", t.erase_ms),
        ("render", t.render_ms),
    ] {
        STAGE_SECONDS
            .with_label_values(&[stage])
            .observe(ms / 1000.0);
    }
}
