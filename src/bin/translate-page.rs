//! Translates manga pages from disk and reports how long each stage took on this machine.
//!
//! translate-page --out out/ page1.jpg page2.jpg

use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::Parser;
use image::Rgb;
use imageproc::drawing::draw_hollow_rect_mut;
use imageproc::rect::Rect as DrawRect;

use translate::detect::DetectionKind;
use translate::layout::{ReadingDirection, ReadingOrder};
use translate::ocr::Engine;
use translate::onnx::init_environment;
use translate::pipeline::{
    Chapter, DEFAULT_DETECTOR, PageReport, Pipeline, StageTimings, default_font,
};
use translate::render::{LetterCase, Renderer};
use translate::translator::{LlmConfig, LlmTranslator, PassthroughTranslator, Translator};

#[derive(Parser)]
struct Args {
    /// Page images, in reading order (earlier pages are context for later ones).
    #[arg(required = true)]
    pages: Vec<PathBuf>,
    #[arg(long, default_value = "out")]
    out: PathBuf,
    #[arg(long, default_value = "models")]
    models: PathBuf,
    /// Language of the text on the page: ja, ko, en, or another Latin-script language.
    #[arg(long, default_value = "ja")]
    source: String,
    /// Page reading order; defaults to rtl for Japanese and ltr otherwise. Translated
    /// manga keep the original rtl layout.
    #[arg(long, value_parser = ["rtl", "ltr"])]
    page_direction: Option<String>,
    #[arg(long, default_value = "pt-BR")]
    target: String,
    /// Detector weights, relative to the detector model directory.
    #[arg(long, default_value = DEFAULT_DETECTOR)]
    detector: String,
    /// Letter case of the translation: auto follows upper-case source lettering.
    #[arg(long, default_value = "auto", value_parser = ["auto", "upper", "preserve"])]
    case: String,
    /// Font file for the translation (TTF/OTF); defaults to the bundled Comic Neue Bold.
    #[arg(long)]
    font: Option<PathBuf>,
    /// Intra-op threads per ONNX session.
    #[arg(long, default_value_t = 4)]
    threads: usize,
    /// Pixels of surrounding image LaMa sees around each hole.
    #[arg(long, default_value_t = 64)]
    lama_context: u32,
    /// Skip the LLM and keep the source text (timing only).
    #[arg(long)]
    no_translate: bool,
    #[arg(
        long,
        env = "LLM_BASE_URL",
        default_value = "http://localhost:11434/v1"
    )]
    llm_base_url: String,
    #[arg(long, env = "LLM_MODEL", default_value = "qwen2.5")]
    llm_model: String,
    #[arg(long, env = "LLM_API_KEY", hide_env_values = true)]
    llm_api_key: Option<String>,
    #[arg(long, default_value_t = 120)]
    llm_timeout_secs: u64,
    /// Also write an image with the detections drawn on the original page.
    #[arg(long)]
    debug: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    std::fs::create_dir_all(&args.out)?;

    let loading = Instant::now();
    let env = init_environment()?;
    let mut pipeline = Pipeline::load(
        &env,
        &args.models,
        &args.detector,
        args.threads,
        args.lama_context,
    )?;
    let mut ocr = Engine::for_language(&args.source).load(&env, &args.models, args.threads)?;
    let mut translator = build_translator(&args)?;
    let mut renderer = Renderer::new(
        &args
            .font
            .clone()
            .unwrap_or_else(|| default_font(&args.models)),
        &args.target,
    )?;
    let mut chapter = Chapter {
        ocr: ocr.as_mut(),
        translator: translator.as_mut(),
        renderer: &mut renderer,
        reading: ReadingOrder::for_source(
            &args.source,
            args.page_direction.as_deref().map(|d| match d {
                "rtl" => ReadingDirection::RightToLeft,
                _ => ReadingDirection::LeftToRight,
            }),
        ),
        case: match args.case.as_str() {
            "upper" => LetterCase::Upper,
            "preserve" => LetterCase::Preserve,
            _ => LetterCase::Auto,
        },
    };
    let load_ms = loading.elapsed().as_secs_f64() * 1000.0;
    eprintln!("models loaded in {load_ms:.0} ms");

    let mut all = Vec::new();
    for path in &args.pages {
        let page = image::open(path)
            .with_context(|| format!("failed to open {}", path.display()))?
            .to_rgb8();
        let (translated, report) = pipeline
            .process(&page, &mut chapter)
            .with_context(|| format!("failed to translate {}", path.display()))?;

        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        translated.save(args.out.join(format!("{stem}.png")))?;
        std::fs::write(
            args.out.join(format!("{stem}.json")),
            serde_json::to_string_pretty(&report)?,
        )?;
        if args.debug {
            let mut overlay = page.clone();
            draw_detections(&mut overlay, &report);
            overlay.save(args.out.join(format!("{stem}.detections.png")))?;
        }
        print_timings(&stem, &report);
        all.push(report.timings);
    }
    print_mean(&all);
    Ok(())
}

fn build_translator(args: &Args) -> Result<Box<dyn Translator>> {
    if args.no_translate {
        return Ok(Box::new(PassthroughTranslator));
    }
    Ok(Box::new(LlmTranslator::new(LlmConfig {
        base_url: args.llm_base_url.clone(),
        model: args.llm_model.clone(),
        api_key: args.llm_api_key.clone(),
        source_language: args.source.clone(),
        target_language: args.target.clone(),
        timeout: Duration::from_secs(args.llm_timeout_secs),
        max_attempts: 3,
        history_pages: 4,
        temperature: 0.2,
    })?))
}

fn draw_detections(image: &mut image::RgbImage, report: &PageReport) {
    for d in &report.detections {
        let color = match d.kind {
            DetectionKind::Bubble => Rgb([0, 160, 255]),
            DetectionKind::TextBubble => Rgb([0, 200, 0]),
            DetectionKind::TextFree => Rgb([255, 0, 160]),
        };
        let r = DrawRect::at(d.rect.x0 as i32, d.rect.y0 as i32)
            .of_size(d.rect.width(), d.rect.height());
        draw_hollow_rect_mut(image, r, color);
    }
}

fn print_timings(name: &str, report: &PageReport) {
    let t = &report.timings;
    let lama = report
        .regions
        .iter()
        .filter(|r| r.erase == translate::inpaint::EraseMethod::Lama)
        .count();
    println!(
        "{name}: {}x{} regions={} lama={} | detect {:.0} ms, ocr {:.0} ms, translate {:.0} ms, erase {:.0} ms, render {:.0} ms, total {:.0} ms",
        report.width,
        report.height,
        report.regions.len(),
        lama,
        t.detect_ms,
        t.ocr_ms,
        t.translate_ms,
        t.erase_ms,
        t.render_ms,
        t.total_ms
    );
}

fn print_mean(all: &[StageTimings]) {
    if all.len() < 2 {
        return;
    }
    let n = all.len() as f64;
    let mean = |f: fn(&StageTimings) -> f64| all.iter().map(f).sum::<f64>() / n;
    println!(
        "mean of {} pages | detect {:.0} ms, ocr {:.0} ms, translate {:.0} ms, erase {:.0} ms, render {:.0} ms, total {:.0} ms",
        all.len(),
        mean(|t| t.detect_ms),
        mean(|t| t.ocr_ms),
        mean(|t| t.translate_ms),
        mean(|t| t.erase_ms),
        mean(|t| t.render_ms),
        mean(|t| t.total_ms)
    );
}
