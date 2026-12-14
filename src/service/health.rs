//! `/healthz`, `/readyz` and `/metrics`, on the same port layout as the file-processor.

use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, anyhow};
use prometheus::{
    Encoder, HistogramVec, IntCounterVec, TextEncoder, register_histogram_vec,
    register_int_counter_vec,
};
use tiny_http::{Response, Server};

/// Chapters by outcome: completed, failed (dead-lettered) or invalid.
pub static CHAPTERS: LazyLock<IntCounterVec> = LazyLock::new(|| {
    register_int_counter_vec!(
        "translate_chapters_total",
        "Chapter requests handled, by outcome.",
        &["outcome"]
    )
    .expect("metric registers once")
});

pub static PAGES: LazyLock<IntCounterVec> = LazyLock::new(|| {
    register_int_counter_vec!(
        "translate_pages_total",
        "Pages translated, by source and target language.",
        &["source", "target"]
    )
    .expect("metric registers once")
});

/// Seconds per page and stage; the LLM call dominates, so the buckets reach minutes.
pub static STAGE_SECONDS: LazyLock<HistogramVec> = LazyLock::new(|| {
    register_histogram_vec!(
        "translate_stage_duration_seconds",
        "Time spent per page in each stage.",
        &["stage"],
        vec![
            0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0
        ]
    )
    .expect("metric registers once")
});

pub fn serve(port: u16, ready: Arc<AtomicBool>) -> Result<()> {
    let server = Server::http(("0.0.0.0", port)).map_err(|e| anyhow!("health server: {e}"))?;
    std::thread::Builder::new()
        .name("health".into())
        .spawn(move || {
            for request in server.incoming_requests() {
                let response = match request.url() {
                    "/healthz" => Response::from_string("ok"),
                    "/readyz" if ready.load(Ordering::Relaxed) => Response::from_string("ready"),
                    "/readyz" => Response::from_string("not ready").with_status_code(503),
                    "/metrics" => Response::from_data(metrics()),
                    _ => Response::from_string("not found").with_status_code(404),
                };
                if let Err(e) = request.respond(response) {
                    tracing::debug!(error = %e, "health response failed");
                }
            }
        })?;
    Ok(())
}

fn metrics() -> Vec<u8> {
    let mut buffer = Vec::new();
    if let Err(e) = TextEncoder::new().encode(&prometheus::gather(), &mut buffer) {
        tracing::warn!(error = %e, "failed to encode metrics");
    }
    buffer
}
