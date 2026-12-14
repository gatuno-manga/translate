//! Kafka worker: translates the chapters requested on `translation.chapter.requested`.
//! Configured through environment variables; see the README.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result};
use signal_hook::consts::{SIGINT, SIGTERM};
use tracing_subscriber::EnvFilter;

use translate::service::config::Config;
use translate::service::health;
use translate::service::kafka::Bus;
use translate::service::storage::Storage;
use translate::service::worker::Worker;

fn main() -> Result<()> {
    let config = Config::from_env()?;
    init_logging(config.production);

    let stop = Arc::new(AtomicBool::new(false));
    for signal in [SIGTERM, SIGINT] {
        signal_hook::flag::register(signal, Arc::clone(&stop))?;
    }
    let ready = Arc::new(AtomicBool::new(false));
    health::serve(config.health_port, Arc::clone(&ready))?;

    // Storage and the producer are async; two threads are plenty for their I/O while the
    // pipeline keeps the CPU on the main thread.
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .context("failed to start the async runtime")?;
    let storage = Storage::new(&config.storage, runtime.handle().clone());

    let loading = std::time::Instant::now();
    let mut worker = Worker::load(config.models, config.llm, config.storage, storage)?;
    tracing::info!(ms = loading.elapsed().as_millis() as u64, "models loaded");

    let bus = Bus::connect(config.kafka, runtime.handle().clone())?;
    bus.run(&mut worker, &stop, &ready);
    Ok(())
}

/// JSON in production, like the Go services' slog setup; readable text otherwise. ONNX
/// Runtime warns about every unused initializer in the PaddleOCR exports, hence `ort=error`.
fn init_logging(production: bool) {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info,ort=error"));
    let builder = tracing_subscriber::fmt().with_env_filter(filter);
    if production {
        builder.json().init();
    } else {
        builder.init();
    }
}
