use std::path::Path;

use anyhow::{Context, Result, anyhow};
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;

pub fn init_environment() -> Result<Environment> {
    ort::init()
        .with_name("translate")
        .build()
        .map_err(|e| anyhow!("failed to initialise ONNX Runtime: {e}"))
}

pub fn load_session(env: &Environment, path: &Path, intra_threads: usize) -> Result<Session> {
    // ort's builder errors carry the builder itself, which is not Send/Sync, so they are
    // flattened to strings before reaching anyhow.
    let flatten = |e: ort::Error<_>| anyhow!("{e}");
    Session::builder(env)
        .map_err(|e| anyhow!("{e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(flatten)?
        .with_intra_threads(intra_threads)
        .map_err(flatten)?
        .with_inter_threads(1)
        .map_err(flatten)?
        .commit_from_file(path)
        .map_err(|e| anyhow!("{e}"))
        .with_context(|| format!("failed to load model {}", path.display()))
}
