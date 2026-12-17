use super::embedder::EmbeddingModel;
use anyhow::Result;
use std::path::Path;

/// SFace (OpenCV Zoo): 112x112, raw 0-255 RGB input, model normalizes internally.
pub fn sface(
    env: &ort::environment::Environment,
    path: &Path,
    threads: usize,
) -> Result<EmbeddingModel> {
    EmbeddingModel::load(env, path, 112, [0.0; 3], [1.0; 3], true, threads)
}

/// ArcFace (InsightFace w600k_r50): 112x112, BGR, (x - 127.5) / 127.5.
pub fn arcface(
    env: &ort::environment::Environment,
    path: &Path,
    threads: usize,
) -> Result<EmbeddingModel> {
    EmbeddingModel::load(env, path, 112, [127.5; 3], [127.5; 3], true, threads)
}
