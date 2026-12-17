use super::onnx::Model;
use super::ops::{align_face, l2_normalize, to_nchw};
use super::{Detection, RgbImage};
use anyhow::{anyhow, Result};
use std::path::Path;

pub struct EmbeddingModel {
    model: Model,
    pub size: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub rgb: bool,
    pub dim: usize,
}

impl EmbeddingModel {
    pub fn load(
        env: &ort::environment::Environment,
        path: &Path,
        size: usize,
        mean: [f32; 3],
        std: [f32; 3],
        rgb: bool,
        threads: usize,
    ) -> Result<Self> {
        let model = Model::load(env, path, threads)?;
        let mut this = Self { model, size, mean, std, rgb, dim: 0 };
        // probe the embedding dimension once at startup
        let probe = vec![0f32; 3 * size * size];
        if let Ok(outs) = this.model.run([1, 3, size, size], probe) {
            if let Some(best) = outs.into_iter().max_by_key(|o| o.data.len()) {
                this.dim = best.data.len();
            }
        }
        Ok(this)
    }

    pub fn embed(&self, img: &RgbImage, det: &Detection) -> Result<Vec<f32>> {
        let aligned = align_face(img, &det.landmarks, self.size);
        let input = to_nchw(&aligned, self.size, self.size, self.rgb, self.mean, self.std);
        let outs = self.model.run([1, 3, self.size, self.size], input)?;
        // pick the longest output: the embedding vector
        let best = outs
            .into_iter()
            .max_by_key(|o| o.data.len())
            .ok_or_else(|| anyhow!("embedding model produced no output"))?;
        let mut v = best.data;
        l2_normalize(&mut v);
        Ok(v)
    }
}
