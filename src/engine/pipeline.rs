use super::arcface;
use super::embedder::EmbeddingModel;
use super::scrfd::ScrfdDetector;
use super::yunet::YuNetDetector;
use super::{Detection, FaceEngine, RgbImage};
use crate::config::Config;
use anyhow::{anyhow, Result};

pub enum Detector {
    YuNet(YuNetDetector),
    Scrfd(ScrfdDetector),
}

pub struct Pipeline {
    pub name: String,
    pub key: String,
    det: Detector,
    emb: EmbeddingModel,
}

impl Pipeline {
    pub fn build(env: &ort::environment::Environment, cfg: &Config) -> Result<Self> {
        let threads = cfg.threads.max(1);
        match cfg.engine.as_str() {
            "yunet-sface" => {
                let mut det = YuNetDetector::load(
                    env,
                    &cfg.model_path(&cfg.yunet_model),
                    cfg.yunet_input,
                    cfg.yunet_rgb,
                    threads,
                )?;
                det.score_threshold = cfg.yunet_threshold.min(0.99);
                let emb = arcface::sface(env, &cfg.model_path(&cfg.sface_model), threads)?;
                Ok(Pipeline {
                    name: "YuNet + SFace".into(),
                    key: "yunet-sface".into(),
                    det: Detector::YuNet(det),
                    emb,
                })
            }
            "scrfd-arcface" => {
                let mut det = ScrfdDetector::load(
                    env,
                    &cfg.model_path(&cfg.scrfd_model),
                    cfg.det_size,
                    threads,
                )?;
                det.score_threshold = cfg.det_threshold.min(0.95);
                let emb = arcface::arcface(env, &cfg.model_path(&cfg.arcface_model), threads)?;
                Ok(Pipeline {
                    name: "SCRFD + ArcFace".into(),
                    key: "scrfd-arcface".into(),
                    det: Detector::Scrfd(det),
                    emb,
                })
            }
            other => Err(anyhow!(
                "unknown engine '{other}', expected 'yunet-sface' or 'scrfd-arcface'"
            )),
        }
    }

}

impl FaceEngine for Pipeline {
    fn name(&self) -> &str {
        &self.name
    }

    fn dim(&self) -> usize {
        self.emb.dim
    }

    fn detect(&self, img: &RgbImage) -> Result<Vec<Detection>> {
        match &self.det {
            Detector::YuNet(d) => d.detect(img),
            Detector::Scrfd(d) => d.detect(img),
        }
    }

    fn embed(&self, img: &RgbImage, det: &Detection) -> Result<Vec<f32>> {
        self.emb.embed(img, det)
    }
}

pub fn sort_by_size(dets: &mut [Detection]) {
    dets.sort_by(|a, b| b.area().partial_cmp(&a.area()).unwrap_or(std::cmp::Ordering::Equal));
}
