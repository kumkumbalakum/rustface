use serde::Deserialize;
use std::path::PathBuf;

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub listen: String,
    pub database_url: String,
    pub admin_token: String,
    pub upload_dir: String,
    pub models_dir: String,
    #[serde(default = "d_engine")]
    pub engine: String,
    #[serde(default = "d_det_size")]
    pub det_size: usize,
    #[serde(default = "d_det_thr")]
    pub det_threshold: f32,
    #[serde(default = "d_yunet_thr")]
    pub yunet_threshold: f32,
    #[serde(default = "d_match")]
    pub match_threshold: f32,
    #[serde(default = "d_yunet_model")]
    pub yunet_model: String,
    #[serde(default = "d_yunet_input")]
    pub yunet_input: [usize; 2],
    #[serde(default = "d_true")]
    pub yunet_rgb: bool,
    #[serde(default = "d_sface_model")]
    pub sface_model: String,
    #[serde(default = "d_scrfd_model")]
    pub scrfd_model: String,
    #[serde(default = "d_arcface_model")]
    pub arcface_model: String,
    #[serde(default = "d_threads")]
    pub threads: usize,
}

fn d_engine() -> String { "yunet-sface".into() }
fn d_det_size() -> usize { 640 }
fn d_det_thr() -> f32 { 0.5 }
fn d_yunet_thr() -> f32 { 0.85 }
fn d_match() -> f32 { 0.40 }
fn d_yunet_model() -> String { "face_detection_yunet_2023mar.onnx".into() }
fn d_yunet_input() -> [usize; 2] { [320, 320] }
fn d_sface_model() -> String { "face_recognition_sface_2021dec.onnx".into() }
fn d_scrfd_model() -> String { "det_10g.onnx".into() }
fn d_arcface_model() -> String { "w600k_r50.onnx".into() }
fn d_threads() -> usize { 2 }
fn d_true() -> bool { true }

impl Config {
    pub fn load(path: &str) -> anyhow::Result<Self> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| anyhow::anyhow!("cannot read config {path}: {e}"))?;
        let cfg: Config = toml::from_str(&raw)?;
        Ok(cfg)
    }

    pub fn model_path(&self, name: &str) -> PathBuf {
        PathBuf::from(&self.models_dir).join(name)
    }
}
