pub mod arcface;
pub mod embedder;
pub mod onnx;
pub mod ops;
pub mod pipeline;
pub mod scrfd;
pub mod yunet;

use anyhow::Result;

#[derive(Clone, Debug)]
pub struct Detection {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub score: f32,
    pub landmarks: [[f32; 2]; 5],
}

impl Detection {
    pub fn w(&self) -> f32 {
        (self.x2 - self.x1).max(0.0)
    }
    pub fn h(&self) -> f32 {
        (self.y2 - self.y1).max(0.0)
    }
    pub fn area(&self) -> f32 {
        self.w() * self.h()
    }
    pub fn iou(&self, o: &Detection) -> f32 {
        let x1 = self.x1.max(o.x1);
        let y1 = self.y1.max(o.y1);
        let x2 = self.x2.min(o.x2);
        let y2 = self.y2.min(o.y2);
        let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
        let uni = self.area() + o.area() - inter;
        if uni <= 0.0 { 0.0 } else { inter / uni }
    }
}

/// Interleaved RGB8 image.
pub struct RgbImage {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn new(w: usize, h: usize, data: Vec<u8>) -> Self {
        Self { w, h, data }
    }
    pub fn from_dynamic(img: image::DynamicImage) -> Self {
        let rgb = img.to_rgb8();
        let (w, h) = (rgb.width() as usize, rgb.height() as usize);
        Self { w, h, data: rgb.into_raw() }
    }
    pub fn pixel(&self, x: usize, y: usize) -> [u8; 3] {
        let i = (y * self.w + x) * 3;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }
}

pub trait FaceEngine: Send + Sync {
    fn name(&self) -> &str;
    fn dim(&self) -> usize;
    fn detect(&self, img: &RgbImage) -> Result<Vec<Detection>>;
    fn embed(&self, img: &RgbImage, det: &Detection) -> Result<Vec<f32>>;
}
