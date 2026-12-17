use super::onnx::{Model, OutputTensor};
use super::ops::{nms, resize, to_nchw};
use super::{Detection, RgbImage};
use anyhow::Result;
use std::path::Path;

pub struct YuNetDetector {
    model: Model,
    pub input_w: usize,
    pub input_h: usize,
    pub rgb: bool,
    pub score_threshold: f32,
    pub nms_threshold: f32,
}

impl YuNetDetector {
    pub fn load(
        env: &ort::environment::Environment,
        path: &Path,
        input: [usize; 2],
        rgb: bool,
        threads: usize,
    ) -> Result<Self> {
        let model = Model::load(env, path, threads)?;
        let (mut input_w, mut input_h) = (input[0] / 32 * 32, input[1] / 32 * 32);
        if let Some((h, w)) = model.fixed_hw() {
            input_w = w;
            input_h = h;
        }
        Ok(Self {
            model,
            input_w,
            input_h,
            rgb,
            score_threshold: 0.85,
            nms_threshold: 0.3,
        })
    }

    fn find<'a>(outs: &'a [OutputTensor], name: &str) -> Option<&'a OutputTensor> {
        outs.iter().find(|o| o.name == name)
    }

    fn collect(&self, outs: &[OutputTensor], stride: usize) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let cls = Self::find(outs, &format!("cls_{stride}"))?;
        let obj = Self::find(outs, &format!("obj_{stride}"))?;
        let bbox = Self::find(outs, &format!("bbox_{stride}"))?;
        let kps = Self::find(outs, &format!("kps_{stride}"))?;
        Some((cls.data.clone(), obj.data.clone(), bbox.data.clone(), kps.data.clone()))
    }

    pub fn detect(&self, img: &RgbImage) -> Result<Vec<Detection>> {
        let (iw, ih) = (self.input_w, self.input_h);
        let resized = resize(img, iw, ih);
        let input = to_nchw(&resized.data, iw, ih, self.rgb, [0.0; 3], [1.0; 3]);
        let outs = self.model.run([1, 3, ih, iw], input)?;

        let mut dets: Vec<Detection> = Vec::new();
        for &stride in &[8usize, 16, 32] {
            let Some((cls, obj, bbox, kps)) = self.collect(&outs, stride) else {
                continue;
            };
            let fw = iw / stride;
            let fh = ih / stride;
            let cells = fw * fh;
            if cls.len() < cells || obj.len() < cells || bbox.len() < cells * 4 || kps.len() < cells * 10 {
                continue;
            }
            for r in 0..fh {
                for c in 0..fw {
                    let idx = r * fw + c;
                    let score = (cls[idx] * obj[idx]).max(0.0).sqrt();
                    if score < self.score_threshold {
                        continue;
                    }
                    let b = &bbox[idx * 4..idx * 4 + 4];
                    let cx = (c as f32 + b[0]) * stride as f32;
                    let cy = (r as f32 + b[1]) * stride as f32;
                    let bw = b[2].exp() * stride as f32;
                    let bh = b[3].exp() * stride as f32;
                    let mut landmarks = [[0f32; 2]; 5];
                    let k = &kps[idx * 10..idx * 10 + 10];
                    for p in 0..5 {
                        landmarks[p][0] = (c as f32 + k[p * 2]) * stride as f32;
                        landmarks[p][1] = (r as f32 + k[p * 2 + 1]) * stride as f32;
                    }
                    dets.push(Detection {
                        x1: cx - bw / 2.0,
                        y1: cy - bh / 2.0,
                        x2: cx + bw / 2.0,
                        y2: cy + bh / 2.0,
                        score,
                        landmarks,
                    });
                }
            }
        }
        if dets.is_empty() {
            return Ok(dets);
        }
        nms(&mut dets, self.nms_threshold, 750);
        let sx = img.w as f32 / iw as f32;
        let sy = img.h as f32 / ih as f32;
        for d in dets.iter_mut() {
            d.x1 = (d.x1 * sx).clamp(0.0, img.w as f32 - 1.0);
            d.x2 = (d.x2 * sx).clamp(0.0, img.w as f32 - 1.0);
            d.y1 = (d.y1 * sy).clamp(0.0, img.h as f32 - 1.0);
            d.y2 = (d.y2 * sy).clamp(0.0, img.h as f32 - 1.0);
            for p in d.landmarks.iter_mut() {
                p[0] = (p[0] * sx).clamp(0.0, img.w as f32 - 1.0);
                p[1] = (p[1] * sy).clamp(0.0, img.h as f32 - 1.0);
            }
        }
        dets.retain(|d| d.area() > 16.0);
        Ok(dets)
    }

}
