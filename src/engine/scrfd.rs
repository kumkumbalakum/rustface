use super::onnx::{Model, OutputTensor};
use super::ops::{nms, sigmoid, to_nchw};
use super::{Detection, RgbImage};
use anyhow::Result;
use std::path::Path;

pub struct ScrfdDetector {
    model: Model,
    pub size: usize,
    pub score_threshold: f32,
    pub nms_threshold: f32,
}

impl ScrfdDetector {
    pub fn load(
        env: &ort::environment::Environment,
        path: &Path,
        size: usize,
        threads: usize,
    ) -> Result<Self> {
        let model = Model::load(env, path, threads)?;
        let size = model
            .fixed_hw()
            .map(|(h, _)| h)
            .unwrap_or(size) / 32 * 32;
        Ok(Self {
            model,
            size,
            score_threshold: 0.5,
            nms_threshold: 0.4,
        })
    }

    pub fn detect(&self, img: &RgbImage) -> Result<Vec<Detection>> {
        let s = self.size;
        // letterbox: keep aspect, anchor at top-left like InsightFace
        let scale = (s as f32 / img.w as f32).min(s as f32 / img.h as f32);
        let nw = ((img.w as f32 * scale).round() as usize).clamp(1, s);
        let nh = ((img.h as f32 * scale).round() as usize).clamp(1, s);
        let resized = super::ops::resize(img, nw, nh);
        let mut canvas = vec![0u8; s * s * 3];
        for y in 0..nh {
            let src = &resized.data[y * nw * 3..(y + 1) * nw * 3];
            let dst = &mut canvas[y * s * 3..y * s * 3 + nw * 3];
            dst.copy_from_slice(src);
        }
        let input = to_nchw(&canvas, s, s, true, [127.5; 3], [128.0; 3]);
        let outs = self.model.run([1, 3, s, s], input)?;
        if std::env::var("RF_DEBUG").is_ok() {
            for o in &outs {
                let max = o.data.iter().cloned().fold(f32::MIN, f32::max);
                let min = o.data.iter().cloned().fold(f32::MAX, f32::min);
                eprintln!("out name={} shape={:?} n={} min={:.4} max={:.4}", o.name, o.shape, o.data.len(), min, max);
            }
        }

        // group outputs: score [1,N,1], bbox [1,N,4], kps [1,N,10]
        let mut groups: Vec<(usize, Option<&OutputTensor>, Option<&OutputTensor>, Option<&OutputTensor>)> = Vec::new();
        for o in outs.iter() {
            let (n, last) = match o.shape.len() {
                2 => (o.shape[0], o.shape[1]),
                3 => (o.shape[1], o.shape[2]),
                _ => continue,
            };
            if n == 0 {
                continue;
            }
            let entry = match groups.iter_mut().find(|g| g.0 == n) {
                Some(e) => e,
                None => {
                    groups.push((n, None, None, None));
                    groups.last_mut().unwrap()
                }
            };
            match last {
                1 => entry.1 = Some(o),
                4 => entry.2 = Some(o),
                10 => entry.3 = Some(o),
                _ => {}
            }
        }

        let mut dets: Vec<Detection> = Vec::new();
        for (n, score, bbox, kps) in groups {
            let (Some(score), Some(bbox), Some(kps)) = (score, bbox, kps) else {
                continue;
            };
            // recover stride from anchor count, assuming 2 anchors per cell
            for &stride in &[8usize, 16, 32] {
                let cells = (s / stride) * (s / stride);
                if cells * 2 != n {
                    continue;
                }
                let fw = s / stride;
                let fh = s / stride;
                for r in 0..fh {
                    for c in 0..fw {
                        for a in 0..2 {
                            let idx = (r * fw + c) * 2 + a;
                            if idx >= n || idx * 4 + 3 >= bbox.data.len() {
                                continue;
                            }
                            let raw = score.data[idx];
                            let sc = if raw > 1.0 { sigmoid(raw) } else { raw };
                            if sc < self.score_threshold {
                                continue;
                            }
                            let cx = (c * stride) as f32;
                            let cy = (r * stride) as f32;
                            let d = &bbox.data[idx * 4..idx * 4 + 4];
                            let sd = stride as f32;
                            let x1 = cx - d[0] * sd;
                            let y1 = cy - d[1] * sd;
                            let x2 = cx + d[2] * sd;
                            let y2 = cy + d[3] * sd;
                            let mut landmarks = [[0f32; 2]; 5];
                            let k = &kps.data[idx * 10..idx * 10 + 10];
                            for p in 0..5 {
                                landmarks[p][0] = cx + k[p * 2] * sd;
                                landmarks[p][1] = cy + k[p * 2 + 1] * sd;
                            }
                            dets.push(Detection { x1, y1, x2, y2, score: sc, landmarks });
                        }
                    }
                }
            }
        }
        nms(&mut dets, self.nms_threshold, 750);
        let inv = 1.0 / scale;
        for d in dets.iter_mut() {
            d.x1 = (d.x1 * inv).clamp(0.0, img.w as f32 - 1.0);
            d.x2 = (d.x2 * inv).clamp(0.0, img.w as f32 - 1.0);
            d.y1 = (d.y1 * inv).clamp(0.0, img.h as f32 - 1.0);
            d.y2 = (d.y2 * inv).clamp(0.0, img.h as f32 - 1.0);
            for p in d.landmarks.iter_mut() {
                p[0] = (p[0] * inv).clamp(0.0, img.w as f32 - 1.0);
                p[1] = (p[1] * inv).clamp(0.0, img.h as f32 - 1.0);
            }
        }
        dets.retain(|d| d.area() > 16.0);
        Ok(dets)
    }
}
