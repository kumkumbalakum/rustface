use super::{Detection, RgbImage};

/// Bilinear resize of an interleaved RGB image.
pub fn resize(img: &RgbImage, dw: usize, dh: usize) -> RgbImage {
    let mut out = vec![0u8; dw * dh * 3];
    if img.w == 0 || img.h == 0 || dw == 0 || dh == 0 {
        return RgbImage::new(dw, dh, out);
    }
    let sx = img.w as f32 / dw as f32;
    let sy = img.h as f32 / dh as f32;
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * sy - 0.5).max(0.0);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(img.h - 1);
        let wy = fy - y0 as f32;
        for x in 0..dw {
            let fx = ((x as f32 + 0.5) * sx - 0.5).max(0.0);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(img.w - 1);
            let wx = fx - x0 as f32;
            let p00 = img.pixel(x0, y0);
            let p10 = img.pixel(x1, y0);
            let p01 = img.pixel(x0, y1);
            let p11 = img.pixel(x1, y1);
            let o = (y * dw + x) * 3;
            for c in 0..3 {
                let a = p00[c] as f32 * (1.0 - wx) + p10[c] as f32 * wx;
                let b = p01[c] as f32 * (1.0 - wx) + p11[c] as f32 * wx;
                out[o + c] = (a * (1.0 - wy) + b * wy).clamp(0.0, 255.0) as u8;
            }
        }
    }
    RgbImage::new(dw, dh, out)
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Greedy non-maximum suppression, keeps highest scoring first.
pub fn nms(dets: &mut Vec<Detection>, iou_thr: f32, top_k: usize) {
    dets.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    let mut keep: Vec<Detection> = Vec::new();
    for d in dets.iter() {
        if keep.len() >= top_k {
            break;
        }
        if keep.iter().all(|k| k.iou(d) <= iou_thr) {
            keep.push(d.clone());
        }
    }
    *dets = keep;
}

pub fn l2_normalize(v: &mut [f32]) {
    let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 1e-12 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    // embeddings from different models are not comparable
    if a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0;
    for i in 0..a.len() {
        dot += a[i] * b[i];
    }
    dot
}

/// ArcFace / SFace standard 112x112 landmark template (leftmost eye first).
pub const ARCFACE_TEMPLATE: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

/// Align a face to `out x out` using a similarity transform estimated from 5 landmarks.
/// Returns interleaved RGB8.
pub fn align_face(img: &RgbImage, lm: &[[f32; 2]; 5], out: usize) -> Vec<u8> {
    // template -> image similarity transform:  X = a*x - b*y + tx , Y = b*x + a*y + ty
    let n = 5.0f32;
    let (mut sxx, mut syy, mut sx, mut sy) = (0.0f32, 0.0, 0.0, 0.0);
    let (mut r0, mut r1, mut r2, mut r3) = (0.0f32, 0.0, 0.0, 0.0);
    for i in 0..5 {
        let (x, y) = (ARCFACE_TEMPLATE[i][0], ARCFACE_TEMPLATE[i][1]);
        let (xx, yy) = (lm[i][0], lm[i][1]);
        sxx += x * x;
        syy += y * y;
        sx += x;
        sy += y;
        r0 += x * xx + y * yy;
        r1 += -y * xx + x * yy;
        r2 += xx;
        r3 += yy;
    }
    // symmetric normal equations for [a, b, tx, ty]
    let mut m = [[0.0f32; 5]; 4];
    m[0][0] = sxx + syy;
    m[0][2] = sx;
    m[0][3] = sy;
    m[1][1] = sxx + syy;
    m[1][2] = -sy;
    m[1][3] = sx;
    m[2][0] = sx;
    m[2][1] = -sy;
    m[2][2] = n;
    m[3][0] = sy;
    m[3][1] = sx;
    m[3][3] = n;
    m[0][4] = r0;
    m[1][4] = r1;
    m[2][4] = r2;
    m[3][4] = r3;
    // gaussian elimination with partial pivoting
    for col in 0..4 {
        let mut piv = col;
        for r in col + 1..4 {
            if m[r][col].abs() > m[piv][col].abs() {
                piv = r;
            }
        }
        if piv != col {
            m.swap(piv, col);
        }
        let d = m[col][col];
        if d.abs() < 1e-9 {
            // degenerate landmarks, fall back to plain crop
            return crop_resize(img, lm, out);
        }
        for j in col..5 {
            m[col][j] /= d;
        }
        for r in 0..4 {
            if r != col {
                let f = m[r][col];
                if f != 0.0 {
                    for j in col..5 {
                        m[r][j] -= f * m[col][j];
                    }
                }
            }
        }
    }
    let (ta, tb, tx, ty) = (m[0][4], m[1][4], m[2][4], m[3][4]);
    if std::env::var("RF_DEBUG").is_ok() {
        eprintln!("align a={ta} b={tb} tx={tx} ty={ty}");
    }

    let mut out_data = vec![0u8; out * out * 3];
    for v in 0..out {
        for u in 0..out {
            let x = ta * u as f32 - tb * v as f32 + tx;
            let y = tb * u as f32 + ta * v as f32 + ty;
            let px = sample_bilinear(img, x, y);
            let o = (v * out + u) * 3;
            out_data[o..o + 3].copy_from_slice(&px);
        }
    }
    out_data
}

fn crop_resize(img: &RgbImage, lm: &[[f32; 2]; 5], out: usize) -> Vec<u8> {
    let mut x1 = f32::MAX;
    let mut y1 = f32::MAX;
    let mut x2 = f32::MIN;
    let mut y2 = f32::MIN;
    for p in lm.iter() {
        x1 = x1.min(p[0]);
        y1 = y1.min(p[1]);
        x2 = x2.max(p[0]);
        y2 = y2.max(p[1]);
    }
    let cx = (x1 + x2) / 2.0;
    let cy = (y1 + y2) / 2.0;
    let half = ((x2 - x1).max(y2 - y1) * 1.6).max(8.0) / 2.0;
    let mut out_data = vec![0u8; out * out * 3];
    for v in 0..out {
        for u in 0..out {
            let x = cx - half + (u as f32 / out as f32) * 2.0 * half;
            let y = cy - half + (v as f32 / out as f32) * 2.0 * half;
            let px = sample_bilinear(img, x, y);
            let o = (v * out + u) * 3;
            out_data[o..o + 3].copy_from_slice(&px);
        }
    }
    out_data
}

#[inline]
pub fn sample_bilinear(img: &RgbImage, x: f32, y: f32) -> [u8; 3] {
    let x = x.clamp(0.0, (img.w - 1) as f32);
    let y = y.clamp(0.0, (img.h - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(img.w - 1);
    let y1 = (y0 + 1).min(img.h - 1);
    let wx = x - x0 as f32;
    let wy = y - y0 as f32;
    let p00 = img.pixel(x0, y0);
    let p10 = img.pixel(x1, y0);
    let p01 = img.pixel(x0, y1);
    let p11 = img.pixel(x1, y1);
    let mut o = [0u8; 3];
    for c in 0..3 {
        let a = p00[c] as f32 * (1.0 - wx) + p10[c] as f32 * wx;
        let b = p01[c] as f32 * (1.0 - wx) + p11[c] as f32 * wx;
        o[c] = (a * (1.0 - wy) + b * wy).clamp(0.0, 255.0) as u8;
    }
    o
}

/// Convert interleaved RGB8 into NCHW f32 tensor data with mean/std normalization.
pub fn to_nchw(
    rgb: &[u8],
    w: usize,
    h: usize,
    rgb_order: bool,
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<f32> {
    let mut out = vec![0f32; 3 * w * h];
    for i in 0..w * h {
        let r = rgb[i * 3] as f32;
        let g = rgb[i * 3 + 1] as f32;
        let b = rgb[i * 3 + 2] as f32;
        let (c0, c1, c2) = if rgb_order { (r, g, b) } else { (b, g, r) };
        out[i] = (c0 - mean[0]) / std[0];
        out[w * h + i] = (c1 - mean[1]) / std[1];
        out[2 * w * h + i] = (c2 - mean[2]) / std[2];
    }
    out
}
