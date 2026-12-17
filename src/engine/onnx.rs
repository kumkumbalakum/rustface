use anyhow::{anyhow, Context, Result};
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use parking_lot::Mutex;
use std::path::Path;

pub struct OutputTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Thin wrapper around an ONNX Runtime session. ONNX Runtime sessions are not
/// safe for concurrent `run` calls, so each model owns a mutex.
pub struct Model {
    session: Mutex<Session>,
    input_name: String,
    pub inputs: Vec<(String, Vec<i64>)>,
}

impl Model {
    pub fn load(env: &ort::environment::Environment, path: &Path, threads: usize) -> Result<Self> {
        if !path.exists() {
            return Err(anyhow!("model not found: {}", path.display()));
        }
        let mut b = Session::builder(env)
            .map_err(|e| anyhow!("create onnx session builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("set optimization level: {e}"))?;
        if threads > 0 {
            b = b
                .with_intra_threads(threads)
                .map_err(|e| anyhow!("set intra threads: {e}"))?;
        }
        let session = b
            .commit_from_file(path)
            .with_context(|| format!("load onnx model {}", path.display()))?;
        let input_name = session
            .inputs()
            .first()
            .map(|o| o.name().to_string())
            .ok_or_else(|| anyhow!("model has no inputs: {}", path.display()))?;
        let inputs: Vec<(String, Vec<i64>)> = session
            .inputs()
            .iter()
            .map(|o| {
                let shape = match o.dtype() {
                    ort::value::ValueType::Tensor { shape, .. } => shape.to_vec(),
                    _ => vec![],
                };
                (o.name().to_string(), shape)
            })
            .collect();
        Ok(Model {
            session: Mutex::new(session),
            input_name,
            inputs,
        })
    }

    /// Fixed spatial input size `(h, w)` if the graph declares a static one.
    pub fn fixed_hw(&self) -> Option<(usize, usize)> {
        let shape = self.inputs.first()?.1.clone();
        if shape.len() == 4 && shape[2] > 0 && shape[3] > 0 {
            Some((shape[2] as usize, shape[3] as usize))
        } else {
            None
        }
    }

    pub fn run(&self, shape: [usize; 4], data: Vec<f32>) -> Result<Vec<OutputTensor>> {
        let expect = shape.iter().product::<usize>();
        if data.len() != expect {
            return Err(anyhow!(
                "input tensor mismatch: got {} floats, shape {:?} expects {}",
                data.len(),
                shape,
                expect
            ));
        }
        let tensor = Tensor::from_array((shape, data))
            .map_err(|e| anyhow!("create ort tensor: {e}"))?;
        let mut session = self.session.lock();
        let outputs = session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(|e| anyhow!("onnx inference failed: {e}"))?;
        let mut res = Vec::with_capacity(outputs.len());
        for (name, value) in outputs.iter() {
            let name = name.to_string();
            match value.try_extract_tensor::<f32>() {
                Ok((shape, data)) => {
                    let shape: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
                    res.push(OutputTensor { name, shape, data: data.to_vec() });
                }
                Err(_) => {
                    // some graphs emit int64 outputs; widen them to f32
                    let (shape, data) = value
                        .try_extract_tensor::<i64>()
                        .map_err(|e| anyhow!("extract onnx output tensor: {e}"))?;
                    let shape: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
                    res.push(OutputTensor {
                        name,
                        shape,
                        data: data.iter().map(|v| *v as f32).collect(),
                    });
                }
            }
        }
        Ok(res)
    }
}
