use crate::gpu::GpuContext;

#[derive(Clone)]
pub enum Op {
    MatMul { a_id: usize, b_id: usize, m: usize, n: usize, k: usize },
}

pub struct TapeEntry {
    pub op: Op,
    pub output_id: usize,
}

pub struct Tape {
    pub grads: Vec<Vec<f32>>,   // grad for each tensor by id
    pub data: Vec<Vec<f32>>,    // data snapshot for each tensor by id
    pub shapes: Vec<Vec<usize>>,
    pub entries: Vec<TapeEntry>,
    next_id: usize,
}

impl Tape {
    pub fn new() -> Self {
        Self { grads: vec![], data: vec![], shapes: vec![], entries: vec![], next_id: 0 }
    }

    pub fn register(&mut self, data: &[f32], shape: &[usize]) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        self.data.push(data.to_vec());
        self.shapes.push(shape.to_vec());
        self.grads.push(vec![0.0; data.len()]);
        id
    }

    pub fn backward(&mut self, output_id: usize, gpu: &GpuContext) {
        // seed: dL/dOutput = 1.0
        let len = self.grads[output_id].len();
        self.grads[output_id] = vec![1.0; len];

        // walk tape in reverse
        for entry in self.entries.iter().rev() {
            match &entry.op {
                Op::MatMul { a_id, b_id, m, n, k } => {
                    let grad_out = self.grads[entry.output_id].clone();

                    // grad_A = grad_out @ B^T   (M×N) @ (N×K) = (M×K)
                    let b_t = transpose(&self.data[*b_id], *k, *n);
                    let grad_a = gpu.matmul(&grad_out, &b_t, *m, *k, *n);

                    // grad_B = A^T @ grad_out   (K×M) @ (M×N) = (K×N)
                    let a_t = transpose(&self.data[*a_id], *m, *k);
                    let grad_b = gpu.matmul(&a_t, &grad_out, *k, *n, *m);

                    // accumulate
                    for (g, v) in self.grads[*a_id].iter_mut().zip(grad_a.iter()) {
                        *g += v;
                    }
                    for (g, v) in self.grads[*b_id].iter_mut().zip(grad_b.iter()) {
                        *g += v;
                    }
                }
            }
        }
    }
}

fn transpose(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; data.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    out
}