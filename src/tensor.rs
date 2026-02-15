use std::sync::Arc;
use wgpu::Buffer;
use crate::gpu::GpuContext;
pub struct Tensor {
    pub data: Vec<f32>, // data lives on the cpu
    pub shape: Vec<usize>, // shape of the tensor
    pub grad: Option<Vec<f32>>, // gradient of the tensor
    pub requires_grad: bool, // whether the tensor requires gradient
    pub buffer: Option<Arc<Buffer>>, // buffer of the tensor
}
impl Tensor {
    // create a new tensor
    pub fn new(data: Vec<f32>, shape: Vec<usize>) -> Self {
        assert_eq!(data.len(), shape.iter().product::<usize>());
        Self { data, shape, grad: None, requires_grad: false, buffer: None }
    }
    // create a new tensor with all zeros
    pub fn zeros(shape:Vec<usize>) -> Self {
        let size = shape.iter().product();
        Self::new(vec![0.0; size], shape)
    }
    // create a new tensor with all ones
    pub fn ones(shape:Vec<usize>) -> Self {
        let size = shape.iter().product();
        Self::new(vec![1.0; size], shape)
    }
    // create a new tensor with random values
    pub fn random(shape:Vec<usize>) -> Self {
        let size = shape.iter().product();
        Self::new(vec![rand::random::<f32>(); size], shape)
    }
    // wrap the matmul function to the gpu
    pub fn matmul_tracked(&self, other: &Tensor, gpu: &GpuContext, tape: &mut crate::autograd::Tape) -> Tensor {
        assert_eq!(self.shape.len(), 2);
        assert_eq!(other.shape.len(), 2);
        assert_eq!(self.shape[1], other.shape[0]);
    
        let m = self.shape[0];
        let k = self.shape[1];
        let n = other.shape[1];
    
        let a_id = tape.register(&self.data, &self.shape);
        let b_id = tape.register(&other.data, &other.shape);
    
        let data = gpu.matmul(&self.data, &other.data, m, n, k);
        let out_id = tape.register(&data, &[m, n]);
    
        tape.entries.push(crate::autograd::TapeEntry {
            op: crate::autograd::Op::MatMul { a_id, b_id, m, n, k },
            output_id: out_id,
        });
    
        Tensor::new(data, vec![m, n])
    }
}