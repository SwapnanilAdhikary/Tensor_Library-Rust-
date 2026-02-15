mod gpu;
mod tensor;
mod autograd;

use gpu::GpuContext;
use tensor::Tensor;
use autograd::Tape;

fn main() { pollster::block_on(run()); }

async fn run() {
    let gpu = GpuContext::new().await;
    let mut tape = Tape::new();

    let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
    let b = Tensor::new(vec![5.0, 6.0, 7.0, 8.0], vec![2, 2]);

    let c = a.matmul_tracked(&b, &gpu, &mut tape);
    println!("C = {:?}", c.data); // [19, 22, 43, 50]

    tape.backward(2, &gpu); // 2 = output tensor id
    println!("grad_A = {:?}", tape.grads[0]); // [11, 15, 11, 15]
    println!("grad_B = {:?}", tape.grads[1]); // [4, 4, 6, 6]
}