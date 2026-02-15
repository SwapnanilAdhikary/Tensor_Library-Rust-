use wgpu::*;

pub struct GpuContext {
    pub device: Device,
    pub queue: Queue,
}

impl GpuContext {
    // create a new gpu context
    // this gpu context is used to create a new device and queue
    pub async fn new()-> Self {
        let instance = Instance::default();
        let adapter = instance.request_adapter(&RequestAdapterOptions::default()).await.unwrap();
        let (device,queue) = adapter.request_device(&DeviceDescriptor::default(),None).await.unwrap();
        Self { device, queue }

    }
    // create a new pipeline
    // this pipeline is used to perform matrix multiplication
    pub fn create_pipeline(&self) -> ComputePipeline {
        // create a new shader module
        // the shader module is used to perform matrix multiplication
        let shader = self.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("matmul"),
            source: ShaderSource::Wgsl(include_str!("../shader/matmul.wgsl").into()),
        });
        self.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("matmul_pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,

        })
    }
    // create a new buffer
    // this buffer is used to store the tensor data
    pub fn create_storage_buffer(&self, data: &[f32]) -> Buffer {
        use wgpu::util::DeviceExt;
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(data),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        })
    }
    // create a new output buffer
    pub fn create_output_buffer(&self, size: usize) -> Buffer {
        self.device.create_buffer(&BufferDescriptor {
            label: None,
            size: (size * std::mem::size_of::<f32>()) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    // matmul dispatch function
    pub fn matmul(&self, a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
        // 1. Create buffers
        let buf_a = self.create_storage_buffer(a);
        let buf_b = self.create_storage_buffer(b);
        let buf_result = self.create_output_buffer(m * n);
    
        // Dims uniform: [M, N, K] as u32
        let dims = [m as u32, n as u32, k as u32];
        let buf_dims = {
            use wgpu::util::DeviceExt;
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&dims),
                usage: BufferUsages::UNIFORM,
            })
        };
    
        // 2. Create pipeline + bind group
        let pipeline = self.create_pipeline();
        let bind_group_layout = pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &bind_group_layout,
            entries: &[
                BindGroupEntry { binding: 0, resource: buf_a.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: buf_b.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: buf_result.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: buf_dims.as_entire_binding() },
            ],
        });
    
        // 3. Dispatch
        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(
                (m as u32 + 15) / 16,
                (n as u32 + 15) / 16,
                1,
            );
        }
    
        // 4. Copy result to staging buffer for readback
        let staging = self.device.create_buffer(&BufferDescriptor {
            label: None,
            size: (m * n * std::mem::size_of::<f32>()) as u64,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&buf_result, 0, &staging, 0, staging.size());
        self.queue.submit(Some(encoder.finish()));
    
        // 5. Read back
        let slice = staging.slice(..);
        slice.map_async(MapMode::Read, |_| {});
        self.device.poll(Maintain::Wait);
    
        let data = slice.get_mapped_range();
        let result: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
    
        result
    }
}