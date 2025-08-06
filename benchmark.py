import torch
import torch.nn.functional as F
import fused_linear_relu

# -------------------------
# PyTorch baseline
# -------------------------
class PyTorchLinearReLU(torch.nn.Module):
    def __init__(self, dims):
        super().__init__()
        assert len(dims) == 4, "dims length must be 4 for 3 layers"
        self.layers = torch.nn.ModuleList()
        for i in range(len(dims) - 1):
            self.layers.append(torch.nn.Linear(dims[i], dims[i + 1], bias=False))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
            x = F.relu(x)
        return x

# -------------------------
# Fused CUDA kernel
# -------------------------
class FusedLinearReLUThreeLayer(torch.nn.Module):
    def __init__(self, dims):
        super().__init__()
        assert len(dims) == 4, "dims length must be 4 for 3 layers"
        self.weight1 = torch.nn.Parameter(torch.randn(dims[0], dims[1]))
        self.weight2 = torch.nn.Parameter(torch.randn(dims[1], dims[2]))
        self.weight3 = torch.nn.Parameter(torch.randn(dims[2], dims[3]))

    def forward(self, x):
        out = torch.empty(x.size(0), self.weight3.size(1), device=x.device)
        fused_linear_relu.forward_three_layers(x, self.weight1, self.weight2, self.weight3, out)
        return out

# -------------------------
# Benchmark Utility
# -------------------------
def benchmark(model, x, device, label, num_iters=100):
    model = model.to(device)
    x = x.to(device)
    model.eval()

    # warmup
    with torch.no_grad():
        for _ in range(10):
            model(x)

    if device.type == 'cuda':
        torch.cuda.synchronize()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        with torch.no_grad():
            for _ in range(num_iters):
                model(x)
        end_event.record()
        torch.cuda.synchronize()
        elapsed_time = start_event.elapsed_time(end_event)  # ms
    else:
        import time
        start = time.time()
        with torch.no_grad():
            for _ in range(num_iters):
                model(x)
        end = time.time()
        elapsed_time = (end - start) * 1000  # ms

    avg_latency = elapsed_time / num_iters
    throughput = (x.size(0) * num_iters) / (elapsed_time / 1000)

    print(f"{label}:")
    print(f"  Total Time     : {elapsed_time:.2f} ms")
    print(f"  Throughput     : {throughput:.2f} samples/sec")

# -------------------------
# Main
# -------------------------
if __name__ == "__main__":
    torch.manual_seed(42)

    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.deterministic = True

    dims = [2048, 4096, 4096, 2048]  # dimension
    batch_size = 2048               
    num_iters = 100               # run 100 time

    # CPU test
    device_cpu = torch.device("cpu")
    x_cpu = torch.randn(batch_size, dims[0], device=device_cpu)
    model_cpu = PyTorchLinearReLU(dims).to(device_cpu)

    # GPU test
    if torch.cuda.is_available():
        device_cuda = torch.device("cuda")
        x_gpu = torch.randn(batch_size, dims[0], device=device_cuda)

        model_pytorch_gpu = PyTorchLinearReLU(dims).to(device_cuda)
        model_fused_three = FusedLinearReLUThreeLayer(dims).to(device_cuda)

        with torch.no_grad():
            model_fused_three.weight1.copy_(model_pytorch_gpu.layers[0].weight.t())
            model_fused_three.weight2.copy_(model_pytorch_gpu.layers[1].weight.t())
            model_fused_three.weight3.copy_(model_pytorch_gpu.layers[2].weight.t())

        benchmark(model_cpu, x_cpu, device_cpu, "⚪ PyTorch (CPU)", num_iters)
        benchmark(model_fused_three, x_gpu, device_cuda, "🟢 Custom CUDA 3-Layer (Fused)", num_iters)
        
