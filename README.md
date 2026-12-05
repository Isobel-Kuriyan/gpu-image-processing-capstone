# GPU-Accelerated Batch Image Processing and Performance Analysis

This capstone explores how CUDA-backed PyTorch accelerates four common image-processing operations: grayscale conversion, Gaussian smoothing, Sobel edge detection and unsharp masking. The workload uses reproducible synthetic RGB images with geometric shapes, gradients and noise. No external dataset or license is required.

## Requirements and setup

Python 3, PyTorch with CUDA support, an NVIDIA GPU and compatible driver, NumPy, Pillow and Matplotlib. Google Colab with a GPU runtime is a convenient environment: select Runtime > Change runtime type > GPU, upload and extract this project, then run the commands below in the project directory. Colab commonly already has CUDA-enabled PyTorch. For local installations, follow the PyTorch installation selector at https://pytorch.org/get-started/locally/ for a CUDA-compatible build.

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
bash run.sh --count 500 --size 256 --batches 1 8 32 64 --repeats 3
```

`make run ARGS="--count 100 --size 128"` is also supported. `make smoke` runs a small CPU-only functionality check, not evidence of GPU execution. `python benchmark.py --help` lists every argument.

## Method

The data are stored as NCHW float32 tensors. RGB is reduced by luminance weights (0.299, 0.587, 0.114). A normalized 5x5 Gaussian kernel smooths the grayscale image. Two 3x3 Sobel kernels applied to the blurred image estimate gradients, and their magnitude is scaled and clipped. Unsharp masking adds 0.8 times the gray-minus-blur residual to the grayscale image. Zero padding is used consistently on both devices. Each image is independent and images are processed in batches using CUDA tensor operations and convolution kernels when placed on `cuda`. No custom CUDA kernels are claimed.

## Benchmark and validation

Both devices process the same seeded inputs. The CPU thread count is configurable (default 4). Each configuration is warmed up; the median of repeated timings is reported. Compute-only timing excludes data transfers but includes Python dispatch and synchronization. End-to-end timing includes host-to-device and device-to-host transfers and excludes generation, file I/O and warmup. CUDA synchronization prevents asynchronous operations from appearing artificially fast. TF32 is disabled for closer numerical comparisons. Every image is checked against the CPU implementation with numerical tolerances. Speedup is CPU time divided by GPU time; a value below one means the CPU is faster. Timings depend on hardware, input size, batch size and transfer overhead. The same workload is used on both devices, but this is not a comparison to every possible optimized CPU implementation.

## Execution artifacts

After an actual GPU run, commit the following generated files to the public repository:

- `artifacts/run.log`: hardware, configuration and benchmark results.
- `artifacts/metadata.json`: GPU identity and correctness summary.
- `artifacts/benchmark.csv`: median compute and end-to-end timings and speedups.
- `artifacts/per_image_validation.csv`: per-image CPU/GPU error for all inputs.
- `artifacts/comparison.png` and `artifacts/samples/`: representative visual outputs.
- `artifacts/speedup.png`: measured batch-size performance plot.

The program processes all inputs in each benchmark iteration; only representative images are saved to avoid repository bloat. No measured CUDA performance is supplied with the starter code. Run on real hardware before reporting results.

## Future work

Investigate overlapping transfers with CUDA streams, pinned memory, fused custom kernels and larger real-world image collections. Compare memory use and throughput at larger image resolutions.
