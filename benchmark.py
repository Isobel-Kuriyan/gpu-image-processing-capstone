"""Benchmark batched image filters on CPU and CUDA using PyTorch."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def make_images(count, size, seed):
    """Generate reproducible RGB images containing edges, circles and noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:size, :size].astype(np.float32) / size
    images = np.empty((count, 3, size, size), dtype=np.float32)
    for i in range(count):
        cx, cy = rng.uniform(.2, .8, 2)
        r = rng.uniform(.08, .25)
        circle = ((x-cx)**2 + (y-cy)**2 < r*r).astype(np.float32)
        stripes = .5 + .5*np.sin((x+y)*rng.uniform(12, 45))
        square = ((abs(x-cx) < r/2) & (abs(y-cy) < r/2)).astype(np.float32)
        images[i] = np.stack((.65*circle+.35*x, .7*stripes+.3*y, .75*square+.25*y))
        images[i] += rng.normal(0, .025, images[i].shape).astype(np.float32)
    return torch.from_numpy(np.clip(images, 0, 1))


class Filters:
    """Fixed convolution kernels; no model training is needed."""
    def __init__(self, device):
        self.rgb = torch.tensor([.299, .587, .114], device=device).view(1, 3, 1, 1)
        grid = torch.arange(-2, 3, dtype=torch.float32, device=device)
        g = torch.exp(-grid.square()/2)
        g /= g.sum()
        self.gaussian = (g[:, None]*g[None, :]).view(1, 1, 5, 5)
        self.sobel = torch.tensor([[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                                   [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]],
                                  dtype=torch.float32, device=device).view(2, 1, 3, 3)

    def __call__(self, images):
        gray = (images*self.rgb).sum(dim=1, keepdim=True)
        blur = F.conv2d(gray, self.gaussian, padding=2)
        grad = F.conv2d(blur, self.sobel, padding=1)
        edges = grad.square().sum(dim=1, keepdim=True).sqrt().div(4).clamp(0, 1)
        sharp = (gray + .8*(gray-blur)).clamp(0, 1)
        return torch.cat((gray, blur, edges, sharp), dim=1)


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def benchmark(images, batch, device, repeats):
    """Time resident computation and end-to-end transfers separately."""
    filters = Filters(device)
    sample = images[:batch].to(device)
    filters(sample)
    synchronize(device)
    compute, end_to_end = [], []
    for _ in range(repeats):
        elapsed = 0.0
        for block in images.split(batch):
            resident = block.to(device)
            synchronize(device)
            start = time.perf_counter()
            result = filters(resident)
            synchronize(device)
            elapsed += time.perf_counter()-start
        compute.append(elapsed)
        synchronize(device)
        start = time.perf_counter()
        for block in images.split(batch):
            result = filters(block.to(device)).cpu()
        synchronize(device)
        end_to_end.append(time.perf_counter()-start)
    return float(np.median(compute)), float(np.median(end_to_end))


def save_examples(images, results, directory):
    """Save a labeled comparison grid and individual outputs for eight inputs."""
    from PIL import ImageDraw
    count = min(8, len(images))
    size = images.shape[-1]
    labels = ['Original', 'Grayscale', 'Gaussian', 'Sobel', 'Sharpened']
    canvas = Image.new('RGB', (5*size, count*size+24), 'white')
    draw = ImageDraw.Draw(canvas)
    for col, label in enumerate(labels):
        draw.text((col*size+4, 5), label, fill='black')
    samples = directory/'samples'
    samples.mkdir(exist_ok=True)
    for i in range(count):
        rgb = (images[i].permute(1, 2, 0).numpy()*255).round().astype(np.uint8)
        panels = [Image.fromarray(rgb)] + [Image.fromarray((a.numpy()*255).round().astype(np.uint8)).convert('RGB') for a in results[i]]
        for col, panel in enumerate(panels):
            canvas.paste(panel, (col*size, i*size+24))
            panel.save(samples/f'{i:03d}_{labels[col].lower()}.png')
    canvas.save(directory/'comparison.png')


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=500)
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--batches', type=int, nargs='+', default=[1, 8, 32, 64])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--output', type=Path, default=Path('artifacts'))
    parser.add_argument('--cpu-only', action='store_true', help='Smoke test only; not GPU execution evidence.')
    args = parser.parse_args()
    if min(args.count, args.size, args.repeats, args.cpu_threads, *args.batches) <= 0:
        parser.error('All sizes and counts must be positive.')
    if not args.cpu_only and not torch.cuda.is_available():
        parser.error('CUDA unavailable. Enable a GPU runtime; use --cpu-only only for smoke testing.')
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    images = make_images(args.count, args.size, args.seed)
    cpu = torch.device('cpu')
    device = cpu if args.cpu_only else torch.device('cuda')
    metadata = dict(count=args.count, size=args.size, repeats=args.repeats, seed=args.seed,
                    batches=args.batches, cpu_threads=args.cpu_threads, torch_version=torch.__version__,
                    cuda_version=torch.version.cuda, device=str(device),
                    gpu=None if args.cpu_only else torch.cuda.get_device_name(0))
    print(json.dumps(metadata, indent=2), flush=True)
    rows = []
    for batch in args.batches:
        cpu_compute, cpu_e2e = benchmark(images, batch, cpu, args.repeats)
        row = dict(batch=batch, images=args.count, cpu_compute_s=cpu_compute, cpu_e2e_s=cpu_e2e,
                   gpu_compute_s='', gpu_e2e_s='', compute_speedup='', e2e_speedup='')
        if not args.cpu_only:
            gpu_compute, gpu_e2e = benchmark(images, batch, device, args.repeats)
            row.update(gpu_compute_s=gpu_compute, gpu_e2e_s=gpu_e2e,
                       compute_speedup=cpu_compute/max(gpu_compute, 1e-12),
                       e2e_speedup=cpu_e2e/max(gpu_e2e, 1e-12))
        rows.append(row)
        print(row, flush=True)
    with (args.output/'benchmark.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    cpu_filters, gpu_filters = Filters(cpu), Filters(device)
    max_error = 0.0
    checks = []
    first = None
    processed = 0
    for block in images.split(min(max(args.batches), 64)):
        actual = gpu_filters(block.to(device)).cpu()
        expected = cpu_filters(block)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-4)
        errors = (actual-expected).abs().flatten(1).amax(1)
        for error in errors.tolist():
            checks.append((processed, error))
            processed += 1
            max_error = max(max_error, error)
        if first is None:
            first = actual[:8].clone()
    # Generate samples even when the largest requested batch is smaller than eight.
    first = gpu_filters(images[:8].to(device)).cpu()
    save_examples(images, first, args.output)
    with (args.output/'per_image_validation.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image_id', 'max_abs_error_vs_cpu'])
        writer.writerows(checks)
    metadata.update(processed=processed, max_abs_error=max_error, correctness='PASS')
    (args.output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    if not args.cpu_only:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(args.batches, [r['compute_speedup'] for r in rows], 'o-', label='Compute only')
        ax.plot(args.batches, [r['e2e_speedup'] for r in rows], 's-', label='Transfers included')
        ax.axhline(1, linestyle='--', color='gray', label='CPU parity')
        ax.set(xlabel='Batch size', ylabel='CPU / GPU time', title='GPU speedup by batch size')
        ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
        fig.savefig(args.output/'speedup.png', dpi=150); plt.close(fig)
    print(f'PASS: {processed} images checked; maximum absolute error {max_error:.8g}', flush=True)


if __name__ == '__main__':
    main()
