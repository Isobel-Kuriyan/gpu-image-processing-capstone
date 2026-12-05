# Suggested demonstration (6–8 minutes)

1. 0:00–0:50 — Introduce the goal: compare CPU and GPU execution of image-processing filters over hundreds of images.
2. 0:50–1:40 — Explain the generated dataset, the four filters, and why images can be processed independently.
3. 1:40–3:00 — Walk through the code: NCHW tensors, fixed convolution kernels, CUDA device placement, batching, synchronization, CPU baseline and verification.
4. 3:00–4:15 — Demonstrate running the command in a CUDA-enabled Colab session and show the actual hardware and logs. Use a smaller count for a live demo if necessary; show saved results of the full run too.
5. 4:15–5:45 — Open comparison.png, benchmark.csv, speedup.png and per_image_validation.csv. Report your measured best batch size, compute-only speedup, end-to-end speedup, and numerical error. Explain why the results differ and whether GPU overhead dominates small batches.
6. 5:45–6:45 — Discuss the challenges you actually encountered, limitations and next steps (pinned memory, streams, fusion, real images). Show the GitHub repository, README and execution evidence.

Do not claim a speedup, time spent or challenge that you have not actually measured or experienced. Record your own demonstration and upload it as an accessible video link.
