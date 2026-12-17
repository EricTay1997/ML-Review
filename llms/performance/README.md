# Performance Engineering

| File | Contents |
|---|---|
| [basics.md](basics.md) | Single-device efficiency: bounds, memory reduction, batch size, speed checklist |
| [parallelism.md](parallelism.md) | Training parallelism, TPU and GPU side by side: collectives and their costs, the α = C/W threshold table, DP/FSDP, TP, PP, CP, EP; LLaMA-3 70B case study on both fabrics; recipe |
| [inference.md](inference.md) | Prefill/decode arithmetic intensity, inference memory, sharding prefill vs generation (scaling book ch. 7); serving engines, vLLM internals, speculative decoding (n-gram / Medusa / EAGLE) |
| [gpus.md](gpus.md) | SM anatomy (Tensor/CUDA cores, SIMT vs SIMD, warp scheduling), memory hierarchy with H100/B200 numbers, GPU↔TPU glossary, NVLink/InfiniBand network topology, occupancy limits |
| [tpus.md](tpus.md) | TPU organization (TensorCore, MXU, VPU), ICI/DCN networking vs GPUs |
| [python_concurrency.md](python_concurrency.md) | OS basics, threading vs multiprocessing vs asyncio |
