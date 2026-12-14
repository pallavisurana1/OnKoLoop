# UChicago RCC / Randi / CRI environment worksheet

The user's [CAFCW experiment scripts](https://github.com/pallavisurana1/OnKoLoop/tree/paper-hypothesis-pipeline/experiments/cafcw2026)
identify a Slurm workflow submitted from an RCC login node. The examples use
`tier1q` for hosted API inference and `gpuq` with one GPU for local Ollama checks. These are observed
experiment settings, not a guarantee of current access or suitable allocations.
The source repository's `experiments/cri/README.md` provides full workflow commands
and a conservative GPU-partition selector.
Confirm each value before use with RCC/CRI staff or current approved documentation:

- official Randi/CRI system name and login host:
- Slurm version and account/project:
- whether `tier1q` and `gpuq` are available to this project:
- required module initialization and supported Python:
- approved shared filesystem for environment, input, and output:
- whether compute nodes can reach `integrate.api.nvidia.com:443`:
- approved method for passing `NVIDIA_NIM_API_KEY`:
- maximum runtime, CPU/memory, and any data-handling restrictions:

Use `onkoloop_uchicago_rcc_api.slurm` for a hosted NIM/OpenRouter route if the
CPU queue is approved; it does not request a GPU. Use
`onkoloop_uchicago_rcc_gpu.slurm` only when running a local Ollama model and
after confirming GPU queue access. NIM's hosted API sends prompts to NVIDIA and
requires an approved network path and API credential. A self-hosted NIM
deployment is a different service and needs GPU resources.
