# DeepSeek-V4.1-Flash-1214 on one DGX Spark

This runs [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), a 510 GB model, on a single NVIDIA DGX Spark or another GB10 machine with 128 GB of memory. It serves an OpenAI-compatible API with thinking mode, tool calls and prompts of up to 120,000 tokens.

It is a fork of [fly9i/spark-engine](https://github.com/fly9i/spark-engine), which runs the model on two or three machines. The fork adds a one-machine mode, 2-bit experts and faster SSD streaming in 12 commits on top of `4f420296`. The original README is [README.spark-engine.md](README.spark-engine.md).

## Results

Measured on one MSI EdgeXpert (GB10, 128 GB, PCIe 5 SSD) on 17 December 2026, with 2-bit experts.

| Test | Result |
|---|---|
| One request, 12 varied prompts | 36.9 tok/s |
| One request, coding prompts with 4,000 tokens of context | 56 tok/s |
| Four requests at once, total | 66 tok/s |
| Reading a 120,000-token prompt | 1,658 tok/s |

| Quality, same tasks and settings | 2-bit experts | DeepSeek's 4-bit experts |
|---|---|---|
| GSM8K (200) | 97.0% | 96.0% |
| HumanEval (164) | 97.0% | 96.3% |
| BFCL, single-turn tool calls (150) | 90.7% | 89.3% |
| MMLU-Pro, letter only (300) | 66.0% | 69.3% |

With DeepSeek's own 4-bit weights the engine matches DeepSeek's reference code to within rounding: KL 0.0132 over 21,057 tokens, against 0.0125 for the reference code compared with itself after changing its summation order. The tool for that check is in `one-box/refcheck/`.

## What you need

- One GB10 machine with CUDA 13.0, Python 3.12 and nothing else using the GPU.
- No desktop session running. The results here were measured without one, because a desktop takes memory away from the experts.
- About 820 GB of free disk during the setup. The 2-bit download (154 GB) can go afterwards.
- An SSD that reads at about 10 GB/s. A slower one lowers the speed.

## Run it

```bash
git clone https://github.com/runtimenoteslabs/DeepSeek-V4.1-Flash-1214-1x-DGX-Spark
cd DeepSeek-V4.1-Flash-1214-1x-DGX-Spark/one-box
./1-build.sh       # 17 minutes on our machine
./2-download.sh    # 664 GB, continues after an interruption, verifies every checksum
./3-convert.sh     # 5 minutes, writes 151 GB
./serve.sh start   # http://127.0.0.1:8888/v1
```

Check that it works with `./test.sh ask` and measure it with `./test.sh mix_bench`. Stop it with `./serve.sh stop`.

The API has no password, so it only listens on this machine.

## Settings

`one-box/settings.env` holds every setting. Change them there or in the shell:

| Setting | Default | What it does |
|---|---|---|
| `CONTEXT` | 32768 | Longest conversation in tokens; 139264 costs less than half a GiB |
| `USERS` | 1 | Requests at once, up to 4; more than one keeps 5 GiB more memory free |
| `DS41_PCACHE` | 0 | 1 keeps prompts that were read on the SSD; a repeated 24,000-token document starts in 1 to 2 seconds instead of 20 |
| `GUARD_MIB` | 6144 | The engine is stopped when less memory than this is free |
| `MODELS` | `one-box/models` | Where the weights go |

## How it works

About 71% of the model's 15,360 experts stay in memory at 2 bits each. The engine predicts which experts the next layer will need, reads the missing ones from the SSD and computes the others in the meantime. The rest of the model keeps DeepSeek's 8-bit weights. The text doesn't depend on what happens to be in memory, so the same request at temperature 0 gives the same answer.

Every commit after `4f420296` describes one change and the setting that controls it.

## Credits

- [fly9i](https://github.com/fly9i/spark-engine) wrote the engine: scheduler, GPU kernels, draft model code and the expert cache.
- [DeepSeek](https://huggingface.co/deepseek-ai) made the model, its prompt encoder and the reference code in `one-box/refcheck/official/` (MIT).
- [BobClawblaw](https://huggingface.co/BobClawblaw/DeepSeek-V4.1-Flash-1214-EXL3-2.0bpw-dense6bpw-mcg) made the 2-bit weights.
- [turboderp](https://github.com/turboderp-org/exllamav3) created the EXL3 format.

MIT license, like spark-engine. See [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md).
