# DeepSeek-V4.1-Flash-1214 on one DGX Spark

The engine and scripts to run [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), a 510 GB model, on a single NVIDIA DGX Spark or another GB10 machine with 128 GB of memory.

- 37.3 tok/s for a single request, up from 12.4 with DeepSeek's original 4-bit weights.
- 92.9% on GPQA Diamond with thinking on.
- An OpenAI-compatible API with thinking, tool calls and prompts of up to 120,000 tokens.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/one-box/stack-dark.png">
  <img src="assets/one-box/stack-light.png" width="680" alt="The engine in seven parts with the speed after each step: expert routing 8.4 to 9.5 tok/s, speculative decoding 12.4, 2-bit experts 30.3, SSD reads 34.9, overlap 37.3.">
</picture>

- [Optimizing DeepSeek-V4.1-Flash-1214 inference on a single GB10](https://runtimenotes.com/blog/optimizing-deepseek-v4-1-flash-1214-inference-on-a-single-gb10/) explains how the engine works.
- [Benchmarks and recipe](https://runtimenotes.com/blog/deepseek-v4-1-flash-1214-on-one-gb10-benchmarks-and-recipe/) has all measurements.

## Setup

You need:

- a GB10 machine with CUDA 13.0 and Python 3.12, nothing else on the GPU and no desktop session
- about 360 GB of free disk
- an SSD that reads at about 10 GB/s

```bash
git clone https://github.com/runtimenoteslabs/DeepSeek-V4.1-Flash-1214-1x-DGX-Spark
cd DeepSeek-V4.1-Flash-1214-1x-DGX-Spark/one-box
./1-build.sh                  # 17 minutes on my machine
./2-download.sh converted     # 354 GB, resumes and verifies every checksum
sudo ./ssd-latency.sh on      # 1 to 2% faster until reboot, "keep" is permanent, "unkeep" undoes it
./serve.sh start              # OpenAI-compatible API on http://127.0.0.1:8888/v1
./test.sh ask                 # checks that it works
./test.sh mix_bench           # measures the speed
./serve.sh stop
```

The API has no password and listens on localhost only.

`converted` gets the 2-bit files from [Hugging Face](https://huggingface.co/runtimenoteslabs/DeepSeek-V4.1-Flash-1214-2bit-1x-DGX-Spark) (151 GB) and the lookup tables from DeepSeek's checkpoint (203 GB). To convert the weights yourself, run these instead. They need about 820 GB of free disk, of which the 2-bit download (154 GB) can be deleted afterwards:

```bash
./2-download.sh               # 664 GB
./3-convert.sh                # 5 minutes, writes 151 GB
```

## Speed

Measured on one MSI EdgeXpert (GB10, 128 GB, PCIe 5 SSD) with 2-bit experts.

| One request | tok/s |
|---|---:|
| Editing a source file | 60 |
| Coding prompt with 4,000 tokens of context | 56 |
| JSON and tables | 46 |
| Prose | 26 |
| 12 varied prompts | 37.3 |

Four requests at once reach 66 tok/s in total. A 120,000-token prompt is read at 1,658 tok/s.

## Accuracy

The same tasks with the 2-bit experts and with DeepSeek's 4-bit experts, with thinking off:

| Test | 2 bits | 4 bits |
|---|---:|---:|
| GSM8K, 200 math problems | 97.0% | 96.0% |
| HumanEval, 164 coding problems | 97.0% | 96.3% |
| MBPP, 100 coding problems | 87.0% | 87.0% |
| BFCL, 150 tool calls | 90.7% | 89.3% |
| TriviaQA, 600 plain facts | 87.2% | 88.2% |
| MMLU-Pro, first 300 | 66.0% | 69.3% |
| MMLU-Pro, 1,000 others | 67.6% | 70.8% |
| MMMLU in German, 600 | 74.8% | 78.5% |

With DeepSeek's 4-bit weights, the engine matches DeepSeek's reference code to within rounding (KL 0.0132 over 21,057 tokens, against 0.0125 for the reference code compared with itself in another order of addition). The tool for that check is in `one-box/refcheck/`.

## Settings

Change them in `one-box/settings.env` or in front of the command, for example `USERS=4 ./serve.sh start`:

| Setting | Default | What it does |
|---|---|---|
| `CONTEXT` | 32768 | Maximum context in tokens; 139264 takes less than half a GiB |
| `USERS` | 1 | Concurrent requests, up to 4; more than one reserves 5 GiB more memory |
| `DS41_PCACHE` | 0 | 1 stores processed prompts on the SSD for reuse |
| `DS41_BOS_GUARD` | 1 | Fixes garbled answers to very short prompts like "Hi" |
| `GUARD_MIB` | 6144 | Stops the engine when free memory drops below this |
| `MODELS` | `one-box/models` | Where the weights go |

## Commits

The first commit is fly9i's engine. Every commit after it describes one change and the setting that controls it.

## References

- [spark-engine](https://github.com/fly9i/spark-engine) by fly9i, the engine this repository is based on: scheduler, GPU kernels, draft model code and expert cache. Its README is [README.spark-engine.md](README.spark-engine.md).
- [DeepSeek](https://huggingface.co/deepseek-ai), the model, its prompt encoder and the reference code in `one-box/refcheck/official/`
- [2-bit weights](https://huggingface.co/BobClawblaw/DeepSeek-V4.1-Flash-1214-EXL3-2.0bpw-dense6bpw-mcg) by BobClawblaw
- [EXL3](https://github.com/turboderp-org/exllamav3) by turboderp, the format of the weights
- [SGLang pull request](https://github.com/sgl-project/sglang/pull/58929) by yudian0504, the fix for very short prompts

MIT license, like spark-engine. See [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md).
