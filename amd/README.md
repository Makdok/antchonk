# Mistral 5 Nano 95B-A7B on an RX 7900 XTX

How to build, start, stop and measure it, under Windows or Linux. The card holds about half of the model, the RAM the rest.

## You need

- **An RX 7900 XTX 24 GB.** The kernels are written for RDNA3 (`gfx11`) and sized for a card of 22 GB or more.
- **48 GB of RAM or more.** All the speeds here are with 64 GB. With less, part of the experts stays on the SSD and the model writes slower.
- **Windows 11**, or **Linux** with ROCm 7.2 or newer.
- 42 GB of free disk space, on an SSD.
- Two files, next to each other:
  - the model, 40 GB: [`NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf`](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) of ISTA-DASLab. The smaller files of that page work too: they are faster, and further from the original model;
  - the drafter, 1.1 GB: [`NemoChonk-Nano-95B-A7B-DMTP5.strata`](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) of Strata. It guesses the next words, the model checks them. Without it the model writes half as fast.

## 1. Build

It downloads nothing and installs nothing. A few minutes.

**Windows.** Install [AMD's HIP SDK 7.2](https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html), Visual Studio 2022 or its Build Tools with "Desktop development with C++", and Python 3.10 or newer. Then, in PowerShell:

```powershell
git clone --depth 1 -b main https://github.com/Makdok/antchonk
cd antchonk
powershell -ExecutionPolicy Bypass -File amd\build.ps1
python -m pip install -r terminal\requirements.txt
```

**Linux.** Install [ROCm](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/) 7.2 or newer, cmake 3.24 or newer, ninja and Python 3.10 or newer. Of ROCm, `hip-dev`, `hipblas-dev`, `rocm-llvm` and `rocm-device-libs` are enough. Then:

```sh
git clone --depth 1 -b main https://github.com/Makdok/antchonk
cd antchonk
amd/build.sh
python3 -m venv amd/.venv
amd/.venv/bin/pip install -r terminal/requirements.txt
```

## 2. Check the card

Every kernel is run on your card and compared with a reference. No model needed, less than a minute:

```powershell
build-amd\strata-nemochonk.exe hiptest --exact
```

```sh
amd/test.sh
```

It must end with `ALL GOOD`. If it says `ERROR`, stop there: the report names the kernel, and that alone is worth [sending back](../../../issues/new/choose).

With the model, `amd/test.sh /path/to/model.gguf` also measures the speeds and compares the texts, about 10 minutes more, and ends with a short report to paste. Stop the server first: the test needs the whole card. Under Windows, run it from Git Bash.

## 3. Use it

Close the games and the other models first. Under Windows:

```powershell
python amd\serve.py C:\path\to\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf
```

Under Linux:

```sh
amd/.venv/bin/python amd/serve.py /path/to/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf
```

It is ready in about a minute. **Ctrl+C in the same window stops it** and gives the memory back.

| | |
|---|---|
| Chat page | <http://127.0.0.1:8093> |
| OpenAI API | `http://127.0.0.1:8093/v1`, model `nemochonk-nano-95b-a7b`, any key |
| Anthropic API | `http://127.0.0.1:8093` |

Only this computer can reach it. One request at a time: the others wait.

| Option | |
|---|---|
| `--effort low`, `high` or `max` | how long the model thinks; its own default is `high` |
| `--ctx 131072` | another context. The default, 524288, is the largest: its memory is taken from the experts as the conversation grows, so a large context costs nothing to a short conversation |
| `--vram-gib N` | memory of the card for the engine. Without it: what the other programs leave, 2 GiB less than the card has at most |
| `--ram-gib N` | RAM for the experts. 33.5 holds all of them |
| `--port 8100` | another port |
| `--set NCX_NAME=VALUE` | a switch of the engine, step 4 |

**With a launcher of your own**, the program takes the same options as Strata's `strata-nemochonk` and keeps its name. Two things to know:

- Under Windows, always give `--vram-gib` (2 GiB less than the card has) and set `NCX_PAGEABLE_RAM_GIB=0`. Without the first, the engine fills the card to the brim and Windows moves part of it to the RAM: it reads 8 times slower. Without the second, it takes all the RAM.
- Do not set `NCX_CPU_EXPERTS`, and do not pass `--cpu-experts`: a launcher that does brings back the older, slower way to write.

## 4. Turn parts off

The engine chooses its settings by itself. `NCX_R3=0` brings all of Strata's kernels back. One by one, with `--set` or as environment variables:

| Variable | Part |
|---|---|
| `NCX_R3_AHEAD=0` | writing: all the kernels of a step launched ahead, on three queues |
| `NCX_R3_DRAFT=0` | writing: the drafter entirely on the card |
| `NCX_R3_DECODE=0` | writing: everything at once |
| `NCX_READ_CPU=0` | reading: the processor computes part of the experts the card lacks, for prompts of 65 to 4,096 tokens |
| `NCX_R3_IQ=0` | reading: experts in large batches, in BF16 |
| `NCX_R3_DSA=0`, `NCX_R3_TOPK=0`, `NCX_R3_MQA=0` | reading: sparse attention |
| `NCX_ELASTIC_KV=0` | the memory of the context lent to the experts while it is empty |
| `NCX_PRIORITY=0` | Windows: a priority just above the other programs |

The full list is at the top of [`ncx_r3.hpp`](../engine/src/nemochonk/ncx_amd/ncx_r3.hpp).

**Same question, same answer?** At temperature 0, the wording can differ from one run to the next after a prompt of 65 to 4,096 tokens: the processor and the card do not round the same way, and which experts are on the card depends on what was asked before. `--set NCX_READ_CPU=0` gives the same text every time, with a longer wait before the first word. The drafter never changes the text.

## What changed

This engine is in `engine/src/nemochonk/ncx_amd`, a copy of Strata's `ncx` with these changes. The `ncx` folder next to it is the one for NVIDIA cards.

Writing:

- **The card no longer waits for the processor** (`ncx_r3_ahead`, `ncx_r3_gate`, `ncx_r3_wait`, `ncx_r3_flow`). The model has 28 layers of experts, and at each one the card used to stop, tell the processor which experts it wanted, and wait. Now all the kernels of a step are launched ahead on three queues: the model, its experts, and the copies of the experts that are missing. Kernels wait for each other on the card, and the processor only fills in the addresses of what is missing.
- **The drafter runs entirely on the card** (`ncx_r3_draft`), and so does the draw of a word at a temperature (`ncx_r3_chance`). Up to 7 words are guessed, then checked together.
- **New kernels for 1 to 8 words at a time** (`ncx_r3_decode`, `ncx_r3_attn`, `ncx_r3_dsa_dec`), close to what the memory of the card can deliver.
- **The last matrix in two steps** (`ncx_r3_head`): a small version of it rules out nearly all of the 262,144 words, the full one is read only for those that can still win. The margin is statistical: 9 standard deviations, where the largest gap seen is 5.6.

Reading:

- **Experts in large batches, in BF16** (`ncx_r3_iq`): each expert meets all the words of the batch that ask for it at once. Closer to the exact result than the INT8 products it replaces.
- **Sparse attention** (`ncx_r3_dsa`, `ncx_r3_mqa`), **router** (`ncx_r3_gate.cuh`) and **GDP recurrence** (`ncx_gdp_rdna3_seq`) with the matrix instructions of RDNA3.
- **The processor lends a hand** (`ncx_r3_lend`): in a short prompt, most of the missing experts serve one or two words. It computes those where they are, in the RAM, while the link brings the others.

Memory:

- **512K of context without a fixed cost** (`ncx_overlay_hip`): the memory of the context lies over the experts, and takes their place only as the conversation grows.

**toreanjoel's part.** The reading part of version 0.3 was written without a card. [toreanjoel](https://github.com/toreanjoel) ran it on a real RX 7900 XTX, then wrote the first kernels that made it write faster ([#2](https://github.com/Makdok/antchonk/pull/2)): the six input projections of a GDP layer in one launch, weight rows read ahead, router results and expert table through host memory, merged launches, and drafts at a temperature. This version is built on that work, and uses it.

Measured by toreanjoel with the version before this one, on 25 December 2026, under Linux: RX 7900 XTX at 2,300 MHz and 294 W, ROCm 7.2.4, Ryzen 9 7945HX, 92 GB of RAM, `IQ3_S` with the drafter, tokens per second.

| | with the reading part of 0.3 | with both |
|---|---:|---:|
| Read 4K / 32K (engine alone) | 2,952 / 3,683 | 3,017 / 3,683 |
| Write, short prompts, temperature 0 / 1 | 107 / 77 | 158 / 147 |
| Write in a chat of 45K, temperature 0 / 1 | 87 / 73 | 109 / 116 |

HumanEval with both parts: 157 and 160 of 164. That test was not run again with this version.

## How it was checked

- **Each kernel alone**, on the card: 65 cases, compared with the kernels of Strata or with a sum in double precision. All good under Windows (HIP SDK 7.2) and under Linux (ROCm 7.2.4).
- **The whole model**, on 16,384 tokens of text: the average gap (KL) with Strata's kernels is 0.00126, and the first choice is the same for 99.15 % of the tokens. Strata compared with itself, with the same sums done in another order, gives 0.00125 and 99.05 %: the gap is that of rounding.
- **With and without the drafter**: the same text, word for word, 32 times out of 32, at temperature 0 and at temperature 1 with the same seed (`NCX_READ_CPU=0`).
- **Three sentences hidden in a long text**, to quote exactly: found 5 times out of 5, at 23,000, 70,000 and 460,000 tokens.
- **Ten minutes of mixed requests** through the server, 5 to 40,000 tokens, three conversations in turn, readers who leave in the middle: 82 requests, 2.7 million tokens read, no error.

## Limits

- **One card, one PC.** All of this was measured on one RX 7900 XTX. An RX 7900 XT 20 GB gets the kernels, not the settings chosen by themselves. Other Radeons: use [Strata](https://github.com/Niko1221/Strata).
- **Under Linux, checked but not timed.** With ROCm 7.2.4 on the same card, through WSL (Linux inside Windows): the 65 cases are good, the model writes the same text with and without the drafter, and the server starts, answers and stops. WSL makes all of it slow, about 35 tokens per second: there, use the Windows build. This version has not run on a real Linux PC yet, and [your report](../../../issues/new/choose) would be the first.
- **One request at a time.** Pictures were not tried with this engine.
- **A busy processor slows the writing**: with all its threads taken by another program, 120 tokens per second instead of 250.
- **Too little room for the experts** (a `--vram-gib` far below 22): the engine can stop with `expert pool deadlock`. Version 0.3.1 corrected it for NVIDIA cards only.
- **Not measured**: power, noise, days of use, and a full quality test.

License: MIT, like Strata. Based on [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors. Written with Claude (Anthropic). Not affiliated with Strata, AMD, Mistral or ISTA-DASLab.
