# Mistral 5 Nano 95B-A7B on an RX 7900 XTX

How to get, check, start and stop it, under Windows or Linux. The card holds about half of the model, the RAM the rest.

**Less than 32 GB of RAM, or more speed?** [Qwen4-35B-A3B](QWEN4.md) fits whole on the same card, needs 16 GB of RAM, and writes almost twice as fast.

| Writing, tokens per second | llama.cpp `b13893` | Strata 0.2.49 | antchonk 0.3.1 | this version |
|---|---:|---:|---:|---:|
| a file of 184 lines, rewritten with one name changed | 77 to 82 | 164 to 200 | 197 to 210 | **489 to 503** |
| a change in a file | 24 | 87 to 95 | 122 to 123 | **307 to 325** |
| a web page | 26 to 33 | 66 to 80 | 102 to 111 | **272 to 288** |
| a puzzle | 29 to 33 | 74 to 82 | 105 to 112 | **274 to 300** |
| a story | 27 to 32 | 66 to 70 | 92 to 95 | **226 to 257** |
| these last four together | 26 to 30 | 72 to 79 | 104 to 109 | **265 to 289** |

| Seconds before the first word | llama.cpp `b13893` | Strata 0.2.49 | antchonk 0.3.1 | this version |
|---|---:|---:|---:|---:|
| 600 tokens | 1.0 | 0.59 | 0.65 | **0.34** |
| 3,000 tokens | 2.2 | 1.4 | 1.3 | **0.62** |
| 12,000 tokens | 8.1 | 4.4 | 3.2 | **2.0** |
| 32,000 tokens | 27 | 12 | 8.5 | **5.4** |

RX 7900 XTX 24 GB, 6-core desktop processor, 64 GB of DDR4, PCIe 4.0 x16, Windows 11, night of 1 to 2 January 2027. Same PC, same model file (`IQ3_S`), same requests, one program at a time, through its own server, with the best settings I found for it. Where there are two figures, one is at temperature 0 and the other at temperature 1, the lower one first. Each one is the median of three takes, or one take of 600 tokens for each new text. The rewritten file came out exact every time.

- **The more a text looks like what the model has just read, the more words it guesses ahead.** A file to rewrite is the best case. A new text gives about half of that.
- The engine alone reads 32,768 tokens at 6,450 tokens per second, and 500,000 tokens in 97 seconds (233 with version 0.3.1).
- Strata's speed moved from one take to the next: 160 to 200 tokens per second for the rewritten file at temperature 0. I ran it on three occasions, and every row keeps its best value, not its median. It ran with `NCX_SERVE_SUPER=1`, which makes it read faster.
- llama.cpp ran on ROCm, and each row shows the best of three settings: its automatic placement with batches of 4,096, alone (reading) or with its n-gram drafts, `--spec-type ngram-simple` (the rewritten file), and its cache of experts, `--moe-cache-fit`, with n-gram drafts (new texts). I tried thirteen, on ROCm and on Vulkan. Its MTP drafts made it slower here.

## You need

- **An RX 7900 XTX 24 GB.** The kernels are written for RDNA3 (`gfx11`) and sized for this card.
- **48 GB of RAM for the full speed, 32 GB at least.** The tables above are with 64 GB. With 48 GB, the model writes as fast. With 32 GB and everything else closed, it writes about 40 % slower, 157 to 207 tokens per second: part of the experts is then read from the SSD, which has to be an NVMe one. I tried both on the same PC, under Windows, with the rest of its RAM locked by another program.
- **Windows 11**, or **Linux** with ROCm 7.2 or newer.
- 42 GB of free disk space, on an SSD.
- Two files, next to each other:
  - the model, 40 GB: [`NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf`](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) of ISTA-DASLab. The smaller files of that page work too: they are faster, and further from the original model;
  - the drafter, 1.1 GB: [`NemoChonk-Nano-95B-A7B-DMTP5.strata`](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) of Strata. It guesses the next words, the model checks them. Without it the model writes half as fast.

## 1. Get the engine

Two ways, same code: a ready-made zip for Windows, or a build of your own, for Windows or Linux.

**The zip, for Windows.** [Take it from the release](https://github.com/Makdok/antchonk/releases/tag/v0.4-amd), 54 MB, and unpack it in a folder of yours with a short path, `C:\antchonk` for instance, not in Program Files or OneDrive. It needs a recent AMD driver (tried with Adrenalin 26.12.1) and [Python](https://www.python.org/downloads/) 3.10 to 3.15 (if its installer has a box "Add python.exe to PATH", tick it). No SDK, no compiler.

GitHub makes it from the public code, not me: here are [the recipe](https://github.com/Makdok/antchonk/blob/main/.github/workflows/amd-release.yml) and [its runs](https://github.com/Makdok/antchonk/actions/workflows/amd-release.yml). Two ways to make sure that the zip you have comes from there:

- without an account: `Get-FileHash antchonk-0.4-win64-rx7900xtx.zip` in PowerShell must give the SHA-256 that the run `v0.4-amd` shows;
- with an account, [GitHub's command-line tool](https://cli.github.com) checks GitHub's signature, after `gh auth login`:

```powershell
gh attestation verify antchonk-0.4-win64-rx7900xtx.zip --repo Makdok/antchonk
```

The program itself has no Windows signature, so Windows or an antivirus may ask about it. Smart App Control, on some Windows 11 PCs, can block every program without one, a build of your own included.

**Your own build, for Windows.** If you would rather not run a program that was built elsewhere. It downloads nothing, installs nothing, and takes a few minutes. Install [AMD's HIP SDK 7.2](https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html), Visual Studio 2022 or its Build Tools with "Desktop development with C++", and Python 3.10 to 3.15. Then, in PowerShell:

```powershell
git clone --depth 1 -b main https://github.com/Makdok/antchonk
cd antchonk
powershell -ExecutionPolicy Bypass -File amd\build.ps1
```

**Your own build, for Linux.** Install [ROCm](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/) 7.2 or newer, cmake 3.24 or newer, ninja and Python 3.10 to 3.15 (under Ubuntu: `ninja-build` and `python3-venv`). Of ROCm, `hip-dev`, `hipblas-dev`, `rocm-llvm` and `rocm-device-libs` are enough. If it is not in `/opt/rocm`, give its place in `ROCM_PATH`. Your user must be in the groups `render` and `video`. Then:

```sh
git clone --depth 1 -b main https://github.com/Makdok/antchonk
cd antchonk
amd/build.sh
```

## 2. Check the card

Every kernel is run on your card and compared with a reference. No model needed, less than a minute. In the folder of the zip, or of your build:

```powershell
python amd\test.py
```

```sh
python3 amd/test.py
```

It must say `ALL GOOD`. If it says `ERROR`, stop there: the report names the kernel, and that alone is worth [sending back](https://github.com/Makdok/antchonk/issues/new/choose).

With the model file after it, `python amd\test.py C:\path\to\model.gguf` also measures the speeds and compares the texts, about 10 minutes more, and ends with a short report to paste. Stop the server first: the test needs the whole card.

What it said on the card of this page:

```text
kernels: VERDICT: ALL GOOD. 65 cases passed.

tokens per second           read 4096   read 32768  one by one*
new kernels, 1                 5894.5       6486.6       162.86
Strata 0.2.40's kernels        1926.9       1916.5        63.42
new kernels, 2                 5872.2       6473.2       163.39
* written one token at a time, without the drafter
with the drafter, temperature 0: short prompt 292.2 (same text: YES), long prompt 263.5 (same text: YES)
with the drafter, temperature 1: short prompt 234.7 (same text: YES), long prompt 283.5 (same text: YES)
text:    64 of the first 64 tokens in a row are the same with both
```

## 3. Use it

Once, the Python packages of the server, in a folder of their own. Under Windows:

```powershell
python -m venv amd\.venv
amd\.venv\Scripts\python.exe -m pip install -r amd\requirements.txt
```

Under Linux:

```sh
python3 -m venv amd/.venv
amd/.venv/bin/pip install -r amd/requirements.txt
```

Then close the games and the other models, and start it. Under Windows:

```powershell
amd\.venv\Scripts\python.exe amd\serve.py C:\path\to\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf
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
| `--drafter FILE` | the drafter, when it is not next to the model |
| `--vram-gib N` | GiB of the card that the engine may take. Without it: what the other programs leave, and never the last 2 |
| `--ram-gib N` | GiB of RAM for the experts: 33.5 holds all of them. Without it, under Windows: all of them when 45 GiB are free, otherwise 8 less than what is free, and 28 at most |
| `--port 8100` | another port |
| `--set NCX_NAME=VALUE` | a switch of the engine, step 4. For several, write `--set` before each |

**With a launcher of your own**, the program takes the same options as Strata's `strata-nemochonk` and keeps its name. Three things to know:

- Under Windows, always give `--vram-gib` (2 GiB less than the card has) and `--ram-gib`, and set `NCX_RAM_TOTAL_GIB` to the same number as `--ram-gib`. Without the first, the engine fills the card to the brim and Windows moves part of it to the RAM: it reads 8 times slower. Without the other two, it takes all the RAM.
- With two Radeons, the one inside the processor included, set `HIP_VISIBLE_DEVICES` to the number of the right one: the engine takes the first it sees.
- Do not set `NCX_CPU_EXPERTS`, and do not pass `--cpu-experts`: a launcher that does brings back the older, slower way to write.

## 4. Turn parts off

The engine chooses its settings by itself. `--set NCX_R3=0` brings all of Strata's kernels back. One by one, the same way (`serve.py` ignores the `NCX_` variables of the window, the engine alone reads them):

| Variable | Part |
|---|---|
| `NCX_R3_AHEAD=0` | writing: all the kernels of a step launched ahead, on three queues |
| `NCX_R3_DRAFT=0` | writing: the drafter entirely on the card |
| `NCX_R3_DECODE=0` | writing: the settings chosen for these cards, kernels launched ahead and drafts at a temperature included |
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
- **The whole model**, on 16,384 tokens of text, compared with Strata's kernels. Next to it, Strata's kernels compared with themselves, with the same sums done in another order: that is what rounding alone changes.

  | | this version | Strata itself |
  |---|---:|---:|
  | average gap (KL) | 0.00126 | 0.00125 |
  | same first choice | 99.15 % | 99.05 % |
  | tokens with another first choice | 139 | 156 |
  | lead of the first choice over the second at those tokens, in logits: median | 0.064 | 0.060 |
  | the same, largest | 0.71 | 0.80 |

  Over the whole text, the median of that lead is 7.1. None of the 14,195 tokens where it is above 1 changed its first choice, in either column: where the choice differs, two words were almost tied.
- **With and without the drafter**: the same text, word for word, 32 times out of 32, at temperature 0 and at temperature 1 with the same seed (`NCX_READ_CPU=0`).
- **Three sentences hidden in a long text**, to quote exactly: found 5 times out of 5, at 23,000, 70,000 and 460,000 tokens.
- **Ten minutes of mixed requests** through the server, 5 to 40,000 tokens, three conversations in turn, readers who leave in the middle: 82 requests, 2.7 million tokens read, no error.

## Limits

- **One card, one PC.** All of this was measured on one RX 7900 XTX. An RX 7900 XT 20 GB gets the same kernels and the same settings, but nobody has run it yet. With only as much memory as that card has, mine wrote 204 to 258 tokens per second. Other Radeons: use [Strata](https://github.com/Niko1221/Strata).
- **Under Linux, checked but not timed.** With ROCm 7.2.4 on the same card, through WSL (Linux inside Windows): the 65 cases are good, the model writes word for word what it writes under Windows, with and without the drafter, even after 32,800 tokens of reading, and the server starts, answers and stops. WSL makes all of it slow, about 35 tokens per second: there, use the Windows build. This version has not run on a real Linux PC yet, and [your report](https://github.com/Makdok/antchonk/issues/new/choose) would be the first.
- **One request at a time.** Pictures were not tried with this engine.
- **A busy processor slows the writing**: with all its threads taken by another program, 120 tokens per second instead of 250.
- **Too little room for the experts** (a `--vram-gib` far below 22): the engine can stop with `expert pool deadlock`. Version 0.3.1 corrected it for NVIDIA cards only.
- **Not measured**: power, noise, days of use, and a full quality test.

License: MIT, like Strata. Based on [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors. Written with Claude (Anthropic). Not affiliated with Strata, AMD, Mistral or ISTA-DASLab.
