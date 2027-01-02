# Qwen4-35B-A3B on an RX 7900 XTX

How to get, check, start and stop it, under Windows or Linux. The whole model stays on the card, and the processor and the RAM have little to do.

| Writing, tokens per second | llama.cpp `b13893` | Strata 0.2.49 | **this version** | with `--lean` |
|---|---|---|---|---|
| a file of 184 lines, given back with one name changed | 500 to 535 | 363 to 367 | **956 to 971** | 1027 to 1032 |
| a small file, with an option more | 189 to 197 | 284 to 310 | **598 to 663** | 629 to 716 |
| a web page with a game | 148 to 152 | 272 | **604 to 642** | 624 to 658 |
| a puzzle, thinking included | 141 to 149 | 232 to 257 | **515 to 535** | 538 to 574 |
| a story | 108 to 112 | 172 to 186 | **342 to 367** | 374 to 400 |
| these last four together | 136 to 143 | 224 to 240 | **486 to 505** | 514 to 538 |

| Seconds before the first word | llama.cpp `b13893` | Strata 0.2.49 | **this version** | with `--lean` |
|---|---|---|---|---|
| after 600 tokens | 0.28 | 0.23 | **0.27** | 0.28 |
| after 3,000 tokens | 0.85 | 0.73 | **0.72** | 0.73 |
| after 12,000 tokens | 2.89 | 2.39 | **2.16** | 2.18 |
| after 32,000 tokens | 8.47 | 6.68 | **5.75** | 5.79 |

One PC, on 2 January 2027: RX 7900 XTX 24 GB, 6-core desktop processor, 64 GB of DDR4, PCIe 4.0 x16, Windows 11. Same model file, same requests, one program at a time, through its own server, with the best settings I found for it. Where there are two figures, one is at temperature 0 and the other at temperature 1, the lower one first. The file is the median of three takes, and at temperature 0 it came out exact every time; each new text is one take, of 600 tokens at most.

- **Strata** has the settings of its own installer, and the best of four sessions for each line, five for the reading. It keeps the table of n-grams in the RAM, 11 GB, where this version reads it from the SSD.
- **llama.cpp** has its best setting for each line: words copied from the text for the file, the drafter of the model for the new texts, neither for the reading.
- **`--lean`** is not exactly the model of the file any more: see step 3.
- **Reading, when other programs hold more than 1 GiB of the card** (browser, chat programs): 10 to 15 % slower than this table. The engine then borrows room from the model to read. Writing keeps its speed.

- **The more a text looks like what the model has just read, the more words it guesses ahead.** A file to rewrite is the best case.
- **One word at a time, without any guess, the engine writes 320 tokens per second.** Reading the weights of one word takes the memory of this card 3.06 ms at best, which makes 327.

## You need

- **An RX 7900 XTX 24 GB.** The kernels are written for RDNA3 (`gfx11`) and sized for this card.
- **16 GB of RAM.** The tables above are with 64 GB, but the engine needs only 3 GB of it: with 5 GB left free on this PC, it writes as fast. It then takes a minute to start, the time to read the file. When more RAM is free it uses some of it: up to 8 GB over time, to keep your last conversations ready, and 15 GB when other programs hold a part of the card, to read your questions faster.
- **Windows 11**, or **Linux** with ROCm 7.2 or newer.
- 32 GB of free disk space, on an SSD: the model looks words up there while it writes.
- The two files of the model, next to each other, from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), folder `UD-Q3_K_XL`, version of 7 December 2026:
  - [`Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf), 19.4 GB: the model and its drafter, which guesses the next words;
  - [`Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf), 11.5 GB: its table of n-grams.

**Why this one?** Three versions of it were published, with the same name and the same size. The distance of each to the model was measured with llama.cpp, against the nearly lossless `UD-Q6_K` (KL divergence, over 8,176 words; lower is closer):

| | size | distance | |
|---|---|---|---|
| **`UD-Q3_K_XL`, 7 December** | 19.4 GB | **0.051** | the links above |
| `UD-Q3_K_XL`, 4 December | 19.4 GB | 0.051 | the same answers, word for word, but its drafter guesses less well |
| `UD-Q3_K_XL`, 28 December | 19.4 GB | 0.056 | runs as fast |
| `GSQ-RCO-IQ3_XXS` of ISTA-DASLab | 15.5 GB | 0.115 | smaller; does not run here |

Any other file may not fit, or may run on Strata's own kernels, much slower.

## 1. Get the engine

Two ways, same code: a ready-made zip for Windows, or a build of your own, for Windows or Linux.

**The zip, for Windows.** [Take it from the release](https://github.com/Makdok/antchonk/releases/tag/v0.5-qwen4-amd), 70 MB, and unpack it in a folder of yours with a short path, `C:\antchonk` for instance, not in Program Files or OneDrive. It needs a recent AMD driver (tried with Adrenalin 26.12.1) and [Python](https://www.python.org/downloads/) 3.10 to 3.15 (if its installer has a box "Add python.exe to PATH", tick it). No SDK, no compiler.

GitHub makes it from the public code, not me: here are [the recipe](https://github.com/Makdok/antchonk/blob/main/.github/workflows/amd-release.yml) and [its runs](https://github.com/Makdok/antchonk/actions/workflows/amd-release.yml). Two ways to make sure that the zip you have comes from there:

- without an account: `Get-FileHash antchonk-0.5-qwen4-win64-rx7900xtx.zip` in PowerShell must give the SHA-256 that the run `v0.5-qwen4-amd` shows;
- with an account, [GitHub's command-line tool](https://cli.github.com) checks GitHub's signature, after `gh auth login`:

```powershell
gh attestation verify antchonk-0.5-qwen4-win64-rx7900xtx.zip --repo Makdok/antchonk
```

The program itself has no Windows signature, so Windows or an antivirus may ask about it. Smart App Control, on some Windows 11 PCs, can block every program without one, a build of your own included.

**Your own build, for Windows.** If you would rather not run a program that was built elsewhere. It downloads nothing, installs nothing, and takes about 10 minutes. Install [AMD's HIP SDK 7.2](https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html), Visual Studio 2022 or its Build Tools with "Desktop development with C++", and Python 3.10 to 3.15. Then, in PowerShell:

```powershell
git clone --depth 1 -b main https://github.com/Makdok/antchonk
cd antchonk
powershell -ExecutionPolicy Bypass -File amd\build.ps1 -Model qwen4
```

**Your own build, for Linux.** Install [ROCm](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/) 7.2 or newer, cmake 3.24 or newer, ninja and Python 3.10 to 3.15 (under Ubuntu: `ninja-build` and `python3-venv`). Of ROCm, `hip-dev`, `hipblas-dev`, `rocm-llvm` and `rocm-device-libs` are enough. If it is not in `/opt/rocm`, give its place in `ROCM_PATH`. Your user must be in the groups `render` and `video`. Then:

```sh
git clone --depth 1 -b main https://github.com/Makdok/antchonk
cd antchonk
amd/build.sh qwen4
```

## 2. Check the card

Every kernel is run on your card and compared with the same sum in plain code on the processor. No model needed, about a minute. In the folder of the zip, or of your build:

```powershell
python amd\qwen4_test.py
```

```sh
python3 amd/qwen4_test.py
```

It must say `ALL GOOD`. If it says `ERROR`, stop there: the report names the kernel, and that alone is worth [sending back](https://github.com/Makdok/antchonk/issues/new/choose).

With the first file of the model after it, and with the Python of step 3, it also measures the speeds and compares the texts, about 4 minutes more, and ends with a short report to paste. Stop the server first: the test needs the whole card.

What it said on the card of this page:

```text
kernels: ALL GOOD

model:   Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf, 19360743520 bytes
reading: 7168 tokens at a time, with buffers of its own
tokens per second             read      read     story       web      file     story       web      file
                              4096     32768                page rewritten                page rewritten
temperature                                          0         0         0         1         1         1
new kernels                   4658      5896       414       585       974       347       581       966
the same, no drafter          4866      5895       302       305       303       298       311       301
the same, --lean              4769      5868       428       614      1039       376       595      1030
Strata's kernels              1372      1439       155       251       397       163       262       398
text:    with and without the drafter, 6 texts of 6 are the same, word for word
text:    at temperature 0, the first 3, 99 and 400 tokens are those of Strata's kernels
path:    the windows of 1 to 8 tokens run on the RDNA3 decode path (445 MiB of places, a small copy of the head among them), the drafter behind them
```

"Strata's kernels" is this engine with the new path turned off and the other settings of this version. Strata with its own settings does better, above all for reading: the tables at the top compare the two.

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
amd\.venv\Scripts\python.exe amd\qwen4_serve.py C:\path\to\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
```

Under Linux:

```sh
amd/.venv/bin/python amd/qwen4_serve.py /path/to/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
```

It is ready in about 20 seconds, or in a minute when the file is not in the RAM yet. The first time takes one more minute. **Ctrl+C in the same window stops it** and gives the memory back.

| | |
|---|---|
| Chat page | <http://127.0.0.1:8198> |
| OpenAI API | `http://127.0.0.1:8198/v1`, model `qwen4-35b-a3b`, any key |
| Anthropic API | `http://127.0.0.1:8198` |

Only this computer can reach it. One request at a time: the others wait.

| Option | |
|---|---|
| `--effort off`, `low`, `high` or `xhigh` | how long the model thinks; its own default is `high` |
| `--ctx 262144` | another context. The default is 131072, or less when other programs hold a part of the card. 262144 is the largest, and leaves 2 GiB of the card to the other programs |
| `--words en` | the words the drafter may guess: `latin` (default) for the languages in Latin letters, `en`, `fr`, `cyrillic`, `arabic` or `cjk`. It changes the speed, never the text |
| `--lean` | faster, and no longer exactly the model of the file: see below |
| `--no-drafter` | one word at a time: slower, and 0.7 GiB less on the card. The text is the same |
| `--port 8100` | another port |
| `--set STRATA_NAME=VALUE` | a switch of the engine, step 4. For several, write `--set` before each |

**`--lean`** reads most of the matrices that every word goes through on 6 bits a weight, instead of the 8 of the file. New text comes about 6 % faster, from 2 to 9 % depending on the text, and a file to rewrite 6 to 7 %. Prompts are read at the same speed.

What it costs, over 223,000 words of prose, web pages, Python and C++, against the 8 bits: a perplexity 0.03 % higher, which is less than the uncertainty of the measure (0.04 %), and the same best word 97.3 % of the time. A change of the last bit alone already gives 97.7 %: this model has many near ties.

## 4. Turn parts off

`--set STRATA_Q4R=0` brings all of Strata's kernels back. One by one, the same way (`qwen4_serve.py` ignores the `STRATA_` variables of the window, the engine alone reads them):

| Variable | Part |
|---|---|
| `STRATA_Q4R_SIEVE=0` | the last matrix read whole for every word, to compare |
| `STRATA_Q4R_GUESSES=1` | words drawn by the engine's own sampler, and the card's guesses only compared with the engine's |
| `STRATA_Q4R_CHECK=1` | every step once more with Strata's kernels: the log says how far apart the two are |
| `STRATA_Q4R_PRIORITY=0` | Windows: without a priority just above the other programs |
| `STRATA_Q4R_AHEAD=0` | every kernel launched after all those it waits for, as under Linux, where AMD's runtime may add a barrier by itself |
| `STRATA_PF_FUSED_Q4D=0` and `STRATA_GDN_CHUNKED=0` | the prompts read by the kernels that Strata would take |
| `STRATA_Q4R_STATS=1` | the time of each step, in the log |

**Same question, same answer?** At temperature 0, yes, with or without the drafter. Strata's kernels can give another wording: two words are sometimes so close that the last bit decides. So can another `--ctx`, or a card that other programs fill: a long question is then read in other pieces.

## What changed

The new path is in `engine/src/q4radeon`. Strata's engine loads the model, reads the prompts and serves; the steps of 1 to 8 words run here.

- **All the kernels of a word launched at once** (`decoder`, `launches`): about 560, without a barrier. Each place between two kernels is filled beforehand with a value that cannot be, and the next kernel looks at it until the real one comes. The weights are read while it waits.
- **The next step starts while this one runs.** Its words come from the card itself, and only the n-grams go through the processor: 0.07 ms between two steps.
- **The drafter runs on the card, behind each step** (`draft`). It keeps the guesses that hold, makes up to 3 new ones, and hands them to the step that is already launched. The card also chooses how many guesses the next step takes.
- **Up to 8 words in a row through every kernel**: a second word costs 13 % more, not 100 %, and 8 words 2.4 times as much as one.
- **The last matrix in two looks** (`sieve`): a copy in 2 bits rules out nearly all of the 248,320 words, and only those that can still win are read exactly. The margin is statistical: 9 standard deviations, where the largest gap seen is 7.2.
- **The large matrices on 6 bits, with `--lean`** (`lean.cuh`): three numbers of four keep their place in the file's own blocks, and carry the fourth in their low bits. The rounding takes back, from block to block, the error it makes on what usually goes into the matrix (`terminal/data/qwen4_dense_inputs.bin`).
- **Words copied from the text**: when the end of the text stands earlier in the conversation, the next guesses are what followed it there, up to 7 at once.
- **Draws at a temperature, and penalties, on the card**, with the same numbers as Strata's sampler: same seed, same text.
- **The cells of a long context** chosen by blocks of 8,192 (`qsa`).
- **Prompts read on the matrix units of the card.** Strata had such kernels for the experts, but did not use them with the formats of this file. Now it does (`prefill/moe_fused_iq.cu`), and the recurrence goes 16 words at a time: a third faster.

## How it was checked

- **Each kernel alone**, with and without `--lean`, on the card, against the same sum in plain code on the processor, for 1, 2, 3, 4 and 8 words at once: the same bits whatever the number of words, and the same bits with AMD's public SDK (the zip) and with a newer compiler.
- **With and without the drafter**: the same text, word for word, at temperature 0 and with draws (same seed), up to 7 guesses a step, on 16,000 words in a row too.
- **The last matrix in two looks**: the same word as with the whole matrix, 2,832 choices out of 2,832, with five ways to draw.
- **The whole model**, on 34,799 tokens of text and code written one by one: perplexity 2.1255, and 2.1252 with Strata's kernels. The difference, 0.018 %, is smaller than its own uncertainty (0.095 %). Both choose the same word 97.4 % of the time: this file has many near ties, and the last bits decide them.
- **The faster reading**, on 55,814 words that follow 6,000 or 30,720 words read that way, at the default context: perplexity 0.10 % lower than with Strata's usual kernels, with an uncertainty of 0.06 %, and the same best word 97.8 % of the time.
- **Three sentences hidden in a long text**, to quote exactly: all three found, in texts of 30,000, 108,000 and 239,000 tokens, with a context of 262,144.
- **Ten minutes of mixed requests** through the server, up to 120,000 tokens of conversation, three conversations in turn, ten readers who leave in the middle, and a processor taken by 12 other programs for three of these minutes: 133 requests, 8.8 million tokens of questions, no error. Five minutes of the same with `--lean`: 89 requests, no error. A request that asks for more than the context is refused, and the server says why.
- **A conversation that goes on, a tool call, an answer in JSON after a schema, a stop word**: right.

## Limits

- **One card, one PC, one file of the model**, in its three versions. An RX 7900 XT 20 GB has too little memory for this file. Other Radeons: use [Strata](https://github.com/Niko1221/Strata).
- **Under Linux, checked but not timed.** With ROCm 7.2.4 on the same card, through WSL (Linux inside Windows): every kernel is good, the model writes the same text with and without the drafter (6 texts of 6), and the server starts, answers and stops. WSL makes all of it slower (about 920 tokens per second for a file rewritten, and little more than a third of the speed for reading): there, use the Windows build. This version has not run on a real Linux PC yet, and [your report](https://github.com/Makdok/antchonk/issues/new/choose) would be the first.
- **One request at a time.** Pictures were not tried.
- **An answer held to a JSON schema comes in one piece**, once the server has checked it. It is written at 430 tokens per second. Grammars (GBNF) are refused, as with Strata.
- **262,144 tokens of context leave little of the card to the other programs.** When they take it, Windows moves a part of the engine to the RAM, and everything slows down. The default, 131,072, leaves more.
- **Power**: the whole card draws up to 390 W on average while it writes and about 345 W while it reads, at its factory settings. Five seconds after an answer it is back to 12 W, with the model still loaded.
- **Not measured**: noise, days of use, and a full quality test.

License: MIT, like Strata. Based on [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors. Written with Claude (Anthropic). Not affiliated with Strata, AMD, Qwen or Unsloth.
