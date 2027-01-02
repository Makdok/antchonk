**This version is for one card, the RX 7900 XTX 24 GB, under Windows 11, and for one model, Qwen4-35B-A3B.** Linux? [Build it](https://github.com/Makdok/antchonk/blob/main/amd/QWEN4.md#1-get-the-engine), one command.

Qwen4-35B-A3B (`UD-Q3_K_XL`, 31 GB), whole on one Radeon, through the server:

| | llama.cpp | Strata 0.2.49 | this version |
|---|---:|---:|---:|
| Rewrite a file (tokens per second, best case) | 500 to 535 | 363 to 367 | **956 to 971** |
| Write new text and code (tokens per second) | 136 to 143 | 224 to 240 | **486 to 505** |
| First word after 12,000 tokens | 2.89 s | 2.39 s | **2.16 s** |
| First word after 32,000 tokens | 8.47 s | 6.68 s | **5.75 s** |

Measured on one PC: 6-core desktop processor, 64 GB of DDR4, Windows 11. Yours will differ, and [your report](https://github.com/Makdok/antchonk/issues/new/choose) is welcome, good or bad.

## Start

You need a recent AMD driver, [Python](https://www.python.org/downloads/) 3.10 to 3.15 (if its installer has a box "Add python.exe to PATH", tick it), and the two files of the model next to each other: [`UD-Q3_K_XL` of Unsloth, 7 December 2026](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-Q3_K_XL). No SDK, no compiler.

Unpack the zip in a folder of yours with a short path, `C:\antchonk` for instance. Open PowerShell in the unpacked folder and check the card, about a minute:

```powershell
python amd\qwen4_test.py
```

Then start the model:

```powershell
python -m venv amd\.venv
amd\.venv\Scripts\python.exe -m pip install -r amd\requirements.txt
amd\.venv\Scripts\python.exe amd\qwen4_serve.py C:\path\to\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
```

Chat page and API at <http://127.0.0.1:8198>. Ctrl+C in that window stops it. [Everything else](https://github.com/Makdok/antchonk/blob/main/amd/QWEN4.md)

## Would you rather not trust a zip?

- GitHub built it from the public code of this tag, with [this recipe](https://github.com/Makdok/antchonk/blob/main/.github/workflows/amd-release.yml), and signed it. To check that yours is that one: `gh attestation verify antchonk-0.5-qwen4-win64-rx7900xtx.zip --repo Makdok/antchonk`, with [GitHub's command-line tool](https://cli.github.com) and after `gh auth login`. Without an account, compare its SHA-256 (`Get-FileHash`) with the one that [GitHub's run](https://github.com/Makdok/antchonk/actions/workflows/amd-release.yml) shows.
- Or [build it yourself](https://github.com/Makdok/antchonk/blob/main/amd/QWEN4.md#1-get-the-engine), in about 10 minutes: same code, same speed.

The program itself has no Windows signature: Windows or an antivirus may ask about it. Smart App Control, on some PCs, can block every program without one, a build of your own included.

An unofficial fork of [Strata](https://github.com/Niko1221/Strata) by Niko1221, MIT. Not affiliated with Strata, AMD, Qwen or Unsloth.
