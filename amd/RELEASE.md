**This version is for one card, the RX 7900 XTX 24 GB, under Windows 11.** NVIDIA card? Take the [latest release](https://github.com/Makdok/antchonk/releases/latest). Linux? [Build it](https://github.com/Makdok/antchonk/blob/main/amd/README.md#1-get-the-engine), one command.

Mistral 5 Nano 95B-A7B (`IQ3_S`, 40 GB) on one Radeon, through the server:

| | 0.3.1 | this version |
|---|---:|---:|
| Rewrite a file (tokens per second, best case) | 197 to 210 | **489 to 503** |
| Write new text and code | 104 to 109 | **265 to 289** |
| First word after 12,000 tokens | 3.2 s | **2.0 s** |
| First word after 32,000 tokens | 8.5 s | **5.4 s** |

Measured on one PC: 6-core desktop processor, 64 GB of DDR4, Windows 11. Yours will differ, and [your report](https://github.com/Makdok/antchonk/issues/new/choose) is welcome, good or bad.

## Start

You need 48 GB of RAM (with 32 GB it writes about 40 % slower), a recent AMD driver, [Python](https://www.python.org/downloads/) 3.10 to 3.15 (if its installer has a box "Add python.exe to PATH", tick it), and two files next to each other: the [model](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) (`IQ3_S`) and its [drafter](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) (`NemoChonk-Nano-95B-A7B-DMTP5.strata`). No SDK, no compiler.

Unpack the zip in a folder of yours with a short path, `C:\antchonk` for instance. Open PowerShell in the unpacked folder and check the card, less than a minute:

```powershell
python amd\test.py
```

Then start the model:

```powershell
python -m venv amd\.venv
amd\.venv\Scripts\python.exe -m pip install -r amd\requirements.txt
amd\.venv\Scripts\python.exe amd\serve.py C:\path\to\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf
```

Chat page and API at <http://127.0.0.1:8093>. Ctrl+C in that window stops it. [Everything else](https://github.com/Makdok/antchonk/blob/main/amd/README.md)

## Would you rather not trust a zip?

- GitHub built it from the public code of this tag, with [this recipe](https://github.com/Makdok/antchonk/blob/main/.github/workflows/amd-release.yml), and signed it. To check that yours is that one: `gh attestation verify antchonk-0.4-win64-rx7900xtx.zip --repo Makdok/antchonk`, with [GitHub's command-line tool](https://cli.github.com) and after `gh auth login`. Without an account, compare its SHA-256 (`Get-FileHash`) with the one that [GitHub's run](https://github.com/Makdok/antchonk/actions/workflows/amd-release.yml) `v0.4-amd` shows.
- Or [build it yourself](https://github.com/Makdok/antchonk/blob/main/amd/README.md#1-get-the-engine), in a few minutes: same code, same speed.

The program itself has no Windows signature: Windows or an antivirus may ask about it. Smart App Control, on some PCs, can block every program without one, a build of your own included.

An unofficial fork of [Strata](https://github.com/Niko1221/Strata) by Niko1221, MIT, built on the first RX 7900 XTX kernels of [toreanjoel](https://github.com/toreanjoel). Not affiliated with Strata, AMD, Mistral or ISTA-DASLab.
