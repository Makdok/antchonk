This zip runs Mistral 5 Nano 95B-A7B on an NVIDIA RTX 30, 40 or 50 card with 8 GB or more and 32 GB of RAM, under Windows. RX 7900 XTX? Take [0.4](https://github.com/Makdok/antchonk/releases/tag/v0.4-amd).

**One change since 0.3.1: `setup.ps1` works with Python 3.15**, the version that python.org gives now. On a PC with this Python and no C++ compiler, it stopped while installing `zstandard`. The list of packages is now shorter, and each of them has a ready-made version for Python 3.10 to 3.15.

The engine is the same file as in [0.3.1](https://github.com/Makdok/antchonk/releases/tag/v0.3.1): same answers, same speed. If 0.3.1 runs on your PC, you can keep it.

## Start

Unpack the zip where you like, then open PowerShell in its folder:

```powershell
powershell -ExecutionPolicy Bypass -File rtx\setup.ps1 -Download
powershell -ExecutionPolicy Bypass -File rtx\start.ps1
```

`setup.ps1` looks at your card and your RAM, chooses the model file they can hold (28 to 40 GB) and downloads it. If you already have one, add `-Folder` and the folder where it is: nothing big is downloaded again. The chat page is <http://127.0.0.1:8093>, and `rtx\stop.ps1` stops the model. [Everything else](https://github.com/Makdok/antchonk/blob/main/rtx/README.md)

Tried on an RTX 5060 8 GB with 32 GB of RAM, under Windows 11, with Python 3.15. A report from `rtx\test.ps1` on another card, good or bad, [helps a lot](https://github.com/Makdok/antchonk/issues/new/choose).

## Would you rather not trust a zip?

- GitHub packed it from the public files of this tag, with [this recipe](https://github.com/Makdok/antchonk/blob/main/.github/workflows/rtx-release.yml), and signed it. The engine inside, `antchonk.exe`, is the one of 0.3.1, which I built on my PC. To check that your zip is that one: `gh attestation verify antchonk-0.3.2-win64-rtx30-40-50.zip --repo Makdok/antchonk`, with [GitHub's command-line tool](https://cli.github.com) and after `gh auth login`. Without an account, compare its SHA-256 (`Get-FileHash`) with the one that [GitHub's run](https://github.com/Makdok/antchonk/actions/workflows/rtx-release.yml) `v0.3.2` shows.
- Or [build the engine yourself](https://github.com/Makdok/antchonk/blob/main/rtx/README.md#build-the-engine), from the same code.

The program has no Windows signature: Windows or an antivirus may ask about it. Smart App Control, on some PCs, blocks every program without one.

An unofficial fork of [Strata](https://github.com/Niko1221/Strata) by Niko1221, MIT. Not affiliated with Strata, NVIDIA, Mistral or ISTA-DASLab.
