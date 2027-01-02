#!/usr/bin/env python3
"""Starts Qwen4-35B-A3B on an RX 7900 XTX, under Windows or Linux. Ctrl+C stops it.

  python amd/qwen4_serve.py Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf

  chat page    http://127.0.0.1:8198          this computer only, without a key
  OpenAI API   http://127.0.0.1:8198/v1       model qwen4-35b-a3b
  Anthropic    http://127.0.0.1:8198          one request at a time, the others wait

Needs the engine (the zip, build.ps1 or build.sh), the two files of the model next to each other, and the Python packages of requirements.txt: see QWEN4.md.
"""
import argparse
import json
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
from pathlib import Path

import serve          # the same start for Mistral 5 Nano: it finds the card and the libraries of the engine

HERE, ROOT, WINDOWS = serve.HERE, serve.ROOT, serve.WINDOWS
DATA = HERE / ".data" / "qwen4"
ENGINE = ROOT / "build-amd-qwen4" / ("strata.exe" if WINDOWS else "strata")
CONTEXTS = 131072, 65536, 32768
WORDS = "latin", "en", "fr", "cyrillic", "arabic", "cjk"
LEAN = ROOT / "terminal" / "data" / "qwen4_dense_inputs.bin"          # for --lean: what goes into these matrices, on average. The rounding needs it


def free_ram():
    """GiB of RAM that no program uses."""
    return serve.ram_gib()[1] if WINDOWS else int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) / 2**20


def choose(env, drafter, ctx=None):
    """The context, and how the prompts are read, from what the other programs leave of the card. What the engine takes of it was measured at 32,768, 131,072 and 262,144 tokens.
    Without ctx: the largest usual context that leaves half a GiB. Once the card is full, Windows moves a part of the engine to the RAM, and it reads 8 times slower.
    own: 1.2 GiB of the card to read the prompts, when enough stays free behind them for what the other programs take later. Without it, the engine borrows the place of some experts for that and brings
    them back behind it: from a copy of all of them in the RAM (15 GiB), or from the file, which is slower. With it, no copy is of use.
    chunk: so many tokens at a time. 7168 read 3 % faster than 4096, and take 0.6 GiB more where the room is not borrowed."""
    size, used = serve.card_gib(env)
    if not size:          # the system does not say
        return ctx or CONTEXTS[0], True, False, 4096

    def left(ctx):
        return size - used - (19.4 if drafter else 18.8) - (ctx - 32768) * 12 / 2**20
    if ctx:
        if left(ctx) < 0.3:
            print(f"Other programs hold {used:.1f} GiB of the card: with {ctx} tokens of context it is too full, and the model will be much slower. Close them, or give a smaller --ctx.")
    else:
        ctx = next((c for c in CONTEXTS if left(c) >= 0.5), None)
        if not ctx:
            sys.exit(f"Other programs hold {used:.1f} GiB of the card, and the model needs {0.5 - left(CONTEXTS[-1]):.1f} GiB of them: close them (games, browser, another model).")
        if ctx < CONTEXTS[0]:
            print(f"Other programs hold {used:.1f} GiB of the card: the context is {ctx} tokens instead of {CONTEXTS[0]}. Close them for the whole of it, or give --ctx.")
    own = left(ctx) >= 2.5
    return ctx, own, not own and free_ram() >= 24, 4096 if own and left(ctx) < 3.1 else 7168


def two_files(first):
    """The model and its second part, the table of n-grams, which is next to it. A link, as those of the Hugging Face cache, is not followed."""
    first = Path(os.path.abspath(first))
    if "-00001-of-00002" not in first.name:
        sys.exit(f"Give the first of the two files of the model, the one whose name ends with 00001-of-00002.gguf, not {first.name}")
    files = first, first.with_name(first.name.replace("-00001-of-", "-00002-of-"))
    sys.path.insert(0, str(ROOT / "terminal" / "tools"))
    from gguf_reader import GGUFFile
    for file in files:
        if not file.is_file():
            sys.exit(f"No file at {file}")
        try:
            gguf = GGUFFile(file)
        except ValueError as e:
            sys.exit(f"{e}. Download it again, from the link of QWEN4.md.")
        if file.stat().st_size < max(gguf.data_start + t.offset + (t.expected_bytes() or 0) for t in gguf.tensors):
            sys.exit(f"{file} is not complete: download it again.")
    return files


def prepared(first):
    """The small files the engine reads beside the model (75 MB: its tokenizer, and where each matrix is in the file). Made once, and again when the file is another one: a new version
    of it can have the same name and the same size."""
    out, ready = DATA / first.stem, DATA / first.stem / "ready"
    version = f"{first.stat().st_size} {first.stat().st_mtime_ns}"
    if not ready.is_file() or ready.read_text() != version:
        print("First start with this file: preparing it, about a minute ...", flush=True)
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        if subprocess.run([sys.executable, "-X", "utf8", "-I", "-B", str(ROOT / "terminal" / "tools" / "qwen4_direct.py"), "--gguf", str(first), "--out", str(out)], stdout=subprocess.DEVNULL).returncode:
            sys.exit(f"{first.name} could not be prepared: see above.")
        layers, experts = range(40), range(256)          # the order in which the experts go to the card: all of them do
        (out / "experts.bin").write_bytes(struct.pack("<4s5I", b"STRP", 1, 40, 256, 10240, 10240) + b"".join(struct.pack("<HH", n, e) for e in experts for n in layers)
                                          + struct.pack("<10240i", *(e * 40 + n for n in layers for e in experts)))
        ready.write_text(version)
    return out


def engine_args(files, folder, drafter, ctx, own, copy, chunk, words="latin"):
    """How the engine is started: the whole model on the card, the n-grams read from the SSD. ctx, own, copy, chunk: see choose()."""
    args = ["--pack", str(folder / "pack"), "--native", str(files[0]), "--ple-gguf", str(files[1]), "--ple-io", "direct", "--expert-profile", str(folder / "experts.bin"),
            "--expert-cache", "10240", "--expert-cache-per-layer", "--vram-reserve-mib", "512", "--kv", "int8", "--max-context", str(ctx), "--prefill", str(chunk), "--lookup-max-t", "0"]
    args += ["--no-prefill-borrow"] if own else []
    args += [] if copy else ["--mmap-experts"]          # the experts go from the file to the card, and the RAM keeps none
    if not drafter:
        return args + ["--spec", "2"]
    return args + ["--spec", "8", "--mtp-max-t", "4", "--mtp", str(folder / "mtp"), "--spec-min-p", "0.5", "--mtp-draft-vocab", str(ROOT / "terminal" / "data" / ("draft_vocab.bin" if words == "cjk" else f"draft_vocab_{words}.bin"))]


def engine_env(exe):
    """serve.py's environment, without the STRATA_ variables of this window; and the switches: the decode path of this card, 16 experts at a time on their way to it, and the pages of the file given back."""
    env = {k: v for k, v in serve.engine_env(exe).items() if not k.startswith("STRATA_")}
    return env, {"STRATA_Q4R": "1", "STRATA_PREFILL_RING": "16", "STRATA_FILE_RELEASE": "1"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path, help="Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf of Unsloth, with its second file next to it")
    p.add_argument("--ctx", type=int, help=f"context in tokens, 262144 at most (default: {CONTEXTS[0]}, or less when other programs hold a part of the card)")
    p.add_argument("--effort", choices=("off", "low", "high", "xhigh"), default="high", help="how long the model thinks (default: high, the model's own)")
    p.add_argument("--words", choices=WORDS, default="latin", help="the words the drafter may guess: those of the languages in Latin letters (default), of one of them, or of another script. "
                   "It changes the speed, never the text")
    p.add_argument("--lean", action="store_true", help="read most of the matrices that every word goes through on 6 bits a weight, instead of the 8 of the file: faster, and the answers are no longer "
                   "exactly those of the file (QWEN4.md)")
    p.add_argument("--no-drafter", action="store_true", help="one word at a time: slower, and 0.7 GiB less on the card. The text is the same")
    p.add_argument("--port", type=int, default=8198)
    p.add_argument("--exe", type=Path, default=ENGINE, help="another engine")
    p.add_argument("--set", action="append", default=[], metavar="STRATA_NAME=VALUE", help="a switch of the engine for this start (QWEN4.md, step 4); for several, --set before each")
    a = p.parse_args()

    exe = a.exe.resolve()
    files = two_files(a.model)
    env, switches = engine_env(exe)
    look = f"import importlib.util; print(*[m for m in {serve.PACKAGES} if not importlib.util.find_spec(m)])"          # with -I, as the server will run: it sees no package of the user's home
    missing = subprocess.run([sys.executable, "-I", "-c", look], capture_output=True, text=True).stdout.split()
    if missing:
        own = sys.prefix != sys.base_prefix          # a folder of packages of its own, not those of the system
        sys.exit(f"Python packages are missing ({', '.join(missing)}): " + (f"{sys.executable} -m pip install -r {HERE / 'requirements.txt'}" if own
                 else f"QWEN4.md, step 3, installs them in {HERE / '.venv'}. Then start this with the Python of that folder."))
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", a.port)) == 0:
            sys.exit(f"Port {a.port} is taken, maybe by a model that already runs. Another one: --port {a.port + 1}")
    wrong = [s for s in a.set if not re.fullmatch(r"STRATA_[A-Z0-9_]+=.*", s)]
    if wrong:
        sys.exit(f"Not understood: {wrong[0]}. Expected: --set STRATA_NAME=VALUE")
    if a.lean:
        switches["STRATA_Q4R_LEAN"] = str(LEAN)
    switches.update(s.split("=", 1) for s in a.set)
    chosen = choose(env, not a.no_drafter, a.ctx)
    folder = prepared(files[0])
    if WINDOWS:
        env["LOCALAPPDATA"] = str(DATA)          # the server keeps its files here, away from an installed Strata
    run = {
        "arch": "qwen4exp_q4_lite", "backend": "hip", "gpu": 0, "exe": str(exe), "cwd": str(DATA), "log": str(DATA / "engine.log"), "tokenizer": str(folder / "pack" / "tokenizer"),
        "model_name": "qwen4-35b-a3b", "args": engine_args(files, folder, not a.no_drafter, *chosen, a.words), "env": switches, "effort": a.effort, "open_browser": False,
    }
    (DATA / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(f"Loading, about 20 seconds, a minute when the file is not in the RAM yet. Then: http://127.0.0.1:{a.port}   Engine log: {DATA / 'engine.log'}   Stop: Ctrl+C", flush=True)
    server = [sys.executable, "-X", "utf8", "-I", "-B", str(ROOT / "terminal" / "serve" / "server.py"), "--engine", "strata", "--config", str(DATA / "run.json"),
              "--host", "127.0.0.1", "--port", str(a.port), "--no-api-key", "--offline"]
    if not WINDOWS:
        os.execve(sys.executable, server, env)
    signal.signal(signal.SIGBREAK, signal.default_int_handler)          # this window closed
    with subprocess.Popen(server, env=env) as process:          # Ctrl+C reaches the server too: wait until it has stopped the engine
        while True:
            try:
                sys.exit(process.wait())
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
