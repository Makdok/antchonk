#!/usr/bin/env python3
"""Starts Mistral 5 Nano 95B-A7B on an RX 7900 XTX, under Windows or Linux. Ctrl+C stops it.

  python amd/serve.py MODEL.gguf

  chat page    http://127.0.0.1:8093          this computer only, without a key
  OpenAI API   http://127.0.0.1:8093/v1       model nemochonk-nano-95b-a7b
  Anthropic    http://127.0.0.1:8093          one request at a time, the others wait

Needs the engine (the zip, build.ps1 or build.sh) and the Python packages of terminal/requirements.txt: see README.md.
"""
import argparse
import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / ".data"
WINDOWS = os.name == "nt"
ENGINE = ROOT / "build-amd" / ("strata-nemochonk.exe" if WINDOWS else "strata-nemochonk")
DRAFTER = "NemoChonk-Nano-95B-A7B-DMTP5.strata"
PACKAGES = ("numpy", "jinja2", "regex", "yaml", "requests", "psutil")
if sys.stdout:
    sys.stdout.reconfigure(errors="replace")          # a folder name that the code page of a redirected output does not know must not stop anything


def powershell(command):
    return subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True).stdout.strip()


def card_gib():
    """Size of the card, and what the other programs hold of it now, in GiB. (0, 0) when the system does not say."""
    if not WINDOWS:
        cards = [[int(f.with_name(f"mem_info_vram_{n}").read_text()) / 2**30 for n in ("total", "used")] for f in Path("/sys/class/drm").glob("card*/device/mem_info_vram_total")]
        return max(cards, default=(0, 0))
    import winreg
    sizes = []
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}") as cards:
        for i in range(20):
            try:
                with winreg.OpenKey(cards, f"{i:04}") as card:
                    sizes.append(winreg.QueryValueEx(card, "HardwareInformation.qwMemorySize")[0] / 2**30)
            except OSError:
                pass
    used = powershell("(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory | Measure-Object DedicatedUsage -Maximum).Maximum")
    return max(sizes, default=0), int(used or 0) / 2**30


def ram_gib():
    """The RAM, and what is free of it. Windows only."""
    import ctypes
    status = (ctypes.c_uint64 * 8)(64)          # MEMORYSTATUSEX: its length, then these two
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status[1] / 2**30, status[2] / 2**30


def vram_limit():
    """The engine fills what it may take with experts, then needs a little more. Too full, the card stops it under Linux; under Windows it reads 8 times slower."""
    size, used = card_gib()
    if not size:
        if WINDOWS:
            sys.exit("The size of the card was not found. Give the memory the engine may take, 2 GiB less than the card has: --vram-gib 22")
        return 0          # the engine asks the driver
    vram = min(size - 2, size - 0.3 - used)
    if vram < 14:
        sys.exit(f"Other programs hold {used:.1f} GiB of the card, which has {size:.0f}: close them (games, browser, another model), or give --vram-gib.")
    return vram


def ram_limit():
    """Linux says what is free and what a program may lock: the engine finds its limits by itself. Windows would let it take all the RAM."""
    if not WINDOWS:
        return -1
    free = ram_gib()[1]
    ram = 33.5 if free >= 45 else min(28, free - 8)          # IQ3_S has 33 GiB of experts. The engine takes about 8 GiB more than this
    if ram < 1:
        sys.exit(f"Only {free:.0f} GiB of RAM free: close other programs, or give --ram-gib.")
    return ram


def engine_env(exe):
    """Environment of the engine: none of the NCX_ variables of this window, and under Windows the libraries it loads. AMD's driver brings amdhip64_7.dll;
    hipblas.dll and what it loads are next to the engine in the zip, and in the HIP SDK when the engine was built here."""
    if not exe.is_file():
        sys.exit(f"No engine at {exe}: " + ("take the zip, or run build.ps1 (README.md, step 1)." if WINDOWS else "run build.sh first."))
    env = {k: v for k, v in os.environ.items() if not k.startswith("NCX_")}
    if WINDOWS:
        sdk = env.get("HIP_PATH") or max(Path(r"C:\Program Files\AMD\ROCm").glob("*.*"), default=None)
        if sdk and not (exe.parent / "hipblas.dll").is_file():
            env["PATH"] = os.pathsep.join([str(Path(sdk) / "bin"), env["PATH"]])
        folders = [exe.parent, *map(Path, filter(None, env["PATH"].split(os.pathsep)))]
        for name, where in ("amdhip64_7.dll", "It comes with AMD's driver: install a recent one (Adrenalin 26 or newer)."), ("hipblas.dll", "It is in the zip and in the HIP SDK."):
            if not any((f / name).is_file() for f in folders):
                sys.exit(f"{name} was not found. {where}")
    return env


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path, help="a GGUF of ISTA-DASLab: NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf")
    p.add_argument("--drafter", type=Path, help=f"{DRAFTER} (default: the one next to the model). It doubles the writing speed and does not change the text")
    p.add_argument("--ctx", type=int, default=524288, help="context in tokens (default and maximum: 524288). Its memory is taken as the conversation grows")
    p.add_argument("--effort", choices=("low", "high", "max"), help="how long the model thinks (its own default: high)")
    p.add_argument("--port", type=int, default=8093)
    p.add_argument("--vram-gib", type=float, help="memory of the card for the engine (default: what the other programs leave)")
    p.add_argument("--ram-gib", type=float, help="RAM for the experts (default: 33.5, all of them, when 45 GiB are free, less otherwise; the engine chooses under Linux)")
    p.add_argument("--exe", type=Path, default=ENGINE, help="another engine")
    p.add_argument("--set", nargs="*", default=[], metavar="NCX_NAME=VALUE", help="switches of the engine, for this start (README.md, step 4)")
    a = p.parse_args()

    model, exe = a.model.resolve(), a.exe.resolve()
    drafter = a.drafter.resolve() if a.drafter else model.with_name(DRAFTER)
    env = engine_env(exe)          # of the NCX_ switches, only those of --set count
    if not model.is_file() or (a.drafter and not drafter.is_file()):
        sys.exit(f"No file at {drafter if model.is_file() else model}")
    look = f"import importlib.util; print(*[m for m in {PACKAGES} if not importlib.util.find_spec(m)])"          # with -I, as the server will run: it sees no package of the user's home
    missing = subprocess.run([sys.executable, "-I", "-c", look], capture_output=True, text=True).stdout.split()
    if missing:
        sys.exit(f"Python packages are missing ({', '.join(missing)}): {sys.executable} -m pip install -r {ROOT / 'terminal' / 'requirements.txt'}")
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", a.port)) == 0:
            sys.exit(f"Port {a.port} is taken, maybe by a model that already runs. Another one: --port {a.port + 1}")
    wrong = [s for s in a.set if not re.fullmatch(r"NCX_[A-Z0-9_]+=.*", s)]
    if wrong:
        sys.exit(f"Not understood: {wrong[0]}. Expected: --set NCX_NAME=VALUE")

    switches = {}
    vram = vram_limit() if a.vram_gib is None else a.vram_gib
    ram = ram_limit() if a.ram_gib is None else a.ram_gib
    if WINDOWS:
        switches["NCX_PAGEABLE_RAM_GIB"] = "0"          # the experts stay within --ram-gib; the rest of the RAM is left to the other programs
        env["LOCALAPPDATA"] = str(DATA)          # the server keeps its files here, away from an installed Strata
    switches.update(s.split("=", 1) for s in a.set)
    options = ["--kv", "bf16", "--spec", "1", "--conversation-cache-mib", "1024", "--vram-gib", f"{vram:.1f}", "--ram-gib", f"{ram:.1f}"]
    if drafter.is_file():
        options += ["--dmtp5", str(drafter)]
    else:
        print(f"Without the drafter, the model writes half as fast: put {DRAFTER} next to the model.")

    tokenizer = DATA / "tokenizer"
    if not (tokenizer / "tokenizer.json").is_file():
        subprocess.run([sys.executable, "-X", "utf8", "-I", "-B", str(ROOT / "rtx" / "tokenizer_from_gguf.py"), str(model), str(tokenizer)], check=True)
    run = {
        "arch": "nemochonk", "family": "nemochonk", "backend": "hip", "exe": str(exe), "cwd": str(exe.parent), "log": str(DATA / "engine.log"),
        "model": str(model), "tokenizer": str(tokenizer), "host": "127.0.0.1", "port": a.port, "ctx": a.ctx, "max_tokens": 64000,
        "model_name": "nemochonk-nano-95b-a7b", "mtp": drafter.is_file(), "open_browser": False, "answer_room": True, "reasoning_soft_landing": True,
        "keep_past_reasoning": True, "engine_silence_s": 900, "prevent_sleep": True, "env": switches,
        "args": ["--model", str(model), "--ctx", str(a.ctx), "--max-ctx", str(a.ctx)], "user_args": options,
    }
    if a.effort:
        run["reasoning_effort"] = a.effort
    (DATA / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(f"Loading, about a minute. Then: http://127.0.0.1:{a.port}   Engine log: {DATA / 'engine.log'}   Stop: Ctrl+C", flush=True)
    server = [sys.executable, "-X", "utf8", "-I", "-B", str(ROOT / "terminal" / "serve" / "server.py"), "--engine", "strata", "--config", str(DATA / "run.json"),
              "--host", "127.0.0.1", "--port", str(a.port), "--no-api-key", "--offline"]
    if not WINDOWS:
        os.execve(sys.executable, server, env)
    with subprocess.Popen(server, env=env) as process:          # Ctrl+C reaches the server too: wait until it has stopped the engine
        while True:
            try:
                sys.exit(process.wait())
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
