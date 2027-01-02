#!/usr/bin/env python3
"""Starts Mistral 5 Nano 95B-A7B on an RX 7900 XTX, under Windows or Linux. Ctrl+C stops it.

  python amd/serve.py MODEL.gguf

  chat page    http://127.0.0.1:8093          this computer only, without a key
  OpenAI API   http://127.0.0.1:8093/v1       model nemochonk-nano-95b-a7b
  Anthropic    http://127.0.0.1:8093          one request at a time, the others wait

Needs the engine (the zip, build.ps1 or build.sh) and the Python packages of requirements.txt: see README.md.
"""
import argparse
import json
import os
import re
import socket
import struct
import subprocess
import sys
from pathlib import Path

if sys.version_info < (3, 10):
    sys.exit("Python 3.10 or newer is needed.")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / ".data"
WINDOWS = os.name == "nt"
ENGINE = ROOT / "build-amd" / ("strata-nemochonk.exe" if WINDOWS else "strata-nemochonk")
DRAFTER = "NemoChonk-Nano-95B-A7B-DMTP5.strata"
PACKAGES = ("jinja2", "regex", "requests", "psutil", "numpy", "PIL")
if sys.stdout:
    sys.stdout.reconfigure(errors="replace")          # a folder name that the code page of a redirected output does not know must not stop anything


# Asks HIP for its largest real card: its number and its size. In a PC whose processor has a Radeon too, it may not be the first one
CARDS = """
import ctypes, sys
hip, n, cards = ctypes.CDLL(sys.argv[1]), ctypes.c_int(), []
hip.hipGetDeviceCount(ctypes.byref(n))
for i in range(n.value):
    size, inside = ctypes.c_size_t(), ctypes.c_int()
    hip.hipDeviceTotalMem(ctypes.byref(size), i)
    hip.hipDeviceGetAttribute(ctypes.byref(inside), 16, i)          # hipDeviceAttributeIntegrated
    cards.append((not inside.value, size.value, -i))
if cards:
    print(-max(cards)[2], max(cards)[1])
"""


def powershell(command):
    return subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True).stdout.strip()


def hip_card(env):
    """Number and size in GiB of the card for the engine. (0, 0) when HIP does not answer."""
    rocm = Path(env.get("ROCM_PATH", "/opt/rocm"), "lib", "libamdhip64.so")
    library = "amdhip64_7.dll" if WINDOWS else str(rocm) if rocm.is_file() else rocm.name
    found = subprocess.run([sys.executable, "-I", "-c", CARDS, library], env=env, capture_output=True, text=True).stdout.split()
    return (int(found[0]), int(found[1]) / 2**30) if len(found) == 2 else (0, 0)


def card_gib(env):
    """Size of the card, and what the other programs hold of it now, in GiB. (0, 0) when the system does not say."""
    if not WINDOWS:
        cards = [[int(f.with_name(f"mem_info_vram_{n}").read_text()) / 2**30 for n in ("total", "used")] for f in Path("/sys/class/drm").glob("card*/device/mem_info_vram_total")]
        return max(cards, default=(0, 0))
    used = powershell("(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory | Measure-Object DedicatedUsage -Maximum).Maximum")
    return hip_card(env)[1], int(used or 0) / 2**30


def ram_gib():
    """The RAM, and what is free of it. Windows only."""
    import ctypes
    status = (ctypes.c_uint64 * 8)(64)          # MEMORYSTATUSEX: its length, then these two
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status[1] / 2**30, status[2] / 2**30


def vram_limit(env):
    """The engine fills what it may take with experts, then needs a little more. Too full, the card stops it under Linux; under Windows it reads 8 times slower."""
    size, used = card_gib(env)
    if not size:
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
    ram = 33.5 if free >= 45 else min(28, free - 8)          # IQ3_S has 33 GiB of experts. The engine takes 6 GiB more than this, and 3 more when there is room: pages of the file, which Windows takes back
    if ram < 1:
        sys.exit(f"Only {free:.0f} GiB of RAM free: close other programs, or give --ram-gib.")
    return ram


def engine_env(exe):
    """Environment of the engine: none of the NCX_ variables of this window, the right card, and under Windows the libraries it loads. AMD's driver brings amdhip64_7.dll;
    hipblas.dll and what it loads are next to the engine in the zip, and in the HIP SDK when the engine was built here."""
    if not exe.is_file():
        sys.exit(f"No engine at {exe}: " + ("take the zip, or run build.ps1 (README.md, step 1)." if WINDOWS else "run build.sh first."))
    env = {k: v for k, v in os.environ.items() if not k.startswith("NCX_")}
    if WINDOWS:
        if (exe.parent / "hipblas.dll").is_file():
            for name in "ROCBLAS_TENSILE_LIBPATH", "HIPBLASLT_TENSILE_LIBPATH":          # where another ROCm has its kernels
                env.pop(name, None)
        else:
            cache = exe.parent / "CMakeCache.txt"
            sdk = re.search(r"^CMAKE_HIP_COMPILER_ROCM_ROOT:\w+=(.+)$", cache.read_text("utf-8", "replace") if cache.is_file() else "", re.M)          # the one it was built with
            sdk = sdk[1] if sdk else env.get("HIP_PATH")
            if sdk:
                env["PATH"] = os.pathsep.join([str(Path(sdk) / "bin"), env["PATH"]])
        folders = [exe.parent, Path(env.get("SYSTEMROOT", r"C:\Windows"), "System32"), *(Path(f.strip('"')) for f in env["PATH"].split(os.pathsep) if f)]
        for name, where in ("amdhip64_7.dll", "It comes with AMD's driver: install a recent one (Adrenalin 26 or newer)."), ("hipblas.dll", "It is in the zip and in the HIP SDK."):
            if not any((f / name).is_file() for f in folders):
                sys.exit(f"{name} was not found. {where}")
    elif Path("/dev/kfd").exists() and not os.access("/dev/kfd", os.R_OK | os.W_OK):
        sys.exit("This user may not use the card. Run: sudo usermod -aG render,video $USER, then log out and in again.")
    number, size = hip_card(env)
    if WINDOWS and not size:
        sys.exit("AMD's driver finds no Radeon card. Install a recent one (Adrenalin 26 or newer), then restart the PC.")
    if number and "HIP_VISIBLE_DEVICES" not in env:          # the engine takes the first card it sees
        env["HIP_VISIBLE_DEVICES"] = str(number)
    return env


def two_files(model, drafter):
    """The model and its drafter, by default the one next to it. A link, as those of the Hugging Face cache, is not followed: the drafter is next to the link."""
    model, given = Path(os.path.abspath(model)), drafter
    drafter = Path(os.path.abspath(drafter)) if drafter else model.with_name(DRAFTER)
    for file in [model, drafter] if given else [model]:
        if not file.is_file():
            sys.exit(f"No file at {file}")
    sys.path.insert(0, str(ROOT / "terminal" / "tools"))
    from gguf_reader import GGUFFile
    try:
        gguf = GGUFFile(model)
    except ValueError as e:
        sys.exit(f"{e}. Download it again, from the link of README.md.")
    if model.stat().st_size < max(gguf.data_start + t.offset + (t.expected_bytes() or 0) for t in gguf.tensors):
        sys.exit(f"{model} is not complete: download it again.")
    if drafter.is_file():
        with open(drafter, "rb") as f:
            head = f.read(416).ljust(416, b"\xff")          # a .strata file begins with the place and the size of its six parts
        if head[:6] in (b"STRATA", b"\xff" * 6) and drafter.stat().st_size < max(sum(struct.unpack_from("<QQ", head, 32 + 64 * i)) for i in range(6)):
            sys.exit(f"{drafter} is not complete: download it again.")
    return model, drafter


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
    p.add_argument("--set", action="append", default=[], metavar="NCX_NAME=VALUE", help="a switch of the engine for this start (README.md, step 4); for several, --set before each")
    a = p.parse_args()

    exe = a.exe.resolve()
    model, drafter = two_files(a.model, a.drafter)
    env = engine_env(exe)
    ignored = [k for k in os.environ if k.startswith("NCX_")]
    if ignored:
        print(f"Of the NCX_ switches, only those of --set count. Ignored: {', '.join(ignored)}")
    look = f"import importlib.util; print(*[m for m in {PACKAGES} if not importlib.util.find_spec(m)])"          # with -I, as the server will run: it sees no package of the user's home
    missing = subprocess.run([sys.executable, "-I", "-c", look], capture_output=True, text=True).stdout.split()
    if missing:
        own = sys.prefix != sys.base_prefix          # a folder of packages of its own, not those of the system
        sys.exit(f"Python packages are missing ({', '.join(missing)}): " + (f"{sys.executable} -m pip install -r {HERE / 'requirements.txt'}" if own
                 else f"README.md, step 3, installs them in {HERE / '.venv'}. Then start this with the Python of that folder."))
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", a.port)) == 0:
            sys.exit(f"Port {a.port} is taken, maybe by a model that already runs. Another one: --port {a.port + 1}")
    wrong = [s for s in a.set if not re.fullmatch(r"NCX_[A-Z0-9_]+=.*", s)]
    if wrong:
        sys.exit(f"Not understood: {wrong[0]}. Expected: --set NCX_NAME=VALUE")

    switches = {}
    vram = vram_limit(env) if a.vram_gib is None else a.vram_gib
    ram = ram_limit() if a.ram_gib is None else a.ram_gib
    if WINDOWS:
        switches["NCX_RAM_TOTAL_GIB"] = f"{ram:.1f}"          # within --ram-gib too: what Windows does not let the engine lock. The rest of the RAM is left to the other programs
        env["LOCALAPPDATA"] = str(DATA)          # the server keeps its files here, away from an installed Strata
    switches.update(s.split("=", 1) for s in a.set)
    options = ["--kv", "bf16", "--spec", "1", "--conversation-cache-mib", "1024", "--vram-gib", f"{vram:.1f}", "--ram-gib", f"{ram:.1f}"]
    if drafter.is_file():
        options += ["--dmtp5", str(drafter)]
    else:
        print(f"Without the drafter, the model writes half as fast: put {DRAFTER} next to the model, or give --drafter.")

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
