#!/usr/bin/env python3
"""Checks the engine on your card, under Windows or Linux, and ends with a short report to paste.

  python amd/test.py                the kernels alone, without a model: less than a minute
  python amd/test.py MODEL.gguf     the same, then the speeds and the text, with Strata's kernels and with the new ones: about 10 minutes more

Stop the server first: the test needs the whole card. The logs stay in amd/results-<time>/. Needs nothing but Python and the engine.
"""
import argparse
import hashlib
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import serve

HERE = serve.HERE
OUT = HERE / time.strftime("results-%Y%m%d-%H%M%S")
READS = 4096, 32768          # tokens


def say(line=""):
    """One line of the report."""
    print(line, flush=True)
    with open(OUT / "report.txt", "a", encoding="utf-8") as report:
        report.write(line + "\n")


def find(pattern, text, default=""):
    found = re.search(pattern, text, re.M)
    return found[1].strip() if found else default


def computer():
    if serve.WINDOWS:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            processor = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        build = sys.getwindowsversion().build
        driver = " ".join(serve.powershell("(Get-CimInstance Win32_VideoController | Where-Object Name -match 'AMD|Radeon').DriverVersion").split())
        system, ram = f"Windows {11 if build >= 22000 else 10} build {build}, driver {driver or '?'}", serve.ram_gib()[0]
    else:
        processor = find(r"^model name\s*:(.*)", Path("/proc/cpuinfo").read_text(), "?")
        rocm = Path(os.environ.get("ROCM_PATH", "/opt/rocm"), ".info", "version")
        system, ram = f"Linux {platform.release()}, ROCm {rocm.read_text().strip() if rocm.is_file() else '?'}", os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    return f"{system}, {processor}, {ram:.0f} GiB of RAM"


def program(exe):
    """Its hash, and where it comes from: version.txt in the zip, else the commit of this folder."""
    zipped = exe.parent / "version.txt"
    try:
        origin = zipped.read_text("utf-8").strip() if zipped.is_file() else "commit " + subprocess.run(
            ["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        origin = "commit ?"
    return f"{hashlib.sha256(exe.read_bytes()).hexdigest()[:12]}, {origin}"


def stopped(code, log):
    lines = log.strip().splitlines()
    return f"stopped ({hex(code & 0xFFFFFFFF) if isinstance(code, int) and abs(code) > 255 else code}): {lines[-1][:300] if lines else 'nothing in the log'}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path, nargs="?", help="the model file, to measure the speeds and compare the texts")
    p.add_argument("--drafter", type=Path, help=f"{serve.DRAFTER} (default: the one next to the model)")
    p.add_argument("--exe", type=Path, default=serve.ENGINE, help="another engine")
    p.add_argument("--ctx", type=int, default=131072, help="context in tokens (default: 131072)")
    p.add_argument("--gen", type=int, default=200, help="tokens to write in each measure (default: 200)")
    p.add_argument("--vram-gib", type=float, help="memory of the card for the engine (default: as serve.py)")
    p.add_argument("--ram-gib", type=float, help="RAM for the experts (default: as serve.py)")
    a = p.parse_args()
    exe = a.exe.resolve()
    if a.model:
        a.model, drafter = serve.two_files(a.model, a.drafter)
    env = serve.engine_env(exe)
    OUT.mkdir()

    print("[1] kernels, no model", flush=True)
    with open(OUT / "kernels.txt", "w", encoding="utf-8") as out, open(OUT / "kernels.err", "wb") as err:
        try:
            test = subprocess.Popen([str(exe), "hiptest", "--exact", "--json", str(OUT / "kernels.json")], env=env, stdout=subprocess.PIPE, stderr=err, text=True, encoding="utf-8", errors="replace")
        except OSError as e:
            sys.exit(f"The engine did not start: {e}. Smart App Control or an antivirus may have refused it.")
        with test:
            for line in test.stdout:
                print(line, end="", flush=True)
                out.write(line)
    kernels = (OUT / "kernels.txt").read_text("utf-8")
    say(f"card:    {find(r'^Card: (.*)', kernels, '?')}")
    say(f"system:  {computer()}")
    say(f"program: {program(exe)}")
    say(f"kernels: {find(r'^(VERDICT.*)', kernels) or stopped(test.returncode, (OUT / 'kernels.err').read_text('utf-8', 'replace'))}")
    if test.returncode:
        say("speed:   not measured")
        sys.exit(1)
    if not a.model:
        print(f"\nReport: {OUT / 'report.txt'}. With the model file as argument, the speeds are measured too.")
        return

    vram = serve.vram_limit(env) if a.vram_gib is None else a.vram_gib
    ram = serve.ram_limit() if a.ram_gib is None else a.ram_gib
    options = ["--vram-gib", f"{vram:.1f}", "--ram-gib", f"{ram:.1f}"]
    if serve.WINDOWS:
        env["NCX_RAM_TOTAL_GIB"] = f"{ram:.1f}"          # as serve.py
    env |= {"NCX_OVERLAP": "1", "NCX_SH_EARLY": "1"}          # for Strata's kernels: what rdna3-moe-tuning sets. The new ones set them, and others, by themselves

    def engine(name, r3, command, *words, **switches):
        """One run, with Strata's kernels (r3 = 0) or the new ones: what it wrote, its log, its exit code."""
        line = [str(exe), command, "--model", str(a.model), "--ctx", str(a.ctx), "--prompts", str(HERE / "prompts.json"), *options, *words]
        with open(OUT / f"{name}.txt", "wb") as out, open(OUT / f"{name}.log", "wb") as log:
            try:
                code = subprocess.run(line, env={**env, "NCX_R3": str(r3), **switches}, stdout=out, stderr=log, timeout=900).returncode
            except subprocess.TimeoutExpired:
                code = "after 15 minutes"
        return *((OUT / f"{name}{end}").read_text("utf-8", "replace") for end in (".txt", ".log")), code

    def must(*args):
        out, log, code = engine(*args)
        if code:
            say(stopped(code, log))
            sys.exit(f"The logs are in {OUT}")
        return out, log

    def speed(label, name, r3):
        print(f"[2] {label} ...", flush=True)
        _, log = must(name, r3, "bench", "--ids", ",".join(map(str, (2048, *READS))), "--gen", str(a.gen), "--out", str(OUT / f"{name}.json"))          # 2048 warms the kernels up: not reported
        figures = [find(rf"^\[bench\] prefill {n} tokens: .* = ([\d.]+) tok", log, "?") for n in READS] + [find(r"^\[bench\] decode .* = ([\d.]+) tok", log, "?")]
        say(f"{label:24}" + "".join(f"{f:>13}" for f in figures))

    def draft(label, name, temperature, **switches):
        draw = ["--temp", "1", "--seed", "1"] if temperature else []
        # NCX_READ_CPU=0: short prompts are read by the card alone, so that a text can be written twice and compared
        out, log, code = engine(name, 1, "spec2", "--dmtp5", str(drafter), "--gen", str(a.gen), *draw, NCX_READ_CPU="0", **switches)
        found = re.findall(r"^SPEC2 (short|long) .*\| spec [^(]*\(([\d.]+) t/s\).*identical ([A-Z]+)", out, re.M)
        say(f"{label}: " + ("the drafter was not loaded" if "drafter failed to load" in log else ", ".join(f"{prompt} prompt {rate} (same text: {same})" for prompt, rate, same in found)))
        if code:
            say(f"  {stopped(code, log)}")
        return not code

    def text(name, r3):
        return find(r"^GEN .* tok/s\) :(.*)", must(name, r3, "gen", "--first-prompt", "1", "--max-prompts", "1", "--gen", "64")[0]).split()

    say()
    say(f"model:   {a.model.name}, {a.model.stat().st_size} bytes, options: {' '.join(options)}")
    say(f"{'tokens per second':24}" + "".join(f"{f'read {n}':>13}" for n in READS) + f"{'one by one*':>13}")
    speed("new kernels, 1", "new-1", 1)
    speed("Strata 0.2.40's kernels", "old-1", 0)
    speed("new kernels, 2", "new-2", 1)
    say("* written one token at a time, without the drafter")
    if drafter.is_file():
        for t in 0, 1:
            print(f"[3] writing with the drafter, temperature {t} ...", flush=True)
            # the new way needs three queues that run side by side: if it stops, the same thing layer by layer tells where the fault is
            if not draft(f"with the drafter, temperature {t}", f"draft-{t}", t):
                draft("  with NCX_R3_AHEAD=0", f"draft-{t}-layers", t, NCX_R3_AHEAD="0")
    else:
        say(f"no drafter at {drafter}: writing with it is not measured")
    print("[4] text written after 32,800 tokens, with both sets of kernels ...", flush=True)
    old, new = text("old-text", 0), text("new-text", 1)
    same = next((i for i, (x, y) in enumerate(zip(old, new)) if x != y), min(len(old), len(new)))
    say(f"text:    {same} of the first 64 tokens in a row are the same with both")
    logs = {f.name: f.read_text("utf-8", "replace") for f in OUT.glob("*.log")}
    paths = {m.strip() for name, log in logs.items() if name.startswith(("draft-0", "new-1")) for m in re.findall(r"(?:decode|KV cache): [a-z][^(\n]*|NCX_R3_[A-Z_]*: [^(\n]*", log)}
    say("paths:   " + " | ".join(sorted(paths)))
    say("memory:  " + find(r"(GPU used [\d.]+ GiB of [\d.]+ GiB)", logs["new-1.log"], "?"))
    print("\nPlease paste this back:\n\n" + (OUT / "report.txt").read_text("utf-8"))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(f"\nStopped. The logs are in {OUT}")
