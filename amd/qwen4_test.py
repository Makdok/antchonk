#!/usr/bin/env python3
"""Checks Qwen4-35B-A3B on your card, under Windows or Linux, and ends with a short report to paste.

  python amd/qwen4_test.py                the kernels alone, without a model: about a minute
  python amd/qwen4_test.py MODEL.gguf     the same, then the speeds and the texts, with Strata's kernels and with the new ones: about 4 minutes more

Stop the server first: the test needs the whole card. The logs stay in amd/results-<time>/. With a model, it needs the Python of QWEN4.md, step 3.
"""
import argparse
import json
import subprocess
import sys
import threading
from pathlib import Path

import qwen4_serve
import serve
import test          # the same check for Mistral 5 Nano: its report, and what it says of the computer

CHECKS = {          # what each program compares, kernel by kernel, with the same sum in plain code on the processor
    "recurrence and experts": ("layer", "check"), "the same, up to 8 tokens at once": ("layer", "bits"), "the same, for --lean": ("lean", "check"), "attention, n-grams, head": ("more",),
    "drafter": ("draft",), "cells of a long context": ("select",), "choice of a token": ("sieve",),
}
STORY = "Write a short story of about 400 words about a lighthouse keeper who finds a letter in a bottle."
PAGE = "Write a complete HTML page with a Snake game played with the keyboard: score, growing speed, replay button. Everything in one file."
FILE = "Rename the function `hip_card` to `find_card` everywhere in this file. Change nothing else. Return the whole file in one code block, without comment.\n\n```python\n"


def questions(folder):
    """Their tokens: three texts to write, and two lengths of source code to read."""
    sys.path.insert(0, str(serve.ROOT / "terminal" / "tools"))
    import strata_tokenizer
    words = folder / "pack" / "tokenizer"
    vocab, settings = (json.loads((words / f"{name}.json").read_text("utf-8")) for name in ("vocab", "tokenizer"))
    tokenizer = strata_tokenizer.Tokenizer(sorted(vocab, key=vocab.get), [m for m in (words / "merges.txt").read_text("utf-8").split("\n") if m], json.loads((words / "token_type.json").read_text()),
                                           settings.get("pre") or "qwen35", settings.get("special_ids") or None, normalizer=settings.get("normalizer"))

    def ask(text):
        return tokenizer.encode(f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", parse_special=True)
    code = tokenizer.encode((serve.ROOT / "terminal" / "serve" / "server.py").read_text("utf-8")[:200000], parse_special=False)
    return {"read 4096": code[:4096], "read 32768": code[4096:36864], "story": ask(STORY), "web page": ask(PAGE), "file rewritten": ask(FILE + (serve.HERE / "serve.py").read_text("utf-8")[:9000] + "```")}


class Engine:
    """The engine alone, without the server: one question after the other, as lines of token numbers."""

    def __init__(self, name, exe, args, env):
        self.log = test.OUT / f"{name}.log"
        with open(self.log, "wb") as log:
            self.process = subprocess.Popen([str(exe), *args, "--prompt-cache", "0", "--conversation-cache-mib", "0", "--serve"], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                            text=True, encoding="utf-8", errors="replace", bufsize=1)
        self.guard = threading.Timer(300, self.process.kill)          # a card that hangs must not hang the test
        self.guard.daemon = True
        self.guard.start()
        self.until("READY")

    def until(self, *ends):
        lines = []
        for line in self.process.stdout:
            lines.append(line.rstrip("\n"))
            if lines[-1].startswith(ends):
                return lines
            if lines[-1].startswith("ERR"):
                break
        self.process.kill()
        test.say(test.stopped(self.process.wait(), "\n".join([self.log.read_text("utf-8", "replace"), *lines[-1:]])))
        sys.exit(f"The logs are in {test.OUT}")

    def ask(self, tokens, n, temperature=0):
        """What it wrote, and its speeds: reading, writing."""
        draw = "temperature=1.0 top_p=0.95 top_k=20 seed=7 " if temperature else ""
        self.process.stdin.write(f"GEN {n} {draw}{','.join(map(str, tokens))}\n")
        self.process.stdin.flush()
        *lines, done = self.until("DONE ")
        wrote, done = [int(line[2:]) for line in lines if line.startswith("T ")], done.split()
        return wrote, int(done[2]) / max(float(done[3]), 1e-3) * 1e3, (len(wrote) - 1) / max(float(done[4]), 1e-3) * 1e3

    def stop(self):
        self.process.stdin.write("QUIT\n")
        self.process.stdin.flush()
        self.process.wait()
        self.guard.cancel()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path, nargs="?", help="Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf, to measure the speeds and compare the texts")
    p.add_argument("--exe", type=Path, default=qwen4_serve.ENGINE, help="another engine")
    p.add_argument("--gen", type=int, default=400, help="tokens to write in each measure (default: 400)")
    a = p.parse_args()
    exe = a.exe.resolve()
    files = qwen4_serve.two_files(a.model) if a.model else None
    env, switches = qwen4_serve.engine_env(exe)
    test.OUT.mkdir()

    print("[1] kernels, no model", flush=True)
    said, bad = [], 0
    for what, (name, *args) in CHECKS.items():
        program = exe.with_name(f"q4r-{name}{exe.suffix}")
        try:
            run = subprocess.run([str(program), *args], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
            out, code = run.stdout + run.stderr, run.returncode
        except subprocess.TimeoutExpired:
            out, code = "", "after 10 minutes"
        except OSError as e:
            sys.exit(f"{program.name} did not start: {e}. Smart App Control or an antivirus may have refused it.")
        said.append(f"== {name} {' '.join(args)}\n{out}")
        good = not code and "ALL GOOD" in out
        bad += not good
        print(f"  {what:34}{'good' if good else 'ERROR: ' + next((line.strip() for line in out.splitlines() if 'ERROR' in line), test.stopped(code, out))}", flush=True)
    (test.OUT / "kernels.txt").write_text("\n".join(said), encoding="utf-8")
    card, used = serve.card_gib(env)
    test.say(f"card:    {card:.0f} GiB, {used:.1f} of them held by other programs")
    test.say(f"system:  {test.computer()}")
    test.say(f"program: {test.program(exe)}")
    test.say(f"kernels: {'ALL GOOD' if not bad else f'{bad} of {len(CHECKS)} checks failed, see kernels.txt'}")
    if bad:
        test.say("speed:   not measured")
        sys.exit(1)
    if not files:
        print(f"\nReport: {test.OUT / 'report.txt'}. With the model file as argument, the speeds are measured too.")
        return

    folder = qwen4_serve.prepared(files[0])
    asked = questions(folder)
    chosen = qwen4_serve.choose(env, True, 65536)
    columns = [*list(asked)[:2], *(f"{name}, {t}" for t in (0, 1) for name in list(asked)[2:])]
    test.say()
    test.say(f"model:   {files[0].name}, {files[0].stat().st_size} bytes")
    test.say(f"reading: {chosen[3]} tokens at a time, {'with buffers of its own' if chosen[1] else 'in the place of some experts, which come back from ' + ('the RAM' if chosen[2] else 'the file')}")
    heads = [(*what.split(" "), "")[:2] + (temperature,) for what, _, temperature in (c.partition(", ") for c in columns)]          # three short lines: a window has 120 columns
    for title, head in zip(("tokens per second", "", "temperature"), zip(*heads)):
        test.say(f"{title:24}" + "".join(f"{h:>10}" for h in head))
    texts = {}
    for label, name, drafter, other in (("new kernels", "new", True, {}), ("the same, no drafter", "new-single", False, {}), ("the same, --lean", "new-lean", True, {"STRATA_Q4R_LEAN": str(qwen4_serve.LEAN)}),
                                        ("Strata's kernels", "strata", True, {"STRATA_Q4R": "0"})):
        print(f"[2] {label} ...", flush=True)
        engine = Engine(name, exe, qwen4_serve.engine_args(files, folder, drafter, *chosen), {**env, **switches, **other})
        engine.ask(asked["story"], 64)          # the first one warms the kernels up
        figures, texts[name] = [], []
        for c in columns:
            what, _, temperature = c.partition(", ")
            wrote, reading, writing = engine.ask(asked[what], a.gen if temperature else 1, int(temperature or 0))
            figures.append(writing if temperature else reading)
            if temperature:
                texts[name].append(wrote)
        engine.stop()
        test.say(f"{label:24}" + "".join(f"{f:>10.0f}" for f in figures))
    same = sum(x == y for x, y in zip(texts["new"], texts["new-single"]))
    test.say(f"text:    with and without the drafter, {same} texts of {len(texts['new'])} are the same, word for word")
    first = [next((i for i, (x, y) in enumerate(zip(new, old)) if x != y), min(len(new), len(old))) for new, old in zip(texts["new"][:3], texts["strata"][:3])]
    test.say(f"text:    at temperature 0, the first {first[0]}, {first[1]} and {first[2]} tokens are those of Strata's kernels")
    path = [line.partition(": ")[2] for line in (test.OUT / "new.log").read_text("utf-8", "replace").splitlines() if line.startswith("strata q4radeon: the windows")]
    test.say(f"path:    {path[0] if path else 'NOT the new one: see new.log'}")
    print("\nPlease paste this back:\n\n" + (test.OUT / "report.txt").read_text("utf-8"))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(f"\nStopped. The logs are in {test.OUT}")
