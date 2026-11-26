#!/usr/bin/env python3
"""Copy results from the Pod to this Mac (runs on the Mac, stdlib only).

Usage: python3 sync_from_pod.py <ssh-user@ssh.runpod.io> [--loop SECONDS] [--until-done]
                                [--until-runs run1,run2,...]   (stop once each runs/X/DONE is synced)

Mirrors the Pod's tokenizer, checkpoints, logs and eval outputs into ./results/.
Only files that are new or changed (by size) are fetched. Runpod's SSH proxy has no
scp, so files travel as base64 text through an interactive SSH session.
"""
import base64
import json
import os
import subprocess
import sys
import time

REMOTE_DIR = "/workspace/TinyStory-runpod"
LOCAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
KEY = os.path.expanduser("~/.ssh/id_ed25519")
FIND = ("{ find data/tokenizer.json runs eval -type f ! -path 'runs/s7/*' "
        "! -name '*.tmp*' ! -name resume.pt ! -name '*.npz' -printf '%s %T@ %p\\n'; "
        "find . -maxdepth 1 -name '*.log' -printf '%s %T@ %P\\n'; } 2>/dev/null")
MANIFEST = os.path.join(LOCAL_DIR, ".manifest.json")   # remote size + mtime of each synced file


def remote(host, script):
    """Run shell lines on the Pod through the PTY-only proxy; return stdout lines."""
    cmd = ["ssh", "-tt", "-o", "ConnectTimeout=20", "-o", "BatchMode=yes", "-i", KEY, host]
    full = f"stty -echo; cd {REMOTE_DIR}\n{script}\nexit\n"
    out = subprocess.run(cmd, input=full.encode(), capture_output=True, timeout=3600).stdout
    return out.decode(errors="replace").replace("\r", "").split("\n")


def between(lines, start, end):
    """Collect lines between two marker lines (markers printed by echo, not the echoed command)."""
    blocks, cur, name = {}, None, None
    for ln in lines:
        if ln.startswith(start + " "):
            name, cur = ln[len(start) + 1:], []
        elif ln == end and cur is not None:
            blocks[name] = cur
            cur = None
        elif cur is not None:
            cur.append(ln)
    return blocks


def sync_once(host):
    lines = remote(host, f"echo __LIST__ x; {FIND}; echo __END__")
    listing = between(lines, "__LIST__", "__END__").get("x", [])
    # Compare size AND modification time: a file overwritten in place (e.g. ckpt.pt,
    # the best-so-far checkpoint) keeps the same size, so size alone misses updates.
    manifest = json.load(open(MANIFEST)) if os.path.exists(MANIFEST) else {}
    want = []
    for ln in listing:
        parts = ln.strip().split(" ", 2)
        if len(parts) != 3 or not parts[0].isdigit():
            continue
        size, mtime, path = int(parts[0]), parts[1], parts[2]
        local = os.path.join(LOCAL_DIR, path)
        if not os.path.exists(local) or manifest.get(path) != [size, mtime]:
            want.append((path, size, mtime))
    for path, size, mtime in want:   # one session per file keeps memory use bounded
        out = remote(host, f"echo __FILE__ {path}; base64 -w 76 {path}; echo __EOF__")
        data = between(out, "__FILE__", "__EOF__").get(path)
        if data is None:
            print(f"  ! failed {path}")
            continue
        blob = base64.b64decode("".join(data))
        if len(blob) != size and not path.endswith((".csv", ".log")):  # logs may grow mid-copy
            print(f"  ! size mismatch {path} ({len(blob)} != {size}), will retry")
            continue
        local = os.path.join(LOCAL_DIR, path)
        os.makedirs(os.path.dirname(local), exist_ok=True)
        with open(local + ".tmp", "wb") as f:
            f.write(blob)
        os.replace(local + ".tmp", local)
        manifest[path] = [size, mtime]
        with open(MANIFEST, "w") as f:
            json.dump(manifest, f)
        print(f"  synced {path} ({len(blob) / 1e6:.1f} MB)")
    return want


def pipeline_done():
    p = os.path.join(LOCAL_DIR, "pipeline.log")
    return os.path.exists(p) and "PIPELINE DONE" in open(p, errors="replace").read()


if __name__ == "__main__":
    host = sys.argv[1]
    loop = int(sys.argv[sys.argv.index("--loop") + 1]) if "--loop" in sys.argv else 0
    until_done = "--until-done" in sys.argv
    until_runs = sys.argv[sys.argv.index("--until-runs") + 1].split(",") if "--until-runs" in sys.argv else []
    if until_runs:
        until_done = True
        pipeline_done = lambda: all(os.path.exists(os.path.join(LOCAL_DIR, "runs", r, "DONE")) for r in until_runs)
    while True:
        print(time.strftime("[%H:%M:%S] sync"), flush=True)
        try:
            sync_once(host)
        except Exception as e:          # Pod unreachable etc.: keep what we have, try again
            print(f"  ! sync error: {e}")
        if until_done and pipeline_done():
            sync_once(host)             # final pass
            print("pipeline finished; final sync done")
            break
        if not loop:
            break
        time.sleep(loop)
