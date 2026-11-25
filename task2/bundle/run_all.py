#!/usr/bin/env python3
"""Sequential scheduler for the T2 final-training bundle (Colab).

Reads run_config.json (next to this file), runs every enabled model's
command in order, logs stdout/stderr to {drive_dir}/logs/{name}.log and
writes {drive_dir}/status.json at the end.

Uses only the Python standard library. No paths are hard-coded; everything
comes from run_config.json.
"""
import datetime
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "run_config.json")
RESUME_FLAG = "--resume"  # train_t2.py: --resume takes a checkpoint path (argparse type=Path)
CHECKPOINT_NAME = "last_checkpoint.pth"  # written by train_t2.py into its run dir
WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")


def now_iso():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def load_config():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


def resolve_drive_dir(cfg):
    """drive_dir from run_config.json. Colab (/content/...) and Windows (X:\\... or X:/...) paths are kept as-is."""
    raw = cfg.get("drive_dir")
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("run_config.json must set a non-empty drive_dir")
    if raw.startswith("/content/") or WINDOWS_DRIVE_RE.match(raw):
        return raw
    raise ValueError(f"run_config.json drive_dir must start with /content/ or a Windows drive letter: {raw!r}")


def todo_models(cfg):
    """Return names of enabled models whose command contains 'TODO'."""
    bad = []
    for m in cfg["models"]:
        if not m.get("enabled", True):
            continue
        if any("TODO" in str(tok) for tok in m.get("command", [])):
            bad.append(m["name"])
    return bad


def build_command(model, checkpoint_dir):
    cmd = list(model["command"])
    # Resume only when this model already has a resumable checkpoint.
    # train_t2.py's --resume takes a path, so pass the checkpoint file explicitly.
    last = os.path.join(checkpoint_dir, CHECKPOINT_NAME)
    if os.path.isfile(last) and RESUME_FLAG not in cmd:
        cmd += [RESUME_FLAG, last]
    return cmd


def main():
    cfg = load_config()

    pending = todo_models(cfg)
    if pending:
        print("run_config.json 仍有未確認的指令（TODO），未執行任何模型：")
        for name in pending:
            print("  - " + name)
        sys.exit(1)

    deadline = datetime.datetime.fromisoformat(cfg["deadline"])
    drive_dir = resolve_drive_dir(cfg)
    log_dir = os.path.join(drive_dir, "logs")
    ckpt_root = os.path.join(drive_dir, "checkpoints")
    os.makedirs(log_dir, exist_ok=True)

    status = {"started": now_iso(), "deadline": cfg["deadline"], "models": {}}
    stopped = False

    for model in cfg["models"]:
        name = model["name"]
        entry = {"start": None, "end": None, "status": None}

        if not model.get("enabled", True):
            entry["status"] = "disabled"
            status["models"][name] = entry
            continue

        if stopped or datetime.datetime.now().astimezone() > deadline:
            stopped = True
            entry["status"] = "skipped_deadline"
            status["models"][name] = entry
            print(f"[{now_iso()}] {name}: 已超過 deadline，略過")
            continue

        ckpt_dir = os.path.join(ckpt_root, name)
        cmd = build_command(model, ckpt_dir)
        entry["start"] = now_iso()
        print(f"[{entry['start']}] {name}: {' '.join(cmd)}")

        log_path = os.path.join(log_dir, f"{name}.log")
        try:
            with open(log_path, "a", encoding="utf-8") as log:
                log.write(f"\n===== {entry['start']} START {' '.join(cmd)} =====\n")
                log.flush()
                proc = subprocess.run(
                    cmd,
                    cwd=HERE,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                rc = proc.returncode
                log.write(f"===== {now_iso()} EXIT {rc} =====\n")
        except OSError as exc:
            rc = -1
            with open(log_path, "a", encoding="utf-8") as log:
                log.write(f"===== {now_iso()} LAUNCH ERROR {exc} =====\n")

        entry["end"] = now_iso()
        entry["exit_code"] = rc
        entry["status"] = "done" if rc == 0 else "failed"
        status["models"][name] = entry
        print(f"[{entry['end']}] {name}: {entry['status']} (exit {rc})")

    status["finished"] = now_iso()
    os.makedirs(drive_dir, exist_ok=True)
    with open(os.path.join(drive_dir, "status.json"), "w", encoding="utf-8") as f:
        json.dump(status, f, ensure_ascii=False, indent=2)
    print(f"狀態已寫入 {os.path.join(drive_dir, 'status.json')}")


if __name__ == "__main__":
    main()
