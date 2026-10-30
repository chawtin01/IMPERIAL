"""Scores what Opal is given to read, separately from what she writes, so a bad answer can be blamed on the right part.

For each task with evidence (the long book and the memories that change), builds the context the app would send under
each architecture and checks two things, with no brain and no API key:
  found   every piece of evidence the answer needs is in the context
  clean   no fact that's no longer true is among her current memories

Usage: python bench/retrieval.py [--room 12000 --room 120000 --room 2000]
"""

import argparse, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import mind  # noqa: E402
from tasks import DEFAULT_MEMORIES, TASKS  # noqa: E402

ROOMS = {12000: "Groq (12,000 characters)", 120000: "NVIDIA (120,000 characters)", 2000: "phone (2,000 characters)"}


def context(task, arch, room):
    log = task.get("memory_log") or [[None, m] for m in task.get("memories", DEFAULT_MEMORIES)]
    parts = mind({"op": "context", "arch": arch, "query": task["messages"][-1]["content"], "memory_log": log,
                  "compact": room <= 2000, "file": list(task["file"]) if task.get("file") else None, "room": room})
    return parts["memories"], parts["files"]


def score(task, arch, room):
    memories, files = context(task, arch, room)
    current = re.split(r"\nNo longer true", memories)[0]
    found = all(re.search(rx, memories + files) for rx in task.get("evidence", []))
    clean = not any(re.search(rx, current) for rx in task.get("stale", []))
    return found, clean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--room", type=int, action="append")
    args = ap.parse_args()
    tasks = [t for t in TASKS if t.get("evidence")]
    lines = ["| Brain's room | Task | Before: found | Before: clean | After: found | After: clean |", "| --- | --- | --- | --- | --- | --- |"]
    totals = {}
    for room in args.room or list(ROOMS):
        for task in tasks:
            if room <= 2000 and task.get("file"):
                continue  # the phone isn't sent long files
            row = []
            for arch in ("baseline", "smart"):
                found, clean = score(task, arch, room)
                t = totals.setdefault((room, arch), [0, 0, 0, 0])
                t[0] += found
                t[1] += 1
                if task.get("stale"):
                    t[2] += clean
                    t[3] += 1
                row += ["yes" if found else "**no**", ("yes" if clean else "**no**") if task.get("stale") else "–"]
            lines.append(f"| {ROOMS.get(room, room)} | {task['id']} | " + " | ".join(row) + " |")
    print("\n".join(lines) + "\n")
    print("| Brain's room | Before: evidence found | Before: no stale facts | After: evidence found | After: no stale facts |")
    print("| --- | --- | --- | --- | --- |")
    for room in args.room or list(ROOMS):
        b, s = totals[(room, "baseline")], totals[(room, "smart")]
        print(f"| {ROOMS.get(room, room)} | {b[0]}/{b[1]} | {b[2]}/{b[3]} | {s[0]}/{s[1]} | {s[2]}/{s[3]} |")


if __name__ == "__main__":
    main()
