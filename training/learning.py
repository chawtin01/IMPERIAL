"""Turns the chats IMPERIAL shares for learning (Settings › Bigger brains › Learn from my chats) into training data.

Usage: python training/learning.py learning/*.json -o learned.jsonl
The shared chats sit in a private dataset on the user's Hugging Face account, and the output goes to the private
Kaggle dataset: neither ever comes into this public repository. The weekly "Opal learns" workflow runs this,
prints only counts, and retrains Opal-2.

Only replies from open brains whose terms allow training on what they write are kept (never Gemini, Llama, Claude
or GPT), replies the user redid or edited are already gone from the chats, and chats about private matters are
left out, as they were from the first real chats.
"""

import argparse, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from real_chats import examples

# Brains whose licences let their replies train another model.
ALLOWED = re.compile(r"qwen|gpt-oss|deepseek|glm|kimi|nemotron|minimax|mistral", re.I)
# Chats that touch these stay out of training altogether.
PRIVATE = re.compile(r"\b(girlfriend|boyfriend|crush|dating|tinder|hinge|my ex|police|arrest|theft|stole|court|"
                     r"sex|sexual|pregnan|diagnos|therap|medication|password|bank details|pin number)\w*", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundles", nargs="*")
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()
    seen, out, skipped, rejected = set(), [], 0, 0
    args.bundles = [p for p in args.bundles if Path(p).is_file()]
    # Newest first, so a chat shared again after it grew is read in its latest form.
    for path in sorted(args.bundles, reverse=True):
        bundle = json.load(open(path))
        memories = [m for m in bundle.get("memories", []) if len(m) > 3][:8]
        chats = []
        for chat in bundle.get("chats", []):
            if PRIVATE.search(" ".join(m.get("content", "") for m in chat["messages"]) + " " + chat.get("title", "")):
                skipped += 1
            else:
                chats.append(chat)
        out += examples(chats, bundle.get("feelings", []), memories, seen, allow=ALLOWED)
        rejected += len(bundle.get("rejected", []))
    with open(args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # Counts only: this runs where anyone can read the log.
    print(f"{len(args.bundles)} shares, {len(out)} replies to learn from, {skipped} private chats left out, {rejected} redone replies noted")


if __name__ == "__main__":
    main()
