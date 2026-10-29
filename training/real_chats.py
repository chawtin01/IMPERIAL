"""Turns IMPERIAL backups into training conversations from the user's real chats with Opal.

Usage: python training/real_chats.py backup1.json [backup2.json ...] -o real.jsonl
Real chats are private: the output never goes in this public repository. It's uploaded to a private
Kaggle dataset for training instead.
"""

import argparse, datetime, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from compact_prompt import compact_prompt
from generate import BANNED, SIGN_OFF, opening

SKIP_BRAINS = ("mainframe",)  # canned messages, not Opal's own words
WINDOW = 6  # messages of context per example, ending with Opal's reply


def load(path, key):
    v = json.load(open(path))["data"].get(key)
    return json.loads(v) if isinstance(v, str) else (v or [])


def good_reply(m):
    c = m["content"].strip()
    if not c or c.startswith("*") or not m.get("brain") or any(b in m["brain"] for b in SKIP_BRAINS):
        return False
    if BANNED.search(c) or SIGN_OFF.search(c[-120:]) or len(c.split()) > 260:
        return False
    return True


def feeling_for(m, feelings):
    """The emotion Opal logged as she finished this reply, if any."""
    at = m.get("at")
    if not at:
        return None
    near = [f for f in feelings if -10000 <= f["at"] - at <= 180000]
    return min(near, key=lambda f: abs(f["at"] - at)) if near else None


def examples(chats, feelings, memories, seen, allow=None):
    """Training conversations from chats: each ends with one of Opal's replies, with the few messages before it.
    allow, if given, keeps only replies from brains whose label matches it."""
    out = []
    for chat in chats:
        if chat.get("locked"):
            continue
        msgs = [m for m in chat["messages"] if not m.get("hidden") and m.get("content")]
        for i, m in enumerate(msgs):
            if m["role"] != "assistant" or i == 0 or msgs[i - 1]["role"] != "user" or not good_reply(m):
                continue
            if allow and not allow.search(m.get("brain", "")):
                continue
            if len(msgs[i - 1]["content"]) > 700:  # long pastes teach nothing about conversation
                continue
            key = (msgs[i - 1]["content"][:100], m["content"][:100])
            if key in seen:
                continue
            seen.add(key)
            window = msgs[max(0, i - WINDOW + 1): i + 1]
            while window[0]["role"] != "user":
                window = window[1:]
            feel = feeling_for(m, feelings)
            reply = m["content"].strip() + (f"\n[[feel: {feel['emotion']} | {feel['why']}]]" if feel else "")
            when = datetime.datetime.fromtimestamp((m.get("at") or 1793000000000) / 1000)
            turns = [{"role": x["role"], "content": x["content"].strip()[:1500]} for x in window[:-1]]
            out.append({"scenario": "real chat", "chat": chat.get("title", ""), "messages":
                        [{"role": "system", "content": compact_prompt(when.strftime("%A %-d %B %Y at %H:%M"), memories)}]
                        + turns + [{"role": "assistant", "content": reply}]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("backups", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()
    seen, out = set(), []
    for path in args.backups:
        memories = [m for m in load(path, "memories") if len(m) > 3][:8]
        out += examples(load(path, "chats"), load(path, "feelings"), memories, seen)
    with open(args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tagged = sum(1 for r in out if "[[feel:" in r["messages"][-1]["content"])
    print(f"{len(out)} examples from real chats ({tagged} with Opal's logged feeling) -> {args.out}")


if __name__ == "__main__":
    main()
