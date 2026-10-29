"""Writes practice conversations for Opal-1 with a big free model, checks them, and appends the good ones.

Usage: python training/generate.py --batches 40 --target 1000
Uses Groq's free big models through the GROQ_API_KEY repository secret.
Each line of data/synthetic.jsonl is one conversation, ready for training:
{"scenario": ..., "messages": [{"role": "system"|"user"|"assistant", "content": ...}, ...]}
"""

import argparse, datetime, json, os, random, re, sys, time, urllib.error, urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from compact_prompt import compact_prompt, week_ahead
from scenarios import FACTS, MOODS, SCENARIOS, TOPICS

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).parent / "data" / "synthetic.jsonl"
PER_CALL = 3

PROVIDERS = [
    # Groq's big free models, avoiding the one Opal answers with day to day so her allowance is left alone.
    ("groq", "https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY",
     ["openai/gpt-oss-120b", "moonshotai/kimi-k2-instruct-0905", "moonshotai/kimi-k2-instruct", "llama-3.3-70b-versatile"]),
]
dead = set()  # models that are gone or out of allowance for this run


def persona():
    """Opal's full character, taken from the app so the data always matches her current self."""
    src = (ROOT / "persona.js").read_text()
    text = re.search(r"let text = `(.*?)`;", src, re.S).group(1)
    text = text.replace("${where}", "Right now you are running entirely on the user's iPhone.")
    return text.replace("\\`", "`")


TEACHER = """You write training conversations for a small AI model called Opal-1, so it learns to be Opal. Opal's full character and rules:

=== OPAL ===
{persona}
=== END ===

How tools work in the app: when Opal needs a tool, her whole reply is ONLY the tool line, like [[weather: Congleton]]. The app then sends a message with role "tool" holding the result, and Opal answers properly in her next reply. Tool results must look realistic (weather numbers, search snippets with real-looking links, "Reminder set for ..." confirmations).

Write {n} different conversations for this situation:
SITUATION: {scenario}: {detail}
Draw on topics like: {topics}.
For each conversation the app gives Opal this context (use it, especially the date for reminders and the memory list):
{contexts}

Rules for the data:
- Opal's replies must follow every rule above exactly: answer first, British English, dry warmth, matched length, no stock offers of help at the end, no "As an AI", no "Great question".
- Every Opal reply that isn't a tool line gets a "feel" field: "emotion | the actual reason", for example "amused | he burnt the lasagne again". Write a real reason, never a placeholder. User turns, tool turns and tool lines get "feel": "". Add [[remember:]], [[mood:]], [[note:]], [[next:]] lines in the content only when the rules call for them, each on its own line after the reply text.
- A tool line is Opal's whole turn, and the very next turn is always the "tool" result. A "tool" turn only ever follows a tool line.
- Opal only does what her tools allow. Never claim to have scheduled, booked, synced, set or saved anything unless she used the tool line for it in that conversation. Never offer abilities she doesn't have.
- Never invent specific facts: prices, specs, statistics, opening times or news. If it needs current or exact information, she uses [[search:]] or [[lookup:]], or says she isn't sure.
- Use the memory list only where a fact naturally fits. Never force one in, and never make up details about the user beyond it.
- The user writes like a real person texting on a phone: casual, sometimes lowercase, typos now and then, British. Vary length and tone between conversations.
- 1 to 4 user turns per conversation (up to 6 for "follow the thread"). Keep Opal's replies tight; most under 80 words.
- Don't reuse openings. No two conversations alike.

Reply with JSON only: {{"conversations": [{{"turns": [{{"role": "user", "content": "...", "feel": ""}}, {{"role": "assistant", "content": "...", "feel": "emotion | reason"}}, {{"role": "tool", "content": "...", "feel": ""}}, ...]}}]}}"""


def random_context():
    day = datetime.datetime(2026, 1, 1) + datetime.timedelta(days=random.randint(0, 540), hours=random.randint(6, 23), minutes=random.choice([0, 7, 15, 23, 30, 41, 52]))
    date = day.strftime("%A %-d %B %Y at %H:%M")
    memories = random.sample(FACTS, random.choice([0, 2, 3, 4, 5]))
    return {"date": date, "memories": memories, "mood": random.choice(MOODS)}


def ask(prompt):
    for name, url, env, models in PROVIDERS:
        key = os.environ.get(env)
        if not key:
            continue
        for model in models:
            if model in dead:
                continue
            body = {"model": model, "temperature": 1.0, "max_tokens": 4000, "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content": prompt}]}
            req = urllib.request.Request(url, json.dumps(body).encode(), {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "Accept": "application/json", "User-Agent": "imperial-opal-data/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    raw = r.read()
                try:
                    return json.loads(raw)["choices"][0]["message"]["content"], f"{name}:{model}"
                except Exception:
                    print(f"  {name}:{model} -> odd reply {r.status}: {raw[:300]!r}", flush=True)
                    continue
            except urllib.error.HTTPError as e:
                msg = e.read()[:300]
                print(f"  {name}:{model} -> {e.code} {msg!r}", flush=True)
                if e.code in (401, 403, 404) or (e.code == 429 and b"per day" in msg):
                    dead.add(model)
            except Exception as e:  # network trouble: try the next model
                print(f"  {name}:{model} -> {e}", flush=True)
    return None, None


SIGN_OFF = re.compile(r"(let me know if (you|there|i)|feel free to (ask|reach)|anything else (i can|you need)|how (else )?can i (help|assist)|i'm (always )?here (if|whenever|to help)|happy to help|hope (this|that) helps)", re.I)
BANNED = re.compile(r"as an ai|great question|i'm just an ai|language model|certainly!|absolutely!", re.I)
TOOL_LINE = re.compile(r"^\[\[\s*(calc|weather|search|lookup|read|remind|event|list|recall|deep)\s*:\s*[^\]]+\]\]$")
TAG = re.compile(r"\[\[\s*(\w+)\s*:")
KNOWN_TAGS = {"feel", "remember", "mood", "note", "next", "forget"}


def check(turns, today=None):
    """Returns why a conversation is unusable, or None if it's good. today is the date line from the app."""
    if not isinstance(turns, list) or any(not isinstance(t, dict) or t.get("role") not in ("user", "assistant", "tool") or not isinstance(t.get("content"), str) for t in turns):
        return "malformed"
    if not turns or turns[0]["role"] != "user" or turns[-1]["role"] != "assistant":
        return "shape"
    for a, b in zip(turns, turns[1:]):
        if a["role"] == b["role"] or (b["role"] == "tool") != bool(TOOL_LINE.match(a["content"].strip())):
            return "order"
    said = ""  # the user's last message, for rhythm checks
    openings = []
    for t in turns:
        if not isinstance(t.get("content"), str) or not t["content"].strip():
            return "empty"
        if t["role"] == "user":
            said = t["content"].strip()
        if t["role"] != "assistant":
            continue
        c = t["content"].strip()
        if TOOL_LINE.match(c):
            continue
        if BANNED.search(c):
            return "banned phrase"
        body = re.sub(r"\n?\[\[[^\]]*\]\]", "", c).strip()
        if not body:
            return "only tags"
        if SIGN_OFF.search(body[-120:]):
            return "sign-off"
        if not re.search(r"\[\[\s*feel\s*:[^|\]]+\|[^\]]+\]\]\s*$", c):
            return "no feel"
        if re.search(r"\|\s*(why|reason)\b[^\]]*in a few words|\[\[\s*\w+\s*:\s*(the fact|it|one word)\s*[,\]]", c, re.I):
            return "placeholder tag"
        if re.search(r"\b(i'?ve|i have|already) (scheduled|booked|synced|set up|added it|put it in|blocked)|\b(on|in) the (schedule|calendar)\b", body, re.I) and not any(TOOL_LINE.match(x["content"].strip()) for x in turns if x["role"] == "assistant"):
            return "claims an action"
        if any(tag not in KNOWN_TAGS for tag in TAG.findall(c)):
            return "odd tag"
        if len(body.split()) > 260:
            return "too long"
        # Rhythm: a nod gets a short answer, no echoing the user, and sentences that vary in length.
        if len(said.split()) <= 3 and "?" not in said and len(body.split()) > 45 and "```" not in body:
            return "too long for a nod"
        if said and opening(body, 4) and opening(body, 4) == opening(said, 4):
            return "parroting"
        sentences = [len(x.split()) for x in re.split(r"(?<=[.!?])\s+", re.sub(r"```.*?```", "", body, flags=re.S)) if x.strip()]
        if len(sentences) >= 4 and max(sentences) - min(sentences) <= 3:
            return "monotone"
        openings.append(opening(body))
    if today and wrong_date(turns, today):
        return "wrong date"
    # Across the whole set, no opening gets worn out.
    if any(OPENINGS[o] >= MAX_SAME_OPENING for o in openings if o):
        return "overused opening"
    OPENINGS.update(o for o in openings if o)
    return None


DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def wrong_date(turns, today):
    """True if a reminder or event lands on a different day or hour from the one the user asked for."""
    try:
        now = datetime.datetime.strptime(today, "%A %d %B %Y at %H:%M")
    except ValueError:
        return False
    said = ""
    for t in turns:
        if t["role"] == "user":
            said = t["content"].lower()
            continue
        m = re.match(r"^\[\[\s*(remind|event)\s*:[^|]*\|\s*(\d{4}-\d\d-\d\d) (\d\d):(\d\d)", t["content"].strip()) if t["role"] == "assistant" else None
        if not m:
            continue
        when = datetime.datetime.strptime(f"{m.group(2)} {m.group(3)}:{m.group(4)}", "%Y-%m-%d %H:%M")
        if when < now - datetime.timedelta(minutes=1):
            return True
        if re.search(r"\b(tomorrow|2moro|2morrow|tmrw)\b", said) and when.date() != (now + datetime.timedelta(days=1)).date():
            return True
        if re.search(r"\b(tonight|this evening)\b", said) and when.date() != now.date():
            return True
        named = [d for d in DAYS if re.search(rf"\b{d}\b", said)]
        if len(named) == 1 and DAYS[when.weekday()] != named[0]:
            return True
        hour = re.findall(r"\b(?:at|for|by) (\d{1,2})(?::(\d\d))? ?(am|pm)?\b", said)
        if len(hour) == 1:
            h, _, ampm = hour[0]
            h = int(h) % 12 + (12 if ampm == "pm" else 0)
            if when.hour not in ((h, h + 12) if not ampm else (h,)):
                return True
    return False


OPENINGS = Counter()
MAX_SAME_OPENING = 6


def opening(text, n=3):
    words = re.findall(r"[a-z']+", text.lower())
    return " ".join(words[:n]) if len(words) >= n else ""


def seed_openings(path):
    """Counts the openings already in a data file, so a new run keeps to the same limit."""
    if not Path(path).exists():
        return
    for line in Path(path).open():
        for m in json.loads(line)["messages"]:
            if m["role"] == "assistant" and not TOOL_LINE.match(m["content"]):
                o = opening(re.sub(r"\n?\[\[[^\]]*\]\]", "", m["content"]))
                if o:
                    OPENINGS[o] += 1


def recheck(record):
    """Runs a saved record through today's checks, so data written under older rules is held to the new ones."""
    turns = []
    for m in record["messages"][1:]:
        tool = m["role"] == "user" and m["content"].startswith("Tool result:\n")
        turns.append({"role": "tool", "content": m["content"][13:].split("\n\nNow answer my original question.")[0]} if tool else m)
    today = re.search(r"Today is (.*?)\.\n", record["messages"][0]["content"] + "\n")
    return check(turns, today and today.group(1))


def to_record(scenario, ctx, turns):
    msgs = [{"role": "system", "content": compact_prompt(ctx["date"], ctx["memories"], ctx["mood"])}]
    for t in turns:
        if t["role"] == "tool":
            msgs.append({"role": "user", "content": f"Tool result:\n{t['content'].strip()}\n\nNow answer my original question."})
        elif t["role"] == "assistant" and not TOOL_LINE.match(t["content"].strip()):
            # Each tag on its own line after the reply, the way the app reads them best.
            c = t["content"].strip()
            tags = re.findall(r"\[\[[^\]]*\]\]", c)
            text = re.sub(r"[ \t]*\[\[[^\]]*\]\][ \t]*", "", c).strip()
            msgs.append({"role": "assistant", "content": "\n".join([text, *tags])})
        else:
            msgs.append({"role": t["role"], "content": t["content"].strip()})
    return {"scenario": scenario, "messages": msgs}


def new_job(n=PER_CALL):
    """One request to the teacher: a situation, n contexts and the prompt asking for n conversations."""
    _, name, detail = random.choices(SCENARIOS, [w for w, _, _ in SCENARIOS])[0]
    ctxs = [random_context() for _ in range(n)]
    contexts = "\n".join(f"Conversation {k + 1}: today is {c['date']} ({week_ahead(c['date'])}); mood: {c['mood'] or 'none'}; memory list: {c['memories'] or 'empty'}" for k, c in enumerate(ctxs))
    prompt = TEACHER.format(persona=PERSONA, n=n, scenario=name, detail=detail, topics=", ".join(random.sample(TOPICS, 4)), contexts=contexts)
    return {"name": name, "ctxs": ctxs, "prompt": prompt}


def with_feel(turns):
    """Moves each reply's "feel" field into its closing [[feel:]] line, the way the app reads it."""
    out = []
    for t in turns if isinstance(turns, list) else []:
        if isinstance(t, dict) and isinstance(t.get("content"), str):
            feel = t.get("feel")
            t = {"role": t.get("role"), "content": t["content"]}
            if (t["role"] == "assistant" and isinstance(feel, str) and "|" in feel and not TOOL_LINE.match(t["content"].strip())
                    and "[[feel:" not in t["content"]):
                t["content"] = t["content"].rstrip() + f"\n[[feel: {feel.strip()}]]"
        out.append(t)
    return out


# The shape the teacher must write on Kaggle, so its JSON always parses.
SCHEMA = {"type": "object", "required": ["conversations"], "properties": {"conversations": {"type": "array", "minItems": 1, "maxItems": 1, "items": {
    "type": "object", "required": ["turns"], "properties": {"turns": {"type": "array", "minItems": 2, "maxItems": 16, "items": {
        "type": "object", "required": ["role", "content", "feel"], "properties": {
            "role": {"enum": ["user", "assistant", "tool"]}, "content": {"type": "string"}, "feel": {"type": "string"}}}}}}}}}


def take(job, raw, rejected):
    """The teacher's reply turned into checked training records; reasons for any rejects are counted."""
    try:
        raw = re.sub(r"^.*?</think>", "", raw, flags=re.S).strip()
        raw = raw[raw.index("{"): raw.rindex("}") + 1]
        convs = json.loads(raw, strict=False)["conversations"]
    except Exception:
        rejected["bad json"] = rejected.get("bad json", 0) + 1
        return []
    out = []
    for ctx, conv in zip(job["ctxs"], convs if isinstance(convs, list) else []):
        try:
            if isinstance(conv, dict):
                conv["turns"] = with_feel(conv.get("turns", []))
            why = check(conv.get("turns", []) if isinstance(conv, dict) else [], ctx["date"])
        except Exception:  # one odd conversation never stops the rest
            why = "malformed"
        if why:
            rejected[why] = rejected.get(why, 0) + 1
        else:
            out.append(to_record(job["name"], ctx, conv["turns"]))
    return out


PERSONA = persona()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, default=40)
    ap.add_argument("--target", type=int, default=1000)
    args = ap.parse_args()
    if not any(os.environ.get(env) for _, _, env, _ in PROVIDERS):
        sys.exit("::error::Add your Groq key as the GROQ_API_KEY repository secret first.")
    OUT.parent.mkdir(exist_ok=True)
    have = sum(1 for _ in OUT.open()) if OUT.exists() else 0
    seed_openings(OUT)
    print(f"{have} conversations so far, aiming for {args.target}")
    rejected = {}
    for i in range(args.batches):
        if have >= args.target:
            break
        job = new_job(PER_CALL)
        raw, by = ask(job["prompt"])
        if raw is None:
            print("Every model is out of allowance for now. Stopping; the next run carries on.")
            break
        records = take(job, raw, rejected)
        with OUT.open("a") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        have += len(records)
        print(f"[{i + 1}] {job['name']}: kept {len(records)}/{PER_CALL} via {by} (total {have})", flush=True)
        time.sleep(7)
    print(f"Done: {have} conversations. Rejected: {rejected or 'none'}")


if __name__ == "__main__":
    main()
