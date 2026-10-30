"""Training data for Opal Recall, the small model that finds the right memory, message or book passage for a question.

Each line of recall_pairs.jsonl is one example:
{"kind": "memory"|"chat"|"book"|"chatter", "group": ..., "query": ..., "positive": ..., "negative": ...}
"query" is something the user might say, "positive" the text Opal should find for it, and "negative" a close
miss she shouldn't. "chatter" lines are everyday messages that nothing should match; they only set the
cut-off score, below which Opal is shown nothing.

All of it is licence-safe: queries are written by an open Qwen3 model (Apache 2.0), book passages come from
public-domain Project Gutenberg novels, and chat messages come from Opal-1's practice conversations, which
were written by open models too. No real chats, and nothing written by Gemini, Claude or GPT.
"""

import hashlib, json, random, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from scenarios import TOPICS

CHUNK = 1500  # the app cuts files into passages of this many characters, so the model learns on the same size

# Public-domain novels and stories from Project Gutenberg, by book number. A mix of styles and periods,
# so the model learns to find scenes in fiction generally rather than in one book.
BOOKS = {
    1342: "Pride and Prejudice", 84: "Frankenstein", 11: "Alice's Adventures in Wonderland",
    1661: "The Adventures of Sherlock Holmes", 98: "A Tale of Two Cities", 1400: "Great Expectations",
    345: "Dracula", 768: "Wuthering Heights", 1260: "Jane Eyre", 174: "The Picture of Dorian Gray",
    64317: "The Great Gatsby", 46: "A Christmas Carol", 158: "Emma", 161: "Sense and Sensibility",
    105: "Persuasion", 120: "Treasure Island", 36: "The War of the Worlds", 35: "The Time Machine",
    76: "Adventures of Huckleberry Finn", 215: "The Call of the Wild", 43: "Strange Case of Dr Jekyll and Mr Hyde",
    5200: "Metamorphosis", 2814: "Dubliners", 514: "Little Women", 55: "The Wonderful Wizard of Oz",
    113: "The Secret Garden", 16: "Peter Pan", 2554: "Crime and Punishment", 1184: "The Count of Monte Cristo",
    219: "Heart of Darkness", 244: "A Study in Scarlet", 2852: "The Hound of the Baskervilles",
}
# Kept out of training entirely, so the scores show how well it does on books it has never seen (like the user's own).
EVAL_BOOKS = {"The Hound of the Baskervilles", "Persuasion", "The Time Machine", "Little Women"}

NAMES = ["Ella", "Jake", "Priya", "Tom", "Sophie", "Liam", "Aisha", "Callum", "Megan", "Ollie", "Zara", "Ryan", "Hannah", "Dan"]
TOWNS = ["Congleton", "Macclesfield", "Stockport", "Leeds", "Crewe", "Sheffield", "Manchester", "Chester", "Buxton", "Stoke"]

SCHEMAS = {
    "memory": {"type": "object", "required": ["items"], "properties": {"items": {"type": "array", "minItems": 6, "maxItems": 6, "items": {
        "type": "object", "required": ["memory", "query", "near_miss"],
        "properties": {"memory": {"type": "string"}, "query": {"type": "string"}, "near_miss": {"type": "string"}}}}}},
    "queries": {"type": "object", "required": ["queries"], "properties": {"queries": {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "string"}}}},
    "chatter": {"type": "object", "required": ["messages"], "properties": {"messages": {"type": "array", "minItems": 20, "maxItems": 20, "items": {"type": "string"}}}},
}

MEMORY_PROMPT = """You're making test data for a personal assistant's memory search. The user is {name}, who lives in {town}. Their life right now involves: {topics}.

Write 6 things the assistant might have saved about them, each with a later message where that memory is exactly what's needed.
- "memory": one saved note or something they once said, 5 to 30 words, like "Sister Ella's birthday is 14 March, she loves anything Studio Ghibli" or "my knee's been clicking since the 10k, physio said rest it two weeks". Vary between short notes and chatty messages.
- "query": a message they send weeks later where this memory matters, written like a real text from a British person on their phone. It must NOT repeat the memory's key words: refer to it indirectly ("what should I get my sister", "can I go running yet?"). Mix questions, requests and passing mentions.
- "near_miss": another plausible memory on a similar subject that would NOT help with the query (a different person, date, place or problem).
Make the 6 cover different parts of their life. Reply in JSON."""

CHAT_PROMPT = """You're making test data for a personal assistant's memory search. Weeks ago the user sent the assistant this message:

"{message}"

Write 3 messages the user might send later where the assistant should find that old message:
1. asking about it directly, in different words ("what was that thing I said about...")
2. a new question or request where that old message is the key background, without saying so
3. a short, vague reference to it, like a real text
Each must use different words from the old message: no copying its distinctive phrases. British, casual, phone-typed. Reply in JSON."""

BOOK_PROMPT = """You're making test data for a reading assistant's search. A user has shared the novel "{title}" and asks about it. Here is one passage:

<<<
{passage}
>>>

Write 3 different messages the user might send, each best answered by THIS passage rather than the rest of the book:
1. a reader's question about what happens or why, answered here
2. a writer's or editor's request about this scene ("tighten the bit where...", "is the dialogue here too stiff?")
3. a short, vague reference to the moment, the way someone half-remembers a scene
Name characters or places only as a reader would; don't copy sentences or long phrases from the passage. Reply in JSON."""

CHATTER_PROMPT = """Write 20 short, everyday messages someone in the UK might send their phone assistant that have nothing to do with any book, story or earlier conversation: greetings, quick reactions ("haha yeah", "ta"), small talk, and fresh one-off requests (weather, timers, a quick fact, a recipe idea). Vary the length and tone, phone-typed. Theme for variety: {topic}. Reply in JSON."""


def gutenberg_body(raw):
    """A Gutenberg book's text without its licence header and footer."""
    start = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG[^\n]*\n", raw)
    end = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", raw)
    body = raw[start.end() if start else 0:end.start() if end else len(raw)]
    return re.sub(r"\r\n?", "\n", body).strip()


def chunks(text, size=CHUNK):
    """Cut exactly as the app does: fixed-size passages, so the model sees the same ragged edges."""
    return [text[i:i + size] for i in range(0, len(text), size)]


def book_passages(title, text, per_book, rng):
    """Story passages from a book: not the contents page, prefaces or very short bits at the end."""
    parts = chunks(text)
    skip = max(1, len(parts) // 30)  # front matter
    good = [p for p in parts[skip:] if len(p) > CHUNK * 0.8 and len(re.findall(r"[a-z]", p)) > CHUNK * 0.55]
    return rng.sample(good, min(per_book, len(good)))


def chat_messages(conversations, limit, rng):
    """Substantial user messages from the practice conversations: the kind worth finding again later."""
    out = []
    for r in conversations:
        for m in r.get("messages", []):
            c = (m.get("content") or "").strip()
            if m.get("role") == "user" and 50 <= len(c) <= 600 and not c.startswith("["):
                out.append((r.get("scenario", ""), c))
    rng.shuffle(out)
    return out[:limit]


def jobs(books, conversations, rng, memories=500, chats=1500, chatter=12):
    """Every request for the teacher model. books is {title: [passages]}."""
    out = []
    for _ in range(memories):
        out.append({"kind": "memory", "schema": "memory", "group": f"memory-{rng.random():.8f}",
                    "prompt": MEMORY_PROMPT.format(name="Conah" if rng.random() < 0.5 else rng.choice(NAMES), town=rng.choice(TOWNS),
                                                   topics=", ".join(rng.sample(TOPICS, 3)))})
    for scenario, message in chat_messages(conversations, chats, rng):
        out.append({"kind": "chat", "schema": "queries", "group": f"chat-{scenario}", "positive": message,
                    "prompt": CHAT_PROMPT.format(message=message)})
    for title, passages in books.items():
        for p in passages:
            out.append({"kind": "book", "schema": "queries", "group": title, "positive": p,
                        "prompt": BOOK_PROMPT.format(title=title, passage=p)})
    for _ in range(chatter):
        out.append({"kind": "chatter", "schema": "chatter", "group": "chatter", "prompt": CHATTER_PROMPT.format(topic=rng.choice(TOPICS))})
    rng.shuffle(out)  # so a run cut short still has some of everything
    return out


def overlap(a, b):
    """Share of the query's distinctive words that appear in the passage. Copying words defeats the point."""
    words = {w for w in re.findall(r"[a-z']{5,}", a.lower())}
    return len(words & set(re.findall(r"[a-z']{5,}", b.lower()))) / max(1, len(words))


def take(job, raw, rejected):
    """The teacher's reply for a job, as training examples. Bad ones are counted in rejected and dropped."""
    def drop(why):
        rejected[why] = rejected.get(why, 0) + 1
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        drop("broken JSON")
        return []
    out = []
    if job["kind"] == "memory":
        for it in data.get("items", []):
            m, q, n = (str(it.get(k, "")).strip() for k in ("memory", "query", "near_miss"))
            if not (8 <= len(m) <= 300 and 6 <= len(q) <= 300 and 8 <= len(n) <= 300):
                drop("memory: wrong length")
            elif overlap(q, m) > 0.6:
                drop("memory: query copies the memory")
            else:
                out.append({"kind": "memory", "group": job["group"], "query": q, "positive": m, "negative": n})
    elif job["kind"] == "chatter":
        for q in data.get("messages", []):
            q = str(q).strip()
            if 1 <= len(q) <= 200:
                out.append({"kind": "chatter", "group": "chatter", "query": q})
    else:
        for q in data.get("queries", []):
            q = str(q).strip()
            if not 6 <= len(q) <= 300:
                drop(f"{job['kind']}: wrong length")
            elif overlap(q, job["positive"]) > (0.75 if job["kind"] == "book" else 0.6):
                drop(f"{job['kind']}: copies the passage")
            else:
                out.append({"kind": job["kind"], "group": job["group"], "query": q, "positive": job["positive"]})
    return out


def split(record):
    """Held-out examples for scoring: whole books the model never trains on, and a tenth of the rest."""
    if record["kind"] == "book":
        return "eval" if record["group"] in EVAL_BOOKS else "train"
    if record["kind"] == "chatter":
        return "eval"
    key = record["group"] if record["kind"] == "memory" else record["positive"]
    return "eval" if int(hashlib.md5(key.encode()).hexdigest(), 16) % 10 == 0 else "train"


def add_negatives(records, rng):
    """Every training example gets a close miss: another passage from the same book, or another message
    from the same kind of conversation. Memories bring their own."""
    pools = {}
    for r in records:
        if r["kind"] in ("book", "chat"):
            pools.setdefault((r["kind"], r["group"]), set()).add(r["positive"])
    everything = list({r["positive"] for r in records if r.get("positive")})
    for r in records:
        if r.get("negative") or not r.get("positive"):
            continue
        pool = [p for p in pools.get((r["kind"], r["group"]), ()) if p != r["positive"]]
        r["negative"] = rng.choice(pool) if pool else rng.choice([p for p in everything if p != r["positive"]])
    return records
