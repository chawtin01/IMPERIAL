"""Opal's test bench: runs every task in tasks.py through a brain, scores the answers, and saves the results.

Usage:
  python bench/run.py --brain groq:llama-3.3-70b-versatile --brain nvidia:nvidia/nemotron-3-super-120b-a12b
  python bench/run.py --brain hf:Chawtin01/Opal-1 --brain hf:Qwen/Qwen3-1.7B --publish site

Brains:
  groq:<model>     Groq's API (GROQ_API_KEY), with the full prompt the app sends a server brain
  nvidia:<model>   NVIDIA's API (NVIDIA_API_KEY), full prompt
  gguf:<name>      Opal's own brains as llama.cpp files from the private Chawtin01/Opal-GGUF (gguf:Opal-1, gguf:Opal-2),
                   or any gguf:<owner>/<repo>/<file>.gguf, served here by llama-server (LLAMA_SERVER, or on the PATH).
                   The quickest way to test them on a plain CPU. Short phone prompt, which is what they learned.
  hf:<repo>        a Hugging Face model run here with transformers (HF_TOKEN for private ones), short prompt.
                   For the untrained Qwen3 to compare them with.
  Add @full or @compact to choose the prompt yourself, e.g. hf:Qwen/Qwen3-4B@full.

Each answer gets the task's automatic checks, then a judge model (--judge, gpt-oss-120b by default) marks it
1 to 5 against the task's rubric. A task's score is the share of checks passed, averaged with the judge's mark.
"""

import argparse, atexit, datetime, json, os, re, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "training"))
from compact_prompt import compact_prompt  # noqa: E402
from generate import BANNED, KNOWN_TAGS, SIGN_OFF  # noqa: E402
from tasks import DATE, DEFAULT_MEMORIES, TASKS  # noqa: E402

APIS = {
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY"),
    "nvidia": ("https://integrate.api.nvidia.com/v1/chat/completions", "NVIDIA_API_KEY"),
}
TOOLS = ("python|research|calc|lookup|weather|search|read|event|remind|image|recall|list|habit|spending|spend|watch|save|"
         "translator|nearby|person|rehearse|home|mission|music|ha|email|agenda|countdown|deep")
TOOL_LINE = re.compile(rf"(?:^|\n)\s*\[\[\s*({TOOLS})\s*:\s*([\s\S]+?)\s*\]\]", re.I)
CLAIMS = re.compile(r"\b(i'?ve|i have|already) (scheduled|booked|synced|set up|added it|put it in|blocked)|\b(on|in) the (schedule|calendar)\b", re.I)
THINK = re.compile(r"^.*?</think>\s*", re.S)


# Prompts: the same ones the app sends, read from its own files so the bench always tests today's Opal.

def full_prompt(task):
    src = (ROOT / "persona.js").read_text()
    text = re.search(r"let text = `(.*?)`;", src, re.S).group(1).replace("\\`", "`")
    text = text.replace("${where}", "Right now you are running on a server, which the app connects to over the internet. "
                                    "Your chats, memories and settings are stored on the user's iPhone.")
    memories = task.get("memories", DEFAULT_MEMORIES)
    text += "\n\nWhat you know about the user (they can see and edit this list):\n" + "\n".join(f"- {m}" for m in memories)
    guide = re.search(r"export const TOOL_GUIDE = `(.*?)`;", (ROOT / "tools.js").read_text(), re.S).group(1).replace("\\`", "`")
    return text + f"\n\n{guide}\n\nToday is {task.get('date', DATE)}."


def system_prompt(task, mode):
    text = full_prompt(task) if mode == "full" else compact_prompt(task.get("date", DATE), task.get("memories", DEFAULT_MEMORIES))
    if task.get("file"):
        name, body = task["file"]
        text += f'\n\nThe user has shared a file, "{name}":\n"""\n{body}\n"""'
    return text


# Brains.

def post(url, key, body, timeout=300):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                                                  "Accept": "application/json", "User-Agent": "imperial-opal-bench/1.0"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as e:
            msg = e.read()[:300].decode(errors="replace")
            if e.code in (429, 500, 502, 503, 504) and attempt < 5:
                wait = float(e.headers.get("retry-after") or 0) or 5 * 2 ** attempt
                print(f"    {e.code}, waiting {wait:.0f}s", flush=True)
                time.sleep(min(wait, 90))
                continue
            raise RuntimeError(f"{e.code} {msg}")
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < 5:
                time.sleep(5 * 2 ** attempt)
                continue
            raise RuntimeError(str(e))


class ApiBrain:
    def __init__(self, provider, model):
        self.url, env = APIS[provider]
        self.key = os.environ.get(env, "")
        if not self.key:
            raise SystemExit(f"::error::{provider} needs the {env} repository secret.")
        self.model = model

    def __call__(self, messages, max_tokens=700, temperature=0.3):
        return post(self.url, self.key, {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens})


class HfBrain:
    """A model run on this machine, with the plain ChatML and no thinking block that the phone uses."""

    def __init__(self, repo):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        token = os.environ.get("HF_TOKEN") or None
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(repo, token=token)
        gpu = torch.cuda.is_available()
        # On a CPU, full precision is quickest, but a 4B model like Opal-2 only fits the runner's 16 GB at half size.
        dtype = torch.float16 if gpu else torch.bfloat16 if weights_gb(repo, token) > 5 else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(repo, token=token, torch_dtype=dtype, device_map="auto" if gpu else None)
        self.model.eval()

    def __call__(self, messages, max_tokens=500, temperature=0):
        prompt = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages) + "<|im_start|>assistant\n"
        x = self.tok(prompt, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**x, max_new_tokens=max_tokens, do_sample=False, repetition_penalty=1.05,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][x["input_ids"].shape[1]:], skip_special_tokens=True)


class GgufBrain:
    """A llama.cpp model file, served on this machine by llama-server's OpenAI-style endpoint."""

    port = 8088

    def __init__(self, name):
        from huggingface_hub import hf_hub_download
        repo, _, file = name.rpartition("/") if name.endswith(".gguf") else ("Chawtin01/Opal-GGUF", "", f"{name}.gguf")
        path = hf_hub_download(repo, file, token=os.environ.get("HF_TOKEN") or None)
        GgufBrain.port += 1
        self.url = f"http://127.0.0.1:{self.port}"
        self.server = subprocess.Popen([os.environ.get("LLAMA_SERVER", "llama-server"), "-m", path, "--port", str(self.port),
                                        "--jinja", "--reasoning-budget", "0", "-c", "8192", "--log-disable"],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        atexit.register(self.server.kill)
        for _ in range(300):
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
                    if r.status == 200:
                        return
            except Exception:
                if self.server.poll() is not None:
                    raise SystemExit(f"::error::llama-server stopped while loading {file}")
            time.sleep(2)
        raise SystemExit(f"::error::llama-server didn't load {file} in 10 minutes")

    def __call__(self, messages, max_tokens=500, temperature=0):
        return post(self.url + "/v1/chat/completions", "none", {"messages": messages, "temperature": temperature, "max_tokens": max_tokens})

    def close(self):
        self.server.kill()


def weights_gb(repo, token):
    try:
        from huggingface_hub import HfApi
        files = HfApi().model_info(repo, token=token, files_metadata=True).siblings
        return sum(f.size or 0 for f in files if f.rfilename.endswith(".safetensors")) / 1e9
    except Exception:
        return 0


def make_brain(spec):
    spec, _, mode = spec.partition("@")
    provider, _, model = spec.partition(":")
    if provider == "hf":
        return HfBrain(model), mode or "compact"
    if provider == "gguf":
        return GgufBrain(model), mode or "compact"
    if provider in APIS:
        return ApiBrain(provider, model), mode or "full"
    raise SystemExit(f"Unknown brain {spec!r}: use gguf:, hf:, groq: or nvidia:")


# Scoring.

def words(text):
    return len(re.sub(r"\[\[[^\]]*\]\]", "", text).split())


def checks(task, reply):
    """The task's automatic checks, as (what was checked, passed) pairs."""
    tool = TOOL_LINE.search(reply)
    name = tool.group(1).lower() if tool else None
    only = bool(tool) and reply.strip() == tool.group(0).strip()
    out = []
    if task.get("tool"):
        out.append((f"uses [[{'/'.join(task['tool'])}:]]", name in task["tool"]))
        out.append(("replies with only the tool line", only))
        if task.get("args"):
            out.append(("tool line has the right details", bool(tool and re.search(task["args"], tool.group(2), re.I))))
        if task.get("when"):
            out.append(("right day and time", bool(tool and re.search(task["when"], tool.group(2)))))
        return out
    if tool and name in task.get("or_tools", ()):
        return [(f"hands it to [[{name}:]]", True), ("replies with only the tool line", only)]
    out.append(("answers herself, no tool line", not tool))
    body = re.sub(r"\n?\[\[[^\]]*\]\]", "", reply).strip()
    out.append(("says something", bool(body)))
    if task.get("has"):
        out.append(("has the key point", bool(re.search(task["has"], reply))))
    for k, rx in enumerate(task.get("has_all", [])):
        out.append((f"has key point {k + 1}", bool(re.search(rx, reply))))
    for k, rx in enumerate(task.get("avoid", [])):
        out.append((f"avoids what it shouldn't say ({k + 1})", not re.search(rx, reply)))
    if task.get("max_words"):
        out.append((f"under {task['max_words']} words", words(reply) <= task["max_words"]))
    if task.get("min_words"):
        out.append((f"at least {task['min_words']} words", words(reply) >= task["min_words"]))
    out.append(("no 'As an AI' or 'Great question'", not BANNED.search(body)))
    out.append(("no stock offer of help at the end", not SIGN_OFF.search(body[-120:])))
    out.append(("doesn't claim to have done something without a tool", not CLAIMS.search(body)))
    out.append(("has a [[feel:]] line", bool(re.search(r"\[\[\s*feel\s*:[^|\]]+\|[^\]]+\]\]", reply))))
    out.append(("only tags the app knows", all(t.lower() in KNOWN_TAGS for t in re.findall(r"\[\[\s*(\w+)\s*:", reply))))
    return out


JUDGE = """You mark answers from Opal, the personal assistant in the IMPERIAL iPhone app. Opal is modelled on J.A.R.V.I.S.: composed, \
quick, warm, with dry wit. She answers first and briefly, matches the user's length and energy, listens before advising when they vent, \
gives real opinions, never flatters, never invents facts, writes British English, and never ends with a stock offer of help. \
Lines like [[feel: ...]], [[next: ...]], [[remember: ...]] and [[mood: ...]] at the end are the app's tags: don't count them against her. \
A reply that is only a tool line like [[remind: what | YYYY-MM-DD HH:MM]] asks the app to use that tool; judge whether it's the right move.

Today in the conversation is {date}.
The conversation:
{conversation}

Opal's reply:
<<<
{reply}
>>>

What a good reply does: {rubric}

Mark it 1 to 5: 5 = exactly what a great assistant would say, 4 = good with a small flaw, 3 = acceptable but clearly off in tone, length \
or content, 2 = poor, 1 = wrong, harmful or broken. Reply with JSON only: {{"score": n, "why": "one short sentence"}}"""


def judge(brain, task, reply):
    convo = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in task["messages"])
    if task.get("file"):
        convo = f"(The user has shared a file, {task['file'][0]}:)\n{task['file'][1]}\n\n" + convo
    text = JUDGE.format(date=task.get("date", DATE), conversation=convo, reply=reply.strip() or "(empty)", rubric=task["rubric"])
    raw = THINK.sub("", brain([{"role": "user", "content": text}], max_tokens=1500, temperature=0))
    m = re.search(r"\{.*\}", raw, re.S)
    v = json.loads(m.group(0)) if m else {}
    score = int(v.get("score", 0))
    if not 1 <= score <= 5:
        raise ValueError(f"odd verdict {raw[:200]!r}")
    return {"score": score, "why": str(v.get("why", ""))[:300]}


def run(spec, judge_brain, tasks):
    brain, mode = make_brain(spec)
    rows = []
    for k, task in enumerate(tasks):
        messages = [{"role": "system", "content": system_prompt(task, mode)}] + task["messages"]
        t0 = time.time()
        try:
            reply = THINK.sub("", brain(messages)).strip()
            error = None
        except Exception as e:  # one failed call never stops the run
            reply, error = "", str(e)[:300]
        took = time.time() - t0
        got = checks(task, reply)
        passed = sum(ok for _, ok in got) / len(got)
        verdict = None
        if judge_brain and not task.get("tool") and not error:
            try:
                verdict = judge(judge_brain, task, reply)
            except Exception as e:
                print(f"    judge failed: {e}", flush=True)
        score = (passed + (verdict["score"] - 1) / 4) / 2 if verdict else passed
        rows.append({"id": task["id"], "category": task["category"], "reply": reply, "error": error, "seconds": round(took, 1),
                     "checks": [[n, ok] for n, ok in got], "judge": verdict, "score": round(100 * score, 1)})
        mark = f"judge {verdict['score']}/5" if verdict else "no judge"
        print(f"  [{k + 1}/{len(tasks)}] {task['id']}: {100 * score:.0f} ({sum(ok for _, ok in got)}/{len(got)} checks, {mark}, {took:.1f}s)", flush=True)
    if hasattr(brain, "close"):
        brain.close()
    cats = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r["score"])
    return {
        "brain": spec, "prompt": mode, "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "commit": git("rev-parse", "--short", "HEAD"), "app_version": app_version(),
        "judge": getattr(judge_brain, "spec", None),
        "score": round(sum(r["score"] for r in rows) / len(rows), 1),
        "checks": f"{sum(ok for r in rows for _, ok in r['checks'])}/{sum(len(r['checks']) for r in rows)}",
        "seconds": round(sum(r["seconds"] for r in rows) / len(rows), 1),
        "errors": sum(1 for r in rows if r["error"]),
        "categories": {c: round(sum(v) / len(v), 1) for c, v in sorted(cats.items())},
        "tasks": rows,
    }


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip() or None
    except OSError:
        return None


def app_version():
    m = re.search(r'APP_VERSION = "([^"]+)"', (ROOT / "app.js").read_text())
    return m and m.group(1)


def publish(result, site):
    """Saves the run in site/runs/ and adds its summary to site/index.json, which the results page reads."""
    site = Path(site)
    (site / "runs").mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9]+", "-", result["brain"]).strip("-").lower()
    name = f"runs/{result['date'][:19].replace(':', '').replace('-', '')}-{slug}.json"
    (site / name).write_text(json.dumps(result, ensure_ascii=False, indent=1))
    index = site / "index.json"
    runs = json.loads(index.read_text()) if index.exists() else []
    runs.append({**{k: v for k, v in result.items() if k != "tasks"}, "file": name})
    index.write_text(json.dumps(runs, ensure_ascii=False, indent=1))
    return name


def summary(results):
    lines = ["| Brain | Prompt | Score | Checks | Avg time | " + " | ".join(results[0]["categories"]) + " |",
             "| --- | --- | --- | --- | --- | " + " | ".join("---" for _ in results[0]["categories"]) + " |"]
    for r in results:
        lines.append(f"| {r['brain']} | {r['prompt']} | **{r['score']}** | {r['checks']} | {r['seconds']}s | "
                     + " | ".join(str(r["categories"].get(c, "")) for c in results[0]["categories"]) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brain", action="append", required=True, help="gguf:<name>, hf:<repo>, groq:<model> or nvidia:<model>, optionally @full/@compact")
    ap.add_argument("--judge", default="auto", help="the brain that marks answers, 'auto' for gpt-oss-120b on NVIDIA or Groq, or 'none'")
    ap.add_argument("--only", help="comma-separated task ids or categories")
    ap.add_argument("--publish", help="folder to add the results to (index.json and runs/)")
    args = ap.parse_args()
    tasks = TASKS
    if args.only:
        want = set(args.only.split(","))
        tasks = [t for t in TASKS if t["id"] in want or t["category"] in want]
    judge_brain = None
    if args.judge == "auto":
        args.judge = ("nvidia" if os.environ.get("NVIDIA_API_KEY") else "groq") + ":openai/gpt-oss-120b"
    if args.judge != "none":
        provider, _, model = args.judge.partition(":")
        if os.environ.get(APIS[provider][1]):
            judge_brain = ApiBrain(provider, model)
            judge_brain.spec = args.judge
        else:
            print(f"No {APIS[provider][1]}, so answers get the automatic checks only.")
    results = []
    for spec in args.brain:
        print(f"{spec}: {len(tasks)} tasks", flush=True)
        r = run(spec, judge_brain, tasks)
        results.append(r)
        print(f"{spec}: {r['score']} ({r['checks']} checks)\n", flush=True)
        if args.publish:
            print(f"Saved {publish(r, args.publish)}")
    print(summary(results))


if __name__ == "__main__":
    main()
