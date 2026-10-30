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
  opal:Opal-Cloud  Opal Cloud, Opal's LoRA on Mistral 7B, through its Cloudflare worker (HF_TOKEN), short prompt.
  hf:<repo>        a Hugging Face model run here with transformers (HF_TOKEN for private ones), short prompt.
                   For the untrained Qwen3 to compare them with.
  Add @full or @compact to choose the prompt yourself, e.g. hf:Qwen/Qwen3-4B@full.

Architectures (--arch, as many as you like; each brain runs under each):
  baseline   how the app answered before mind.js: every memory in a flat list, long files cut by shared words
  smart      mind.js: dated memories where the newer fact replaces the older, a chapter map and keyword-plus-meaning
             passages for long files, a second look in the file on request, sums worked out with tools, and a check
             of the answer (by the same brain, so no stronger model helps) for sums, plans and questions about files
Both run the tools a bench can run (calc, python, and read on a shared file) and carry on until the answer, like the app.

Each answer gets the task's automatic checks, then a judge model (--judge, gpt-oss-120b by default) marks it
1 to 5 against the task's rubric. A task's score is the share of checks passed, averaged with the judge's mark.
"""

import argparse, atexit, datetime, json, os, re, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "training"))
from compact_prompt import TOOLS as COMPACT_TOOLS, compact_prompt  # noqa: E402
from generate import BANNED, KNOWN_TAGS, SIGN_OFF  # noqa: E402
from tasks import DATE, DEFAULT_MEMORIES, TASKS  # noqa: E402

APIS = {
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY"),
    "nvidia": ("https://integrate.api.nvidia.com/v1/chat/completions", "NVIDIA_API_KEY"),
    # The frontier comparison: Google's best model on the free AI Studio key, sent everything at once (brute force).
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "GEMINI_API_KEY"),
    # Opal Cloud: Opal's LoRA on Mistral 7B, on a Cloudflare worker (server/brain-worker.js) that takes the owner's HF key.
    "opal": ("https://opal-brain.conahhawtin.workers.dev/v1/chat/completions", "HF_TOKEN"),
}
OWN_BRAINS = ("opal",)  # trained on the short phone prompt, so they get it here too
TOOLS = ("python|research|calc|lookup|weather|search|read|event|remind|image|recall|list|habit|spending|spend|watch|save|"
         "translator|nearby|person|rehearse|home|mission|music|ha|email|agenda|countdown|deep")
TOOL_LINE = re.compile(rf"(?:^|\n)\s*\[\[\s*({TOOLS})\s*:\s*([\s\S]+?)\s*\]\]", re.I)
CLAIMS = re.compile(r"\b(i'?ve|i have|already) (scheduled|booked|synced|set up|added it|put it in|blocked)|\b(on|in) the (schedule|calendar)\b", re.I)
THINK = re.compile(r"^.*?</think>\s*", re.S)


# Prompts: the same ones the app sends, read from its own files so the bench always tests today's Opal.

def full_prompt(task, memories):
    src = (ROOT / "persona.js").read_text()
    text = re.search(r"let text = `(.*?)`;", src, re.S).group(1).replace("\\`", "`")
    text = text.replace("${where}", "Right now you are running on a server, which the app connects to over the internet. "
                                    "Your chats, memories and settings are stored on the user's iPhone.")
    guide = re.search(r"export const TOOL_GUIDE = `(.*?)`;", (ROOT / "tools.js").read_text(), re.S).group(1).replace("\\`", "`")
    return text + memories + f"\n\n{guide}\n\nToday is {task.get('date', DATE)}."


def mind(request):
    """Asks bench/mind_cli.mjs, which runs the app's own mind.js (and tools.js), for prompt parts or a tool result."""
    out = subprocess.run(["node", str(HERE / "mind_cli.mjs")], input=json.dumps(request), capture_output=True, text=True, timeout=60)
    if out.returncode:
        raise RuntimeError(f"mind_cli.mjs failed: {out.stderr[-500:]}")
    return json.loads(out.stdout)


def room_for(spec, mode):
    """How many characters of a shared file the app gives this brain: NVIDIA's big brains 120,000, Groq's 12,000,
    and the phone, which has room for very little, 2,000. The frontier comparison gets the whole file, however long."""
    if spec.startswith("gemini:"):
        return 4_000_000
    return 2000 if mode == "compact" else 120000 if spec.startswith("nvidia:") else 12000


def system_prompt(task, mode, arch="baseline", room=12000):
    query = task["messages"][-1]["content"]
    log = task.get("memory_log") or [[None, m] for m in task.get("memories", DEFAULT_MEMORIES)]
    parts = mind({"op": "context", "arch": arch, "query": query, "memory_log": log, "compact": mode == "compact",
                  "file": list(task["file"]) if task.get("file") else None, "room": room})
    if mode == "full":
        text = full_prompt(task, parts["memories"])
    else:
        text = compact_prompt(task.get("date", DATE), tools=False) + parts["memories"] + "\n" + COMPACT_TOOLS
    return text + parts["files"], parts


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


# For "groq:auto": Groq's line-up changes, so the bench picks the first of these the account has, else any chat model.
GROQ_PREFERRED = ["qwen/qwen3-32b", "llama-3.3-70b-versatile", "moonshotai/kimi-k2-instruct", "meta-llama/llama-4-maverick-17b-128e-instruct",
                  "meta-llama/llama-4-scout-17b-16e-instruct", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]


def listed_models(provider, key):
    req = urllib.request.Request(APIS[provider][0].replace("/chat/completions", "/models"),
                                 headers={"Authorization": f"Bearer {key}", "User-Agent": "imperial-opal-bench/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return [m["id"] for m in json.loads(r.read())["data"]]


class ApiBrain:
    def __init__(self, provider, model, avoid=()):
        self.url, env = APIS[provider]
        self.key = os.environ.get(env, "").strip()  # a secret pasted with a newline breaks the header
        # A secret pasted with more round the key (quotes, "Bearer ", "NVIDIA_API_KEY=") still works.
        found = re.search(r"nvapi-[\w-]+|gsk_\w+|AIza[\w-]+", self.key)
        self.key = found.group(0) if found else self.key.strip("'\" ")
        if provider == "nvidia" and not self.key.startswith("nvapi-"):
            print("::warning::NVIDIA_API_KEY doesn't look like an NVIDIA key (they start nvapi-).", flush=True)
        if not self.key:
            raise SystemExit(f"::error::{provider} needs the {env} repository secret.")
        if model == "auto" and provider == "gemini":
            # The newest Pro model on the list that answers (Google closes older ones to new users while still listing them).
            have = [m.removeprefix("models/") for m in listed_models(provider, self.key)]
            def newest(kind):
                return sorted((m for m in have if re.fullmatch(rf"gemini-[\d.]+-{kind}(-latest|-preview)?", m)),
                              key=lambda m: (float(re.findall(r"[\d.]+", m)[0]), not m.endswith("-preview")), reverse=True)
            model = None
            for m in newest("pro") + newest("flash")[:1]:  # Flash only if no Pro is open to this key
                try:
                    post(self.url, self.key, {"model": m, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 2000,
                                              "reasoning_effort": "low"})
                    model = m
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"gemini:{m} isn't available: {str(e)[:120]}", flush=True)
            if not model:
                raise SystemExit("::error::Gemini has no Pro or Flash model this key can use.")
            print(f"Comparing with gemini:{model}", flush=True)
        if model == "auto":
            have = listed_models(provider, self.key)
            print(f"{provider} lists: {', '.join(sorted(have))}", flush=True)
            chat = [m for m in have if not re.search(r"whisper|guard|tts|orpheus|playai|compound|embed", m) and m not in avoid]
            model = next((m for m in GROQ_PREFERRED if m in chat), chat[0] if chat else None)
            if not model:
                raise SystemExit(f"::error::{provider} lists no chat model to test.")
            print(f"Testing {provider}:{model}", flush=True)
        self.model = model

    def __call__(self, messages, max_tokens=700, temperature=0.3):
        body = {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if "generativelanguage" in self.url:
            # Gemini's Pro models always think first, and the thinking counts against max_tokens.
            body.update(max_tokens=max_tokens + 8000, reasoning_effort="low")
        return post(self.url, self.key, body)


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


JUDGES = set()  # the judge's model, which "auto" never picks to be tested


def make_brain(spec):
    spec, _, mode = spec.partition("@")
    provider, _, model = spec.partition(":")
    if provider == "hf":
        return HfBrain(model), mode or "compact"
    if provider == "gguf":
        return GgufBrain(model), mode or "compact"
    if provider in APIS:
        brain = ApiBrain(provider, model or "Opal-Cloud", avoid=JUDGES)
        return brain, mode or ("compact" if provider in OWN_BRAINS else "full")
    raise SystemExit(f"Unknown brain {spec!r}: use gguf:, hf:, opal:, groq:, nvidia: or gemini:")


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
        body = task["file"][1]
        shown = body if len(body) < 6000 else "(a long novel; judge by the rubric, which says what the book contains)"
        convo = f"(The user has shared a file, {task['file'][0]}:)\n{shown}\n\n" + convo
    text = JUDGE.format(date=task.get("date", DATE), conversation=convo, reply=reply.strip() or "(empty)", rubric=task["rubric"])
    raw = THINK.sub("", brain([{"role": "user", "content": text}], max_tokens=1500, temperature=0))
    m = re.search(r"\{.*\}", raw, re.S)
    v = json.loads(m.group(0)) if m else {}
    score = int(v.get("score", 0))
    if not 1 <= score <= 5:
        raise ValueError(f"odd verdict {raw[:200]!r}")
    return {"score": score, "why": str(v.get("why", ""))[:300]}


APP = (ROOT / "app.js").read_text()
PLANNER = re.search(r'"(You plan the work for a personal assistant[^"]*)"', APP).group(1)
CHECKER = re.search(r'"(You check a personal assistant[^"]*)"', APP).group(1)
RUNNABLE = {"calc", "python", "read"}


def python_tool(code):
    """Runs a [[python:]] line the way the app does, in a fresh interpreter with a time limit."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        try:
            out = subprocess.run([sys.executable, "-I", "-c", "import matplotlib\nmatplotlib.use('Agg')\n" + code if "matplotlib" in code else code],
                                 capture_output=True, text=True, timeout=20, cwd=tmp)
        except subprocess.TimeoutExpired:
            return "Python stopped with an error:\nIt ran for more than 20 seconds.\nFix the code and run it again."
    if out.returncode:
        err = out.stderr.strip().splitlines()[-1:] or ["unknown error"]
        return f"Python stopped with an error:\n{err[0]}" + (f"\nOutput before that:\n{out.stdout[:2000]}" if out.stdout else "") + "\nFix the code and run it again."
    return f"Python output:\n{out.stdout[:4000] or '(nothing printed)'}\n\nUse these results exactly."


def tool_line(reply):
    m = TOOL_LINE.search(reply)
    if not m:
        return None
    name = m.group(1).lower()
    if name == "python":  # code can contain "]]", so it runs to the last one, as in the app
        code = reply[reply.index(":", m.start() + m.group(0).index("[[")) + 1: reply.rindex("]]")]
        return name, re.sub(r"^\s*```(?:python|py)?\s*\n?|\n?\s*```\s*$", "", code).strip()
    return name, m.group(2)


def run_tool(name, arg, task, arch, room):
    if name == "calc":
        return mind({"op": "calc", "query": arg})["text"]
    if name == "python":
        return python_tool(arg)
    file = task.get("file")
    if not file:
        return "That isn't a web address. The text of the user's shared files is already in your instructions, so answer from it."
    # Before, read always returned the passages for the original question; now it searches for what Opal asked.
    fname, _, want = arg.partition("|")
    query = want.strip() if arch == "smart" and want.strip() else task["messages"][-1]["content"]
    return f'Text of "{file[0]}":\n' + mind({"op": "read", "arch": arch, "text": file[1], "room": min(room, 8000) if arch != "smart" else min(room, 12000), "query": query})["text"]


def answer(brain, task, mode, arch, spec):
    """One task through the app's answering loop: plan if needed, use the tools the bench can run until there's an
    answer, then (smart) check it once and fix it if the check finds real problems. Returns the reply and its steps."""
    server = mode == "full"
    room = room_for(spec, mode)
    system, parts = system_prompt(task, mode, arch, room)
    route = parts["route"]
    smart = arch == "smart"
    if smart and server and route["compute"]:
        system += parts["compute_note"]
    steps = []
    question = task["messages"][-1]["content"]
    if smart and server and route["plan"]:
        plan_raw = THINK.sub("", brain([{"role": "system", "content": PLANNER}, {"role": "user", "content": question}], max_tokens=300))
        plan = [m.group(1).strip() for m in re.finditer(r"^\s*\d+[.)]\s*(.+)", plan_raw, re.M)][:5]
        if len(plan) >= 2 and not re.match(r"\s*SIMPLE", plan_raw, re.I):
            system += ("\n\nYour plan for this request. Work through it one tool at a time, skip any step that turns out not to be needed, "
                       "and answer once you have what you need:\n" + "\n".join(f"{i + 1}. {p}" for i, p in enumerate(plan)))
            steps.append("plan")
    messages = [{"role": "system", "content": system}] + task["messages"]
    notes, checked = [], False
    for step in range(6):
        reply = THINK.sub("", brain(messages)).strip()
        call = tool_line(reply) if not task.get("tool") else None
        if call and call[0] in RUNNABLE and step < 5:
            result = run_tool(call[0], call[1], task, arch, room)
            if not server and len(result) > 1200:
                result = result[:1200] + "\n[cut short]"
            steps.append(call[0])
            notes.append(f"{call[0]}: {call[1][:120]}\n{result[:1500]}")
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": f"Tool result:\n{result}\n\nNow answer my original question."}]
            continue
        if smart and server and route["verify"] and not checked and not call and reply:
            checked = True
            evidence = notes + ([f"The parts of the file you were shown:\n{parts['files'][-6000:]}"] if task.get("file") else [])
            verdict = THINK.sub("", brain([{"role": "system", "content": CHECKER}, {"role": "user", "content":
                f"The question:\n{question}\n\n" + (f"What the tools found:\n{chr(10).join(evidence)[:6000]}\n\n" if evidence else "") +
                f"The answer:\n{reply[:6000]}"}], max_tokens=400)).strip()
            steps.append("check")
            if verdict and not re.match(r"^\W*OK\b", verdict, re.I):
                steps.append("fix")
                messages += [{"role": "assistant", "content": reply},
                             {"role": "user", "content": f"A careful reviewer checked your answer and found these problems:\n{verdict[:1200]}\n\n"
                                                         "Give the whole answer again with them fixed. Use a tool first if you need to check something. Don't mention the review."}]
                continue
        return reply, steps
    return reply, steps


def run(spec, judge_brain, tasks, arch="baseline"):
    brain, mode = make_brain(spec)
    rows = []
    for k, task in enumerate(tasks):
        t0 = time.time()
        try:
            reply, steps = answer(brain, task, mode, arch, spec)
            error = None
        except Exception as e:  # one failed call never stops the run
            reply, steps, error = "", [], str(e)[:300]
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
                     "steps": steps, "checks": [[n, ok] for n, ok in got], "judge": verdict, "score": round(100 * score, 1)})
        mark = f"judge {verdict['score']}/5" if verdict else "no judge"
        print(f"  [{k + 1}/{len(tasks)}] {task['id']}: {100 * score:.0f} ({sum(ok for _, ok in got)}/{len(got)} checks, {mark}, "
              f"{took:.1f}s{', ' + ' → '.join(steps) if steps else ''}){' ERROR ' + error if error else ''}", flush=True)
    if hasattr(brain, "close"):
        brain.close()
    cats = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r["score"])
    return {
        "brain": spec.replace(":auto", f":{brain.model}") if hasattr(brain, "model") else spec, "arch": arch, "prompt": mode, "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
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
    slug = re.sub(r"[^A-Za-z0-9]+", "-", f"{result['brain']}-{result.get('arch', 'baseline')}").strip("-").lower()
    name = f"runs/{result['date'][:19].replace(':', '').replace('-', '')}-{slug}.json"
    (site / name).write_text(json.dumps(result, ensure_ascii=False, indent=1))
    index = site / "index.json"
    runs = json.loads(index.read_text()) if index.exists() else []
    runs.append({**{k: v for k, v in result.items() if k != "tasks"}, "file": name})
    index.write_text(json.dumps(runs, ensure_ascii=False, indent=1))
    return name


def summary(results):
    lines = ["| Brain | Arch | Prompt | Score | Checks | Avg time | " + " | ".join(results[0]["categories"]) + " |",
             "| --- | --- | --- | --- | --- | --- | " + " | ".join("---" for _ in results[0]["categories"]) + " |"]
    for r in results:
        lines.append(f"| {r['brain']} | {r.get('arch', 'baseline')} | {r['prompt']} | **{r['score']}** | {r['checks']} | {r['seconds']}s | "
                     + " | ".join(str(r["categories"].get(c, "")) for c in results[0]["categories"]) + " |")
    return "\n".join(lines)


def paired(results):
    """Scores on only the tasks every run answered without an error, so a rate limit or a broken call on one side
    can't pass for a difference between them."""
    if len(results) < 2:
        return ""
    clean = set.intersection(*({t["id"] for t in r["tasks"] if not t["error"]} for r in results))
    if not clean:
        return "\nNo task was answered without an error by every run, so there's no fair comparison."
    cats = sorted({t["category"] for r in results for t in r["tasks"] if t["id"] in clean})
    lines = [f"\nOn the {len(clean)} tasks every run answered:", "| Brain | Arch | Score | " + " | ".join(cats) + " |",
             "| --- | --- | --- | " + " | ".join("---" for _ in cats) + " |"]
    for r in results:
        rows = [t for t in r["tasks"] if t["id"] in clean]
        by = {c: [t["score"] for t in rows if t["category"] == c] for c in cats}
        lines.append(f"| {r['brain']} | {r.get('arch', 'baseline')} | **{sum(t['score'] for t in rows) / len(rows):.1f}** | "
                     + " | ".join(f"{sum(v) / len(v):.1f}" if v else "" for v in by.values()) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brain", action="append", required=True, help="gguf:<name>, hf:<repo>, opal:Opal-Cloud, groq:<model>, nvidia:<model> or gemini:<model>, optionally @full/@compact; <model> can be auto")
    ap.add_argument("--judge", default="auto", help="the brain that marks answers, 'auto' for gpt-oss-120b on Groq, or 'none'")
    ap.add_argument("--only", help="comma-separated task ids or categories")
    ap.add_argument("--arch", action="append", choices=["baseline", "smart"], help="baseline, smart, or both (repeat the flag)")
    ap.add_argument("--publish", help="folder to add the results to (index.json and runs/)")
    args = ap.parse_args()
    tasks = TASKS
    if args.only:
        want = set(args.only.split(","))
        tasks = [t for t in TASKS if t["id"] in want or t["category"] in want]
    judge_brain = None
    if args.judge == "auto":
        args.judge = "groq:openai/gpt-oss-120b"  # NVIDIA retired gpt-oss-120b on 2026-09-03
    if args.judge != "none":
        provider, _, model = args.judge.partition(":")
        if os.environ.get(APIS[provider][1]):
            judge_brain = ApiBrain(provider, model)
            judge_brain.spec = args.judge
            JUDGES.add(model)
        else:
            print(f"No {APIS[provider][1]}, so answers get the automatic checks only.")
    results = []
    for spec in args.brain:
        # A frontier model is the yardstick: it answers as it is, with everything in its window, no mind.js round it.
        for arch in (["baseline"] if spec.startswith("gemini:") else args.arch or ["smart"]):
            print(f"{spec} [{arch}]: {len(tasks)} tasks", flush=True)
            r = run(spec, judge_brain, tasks, arch)
            results.append(r)
            print(f"{spec} [{arch}]: {r['score']} ({r['checks']} checks)\n", flush=True)
            if args.publish and r["errors"] < len(tasks):
                print(f"Saved {publish(r, args.publish)}")
            elif args.publish:
                print("Every task failed, so this run isn't saved.")
    print(summary(results))
    print(paired(results))


if __name__ == "__main__":
    main()
