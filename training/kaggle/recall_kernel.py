# Trains Opal Recall on Kaggle's free T4 GPUs: a small search model (BGE small, 33M parameters) that finds the
# right memory, earlier message or book passage for what the user says, small enough to run on the iPhone.
# 1. An open model (Qwen3 on vLLM) writes the questions (training/recall_data.py), unless saved ones are reused.
# 2. BGE small is fine-tuned on them, then scored on held-out books and memories against the app's current model.
# 3. It's turned into the phone's format (ONNX, 8-bit) with the cut-off score the app uses.
# The "Train Opal Recall" workflow pushes this script, waits for it, and uploads the result to Hugging Face.
import datetime, json, os, random, subprocess, sys, time, urllib.request

BASE = "BAAI/bge-small-en-v1.5"
CURRENT = "sentence-transformers/all-MiniLM-L6-v2"  # what the app uses today, the score to beat
TEACHER = "Qwen/Qwen3-14B-AWQ"
REPO = "https://github.com/chawtin01/IMPERIAL.git"
REUSE = False  # the workflow sets this to reuse the questions saved on the opal-data branch
PER_BOOK = 110
GEN_HOURS = 3.5  # stop writing questions after this, so training and the workflow both finish in time
EPOCHS = 2
WORK = "/kaggle/working"
PAIRS = f"{WORK}/recall_pairs.jsonl"
OUT = f"{WORK}/opal-recall"


def fetch_books(rd):
    books = {}
    for number, title in rd.BOOKS.items():
        for url in (f"https://www.gutenberg.org/cache/epub/{number}/pg{number}.txt", f"https://www.gutenberg.org/files/{number}/{number}-0.txt"):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "opal-recall-training (one copy per book)"})
                books[title] = rd.gutenberg_body(urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace"))
                break
            except Exception as e:
                print(f"Couldn't fetch {title} from {url}: {e}", flush=True)
        time.sleep(2)  # gently, one book at a time
    print(f"Fetched {len(books)} of {len(rd.BOOKS)} books", flush=True)
    return books


# ---------- 1. Questions, written by the teacher in a child process (vLLM can't hand its GPUs back) ----------
def generate():
    sys.path.insert(0, "/kaggle/temp/imperial/training")
    import recall_data as rd
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    import torch

    rng = random.Random(11)
    books = {t: rd.book_passages(t, text, PER_BOOK, rng) for t, text in fetch_books(rd).items()}
    path = "/kaggle/temp/opal-data/training/data/synthetic.jsonl"
    conversations = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    todo = rd.jobs(books, conversations, rng)
    print(f"{len(todo)} requests: {sum(len(p) for p in books.values())} book passages, {len(conversations)} practice conversations", flush=True)

    tok = AutoTokenizer.from_pretrained(TEACHER)
    llm = LLM(TEACHER, tensor_parallel_size=torch.cuda.device_count(), dtype="half", max_model_len=4096,
              gpu_memory_utilization=0.85, seed=int(time.time()))
    try:
        from vllm.sampling_params import StructuredOutputsParams
        shaped = lambda s: {"structured_outputs": StructuredOutputsParams(json=s)}
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams
        shaped = lambda s: {"guided_decoding": GuidedDecodingParams(json=s)}
    params = {k: SamplingParams(temperature=0.85, top_p=0.95, max_tokens=900, **shaped(s)) for k, s in rd.SCHEMAS.items()}

    started, have, rejected = time.time(), 0, {}
    with open(PAIRS, "a") as f:
        for at in range(0, len(todo), 400):
            batch = todo[at:at + 400]
            prompts = [tok.apply_chat_template([{"role": "user", "content": j["prompt"]}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False) for j in batch]
            results = llm.generate(prompts, [params[j["schema"]] for j in batch])
            for job, res in zip(batch, results):
                for r in rd.take(job, res.outputs[0].text, rejected):
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    have += 1
            f.flush()
            print(f"Written {have} examples from {at + len(batch)}/{len(todo)} requests after {(time.time() - started) / 60:.0f} min. Rejected: {rejected}", flush=True)
            if time.time() - started > GEN_HOURS * 3600:
                print("Out of time for writing; training on what's there.", flush=True)
                break


# ---------- 2. Scoring ----------
def score(model, queries, corpus, answers):
    """Recall@1, recall@5 and mean reciprocal rank: how often the right text comes first, or in the top 5."""
    import numpy as np
    q = model.encode(queries, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
    c = model.encode(corpus, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
    sims = q @ c.T
    ranks = np.array([(sims[i] > sims[i, answers[i]]).sum() for i in range(len(queries))])
    return {"recall@1": float((ranks < 1).mean()), "recall@5": float((ranks < 5).mean()), "mrr": float((1 / (ranks + 1)).mean())}, sims


def evaluate(model, eval_rows, chatter):
    """Scores per kind of search, plus the cut-off: the score that best separates real matches from small talk."""
    import numpy as np
    out, right, best_chatter = {}, [], []
    for kind in ("memory", "chat", "book"):
        rows = [r for r in eval_rows if r["kind"] == kind]
        if not rows:
            continue
        corpus = sorted({r["positive"] for r in rows} | {r["negative"] for r in rows if r.get("negative")})
        index = {t: i for i, t in enumerate(corpus)}
        out[kind], sims = score(model, [r["query"] for r in rows], corpus, [index[r["positive"]] for r in rows])
        right += [sims[i, index[r["positive"]]] for i, r in enumerate(rows)]
        if chatter:
            c = model.encode(corpus, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
            best_chatter += list((model.encode(chatter, normalize_embeddings=True, convert_to_numpy=True) @ c.T).max(axis=1))
    right, best_chatter = np.array(right), np.array(best_chatter)
    if len(best_chatter):
        cuts = np.linspace(0.1, 0.9, 161)
        # Missing a real match costs less than dragging a book into small talk, so wrongly shown counts double.
        cost = [(right < t).mean() + 2 * (best_chatter >= t).mean() for t in cuts]
        t = float(cuts[int(np.argmin(cost))])
        out["threshold"] = round(t, 3)
        out["found_at_threshold"] = float((right >= t).mean())
        out["small_talk_matched_at_threshold"] = float((best_chatter >= t).mean())
    return out


def report(name, m):
    parts = [f"{k} {m[k]['recall@1']:.2f}/{m[k]['recall@5']:.2f}" for k in ("memory", "chat", "book") if k in m]
    extra = f", cut-off {m['threshold']} finds {m['found_at_threshold']:.0%} and lets {m['small_talk_matched_at_threshold']:.0%} of small talk through" if "threshold" in m else ""
    print(f"Scores {name} (recall@1/recall@5): {', '.join(parts)}{extra}", flush=True)


# ---------- 3. The phone's format ----------
def export(model, rows):
    """ONNX in the layout transformers.js reads (onnx/model.onnx and the 8-bit onnx/model_quantized.onnx), checked against PyTorch."""
    import numpy as np, onnxruntime as ort, torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    os.makedirs(f"{OUT}/onnx", exist_ok=True)
    bert = model[0].auto_model.float().cpu().eval()
    tok = model.tokenizer

    class Hidden(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.m(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state

    sample = tok(["a short example", "and a slightly longer one to set the shapes"], padding=True, return_token_type_ids=True, return_tensors="pt")
    names = ["input_ids", "attention_mask", "token_type_ids"]
    args = tuple(sample[n] for n in names)
    axes = {n: {0: "batch_size", 1: "sequence_length"} for n in names + ["last_hidden_state"]}
    try:
        torch.onnx.export(Hidden(bert), args, f"{OUT}/onnx/model.onnx", input_names=names, output_names=["last_hidden_state"],
                          dynamic_axes=axes, opset_version=14, do_constant_folding=True, dynamo=False)
    except TypeError:  # older PyTorch, without the dynamo switch
        torch.onnx.export(Hidden(bert), args, f"{OUT}/onnx/model.onnx", input_names=names, output_names=["last_hidden_state"],
                          dynamic_axes=axes, opset_version=14, do_constant_folding=True)
    quantize_dynamic(f"{OUT}/onnx/model.onnx", f"{OUT}/onnx/model_quantized.onnx", weight_type=QuantType.QUInt8)

    texts = [r["query"] for r in rows[:100]] + [r["positive"] for r in rows[:100]]
    want = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    agreement = {}
    for name in ("model", "model_quantized"):
        sess = ort.InferenceSession(f"{OUT}/onnx/{name}.onnx", providers=["CPUExecutionProvider"])
        got = []
        for t in texts:  # one at a time, as the phone does, so padding can't hide a mistake
            enc = tok([t], truncation=True, max_length=512, return_token_type_ids=True, return_tensors="np")
            h = sess.run(None, {n: enc[n].astype(np.int64) for n in names})[0][:, 0]  # BGE uses the first token
            got.append(h[0] / np.linalg.norm(h[0]))
        agreement[name] = float(np.mean(np.sum(np.array(got) * want, axis=1)))
    print(f"Phone version matches the trained model: {agreement}", flush=True)
    return agreement


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "generate":
        return generate()
    subprocess.run(["nvidia-smi"])
    subprocess.run(["git", "clone", "-q", "--depth", "1", REPO, "/kaggle/temp/imperial"], check=True)
    subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", "opal-data", REPO, "/kaggle/temp/opal-data"])
    sys.path.insert(0, "/kaggle/temp/imperial/training")
    import recall_data as rd

    saved = "/kaggle/temp/opal-data/training/data/recall_pairs.jsonl"
    if REUSE and os.path.exists(saved):
        subprocess.run(["cp", saved, PAIRS], check=True)
        print("Reusing the saved questions from the opal-data branch", flush=True)
    else:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchaudio"])
        subprocess.run([sys.executable, "/kaggle/temp/imperial/training/kaggle/recall_kernel.py", "generate"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers[train]==6.2.0", "accelerate>=1.1.0", "datasets", "onnx", "onnxruntime"], check=True)

    import torch
    from datasets import Dataset
    from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
    from sentence_transformers.base import BatchSamplers
    from sentence_transformers.sentence_transformer import losses

    rng = random.Random(7)
    records = [json.loads(l) for l in open(PAIRS)]
    for r in records:
        r["split"] = rd.split(r)
    rd.add_negatives([r for r in records if r["split"] == "train"], rng)
    rd.add_negatives([r for r in records if r["split"] == "eval"], rng)
    train = [r for r in records if r["split"] == "train" and r["kind"] != "chatter"]
    held = [r for r in records if r["split"] == "eval" and r["kind"] != "chatter"]
    chatter = [r["query"] for r in records if r["kind"] == "chatter"]
    counts = {k: sum(r["kind"] == k for r in train) for k in ("memory", "chat", "book")}
    print(f"Training on {len(train)} examples {counts}; scoring on {len(held)} held-out and {len(chatter)} small-talk messages", flush=True)
    if len(train) < 500:
        sys.exit("Too few examples to train on. See the writing log above.")

    current = evaluate(SentenceTransformer(CURRENT, device="cuda"), held, chatter)
    report(f"today ({CURRENT})", current)
    model = SentenceTransformer(BASE, device="cuda")
    model.max_seq_length = 512
    report(f"before training ({BASE})", evaluate(model, held, chatter))

    rng.shuffle(train)
    data = Dataset.from_dict({"anchor": [r["query"] for r in train], "positive": [r["positive"] for r in train],
                              "negative": [r["negative"] for r in train]})
    args = SentenceTransformerTrainingArguments(
        output_dir=f"{WORK}/checkpoints", num_train_epochs=EPOCHS, per_device_train_batch_size=128, learning_rate=3e-5,
        warmup_ratio=0.1, fp16=True, batch_sampler=BatchSamplers.NO_DUPLICATES, logging_steps=20, save_strategy="no", report_to="none")
    # Every other passage in the batch counts as a wrong answer too; the cached version fits a big batch on a T4.
    loss = losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=32)
    SentenceTransformerTrainer(model=model, args=args, train_dataset=data, loss=loss).train()

    trained = evaluate(model, held, chatter)
    report("after training (Opal Recall)", trained)
    mrr = lambda m: sum(m[k]["mrr"] for k in ("memory", "chat", "book") if k in m)
    better = mrr(trained) > mrr(current)
    print(("Opal Recall beats today's model." if better else "Opal Recall is NOT better than today's model; the workflow won't upload it."), flush=True)

    model.save(OUT)
    agreement = export(model, held or train)
    info = {"name": "Opal Recall", "base": BASE, "pooling": "cls", "max_chars": rd.CHUNK, "threshold": trained.get("threshold", 0.5),
            "trained": datetime.date.today().isoformat(), "examples": counts, "scores": trained, "scores_before": current,
            "phone_agreement": agreement, "better": bool(better and agreement["model_quantized"] > 0.97)}
    json.dump(info, open(f"{OUT}/opal_recall.json", "w"), indent=2)
    with open(f"{OUT}/README.md", "w") as f:
        f.write(f"""---
license: mit
base_model: {BASE}
library_name: sentence-transformers
tags: [sentence-transformers, feature-extraction, transformers.js]
---
# Opal Recall

The memory search model in the IMPERIAL app: it finds the right saved memory, earlier message or book passage for what
the user says, on the iPhone. {BASE} fine-tuned on {sum(counts.values())} examples. Use CLS pooling and normalise.

Training data: questions written by {TEACHER} (Apache 2.0) about passages from public-domain Project Gutenberg novels,
invented memories, and messages from practice conversations written by open models. No real user data.

Held-out scores (recall@1 / recall@5): {json.dumps({k: [round(trained[k]['recall@1'], 3), round(trained[k]['recall@5'], 3)] for k in counts if k in trained})}.
Scores below {info['threshold']} mean "not relevant".
""")
    print(f"\nSaved Opal Recall to {OUT}: {sorted(os.listdir(OUT))}", flush=True)


if __name__ == "__main__":
    main()
