# Trains Opal-1 on a free Kaggle T4: LoRA on Qwen3 1.7B with Opal's practice conversations (and, if the
# private dataset is attached, the user's real chats), then merges it into one ordinary model.
# The "Train Opal-1" workflow pushes this script, waits for it, and uploads the result to Hugging Face.
import glob, json, math, os, random, re, subprocess, sys, time

BASE = "Qwen/Qwen3-1.7B"
REPO = "https://github.com/chawtin01/IMPERIAL.git"
EPOCHS = 3
RANK = 32
REAL_WEIGHT = 2  # the user's real chats count twice: they're the best guide to how Opal sounds
MAX_LEN = 2048
OUT = "/kaggle/working/opal-1"

# Spot checks after training, so the log shows how she sounds.
SPOT_CHECKS = [
    "haha yeah",
    "ugh work was rough today, my manager had a go at me in front of everyone",
    "remind me to call mum at 6 tomorrow",
    "put the dentist in for thursday at 2",
    "what's the weather doing in Congleton?",
    "are you actually annoyed with me?",
    "what does OPAL stand for?",
    "should I buy the car now or wait till next month?",
    "right, off to bed. night",
]


def main():
    subprocess.run(["nvidia-smi"])
    subprocess.run(["git", "clone", "-q", "--depth", "1", REPO, "/kaggle/temp/imperial"], check=True)
    subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", "opal-data", REPO, "/kaggle/temp/opal-data"], check=True)
    sys.path.insert(0, "/kaggle/temp/imperial/training")
    import generate as g
    from compact_prompt import compact_prompt
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft"], check=True)
    # Kaggle's torchao is too old for peft, which then refuses to start; LoRA doesn't need it.
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # ---------- Data ----------
    synthetic = [json.loads(l) for l in open("/kaggle/temp/opal-data/training/data/synthetic.jsonl")]
    reasons = {}
    kept = []
    for r in synthetic:
        why = g.recheck(r)
        if why:
            reasons[why] = reasons.get(why, 0) + 1
        else:
            kept.append(r)
    # The real chats file may arrive as .jsonl or, from a phone, .txt.
    files = [f for f in glob.glob("/kaggle/input/**/*", recursive=True) if f.endswith((".jsonl", ".txt"))]
    real = [json.loads(l) for f in files for l in open(f) if l.strip().startswith("{")]
    print(f"Practice conversations: {len(kept)} of {len(synthetic)} pass today's checks (rejected: {reasons})")
    print(f"Real chats: {len(real)}" + ("" if real else " (private dataset not attached)"), flush=True)
    data = kept + real * REAL_WEIGHT
    # Older data carries an older tool list; everyone trains on today's, the one the app will send.
    from compact_prompt import TOOLS, week_ahead
    for r in data:
        sysmsg = r["messages"][0]
        if "\nTools (reply with only" in sysmsg["content"]:
            sysmsg["content"] = sysmsg["content"].split("\nTools (reply with only")[0] + "\n" + TOOLS
        # And the coming week's dates, which the app sends now.
        today = re.search(r"Today is (.*?)\.\n", sysmsg["content"])
        if today and "Coming days:" not in sysmsg["content"] and week_ahead(today.group(1)):
            sysmsg["content"] = sysmsg["content"].replace(today.group(0), today.group(0) + week_ahead(today.group(1)) + "\n", 1)
    random.seed(7)
    random.shuffle(data)

    tok = AutoTokenizer.from_pretrained(BASE)
    # Plain ChatML, exactly what the phone's runtime sends (its "qwen2" template), with no thinking block.
    def encode(messages):
        ids, labels = [], []
        for m in messages:
            head = tok(f"<|im_start|>{m['role']}\n", add_special_tokens=False)["input_ids"]
            body = tok(f"{m['content']}<|im_end|>\n", add_special_tokens=False)["input_ids"]
            ids += head + body
            # Only Opal's own words are learned from.
            labels += [-100] * len(head) + (body if m["role"] == "assistant" else [-100] * len(body))
        return ids[:MAX_LEN], labels[:MAX_LEN]

    examples = [encode(r["messages"]) for r in data]
    examples = [e for e in examples if any(x != -100 for x in e[1])]
    print(f"Training on {len(examples)} examples, {sum(len(e[0]) for e in examples)} tokens", flush=True)

    # ---------- Model ----------
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map={"": 0})
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=RANK * 2, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():  # the T4 has no bf16, so the small trainable part stays in full precision
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    # ---------- Training ----------
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    accum, tokens_per_step = 16, 0
    steps = math.ceil(len(examples) * EPOCHS / accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 20) * max(0.05, 0.5 * (1 + math.cos(math.pi * s / steps))))
    scaler = torch.amp.GradScaler("cuda")
    model.train()
    started, step, running = time.time(), 0, []
    for epoch in range(EPOCHS):
        random.shuffle(examples)
        for i, (ids, labels) in enumerate(examples):
            x = torch.tensor([ids], device="cuda")
            y = torch.tensor([labels], device="cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=x, labels=y).loss / accum
            scaler.scale(loss).backward()
            running.append(loss.item() * accum)
            if (i + 1) % accum == 0 or i == len(examples) - 1:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step % 10 == 0:
                    print(f"epoch {epoch + 1} step {step}/{steps} loss {sum(running) / len(running):.3f} ({(time.time() - started) / 60:.0f} min)", flush=True)
                    running = []

    # ---------- Spot checks ----------
    model.eval()
    system = compact_prompt("Thursday 29 October 2026 at 19:30", ["Name is Conah", "Lives in Congleton, Cheshire"])
    for q in SPOT_CHECKS:
        prompt = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
        x = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            out = model.generate(**x, max_new_tokens=160, do_sample=True, temperature=0.7, top_p=0.9,
                                 eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
        print(f"\nUSER: {q}\nOPAL-1: {tok.decode(out[0][x['input_ids'].shape[1]:], skip_special_tokens=True).strip()}", flush=True)

    # ---------- Save ----------
    merged = model.merge_and_unload()
    for p in merged.parameters():
        p.data = p.data.half()
    merged.save_pretrained(OUT, safe_serialization=True)
    tok.save_pretrained(OUT)
    with open(f"{OUT}/README.md", "w") as f:
        f.write(f"# Opal-1\n\nOpal, the assistant in the IMPERIAL app: {BASE} fine-tuned with LoRA (rank {RANK}, {EPOCHS} epochs) "
                f"on {len(kept)} practice conversations{' and the owner' + chr(39) + 's real chats' if real else ''}.\n")
    print(f"\nSaved Opal-1 to {OUT}: {sorted(os.listdir(OUT))}")


if __name__ == "__main__":
    main()
