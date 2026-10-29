# Runs on Kaggle's free T4 GPUs: a big open model writes Opal-1's practice conversations.
# Kaggle's image is Python 3.13, so it takes the latest vLLM.
# The "Opal-1 conversations on Kaggle" workflow pushes this script, waits for it, and collects synthetic.jsonl.
import json, os, subprocess, sys, time

COUNT = 1000  # the workflow replaces this with how many conversations to write
TEACHER_MODEL = "Qwen/Qwen3-32B-AWQ"
REPO = "https://github.com/chawtin01/IMPERIAL.git"
CHUNK = 300  # requests per round
YIELD = 0.3  # roughly the share of the teacher's conversations that pass the checks
HOURS = 4.5  # stop starting new rounds after this, so the workflow collects before its own time limit

# vLLM starts helper processes that re-import this script, so everything runs inside main().
def main():
    global g
    subprocess.run(["nvidia-smi"])
    subprocess.run(["git", "clone", "-q", "--depth", "1", REPO, "/kaggle/temp/imperial"], check=True)
    sys.path.insert(0, "/kaggle/temp/imperial/training")
    import generate as g

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
    # vLLM brings its own PyTorch; Kaggle's torchaudio no longer matches it and isn't needed.
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchaudio"])

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    gpus = torch.cuda.device_count()
    print(f"{gpus} GPUs: {[torch.cuda.get_device_name(i) for i in range(gpus)]}", flush=True)
    if gpus < 2 or torch.cuda.get_device_capability(0) < (7, 5):
        sys.exit("Needs Kaggle's 2 x T4 GPUs (Settings > Accelerator > GPU T4 x2).")

    tok = AutoTokenizer.from_pretrained(TEACHER_MODEL)
    # Leaves room for the JSON-shape machinery, which ran a full GPU out of memory at 0.92.
    llm = LLM(TEACHER_MODEL, tensor_parallel_size=gpus, dtype="half", max_model_len=8192,
              gpu_memory_utilization=0.85, seed=int(time.time()))
    # The teacher is held to the JSON shape as it writes, so no conversation is lost to broken JSON.
    try:
        from vllm.sampling_params import StructuredOutputsParams
        shape = {"structured_outputs": StructuredOutputsParams(json=g.SCHEMA)}
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams
        shape = {"guided_decoding": GuidedDecodingParams(json=g.SCHEMA)}
    params = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=2200, **shape)
    try:
        llm.generate(["Say hi in JSON."], SamplingParams(max_tokens=40, **shape))
    except Exception as e:  # this vLLM can't hold it to the shape: carry on without
        print(f"Structured output unavailable ({e}); writing freely.", flush=True)
        params = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=2200)

    out_path = "/kaggle/working/synthetic.jsonl"
    have, rejected, round_no = 0, {}, 0
    started = time.time()
    while have < COUNT and round_no < 60:
        round_no += 1
        # One conversation per request, so the model can batch hundreds at once.
        # Chunks of a few hundred, saved as they finish, so a crash or timeout keeps everything before it.
        jobs = [g.new_job(1) for _ in range(min(CHUNK, int((COUNT - have) / YIELD) + 8))]
        prompts = [tok.apply_chat_template([{"role": "user", "content": j["prompt"]}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False) for j in jobs]
        results = llm.generate(prompts, params)
        with open(out_path, "a") as f:
            for job, res in zip(jobs, results):
                try:
                    records = g.take(job, res.outputs[0].text, rejected)
                except Exception as e:
                    rejected[f"crash: {type(e).__name__}"] = rejected.get(f"crash: {type(e).__name__}", 0) + 1
                    records = []
                for record in records:
                    if have < COUNT:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        have += 1
        print(f"Round {round_no}: {have}/{COUNT} kept after {(time.time() - started) / 60:.0f} min. Rejected so far: {rejected}", flush=True)
        if time.time() - started > HOURS * 3600:
            break

    print(f"Done: {have} conversations.")


if __name__ == "__main__":
    main()
