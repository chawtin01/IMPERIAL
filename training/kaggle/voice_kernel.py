# Tunes Opal's own voice on a free Kaggle T4. Kokoro, the open voice model IMPERIAL runs on the phone, describes
# each voice as one small grid of numbers (510 x 256). This searches nearby grids, starting from the voice in
# voices/, and keeps the changes that make her sound more natural and clearer while she still sounds like herself:
#   natural:  UTMOS, a model that predicts how a listening panel would rate speech out of 5
#   clear:    Whisper transcribes her, and every misheard word counts against
#   herself:  Resemblyzer compares her with the starting voice, and drifting too far away counts against
# The "Tune Opal's voice" workflow pushes this script, waits for it, and saves the result for a listen.
import json, os, random, subprocess, sys, time

REPO = "https://github.com/chawtin01/IMPERIAL.git"
START = os.environ.get("OPAL_START", "bf_opal1")
MINUTES = 100        # search time, well inside Kaggle's limit
SAME_VOICE = 0.86    # below this likeness to the starting voice, she's turning into someone else
OUT = "/kaggle/working/opal-voice"

# She practises on these, and is judged at the end on the held-out lines she never practised on.
PRACTICE = [
    "Morning. You've got the dentist at ten, and it'll rain after lunch, so take a coat.",
    "Done. I've moved your call with Sam to Thursday at two.",
    "Honestly? I'm not sure. The figures don't add up, so let me check before you decide.",
    "That's a lovely idea. Do you want me to write the first draft tonight?",
    "Right, three things today: the invoice, the parcel, and calling your mum at six.",
    "It's eighteen degrees in Congleton, with sunny spells until about four o'clock.",
]
HELD_OUT = [
    "Good evening. All systems are running, and I'm at your service.",
    "I've read the chapter. The middle drags a little, but the ending is really strong.",
    "Your train's running eight minutes late, so you've still got time for a coffee.",
    "Night, Conah. I'll remind you about the meeting first thing tomorrow.",
]
# Kokoro's other female voices, for small steps towards their colouring as well as random ones.
NEIGHBOURS = ["bf_emma", "bf_isabella", "bf_alice", "bf_lily", "af_heart", "af_bella", "af_nicole", "af_kore", "af_sarah", "af_aoede"]


def sh(*cmd):
    subprocess.run(list(cmd), check=True)


def main():
    subprocess.run(["nvidia-smi"])
    subprocess.run("apt-get install -y -qq espeak-ng >/dev/null 2>&1", shell=True)
    sh(sys.executable, "-m", "pip", "install", "-q", "kokoro>=0.9.4", "misaki[en]", "resemblyzer", "jiwer", "soundfile")
    sh("git", "clone", "-q", "--depth", "1", REPO, "/kaggle/temp/imperial")

    import numpy as np, soundfile as sf, torch, jiwer
    from huggingface_hub import hf_hub_download
    from kokoro import KModel, KPipeline
    from resemblyzer import VoiceEncoder, preprocess_wav
    from transformers import pipeline as hf_pipeline

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUT, exist_ok=True)
    model = KModel(repo_id="hexgrad/Kokoro-82M").to(dev).eval()
    say_gb = KPipeline(lang_code="b", repo_id="hexgrad/Kokoro-82M", model=False)
    start = torch.from_numpy(np.fromfile(f"/kaggle/temp/imperial/voices/{START}.bin", dtype=np.float32).reshape(510, 1, 256))
    neighbours = [torch.load(hf_hub_download("hexgrad/Kokoro-82M", f"voices/{v}.pt"), weights_only=True).float() for v in NEIGHBOURS]
    spread = torch.stack(neighbours).std(0)  # how much each number varies between real voices: steps follow that

    # The phonemes for each line never change, so work them out once.
    phonemes = {t: [r.phonemes for r in say_gb(t)] for t in PRACTICE + HELD_OUT}

    @torch.no_grad()
    def speak(voice, text):
        # Kokoro picks the row of the grid by how long the line is, as the phone does.
        return np.concatenate([model(ps, voice[len(ps) - 1].to(dev), 1.0).cpu().numpy() for ps in phonemes[text]]).astype(np.float32)

    mos_model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(dev).eval()
    ears = hf_pipeline("automatic-speech-recognition", model="openai/whisper-small.en", device=0 if dev == "cuda" else -1)
    likeness = VoiceEncoder(device=dev)
    words = jiwer.Compose([jiwer.ToLowerCase(), jiwer.RemovePunctuation(), jiwer.RemoveMultipleSpaces(), jiwer.Strip()])

    def to16k(wav):
        return torch.nn.functional.interpolate(torch.from_numpy(wav)[None, None], scale_factor=16000 / 24000, mode="linear")[0, 0].numpy()

    def embed(wavs):
        e = np.mean([likeness.embed_utterance(preprocess_wav(w, source_sr=24000)) for w in wavs], 0)
        return e / np.linalg.norm(e)

    @torch.no_grad()
    def judge(voice, lines, target):
        wavs = [speak(voice, t) for t in lines]
        mos = float(np.mean([mos_model(torch.from_numpy(w)[None].to(dev), 24000).item() for w in wavs]))
        heard = [ears({"raw": to16k(w), "sampling_rate": 16000})["text"] for w in wavs]
        wer = float(np.mean([jiwer.wer(words(t), words(h) or "-") for t, h in zip(lines, heard)]))
        same = float(embed(wavs) @ target)
        score = mos - 3 * wer - 12 * max(0.0, SAME_VOICE - same)
        return {"score": score, "mos": mos, "wer": wer, "same": same}, wavs

    target = embed([speak(start, t) for t in PRACTICE])
    best = start.clone()
    best_j, _ = judge(best, PRACTICE, target)
    first = dict(best_j)
    print(f"Starting voice {START}: natural {best_j['mos']:.2f}/5, misheard {best_j['wer']:.1%}, likeness {best_j['same']:.3f}", flush=True)

    size, tried, kept = 0.25, 0, 0
    began = time.time()
    while time.time() - began < MINUTES * 60:
        tried += 1
        if random.random() < 0.3:
            other = random.choice(neighbours)
            candidate = best + random.uniform(0.02, 0.12) * (other - best)
        else:
            candidate = best + torch.randn_like(best[:1]) * spread * size  # one change for every length, so she stays consistent
        j, _ = judge(candidate, PRACTICE, target)
        if j["score"] > best_j["score"]:
            best, best_j, kept = candidate, j, kept + 1
            size = min(size * 1.15, 0.6)
            print(f"step {tried}: kept #{kept} natural {j['mos']:.2f}, misheard {j['wer']:.1%}, likeness {j['same']:.3f}", flush=True)
        else:
            size = max(size * 0.985, 0.03)
        if tried % 50 == 0:
            print(f"step {tried}, {kept} kept, {int((time.time() - began) / 60)} min", flush=True)

    # The fair test: lines she never practised on, before and after.
    before, before_wavs = judge(start, HELD_OUT, target)
    after, after_wavs = judge(best, HELD_OUT, target)
    print(f"Held-out lines BEFORE: natural {before['mos']:.2f}/5, misheard {before['wer']:.1%}", flush=True)
    print(f"Held-out lines AFTER:  natural {after['mos']:.2f}/5, misheard {after['wer']:.1%}, likeness {after['same']:.3f}", flush=True)
    best.numpy().astype(np.float32).tofile(f"{OUT}/opal-tuned.bin")
    gap = np.zeros(int(24000 * 0.5), np.float32)
    sf.write(f"{OUT}/before.wav", np.concatenate([x for w in before_wavs for x in (w, gap)]), 24000)
    sf.write(f"{OUT}/after.wav", np.concatenate([x for w in after_wavs for x in (w, gap)]), 24000)
    json.dump({"start": START, "steps": tried, "kept": kept, "practice_start": first, "practice_end": best_j,
               "held_out_before": before, "held_out_after": after}, open(f"{OUT}/report.json", "w"), indent=1)
    print("Saved opal-tuned.bin", flush=True)


main()
