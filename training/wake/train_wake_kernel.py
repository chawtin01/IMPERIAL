# Trains the "Hey Opal" wake word on Kaggle for free, the way openWakeWord does it:
#   1. Piper, a free open text-to-speech engine, says "Hey Opal" in about 1,000 different voices, at different
#      speeds, and the clips are roughened with noise, room echo and phone-like tone.
#   2. It also says near misses ("hey Opel", "hey apple", "hey pal") and ordinary sentences, which teach it what
#      isn't her name, alongside openWakeWord's 2,000 hours of everyday sound already turned into features.
#   3. Every clip becomes the same speech features the phone computes (wake.js), and a small network learns to
#      score the last 1.28 seconds. It's tested on voices it never trained on, and on 11 hours of other audio
#      to count false wakes per hour, which sets how sure it must be before waking her.
# The "Train Hey Opal" workflow pushes this script, waits, and saves wake/hey_opal.onnx and .json to the app.
import json, math, os, random, subprocess, sys, time
from multiprocessing import Pool

OUT = "/kaggle/working"
TMP = "/kaggle/temp" if os.path.isdir("/kaggle") else "/tmp/wake"
SR = 16000
WINDOW = 32000  # 2 s of sound gives exactly 16 speech features, the model's input
POSITIVES = 9000
NEAR_MISSES = 7000
TARGET_FA_PER_HOUR = 0.5
STEPS = 25000
OW = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/"

VOICES = [  # (path in rhasspy/piper-voices, kept for testing only)
    ("en/en_US/libritts_r/medium/en_US-libritts_r-medium", False),
    ("en/en_GB/vctk/medium/en_GB-vctk-medium", False),
    ("en/en_GB/northern_english_male/medium/en_GB-northern_english_male-medium", False),
    ("en/en_GB/southern_english_female/low/en_GB-southern_english_female-low", False),
    ("en/en_GB/jenny_dioco/medium/en_GB-jenny_dioco-medium", False),
    ("en/en_GB/cori/high/en_GB-cori-high", False),
    ("en/en_GB/aru/medium/en_GB-aru-medium", False),
    ("en/en_GB/semaine/medium/en_GB-semaine-medium", False),
    ("en/en_US/l2arctic/medium/en_US-l2arctic-medium", False),
    ("en/en_US/arctic/medium/en_US-arctic-medium", False),
    ("en/en_US/lessac/medium/en_US-lessac-medium", False),
    ("en/en_GB/alba/medium/en_GB-alba-medium", True),
    ("en/en_US/ryan/high/en_US-ryan-high", True),
    ("en/en_US/hfc_female/medium/en_US-hfc_female-medium", True),
]

WAKE = ["hey opal", "hey, opal", "hey opal.", "hey opal!", "hey opal?", "hey, opal!", "Hey Opal,", "hey opal...", "heyy opal"]

NEAR = [
    "hey opel", "hey apple", "hey paul", "hey pal", "hey oprah", "hey all", "hey noble", "hey global", "hey open",
    "hey oval", "hey hope", "hey poll", "hey bowl", "hey people", "hey apollo", "hey opera", "hey okay", "hey o",
    "hey google", "hey siri", "hey jarvis", "hey alexa", "hey ophelia", "hey nopal", "hey dopple", "hey hopper",
    "hey hole", "hey hold on", "hey, oh well", "a opal", "the opal", "an opal ring", "my opal necklace", "okay",
    "hello", "hey", "hey you", "hey there", "hey mabel", "hey april", "hey local", "hey pebble",
    "they hope all", "may all", "hey ho", "hey soap", "hey rope", "hey coat", "hey total", "hey mobile",
    "hey, opportunity", "hey Opa", "hey chopper", "hey popular", "hey, appeal", "hey oak", "hey Otto",
]

WORDS = ("the a my your this that one two time day way people world life work home night water money house school "
         "phone car food friend family morning evening week year today tomorrow later now again here there what when "
         "where why how who is was are going want need like know think see look get make take give find tell ask call "
         "put open close start stop turn play send read write buy pay remind check change keep help show watch listen "
         "music kettle lights weather dinner lunch meeting train bus shop garden dog cat kids mum dad please thanks "
         "sorry yes no maybe really just still never always quite very big small good bad new old long short hot cold").split()


def sh(*cmd):
    subprocess.run(list(cmd), check=True)


def sentences(n, rng):
    out = []
    for _ in range(n):
        out.append(" ".join(rng.choice(WORDS) for _ in range(rng.randint(2, 9))))
    return out


# ---------- Speech ----------
_voices = {}


def voice(path):
    from piper import PiperVoice
    if path not in _voices:
        _voices[path] = PiperVoice.load(f"{TMP}/voices/{path.split('/')[-1]}.onnx")
    return _voices[path]


def speak(job):
    """Says one line with one voice; returns 16 kHz float audio in 16-bit range, or None."""
    import numpy as np
    from scipy.signal import resample_poly
    from piper import SynthesisConfig
    path, text, seed = job
    rng = random.Random(seed)
    try:
        v = voice(path)
        speakers = max(1, v.config.num_speakers)
        cfg = SynthesisConfig(speaker_id=rng.randrange(speakers) if speakers > 1 else None,
                              length_scale=rng.uniform(0.75, 1.35), noise_scale=rng.uniform(0.4, 0.9),
                              noise_w_scale=rng.uniform(0.5, 1.0))
        audio = np.concatenate([c.audio_int16_array for c in v.synthesize(text, syn_config=cfg)]).astype(np.float32)
        sr = v.config.sample_rate
        if sr != SR:
            g = math.gcd(sr, SR)
            audio = resample_poly(audio, SR // g, sr // g).astype(np.float32)
        # Trim the silence Piper leaves either side, so the phrase can be placed exactly.
        loud = np.flatnonzero(np.abs(audio) > 0.02 * (np.abs(audio).max() + 1e-6))
        return audio[max(0, loud[0] - 800): loud[-1] + 800] if len(loud) else None
    except Exception as e:
        print(f"speak failed ({path.split('/')[-1]}, {text!r}): {e}", flush=True)
        return None


def say_all(lines, voices, seed):
    rng = random.Random(seed)
    jobs = [(rng.choice(voices), line, rng.randrange(1 << 30)) for line in lines]
    with Pool(os.cpu_count()) as pool:
        clips = pool.map(speak, jobs, chunksize=32)
    return [c for c in clips if c is not None and len(c) > 1600]


# ---------- Making it sound like a real phone in a real room ----------
def coloured_noise(n, rng, np):
    kind = rng.choice(["white", "pink", "brown"])
    x = np.random.default_rng(rng.randrange(1 << 30)).standard_normal(n).astype(np.float32)
    if kind != "white":
        f = np.fft.rfft(x)
        x = np.fft.irfft(f / (np.sqrt(np.arange(1, len(f) + 1)) if kind == "pink" else np.arange(1, len(f) + 1)), n)
    return (x / (x.std() + 1e-9)).astype(np.float32)


def place(clip, rng, np, length, end_gap=(0, 3200)):
    """Puts the clip in a window so it ends a little before the window does."""
    out = np.zeros(length, np.float32)
    end = length - rng.randint(*end_gap)
    clip = clip[-end:]
    out[end - len(clip): end] = clip
    return out


def roughen(x, rng, np, rirs, babble):
    from scipy.signal import fftconvolve, butter, sosfilt
    x = x * rng.uniform(0.3, 1.0) * 32767 / (np.abs(x).max() + 1e-6)
    if rirs and rng.random() < 0.5:
        r = rng.choice(rirs)
        x = fftconvolve(x, r)[: len(x)].astype(np.float32)
    if rng.random() < 0.7:
        sos = butter(2, [rng.uniform(80, 350), rng.uniform(3400, 7800)], btype="band", fs=SR, output="sos")
        x = sosfilt(sos, x).astype(np.float32)
    speech = np.sqrt(np.mean(x ** 2)) + 1e-6
    noise = coloured_noise(len(x), rng, np)
    if babble and rng.random() < 0.4:
        b = rng.choice(babble)
        start = rng.randint(0, max(0, len(b) - len(x)))
        b = b[start: start + len(x)]
        noise = np.pad(b, (0, len(x) - len(b))) + 0.1 * noise * (np.std(b) + 1)
    snr = rng.uniform(3, 30) if rng.random() < 0.85 else 60
    noise = noise / (np.sqrt(np.mean(noise ** 2)) + 1e-6) * speech / (10 ** (snr / 20))
    x = x + noise
    peak = np.abs(x).max()
    if peak > 32000:
        x = x * 32000 / peak
    return x.astype(np.float32)


def main():
    t0 = time.time()
    os.makedirs(f"{TMP}/voices", exist_ok=True)
    sh(sys.executable, "-m", "pip", "install", "-q", "piper-tts", "onnxruntime", "soundfile", "onnx", "onnxscript", "tqdm", "huggingface_hub")
    sh(sys.executable, "-m", "pip", "install", "-q", "--no-deps", "openwakeword==0.6.0")
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from openwakeword.utils import AudioFeatures

    for f in ["melspectrogram.onnx", "embedding_model.onnx"]:
        sh("wget", "-q", "-O", f"{TMP}/{f}", OW + f)

    # ---------- Voices ----------
    train_voices, test_voices = [], []
    for path, test in VOICES:
        name = path.split("/")[-1]
        try:
            for ext in [".onnx", ".onnx.json"]:
                got = hf_hub_download("rhasspy/piper-voices", path + ext, local_dir=f"{TMP}/hf")
                os.replace(got, f"{TMP}/voices/{name}{ext}")
            (test_voices if test else train_voices).append(path)
        except Exception as e:
            print(f"Voice {name} not available: {e}")
    print(f"Voices: {len(train_voices)} to learn from, {len(test_voices)} kept for testing", flush=True)
    assert train_voices and test_voices, "no voices downloaded"

    rng = random.Random(7)
    pos = say_all([rng.choice(WAKE) for _ in range(POSITIVES)], train_voices, 1)
    near = say_all([rng.choice(NEAR) for _ in range(NEAR_MISSES // 2)] + sentences(NEAR_MISSES // 2, rng), train_voices, 2)
    pos_test = say_all([rng.choice(WAKE) for _ in range(600)], test_voices, 3)
    near_test = say_all([rng.choice(NEAR) for _ in range(600)], test_voices, 4)
    print(f"Spoken clips: {len(pos)} 'Hey Opal', {len(near)} near misses and sentences, "
          f"test {len(pos_test)} + {len(near_test)} ({(time.time() - t0) / 60:.0f} min)", flush=True)

    # Room echoes (MIT's recordings of real rooms), if Hugging Face has them.
    rirs = []
    try:
        import soundfile as sf
        d = snapshot_download("davidscripka/MIT_environmental_impulse_responses", repo_type="dataset", local_dir=f"{TMP}/rir")
        for root, _, files in os.walk(d):
            for f in files:
                if f.endswith(".wav"):
                    r, sr = sf.read(os.path.join(root, f), dtype="float32")
                    if sr == SR:
                        rirs.append(r / (np.abs(r).max() + 1e-6))
    except Exception as e:
        print(f"Room echoes not available: {e}")
    print(f"Room echoes: {len(rirs)}", flush=True)
    babble = [c for c in near[:1500]]

    def windows(clips, copies, seed, length=WINDOW, end_gap=(0, 3200)):
        r = random.Random(seed)
        return np.stack([roughen(place(c / 32767, r, np, length, end_gap), r, np, rirs, babble)
                         for _ in range(copies) for c in clips]).astype(np.int16)

    af = AudioFeatures(melspec_model_path=f"{TMP}/melspectrogram.onnx", embedding_model_path=f"{TMP}/embedding_model.onnx",
                       inference_framework="onnx", ncpu=os.cpu_count())

    def features(audio):
        return np.concatenate([af.embed_clips(audio[i:i + 2048], batch_size=256, ncpu=os.cpu_count())
                               for i in range(0, len(audio), 2048)]).astype(np.float32)

    X_pos = features(windows(pos, 3, 10))
    # Near misses sit anywhere in the window, and some windows are only noise.
    X_near = features(windows(near, 2, 11, end_gap=(0, 16000)))
    X_noise = features(np.stack([coloured_noise(WINDOW, random.Random(i), np) * random.Random(i).uniform(10, 3000)
                                 for i in range(3000)]).clip(-32000, 32000).astype(np.int16))
    # Testing slides along 3 s of sound, as the phone does, and takes the highest score.
    T_pos = features(windows(pos_test, 1, 12, length=48000, end_gap=(3200, 12000)))
    T_near = features(windows(near_test, 1, 13, length=48000, end_gap=(3200, 12000)))
    print(f"Features: {X_pos.shape} positive, {X_near.shape} near misses, {X_noise.shape} noise "
          f"({(time.time() - t0) / 60:.0f} min)", flush=True)

    # ---------- Everyday sound: openWakeWord's 2,000 hours, already as features ----------
    acav = np.load(hf_hub_download("davidscripka/openwakeword_features", "openwakeword_features_ACAV100M_2000_hrs_16bit.npy",
                                   repo_type="dataset", local_dir=f"{TMP}/hf"), mmap_mode="r")
    take = min(len(acav), 3_000_000)
    start = random.Random(5).randrange(0, len(acav) - take + 1)
    X_acav = np.asarray(acav[start:start + take], dtype=np.float16)
    val = np.load(hf_hub_download("davidscripka/openwakeword_features", "validation_set_features.npy",
                                  repo_type="dataset", local_dir=f"{TMP}/hf")).astype(np.float32)
    val_hours = len(val) * 0.08 / 3600
    print(f"Everyday sound: {X_acav.shape} features to learn from, {val_hours:.1f} hours to test false wakes", flush=True)

    # ---------- Training ----------
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Flatten(), torch.nn.Linear(16 * 96, 128), torch.nn.LayerNorm(128), torch.nn.ReLU(),
        torch.nn.Linear(128, 128), torch.nn.LayerNorm(128), torch.nn.ReLU(),
        torch.nn.Linear(128, 1)).to(dev)  # scores as logits while training; the saved model adds the sigmoid
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=STEPS, pct_start=0.1)
    tp, tn, tz = (torch.tensor(a, device=dev) for a in (X_pos, X_near, X_noise))
    nprng = np.random.default_rng(0)
    bce = torch.nn.BCEWithLogitsLoss()

    @torch.no_grad()
    def logits(x, batch=8192):
        return np.concatenate([model(torch.tensor(x[i:i + batch], device=dev).float()).squeeze(1).cpu().numpy()
                               for i in range(0, len(x), batch)])

    def score(x):
        return 1 / (1 + np.exp(-logits(x)))

    # Hard negatives: the everyday sounds and near misses the model currently mistakes for her name, found
    # every so often and drilled hardest. This is what brings false wakes down.
    hard = torch.zeros((0, 16, 96), device=dev)
    for step in range(STEPS):
        if step >= STEPS // 5 and step % 2500 == 0:
            pick = np.sort(nprng.choice(len(X_acav), min(400_000, len(X_acav)), replace=False))
            pool = np.concatenate([X_acav[pick].astype(np.float32), X_near])
            s_ = score(pool)
            worst = pool[np.argsort(-s_)[:20000]][np.sort(-s_)[:20000] < -0.05]
            hard = torch.cat([hard, torch.tensor(worst, device=dev)])[-60000:]
            print(f"step {step}: {int((s_ > 0.5).sum())} of {len(pool)} negatives still fool it, hard pool {len(hard)}", flush=True)
        a = tp[torch.randint(len(tp), (256,), device=dev)]
        b = tn[torch.randint(len(tn), (256,), device=dev)]
        z = tz[torch.randint(len(tz), (64,), device=dev)]
        c = torch.tensor(X_acav[np.sort(nprng.integers(0, len(X_acav), 1024))], device=dev).float()
        h = hard[torch.randint(len(hard), (256,), device=dev)] if len(hard) else hard
        # Each kind of sound is averaged on its own, so a big batch of negatives can't drown out her name.
        # Mistakes count more as training goes on, which is what keeps false wakes rare.
        ramp = min(1, step / (0.6 * STEPS))
        f = lambda t: model(t).squeeze(1)
        loss = bce(f(a), torch.ones(len(a), device=dev)) + (1 + 9 * ramp) * bce(f(b), torch.zeros(len(b), device=dev)) \
            + bce(f(z), torch.zeros(len(z), device=dev)) + (1 + 29 * ramp) * bce(f(c), torch.zeros(len(c), device=dev))
        if len(h):
            loss = loss + 10 * bce(f(h), torch.zeros(len(h), device=dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 2500 == 0 or step == STEPS - 1:
            print(f"step {step} loss {loss.item():.4f}", flush=True)
    model.eval()

    # ---------- Testing ----------
    def best_over_time(t):
        n = t.shape[1] - 15
        return logits(np.stack([t[:, i:i + 16] for i in range(n)], 1).reshape(-1, 16, 96)).reshape(len(t), n).max(1)

    p_scores, n_scores = best_over_time(T_pos), best_over_time(T_near)
    stream = logits(np.lib.stride_tricks.sliding_window_view(val, (16, 96))[:, 0])

    def false_wakes(th):
        hits, quiet = 0, 0
        for s in stream:
            if quiet:
                quiet -= 1
            elif s >= th:
                hits, quiet = hits + 1, 25  # the app waits 2 s after waking
        return hits / val_hours

    rows = []
    # Bars are set on the raw scores, picked to give up a little more of her name each time: a model this sure
    # of itself puts every bar worth trying above 0.9999, where the 0-to-1 score can't tell them apart.
    for keep in [0.99, 0.97, 0.95, 0.92, 0.9, 0.87, 0.85, 0.82, 0.8, 0.75, 0.7, 0.6, 0.5]:
        th = float(np.quantile(p_scores, 1 - keep))
        rows.append((th, float((p_scores >= th).mean()), false_wakes(th), float((n_scores >= th).mean())))
        print(f"bar {th:.2f}: hears {rows[-1][1]:.1%} of 'Hey Opal' from new voices, "
              f"{rows[-1][2]:.2f} false wakes per hour, wakes for {rows[-1][3]:.1%} of near misses", flush=True)
    # The lowest bar that keeps false wakes rare (and, if it can, near misses too) hears her most often.
    fine = [r for r in rows if r[2] <= TARGET_FA_PER_HOUR]
    ok = [r for r in fine if r[1] >= 0.8 and r[3] <= 0.1] or [r for r in fine if r[1] >= 0.8] or fine
    th, recall, fa, near_rate = ok[0] if ok else rows[-1]

    # ---------- Saving ----------
    x0 = torch.zeros(1, 16, 96)
    # The saved model is shifted so the chosen bar sits at 0.5, which is what the app compares against.
    class Shift(torch.nn.Module):
        def forward(self, x):
            return x - th

    cpu = torch.nn.Sequential(model.cpu(), Shift(), torch.nn.Sigmoid()).eval()
    kwargs = dict(input_names=["input"], output_names=["score"], opset_version=13)
    try:
        torch.onnx.export(cpu, x0, f"{OUT}/hey_opal.onnx", dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(cpu, x0, f"{OUT}/hey_opal.onnx", **kwargs)
    import onnxruntime as ort
    check = np.asarray(X_pos[:4], np.float32)
    got = np.concatenate([ort.InferenceSession(f"{OUT}/hey_opal.onnx").run(None, {"input": check[i:i + 1]})[0] for i in range(4)])
    assert np.allclose(got.ravel(), cpu(torch.tensor(check)).detach().numpy().ravel(), atol=1e-4), "ONNX export doesn't match"
    meta = {"version": time.strftime("%Y%m%d%H%M"), "threshold": 0.5, "raw_bar": round(th, 3), "recall": round(recall, 4),
            "false_wakes_per_hour": round(fa, 3), "near_miss_wakes": round(near_rate, 4),
            "test_hours": round(val_hours, 1), "voices": len(train_voices), "positives": int(len(X_pos))}
    json.dump(meta, open(f"{OUT}/hey_opal.json", "w"), indent=1)
    print("RESULT " + json.dumps(meta), flush=True)
    print(f"Done in {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
