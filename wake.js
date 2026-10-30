// "Hey Opal": a small wake-word model that listens on the iPhone while IMPERIAL is open (see training/wake/).
// Nothing leaves the phone. It works the way openWakeWord does: every 80 ms of sound (16 kHz) becomes a few
// rows of a mel spectrogram, the last 76 rows become one speech embedding of 96 numbers, and the last 16
// embeddings (1.28 seconds) go to the Hey Opal model, which scores how sure it is that she was called.
// iPhone only lets a web app use the microphone while it is open on screen, so listening stops whenever
// IMPERIAL is in the background or the phone is locked, and starts again when it comes back.

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const CHUNK = 1280; // 80 ms at 16 kHz
const MEL_CONTEXT = 480; // the mel model needs three extra frames of sound before each chunk
const MEL_ROWS = 76;
const FEATURES = 16;

// The trained model's details, or null while there isn't one yet (the app then uses Apple's speech recognition).
let info;
export async function wakeInfo() {
  if (info !== undefined) return info;
  try {
    const res = await fetch("wake/hey_opal.json", { cache: "no-cache" });
    info = res.ok ? await res.json() : null;
  } catch {
    info = null;
  }
  return info;
}

let loading = null;
function loadModels() {
  loading ??= (async () => {
    const meta = await wakeInfo();
    if (!meta) throw new Error("the Hey Opal model hasn't been trained yet");
    const ort = await import(`${ORT}ort.wasm.min.mjs`);
    ort.env.wasm.wasmPaths = ORT;
    // Threads need a cross-origin isolated page, which GitHub Pages can't give, and one thread is plenty.
    ort.env.wasm.numThreads = 1;
    const open = (file) => ort.InferenceSession.create(file, { executionProviders: ["wasm"] });
    const [mel, embed, wake] = await Promise.all([open("wake/melspectrogram.onnx"), open("wake/embedding_model.onnx"), open(`wake/hey_opal.onnx?v=${meta.version}`)]);
    return { ort, mel, embed, wake, meta };
  })();
  loading.catch(() => (loading = null));
  return loading;
}

// Turns a stream of 16 kHz sound into Hey Opal scores. `feed` takes one 80 ms chunk at a time.
export class WakeDetector {
  constructor({ ort, mel, embed, wake }) {
    Object.assign(this, { ort, mel, embed, wake });
    this.reset();
  }

  reset() {
    this.sound = new Float32Array(MEL_CONTEXT + CHUNK);
    this.melRows = [];
    this.features = [];
  }

  async run(session, data, dims) {
    const out = await session.run({ [session.inputNames[0]]: new this.ort.Tensor("float32", data, dims) });
    return out[session.outputNames[0]].data;
  }

  // `chunk` is 1280 samples in 16-bit range (-32768 to 32767). Returns a score from 0 to 1, or null while
  // there isn't yet two seconds of sound to judge.
  async feed(chunk) {
    this.sound.copyWithin(0, CHUNK);
    this.sound.set(chunk, MEL_CONTEXT);
    const mel = await this.run(this.mel, this.sound, [1, this.sound.length]);
    // openWakeWord scales the mel spectrogram like this so it matches the original TensorFlow one.
    for (let i = 0; i < mel.length; i += 32) this.melRows.push(Float32Array.from(mel.subarray(i, i + 32), (v) => v / 10 + 2));
    if (this.melRows.length > MEL_ROWS) this.melRows.splice(0, this.melRows.length - MEL_ROWS);
    if (this.melRows.length < MEL_ROWS) return null;
    const window = new Float32Array(MEL_ROWS * 32);
    this.melRows.forEach((row, i) => window.set(row, i * 32));
    this.features.push(Float32Array.from(await this.run(this.embed, window, [1, MEL_ROWS, 32, 1])));
    if (this.features.length > FEATURES) this.features.shift();
    if (this.features.length < FEATURES) return null;
    const input = new Float32Array(FEATURES * 96);
    this.features.forEach((f, i) => input.set(f, i * 96));
    return (await this.run(this.wake, input, [1, FEATURES, 96]))[0];
  }
}

// Brings the microphone down to 16 kHz in the audio thread and hands it over in 80 ms chunks.
// A short low-pass filter first, so sounds above 8 kHz don't fold back in as noise.
const WORKLET = `
class Wake16k extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / 16000;
    const taps = 31, cut = 7600 / sampleRate;
    this.taps = Float32Array.from({ length: taps }, (_, i) => {
      const n = i - (taps - 1) / 2;
      const sinc = n === 0 ? 2 * cut : Math.sin(2 * Math.PI * cut * n) / (Math.PI * n);
      return sinc * (0.54 - 0.46 * Math.cos((2 * Math.PI * i) / (taps - 1)));
    });
    this.history = new Float32Array(taps);
    this.at = 0;
    this.prev = 0;
    this.pos = 0;
    this.out = new Float32Array(1280);
    this.filled = 0;
  }
  process(inputs) {
    const input = inputs[0][0];
    if (!input) return true;
    const h = this.history, t = this.taps, n = t.length;
    for (let i = 0; i < input.length; i++) {
      h[this.at] = input[i];
      this.at = (this.at + 1) % n;
      let y = 0;
      for (let k = 0; k < n; k++) y += t[k] * h[(this.at + k) % n];
      // Linear steps between filtered samples land each output sample at the right moment.
      while (this.pos <= 1) {
        const v = this.prev + (y - this.prev) * this.pos;
        this.out[this.filled++] = Math.max(-32768, Math.min(32767, v * 32767));
        if (this.filled === this.out.length) {
          this.port.postMessage(this.out);
          this.out = new Float32Array(1280);
          this.filled = 0;
        }
        this.pos += this.step;
      }
      this.pos -= 1;
      this.prev = y;
    }
    return true;
  }
}
registerProcessor("wake-16k", Wake16k);
`;

// Starts listening for "Hey Opal". Calls onWake(score) when she's called. Returns { stop }.
export async function listenForWake({ onWake, log = () => {} }) {
  const models = await loadModels();
  const threshold = models.meta.threshold ?? 0.5;
  const detector = new WakeDetector(models);
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: false, autoGainControl: true } });
  let stopped = false;
  const ctx = new AudioContext();
  const stop = () => {
    if (stopped) return;
    stopped = true;
    stream.getTracks().forEach((t) => t.stop());
    ctx.close().catch(() => {});
    removeEventListener("pointerdown", wakeUp, true);
  };
  // Safari can start the audio paused until the screen is touched.
  const wakeUp = () => { if (ctx.state === "suspended") ctx.resume().catch(() => {}); };
  addEventListener("pointerdown", wakeUp, true);
  try {
    const url = URL.createObjectURL(new Blob([WORKLET], { type: "text/javascript" }));
    await ctx.audioWorklet.addModule(url);
    URL.revokeObjectURL(url);
    const node = new AudioWorkletNode(ctx, "wake-16k");
    // Safari only runs audio nodes that lead to the speakers, so lead it there through silence.
    const mute = ctx.createGain();
    mute.gain.value = 0;
    ctx.createMediaStreamSource(stream).connect(node).connect(mute).connect(ctx.destination);
    wakeUp();

    const queue = [];
    let working = false, quietUntil = 0;
    node.port.onmessage = async (e) => {
      queue.push(e.data);
      if (working) return;
      working = true;
      while (queue.length && !stopped) {
        // If the phone falls behind (busy elsewhere), skip ahead rather than answer late.
        if (queue.length > 25) { queue.splice(0, queue.length - 1); detector.reset(); }
        let score = null;
        try { score = await detector.feed(queue.shift()); } catch (err) { log(`Hey Opal: ${err.message}`); }
        if (score === null || stopped || Date.now() < quietUntil) continue;
        if (score >= threshold) {
          quietUntil = Date.now() + 2000;
          log(`Hey Opal heard (${score.toFixed(2)})`);
          onWake(score);
        }
      }
      working = false;
    };
  } catch (err) {
    stop();
    throw err;
  }
  return { stop };
}
