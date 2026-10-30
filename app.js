import { instructions, aboutUser } from "./persona.js";
import { readFile, isPhoto, saveFileText, loadFileText, deleteFileText, allFileTexts } from "./files.js";
import { runPython } from "./python.js";
import { strategyFor, COMPUTE_NOTE, noteFact, factsFrom, pickMemories, memoryText, pickPassages, READ_AGAIN, PASSAGE } from "./mind.js";
import { wakeInfo, listenForWake } from "./wake.js";
import { TOOL_GUIDE, parseToolCall, mightBeToolCall, runTool, parseEvent, eventFile, imageUrl, nearby, placeName, distanceKm, read, rainAhead, findPlace } from "./tools.js";

// Safari gives a web page far less memory than a native app, so Opal uses small models.
// Safari's memory limit is tight, so keep the working memory small:
// a 1,024-token context (about 750 words of conversation) and small processing chunks.
const CHAT_OPTS = { context_window_size: 1024, prefill_chunk_size: 128 };
// The version you see. BUILD goes up with every change so phones fetch fresh files.
const APP_VERSION = "2.4.0";
const BUILD = 161;

// Brains we build ourselves (see .github/workflows/build-brain.yml), hosted on Hugging Face.
const HF_USER = "";
const CUSTOM_MODELS = HF_USER ? [{
  model_id: "Qwen3-4B-q3f16_1-MLC",
  model: `https://huggingface.co/${HF_USER}/Qwen3-4B-q3f16_1-MLC`,
  model_lib: `https://huggingface.co/${HF_USER}/Qwen3-4B-q3f16_1-MLC/resolve/main/Qwen3-4B-q3f16_1-MLC-webgpu.wasm`,
  required_features: ["shader-f16"],
  overrides: { context_window_size: 2048 },
}] : [];
// Opal's own brains (see training/), built for the phone. Each has the same shape as a standard Qwen3, so she runs
// on its program, made for this version of WebLLM; only her weights are her own. Opal-1 (Qwen3 1.7B) learned from
// practice conversations only, so she's public. Opal-2 (Qwen3 4B) also learns from the user's own chats, so she's
// private: the app downloads her with the user's Hugging Face key, which stays on this iPhone.
const OPAL_1 = "Opal-1-q4f16_1-MLC";
const OPAL_2 = "Opal-2-q4f16_1-MLC";
const OWN_BRAINS = [
  { id: OPAL_1, base: "Qwen3-1.7B-q4f16_1-MLC" },
  { id: OPAL_2, base: "Qwen3-4B-q4f16_1-MLC", private: true },
];
const isOpalBrain = (id) => OWN_BRAINS.some((b) => b.id === id);
function ownBrains(prebuilt) {
  return OWN_BRAINS.map(({ id, base, private: hidden }) => {
    const qwen = prebuilt.find((m) => m.model_id === base);
    return {
      ...qwen,
      model_id: id,
      model: `https://huggingface.co/Chawtin01/${id}`,
      model_lib: qwen?.model_lib ?? `https://huggingface.co/Chawtin01/${id}/resolve/main/${id}-webgpu.wasm`,
      private: !!hidden,
    };
  });
}
// WebLLM (the on-phone brain) comes from jsDelivr, and is only fetched when the phone brain is needed,
// so a slow or unreachable download can't stop IMPERIAL opening when a server brain answers.
let webllm = null;
async function loadWebLLM() {
  if (!webllm) {
    const lib = await import("https://cdn.jsdelivr.net/npm/@mlc-ai/web-llm@0.2.86/+esm");
    webllm = { ...lib, appConfig: { ...lib.prebuiltAppConfig, model_list: [...lib.prebuiltAppConfig.model_list, ...CUSTOM_MODELS, ...ownBrains(lib.prebuiltAppConfig.model_list)] } };
  }
  return webllm;
}

const $ = (id) => document.getElementById(id);
const store = {
  get: (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } },
  set: (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { storageFull(k, v); } },
};
// Safari keeps about 5 MB for a web app. When that's full, nothing new is saved, so make room by dropping
// the diagnostics log (the one thing that's safe to lose) and try again. If it's still full, say so once.
let warnedFull = false;
function storageFull(k, v) {
  try { localStorage.removeItem("log"); localStorage.setItem(k, JSON.stringify(v)); return; } catch {}
  if (warnedFull || k === "log") return;
  warnedFull = true;
  setTimeout(() => alert("IMPERIAL's storage on this iPhone is full, so new messages might not be kept. Make a safe copy in Settings, then delete some old chats (ones with photos take the most room)."), 500);
}

let engine = null;
let modelName = "";
let chats = store.get("chats", []); // [{id, title, updated, messages: [{role, content}]}]
// Older versions started some titles with an emoji. IMPERIAL doesn't use them, so take them off.
for (const c of chats) c.title = c.title.replace(/^[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\u{FE0F}\s]+/u, "") || "Chat";
let memories = store.get("memories", []);
let projects = store.get("projects", []); // [{id, name, instructions, files: [{name, text}]}]
let activeProject = null; // the project the chats list is showing, or null for all chats
let current = null;
let busy = false;

// ---------- Screens ----------
// Screens slide like iOS: chats push in from the right, settings come in from the left.
// Each entry is [where the new screen starts, where the old one ends up, which one is on top].
const SLIDES = {
  "list>chat": ["100%", "-30%", "in"],
  "chat>list": ["-30%", "100%", "out"],
  "list>sheet": ["-100%", "30%", "in"],
  "sheet>list": ["30%", "-100%", "out"],
  "chat>canvas": ["100%", "-30%", "in"],
  "list>project": ["100%", "-30%", "in"],
  "project>list": ["-30%", "100%", "out"],
  "canvas>chat": ["-30%", "100%", "out"],
  "list>life": ["100%", "-30%", "in"],
  "life>list": ["-30%", "100%", "out"],
  "life>chat": ["100%", "-30%", "in"],
  "chat>life": ["-30%", "100%", "out"],
  "life>translate": ["100%", "-30%", "in"],
  "translate>life": ["-30%", "100%", "out"],
  "chat>translate": ["100%", "-30%", "in"],
  "translate>chat": ["-30%", "100%", "out"],
  // Home sits under the chats list: the list slides up over it.
  "home>list": ["100%", "-12%", "in", "Y"],
  "list>home": ["-12%", "100%", "out", "Y"],
  "home>chat": ["100%", "-30%", "in"],
  "chat>home": ["-30%", "100%", "out"],
  "home>life": ["100%", "-30%", "in"],
  "life>home": ["-30%", "100%", "out"],
  "sheet>vault": ["100%", "-30%", "in"],
  "vault>sheet": ["-30%", "100%", "out"],
  "home>sheet": ["-100%", "30%", "in"],
  "sheet>home": ["30%", "-100%", "out"],
  "home>translate": ["100%", "-30%", "in"],
  "translate>home": ["-30%", "100%", "out"],
};
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

function show(id) {
  const to = $(id);
  // Mid-transition two screens are showing, so leave from whichever one isn't the destination.
  const showing = [...document.querySelectorAll(".screen:not([hidden])")];
  const from = showing.find((s) => s !== to) || showing[0];
  document.body.dataset.screen = id;
  renderMiniPlayer();
  if (from === to) return;
  const fades = from && ["splash", "voice", "camera", "brief", "desk"].some((s) => from.id === s || id === s);
  const slide = from && (fades ? "fade" : SLIDES[`${from.id}>${id}`]);
  for (const s of document.querySelectorAll(".screen")) s.hidden = s !== to && s !== from;
  if (!slide || reduceMotion) {
    if (from && from !== to) from.hidden = true;
    to.hidden = false;
    return;
  }
  if (slide === "fade" && orbMorph(from, to)) return;
  if (slide === "fade") {
    to.hidden = false;
    from.style.zIndex = 2;
    from.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 350, easing: "ease-out" }).onfinish = () => {
      from.hidden = true;
      from.style.zIndex = "";
    };
    return;
  }
  const [start, end, top, axis = "X"] = slide;
  const timing = { duration: 340, easing: "cubic-bezier(0.2, 0.8, 0.2, 1)" };
  to.hidden = false;
  to.style.zIndex = top === "in" ? 2 : 1;
  from.style.zIndex = top === "in" ? 1 : 2;
  const shade = top === "in" ? [{ filter: "brightness(1)" }, { filter: "brightness(0.5)" }] : null;
  const move = (v) => `translate${axis}(${v})`;
  to.animate([{ transform: move(start), ...(top === "out" && { filter: "brightness(0.5)" }) },
              { transform: move(0), ...(top === "out" && { filter: "brightness(1)" }) }], timing);
  const leaving = from.animate([{ transform: move(0), ...(shade && shade[0]) },
                                { transform: move(end), ...(shade && shade[1]) }], timing);
  leaving.onfinish = () => {
    if (!to.hidden) from.hidden = true;
    from.style.zIndex = to.style.zIndex = "";
  };
}

// From a new chat to voice and back, the small orb grows into the voice orb instead of a plain fade.
function orbMorph(from, to) {
  const base = { chat: "#empty .ring", home: "#home-orb" };
  const opening = base[from.id] && to.id === "voice";
  if (!opening && !(from.id === "voice" && base[to.id])) return false;
  const voice = opening ? to : from;
  to.hidden = false;
  const orb = document.querySelector(base[opening ? from.id : to.id]).getBoundingClientRect();
  if (!orb.width) return false;
  // A new morph takes over from one still running, so its end can't undo this one.
  for (const a of voice.getAnimations({ subtree: true })) if (!(a instanceof CSSAnimation)) a.cancel();
  const ring = $("voice-ring");
  const big = ring.getBoundingClientRect();
  const small = `translate(${orb.left + orb.width / 2 - big.left - big.width / 2}px, ${orb.top + orb.height / 2 - big.top - big.height / 2}px) scale(${orb.width / big.width})`;
  const rings = voice.querySelector(".hud-rings");
  const rest = [...voice.children].filter((el) => !el.classList.contains("hud"));
  const done = () => {
    if (document.body.dataset.screen !== from.id) from.hidden = true;
    from.style.zIndex = to.style.zIndex = "";
    for (const a of voice.getAnimations({ subtree: true })) if (!(a instanceof CSSAnimation)) a.cancel();
  };
  // The voice screen opens as a circle out of the orb, and the orb rides along to its place.
  const x = orb.left + orb.width / 2, y = orb.top + orb.height / 2;
  const far = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
  const shut = `circle(${orb.width / 2}px at ${x}px ${y}px)`, wide = `circle(${far}px at ${x}px ${y}px)`;
  const ease = "cubic-bezier(0.6, 0, 0.2, 1)";
  voice.style.zIndex = 2;
  (opening ? from : to).style.zIndex = 1;
  if (opening) {
    voice.animate([{ clipPath: shut }, { clipPath: wide }], { duration: 700, easing: ease }).onfinish = done;
    ring.animate([{ transform: small }, { transform: "none" }], { duration: 700, easing: ease });
    rings.animate([{ opacity: 0, transform: "scale(0.8) rotate(-30deg)" }, { opacity: 1, transform: "none" }],
                  { duration: 500, delay: 380, easing: "ease-out", fill: "backwards" });
    for (const el of rest) el.animate([{ opacity: 0, transform: "translateY(8px)" }, { opacity: 1, transform: "none" }],
                                      { duration: 400, delay: 420, easing: "ease-out", fill: "backwards" });
  } else {
    for (const el of rest) el.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 200, easing: "ease-in", fill: "forwards" });
    rings.animate([{ opacity: 1, transform: "none" }, { opacity: 0, transform: "scale(0.5) rotate(50deg)" }], { duration: 380, easing: ease, fill: "forwards" });
    ring.animate([{ transform: "none" }, { transform: small }], { duration: 600, delay: 100, easing: ease, fill: "forwards" });
    voice.animate([{ clipPath: wide }, { clipPath: shut }], { duration: 600, delay: 100, easing: ease, fill: "forwards" }).onfinish = done;
  }
  return true;
}

// Swipe a chat to the right to go back, and swipe settings away to the left.
function edgeSwipe(screen, fromEdge, direction, action, skip = () => false) {
  let x0 = null, y0 = 0;
  screen.addEventListener("touchstart", (e) => {
    const t = e.touches[0];
    x0 = (!fromEdge || t.clientX < 28) && !skip(e) ? t.clientX : null;
    y0 = t.clientY;
  }, { passive: true });
  screen.addEventListener("touchend", (e) => {
    if (x0 === null) return;
    const t = e.changedTouches[0];
    const dx = (t.clientX - x0) * direction, dy = Math.abs(t.clientY - y0);
    x0 = null;
    if (dx > 70 && dx > dy * 1.5) action();
  });
}

// ---------- Model ----------
// Every step is written to storage straight away, so if iOS kills the page
// we can still see on the next launch how far it got.
function log(line) {
  const entries = store.get("log", []);
  entries.push(`${new Date().toLocaleTimeString()} ${line}`);
  store.set("log", entries.slice(-80));
  renderDiag();
}

// WebLLM reports its internal steps and errors through the console. Keep those too.
for (const level of ["log", "info", "warn", "error"]) {
  const original = console[level].bind(console);
  console[level] = (...args) => {
    original(...args);
    const text = args.map((a) => (a instanceof Error ? a.message : typeof a === "string" ? a : JSON.stringify(a))).join(" ");
    if (text) log(`[${level}] ${text.slice(0, 200)}`);
  };
}
addEventListener("error", (e) => log(`[page error] ${e.message}`));
addEventListener("unhandledrejection", (e) => log(`[unhandled] ${e.reason?.message ?? e.reason}`));

let deviceInfo = "";
function renderDiag() {
  const text = deviceInfo + "\n\n" + store.get("log", []).join("\n");
  $("diag-text").textContent = text;
  // Newest first in Settings, so the latest problem is on screen without scrolling.
  const settings = document.getElementById("sheet-diag-text");
  if (settings) settings.textContent = `IMPERIAL ${APP_VERSION}\n${store.get("log", []).slice().reverse().join("\n")}\n\n${deviceInfo}`;
}

async function collectDeviceInfo() {
  const lines = [`App version: ${APP_VERSION} (build ${BUILD})`, `Browser: ${navigator.userAgent}`, `Standalone: ${matchMedia("(display-mode: standalone)").matches}`];
  try {
    const est = await navigator.storage?.estimate?.();
    if (est) lines.push(`Storage used: ${(est.usage / 1e9).toFixed(2)} GB of ${(est.quota / 1e9).toFixed(1)} GB`);
  } catch {}
  if (!navigator.gpu) {
    lines.push("WebGPU: not available");
  } else {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) lines.push("WebGPU: no adapter");
      else {
        lines.push(`WebGPU: yes, shader-f16 ${adapter.features.has("shader-f16") ? "yes" : "no"}`);
        lines.push(`maxBufferSize ${(adapter.limits.maxBufferSize / 1e6).toFixed(0)} MB, maxStorageBuffer ${(adapter.limits.maxStorageBufferBindingSize / 1e6).toFixed(0)} MB`);
      }
    } catch (err) {
      lines.push(`WebGPU adapter error: ${err.message}`);
    }
  }
  deviceInfo = lines.join("\n");
  renderDiag();
}

function setupMessage(title, detail) {
  show("setup");
  $("setup-title").textContent = title;
  $("setup-detail").textContent = detail;
}

// iOS stops the app when the on-phone brain (about 1 GB) doesn't fit, sometimes while it loads and sometimes just
// after. Loading it again on the next launch only crashes again, so after a crash the phone brain rests for a day
// and a bigger brain answers. It still wakes if nothing else can answer, or when it's picked again in the brain choices.
const PHONE_REST = 86400000;
const phoneResting = () => store.get("phoneCrash", 0) > Date.now() - PHONE_REST;
async function startup() {
  await collectDeviceInfo();
  // "justLoaded" is set for a short while after a load, so a crash straight after loading counts too.
  const crashed = store.get("loading", null) ?? store.get("justLoaded", null);
  const crashedAnswering = store.get("answering", false);
  if (crashed || crashedAnswering) {
    store.set("loading", null);
    store.set("justLoaded", null);
    store.set("answering", false);
    store.set("phoneCrash", Date.now());
    log(crashed ? `Previous launch stopped while loading ${crashed} (iOS probably ran out of memory)`
      : "Previous launch stopped while Opal was answering (iOS probably ran out of memory)");
    // With a bigger brain to answer, open as usual and leave the phone brain resting, rather than stop on a warning.
    if (!serverBrain() && !bigBrain()) {
      setupMessage(crashed ? "Opal crashed last time" : "Opal crashed while answering",
        crashed ? "Your iPhone stopped the app while loading her brain. Try the lighter brain, or tap Code details and take a screenshot."
          : "Try the lighter brain, or tap Code details and take a screenshot.");
      $("diag").open = true;
      return;
    }
    log("The on-phone brain rests for a day, and the bigger brains answer");
  }
  const ready = store.get("readyModel", null);
  log(`Opening: server brain ${serverBrain() ? "on" : "off"}, on-phone brain ${ready ?? "not chosen"}`);
  if (!serverBrain() && !ready) return show("setup");
  if (serverBrain()) modelName = "server";
  // The full boot sequence plays on the first launch of the day; other launches open straight away.
  if (!reduceMotion && store.get("bootDay", "") !== new Date().toDateString()) {
    store.set("bootDay", new Date().toDateString());
    await new Promise((r) => setTimeout(r, Math.max(0, 1300 - performance.now())));
  }
  home();
  // With no other brain, the phone brain loads behind the home screen, so the app opens straight away.
  // With NVIDIA or OpenRouter set up it only loads when they can't answer, as holding it costs a gigabyte of memory.
  if (!serverBrain() && !bigBrain() && ready && !phoneResting() && navigator.gpu) {
    startEngine(ready, () => {}).catch((err) => log(`Couldn't wake the on-phone brain: ${err.message}`));
  }
}

// WebLLM downloads four 30 MB parts at a time, which crashed Safari on iPhone.
// Download them one at a time into the same cache first, so WebLLM finds them all there.
async function prefetchWeights(id, onProgress) {
  const record = (await loadWebLLM()).appConfig.model_list.find((m) => m.model_id === id);
  let base = record.model + (record.model.endsWith("/") ? "" : "/");
  if (!/\/resolve\/.+\//.test(base)) base += "resolve/main/";
  const cache = await caches.open("webllm/model");
  const have = new Set((await cache.keys()).map((r) => r.url));
  // A private brain is fetched with the user's Hugging Face key, and every file WebLLM would fetch itself is put in
  // its caches first, so it never has to ask Hugging Face without the key.
  const key = record.private ? store.get("hfKey", "").trim() : "";
  if (record.private && !key) throw new Error("This brain is private. Add your Hugging Face key in Settings › Bigger brains first.");
  const save = async (url, into = cache) => {
    if (!key) return into.add(url);
    const res = await fetch(url, { headers: { Authorization: `Bearer ${key}` } });
    if (res.status === 401 || res.status === 403) throw new Error("Hugging Face didn't accept your key. Check it in Settings › Bigger brains.");
    if (!res.ok) throw new Error(`Hugging Face said ${res.status} for ${url.split("/").pop()}`);
    await into.put(url, res);
  };
  if (key) {
    const configs = await caches.open("webllm/config");
    const configUrl = new URL("mlc-chat-config.json", base).href;
    if (!(await configs.match(configUrl))) await save(configUrl, configs);
    const config = await (await configs.match(configUrl)).json();
    for (const name of ["tensor-cache.json", ...(config.tokenizer_files ?? ["tokenizer.json"])]) {
      const url = new URL(name, base).href;
      if (!have.has(url)) await save(url);
    }
  }

  const listUrl = new URL("ndarray-cache.json", base).href;
  log(`${have.size} files already in the cache`);
  if (!have.has(listUrl)) await save(listUrl);
  const records = (await (await cache.match(listUrl)).json()).records;
  const total = records.reduce((sum, r) => sum + r.nbytes, 0);

  let done = 0;
  for (const [i, rec] of records.entries()) {
    const url = new URL(rec.dataPath, base).href;
    if (!have.has(url)) {
      log(`Downloading part ${i + 1}/${records.length} (${Math.round(rec.nbytes / 1e6)} MB)`);
      await save(url);
    } else if (i === 0 || i === records.length - 1) {
      log(`Part ${i + 1}/${records.length} already downloaded`);
    }
    done += rec.nbytes;
    onProgress(done / total, `Downloading Opal's brain: ${Math.round(done / 1e6)} of ${Math.round(total / 1e6)} MB`);
  }
}

// Downloads (if needed) and loads an on-phone brain, reporting progress as (fraction, text).
// One load at a time: opening the app starts loading in the background, and a message sent meanwhile waits for
// the same load (taking over its progress) instead of starting a second one.
let engineStarting = null;
let engineProgress = () => {};
function startEngine(id, onProgress) {
  engineProgress = onProgress;
  engineStarting ??= loadEngine(id, (fraction, text) => engineProgress(fraction, text)).finally(() => { engineStarting = null; });
  return engineStarting;
}

async function loadEngine(id, onProgress) {
  store.set("loading", id);
  log(`Loading ${id}`);
  let lastText = "";
  // WebLLM loads the parts back-to-back, and Safari doesn't free the old ones fast enough.
  // Pausing briefly before each part is read gives it time to clean up memory.
  const originalMatch = Cache.prototype.match;
  Cache.prototype.match = async function (...args) {
    await new Promise((r) => setTimeout(r, 300));
    return originalMatch.apply(this, args);
  };
  try {
    await prefetchWeights(id, onProgress);
    log("Download complete, loading into the GPU");
    const { CreateMLCEngine, appConfig } = await loadWebLLM();
    engine = await CreateMLCEngine(id, {
      appConfig,
      logLevel: "INFO",
      initProgressCallback: (r) => {
        onProgress(r.progress ?? 0, r.text);
        // Log each step, without the long progress sentence WebLLM appends.
        const short = r.text.split(". ")[0];
        if (short !== lastText) { lastText = short; log(short); }
      },
    }, CHAT_OPTS);
    store.set("readyModel", id);
    store.set("phoneCrash", 0);
    log(`Loaded ${id}`);
    store.set("justLoaded", id);
    setTimeout(() => store.set("justLoaded", null), 30000);
    modelName = isOpalBrain(id) ? id.split("-q4")[0] : id.split("-q4")[0].replace("-", " ");
  } finally {
    Cache.prototype.match = originalMatch;
    store.set("loading", null);
  }
}

async function loadModel(id) {
  if (!navigator.gpu) {
    setupMessage("This browser can't run Opal", "Opal needs WebGPU. Update your iPhone to the latest iOS.");
    return;
  }
  show("setup");
  $("setup-cancel").hidden = true;
  // Only one brain fits in the iPhone's memory, so the old one goes first.
  if (engine) { await engine.unload().catch(() => {}); engine = null; }
  $("setup-choices").hidden = true;
  $("setup-progress").hidden = false;
  setupMessage("Waking Opal up", "Starting…");
  try {
    await startEngine(id, (fraction, text) => {
      $("setup-progress").value = fraction;
      $("setup-detail").textContent = text;
    });
    home();
  } catch (err) {
    log(`Error: ${err.message}`);
    $("setup-choices").hidden = false;
    $("setup-progress").hidden = true;
    setupMessage("Opal couldn't start", err.message);
    $("diag").open = true;
  }
}

// ---------- Chat list ----------
// On launch, go straight into a new chat if there's nothing to pick from.
let introAfterUnlock = false;
function home() {
  if (window.ownerUnlocked) lockNeeded = false;
  else if (lockOn()) showLock();
  openHome();
  // The start-up shows the user's day, so behind Face ID it waits until they've unlocked.
  let intro = Promise.resolve();
  if (reduceMotion) setTimeout(wakeOrb, 450);
  else if (lockOn() && !window.ownerUnlocked) introAfterUnlock = true;
  else intro = startUp();
  processQueue();
  setTimeout(() => { writeJournal(); checkWatches(); syncSchedule(); }, 6000);
  setTimeout(() => { speakUp(); takeLiberty(); jarvisTick(); }, 15000);
  setTimeout(birthdayNudges, 24000);
  setTimeout(prepTick, 30000);
  setTimeout(learnOutLoud, 40000);
  setTimeout(passOnMessages, 8000);
  // Notifications, the arrival automation and the share sheet open IMPERIAL with ?go=, ?arrived= or ?save=.
  if (route(new URLSearchParams(location.search))) return;
  // A link like …/IMPERIAL/?q=question (from a Siri Shortcut, say) starts a chat with that question.
  const q = new URLSearchParams(location.search).get("q");
  if (q) {
    history.replaceState(null, "", location.pathname);
    requestAnimationFrame(() => { newChat(); send(q); });
    return;
  }
  // The morning brief opens once the start-up has finished.
  if (briefDue()) return intro.then(() => { if (briefDue() && document.body.dataset.screen === "home") runBrief(); });
  // Pick up where the user left off, if they were in a chat in the last two hours.
  const last = store.get("lastChat", null);
  const chat = last && Date.now() - last.at < 2 * 3600000 && chats.find((c) => c.id === last.id && c.messages.length);
  if (chat && !chat.locked) return openChat(chat);
}

function openList() {
  renderList();
  show("list");
}

function renderList() {
  const q = $("search").value.toLowerCase();
  const list = $("chats");
  list.replaceChildren();
  openRow = null;
  renderProjects();
  const shown = chats
    .filter((c) => c.messages.length > 0)
    .filter((c) => !activeProject || c.project === activeProject)
    .filter((c) => !q || c.title.toLowerCase().includes(q) || c.messages.some((m) => m.content.toLowerCase().includes(q)))
    .sort((a, b) => !!b.pinned - !!a.pinned || b.updated - a.updated);
  let lastGroup = "";
  for (const c of shown) {
    const group = c.pinned ? "Pinned" : dayGroup(c.updated);
    if (group !== lastGroup) {
      const h = document.createElement("li");
      h.className = "group";
      h.textContent = lastGroup = group;
      list.append(h);
    }
    const li = document.createElement("li");
    li.className = "row";
    li.innerHTML = `<button class="del">Delete</button><div class="item"><div class="top"><span class="title"></span><span class="when"></span></div><div class="preview"></div></div>`;
    li.querySelector(".title").textContent = c.title;
    li.querySelector(".when").textContent = timeLabel(c.updated);
    li.querySelector(".preview").textContent = c.messages.at(-1).content.replace(/[*`#]/g, "").slice(0, 120);
    li.chat = c;
    li.querySelector(".del").onclick = () => { if (deleteChat(c)) renderList(); else li.close(); };
    if (c.locked) li.querySelector(".preview").innerHTML = `<svg class="inline-icon"><use href="#i-lock"/></svg>Locked`;
    // Press and hold a chat to lock or unlock it. The tap that ends a long press shouldn't open the chat.
    swipeToDelete(li, async () => {
      if (Date.now() - (li.pressedAt ?? 0) < 1500) return;
      if (!c.locked || await unlock()) openChat(c);
    });
    // Press and hold for pin, lock, rename and delete.
    longPress(li.querySelector(".item"), (x, y) => {
      li.pressedAt = Date.now();
      openRadial(x, y, [
        { icon: "i-pin", label: c.pinned ? "Unpin" : "Pin", run: () => { c.pinned = !c.pinned; store.set("chats", chats); renderList(); } },
        { icon: "i-lock", label: c.locked ? "Unlock" : "Lock", run: () => toggleChatLock(c) },
        { icon: "i-new", label: "Rename", run: () => { const t = prompt("Rename this chat", c.title)?.trim(); if (t) { c.title = t.slice(0, 60); store.set("chats", chats); renderList(); } } },
        { icon: "i-trash", label: "Delete", run: () => { if (deleteChat(c)) renderList(); } },
      ]);
    });
    list.append(li);
  }
  renderBanners();
  renderHabitStrip();
  renderGauges();
  const none = chats.every((c) => c.messages.length === 0);
  $("no-chats").hidden = !none;
  $("search").parentElement.hidden = none;
  $("list-hint").hidden = none || store.get("swipedOnce", false);
}

// HUD gauges over the chats: habits done, budget used, things due today. Each opens its page.
function renderGauges() {
  const box = $("gauges");
  const budget = store.get("budget", 0), spent = total(monthSpends());
  const endOfToday = startOfDay(Date.now()) + 86400000;
  const due = promises.filter((p) => !p.done && p.due && p.due < endOfToday).length;
  const done = habits.filter(doneToday).length;
  const gauges = [
    habits.length && { label: "Habits", value: `${done}/${habits.length}`, part: done / habits.length, open: () => openLife("habits") },
    budget && { label: "Budget", value: `${Math.round((spent / budget) * 100)}%`, part: Math.min(1, spent / budget), warn: spent > budget, open: () => openLife("money") },
    { label: "Due today", value: String(due), part: Math.min(1, due / 5), open: () => openLife("lists") },
  ].filter(Boolean);
  box.replaceChildren(...gauges.map((g) => {
    const b = document.createElement("button");
    b.className = `gauge${g.warn ? " warn" : ""}`;
    const len = 2 * Math.PI * 25;
    b.innerHTML = `<svg viewBox="0 0 60 60" aria-hidden="true"><circle class="track" cx="30" cy="30" r="25"/><circle class="fill" cx="30" cy="30" r="25" stroke-dasharray="${(g.part * len).toFixed(1)} ${len.toFixed(1)}"/></svg><strong></strong><small></small>`;
    b.querySelector("strong").textContent = g.value;
    b.querySelector("small").textContent = g.label;
    b.setAttribute("aria-label", `${g.label}: ${g.value}`);
    b.onclick = g.open;
    return b;
  }));
}

function dayGroup(time) {
  const days = Math.floor((startOfDay(Date.now()) - startOfDay(time)) / 86400000);
  if (days <= 0) return "Today";
  if (days === 1) return "Yesterday";
  if (days < 7) return "This week";
  if (days < 30) return "This month";
  return "Earlier";
}

function startOfDay(time) {
  const d = new Date(time);
  d.setHours(0, 0, 0, 0);
  return d.getTime();
}

function timeLabel(time) {
  const d = new Date(time);
  if (dayGroup(time) === "Today") return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  if (dayGroup(time) === "This week" || dayGroup(time) === "Yesterday") return d.toLocaleDateString([], { weekday: "short" });
  return d.toLocaleDateString([], { day: "numeric", month: "short" });
}

function deleteChat(chat) {
  if (!confirm(`Delete "${chat.title}"? This can't be undone.`)) return false;
  chats = chats.filter((x) => x !== chat);
  store.set("chats", chats);
  for (const f of chat.files ?? []) if (f.id) deleteFileText(f.id).catch(() => {});
  return true;
}

// Swipe a row left to show its Delete button, like iOS Mail. A tap opens the chat.
let openRow = null;
function swipeToDelete(li, onTap) {
  const item = li.querySelector(".item");
  const width = 88;
  let x0 = 0, y0 = 0, dx = 0, base = 0, dragging = false, decided = false, edge = false;
  const set = (x) => {
    item.style.transform = x ? `translateX(${x}px)` : "";
    if (x) li.classList.add("swiped");
    else setTimeout(() => { if (!item.style.transform) li.classList.remove("swiped"); }, 220);
  };
  const close = () => { set(0); if (openRow === li) openRow = null; };
  li.close = close;
  item.addEventListener("touchstart", (e) => {
    if (openRow && openRow !== li) openRow.close();
    x0 = e.touches[0].clientX; y0 = e.touches[0].clientY;
    edge = openRow !== li && x0 > innerWidth - RIGHT_EDGE;
    base = openRow === li ? -width : 0;
    dx = 0; dragging = false; decided = false;
  }, { passive: true });
  item.addEventListener("touchmove", (e) => {
    if (edge) return; // a swipe from the right edge means "new chat", not "delete"
    const mx = e.touches[0].clientX - x0, my = e.touches[0].clientY - y0;
    if (!decided && (Math.abs(mx) > 8 || Math.abs(my) > 8)) { decided = true; dragging = Math.abs(mx) > Math.abs(my); }
    if (!dragging) return;
    e.preventDefault();
    li.classList.add("dragging");
    dx = mx;
    set(Math.min(0, Math.max(-width * 1.6, base + dx)));
  }, { passive: false });
  item.addEventListener("touchend", () => {
    li.classList.remove("dragging");
    if (!dragging) return;
    if (base + dx < -width / 2) {
      set(-width);
      openRow = li;
      store.set("swipedOnce", true);
      $("list-hint").hidden = true;
    } else close();
  });
  item.addEventListener("click", () => {
    if (openRow === li) close();
    else if (openRow) openRow.close();
    else onTap();
  });
}

function newChat() {
  const chat = { id: crypto.randomUUID(), title: "New chat", updated: Date.now(), messages: [], ...(activeProject && { project: activeProject }) };
  chats.push(chat);
  openChat(chat);
}

// A chat with nothing in it isn't worth keeping.
function leaveChat() {
  store.set("lastChat", null);
  if (current && current.messages.length === 0 && !current.main) {
    chats = chats.filter((x) => x !== current);
    store.set("chats", chats);
  }
  openList();
}

// ---------- Chat ----------
function openChat(chat) {
  current = chat;
  $("chat-title").textContent = chat.title;
  const box = $("messages");
  box.querySelectorAll(".msg, .day-divider").forEach((n) => n.remove());
  let lastDay = "";
  chat.messages.forEach((m) => {
    if (m.hidden) return;
    // Long conversations are split by day, like a message thread.
    if (m.at && dayKey(m.at) !== lastDay) {
      if (lastDay || chat.main) addDayDivider(m.at);
      lastDay = dayKey(m.at);
    }
    const div = addBubble(m.role, m.content, m.brain, m.photo, m.files);
    div.msgRef = m;
    attachBlocks(div, m);
    if (m.role === "assistant") addActions(div, m);
    if (m.events) showEvents(div, m.events);
    if (m.images) showImages(div, m.images);
    if (m.extras) showExtras(div, m.extras);
  });
  renderPins();
  renderRehearsal();
  const last = chat.messages.at(-1);
  if (last?.next && last.role === "assistant") renderNext($("messages").lastElementChild, last.next);
  updateEmpty();
  renderStudio();
  offerToFinish(chat);
  store.set("lastChat", { id: chat.id, at: Date.now() });
  show("chat");
  scrollDown(true);
}

function addDayDivider(at) {
  const d = document.createElement("div");
  d.className = "day-divider";
  const g = dayGroup(at);
  d.textContent = g === "Today" || g === "Yesterday" ? g : new Date(at).toLocaleDateString([], { weekday: "long", day: "numeric", month: "long" });
  $("messages").append(d);
}

function updateEmpty() {
  $("empty").hidden = current.messages.length > 0 || busy;
}

function addBubble(role, text, brain = "", photo = null, files = []) {
  const div = document.createElement("div");
  div.className = `msg ${role === "user" ? "user" : "opal"}`;
  if (role === "user") {
    div.textContent = text;
    for (const name of [...(files ?? [])].reverse()) div.prepend(fileChip(name));
    if (photo) {
      const img = document.createElement("img");
      img.src = photo;
      img.alt = "Photo";
      div.prepend(img);
    }
    longPress(div, (x, y) => openRadial(x, y, [
      { icon: "i-copy", label: "Copy", run: () => navigator.clipboard?.writeText(text) },
      { icon: "i-new", label: "Edit", run: () => div.msgRef && editMessage(div.msgRef) },
      { icon: "i-spark", label: "Remember", run: () => addMemory(text) },
      { icon: "i-share", label: "Share", run: () => navigator.share?.({ text }).catch(() => {}) },
    ]));
    swipeMessage(div, "i-new", () => div.msgRef && editMessage(div.msgRef));
  } else {
    div.innerHTML = `<div class="ring tiny"></div><div><div class="body"></div><div class="brain"></div></div>`;
    // Press and hold a reply for the radial menu; swipe it left for a different answer.
    const plain = () => div.querySelector(".body").innerText;
    longPress(div.querySelector(".body"), (x, y) => openRadial(x, y, [
      { icon: "i-copy", label: "Copy", run: () => navigator.clipboard?.writeText(plain()) },
      { icon: "i-share", label: "Share", run: () => navigator.share?.({ text: plain() }).catch(() => {}) },
      { icon: "i-speaker", label: "Read aloud", run: () => say(plain()) },
      { icon: "i-check", label: "Fact-check", run: () => div.msgRef && factCheck(div, div.msgRef) },
      { icon: "i-refresh", label: "Redo", run: () => div.msgRef && redoAnswer(div.msgRef) },
      { icon: "i-pin", label: div.msgRef?.pinned ? "Unpin" : "Pin", run: () => div.msgRef && togglePin(div.msgRef) },
      { icon: "i-heart", label: div.msgRef?.voice ? "Not quite Opal" : "That's Opal", run: () => div.msgRef && keepVoice(div.msgRef) },
    ]));
    swipeMessage(div, "i-refresh", () => div.msgRef && redoAnswer(div.msgRef));
    div.querySelector(".body").innerHTML = render(text);
    div.querySelector(".brain").textContent = brain;
  }
  $("messages").append(div);
  return div;
}

// Follows the newest message only while the user is at the bottom, so they can scroll up and read while Opal writes.
let stick = true;
function scrollDown(force = false) {
  const box = $("messages");
  if (force) stick = true;
  if (stick) box.scrollTop = box.scrollHeight;
}

// What Opal is told about the app. It never changes, so it sits in the unchanging opening of her instructions.
const ABOUT_APP = "\n\nAbout the app: IMPERIAL has a Today's brief screen (the banner at the top of the chats list). The app writes it itself, from the weather for the town set in Settings › Morning brief, the user's to-do list, upcoming reminders and the news topics set there. You can't write to it from a chat. If the user says it's empty or wrong, tell them to tap the refresh button at the top of the brief, and to check their town and news topics in Settings › Morning brief. Protocols are set up in Settings › Protocols. The Life screen (the grid button at the top of the chats list) holds the user's lists, habits, spending, the things you're watching for, Listen later and their journal, which you write each night from their day; your tools change them. Notifications and arrival reminders are set up in Settings › Notifications, and Use my location is a switch in Settings. How your memory works: the user's memory list and your own notes (both below, editable in Settings › Memory), this chat plus a running summary of its older part, decisions with their reasons noted from earlier chats (shown below when relevant), and the recall tool, which searches every earlier chat by meaning. Everything stays on the user's iPhone.";

// Opal's own brains learned her character in training, so they get the short prompt they were trained with
// (training/compact_prompt.py): the date, the coming week, her mood, what she knows and the tools.
const OPAL_1_TOOLS = `Tools (reply with only the tool line, and the app sends back the result):
[[calc: sum]] [[weather: place]] [[search: query]] [[lookup: topic]] [[read: url]]
[[remind: what | YYYY-MM-DD HH:MM]] [[event: title | YYYY-MM-DD HH:MM | duration | place]]
[[list: add | list | item, item]] [[recall: what to look for]]
[[deep: the whole problem]] hands a genuinely hard problem to a much bigger brain.`;
function opal1Prompt(query = "") {
  const DAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
  const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
  const pad = (n) => String(n).padStart(2, "0");
  const now = new Date();
  const iso = (d) => `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
  const week = Array.from({ length: 7 }, (_, k) => new Date(now.getFullYear(), now.getMonth(), now.getDate() + k + 1));
  let text = "You are Opal, the personal assistant in the IMPERIAL app, running on the user's iPhone." +
    `\nToday is ${DAYS[now.getDay()]} ${now.getDate()} ${MONTHS[now.getMonth()]} ${now.getFullYear()} at ${pad(now.getHours())}:${pad(now.getMinutes())}.` +
    `\nComing days: ${week.map((d) => `${DAYS[d.getDay()].slice(0, 3)} ${iso(d)}`).join(", ")}.`;
  const f = currentFeeling();
  if (f && !f.gone) text += `\nYour current mood: ${f.emotion}.`;
  text += memoryText(pickMemories(memoryFacts(), query, { max: 8, dated: false, past: pastMemories }), { compact: true });
  if (store.get("tools", true)) text += `\n${OPAL_1_TOOLS}`;
  return text;
}

// Opal's instructions for one answer. The parts that never change come first, then what changes rarely
// (memories, protocols, notes), then what changes every time (the time, the chat's summary, files, mood).
// Groq remembers the opening of a prompt it has just seen, and those remembered tokens don't count against
// the free allowance, so keeping the unchanging part first and identical makes most of each request free.
// room is how many characters of shared files Opal is given; query picks which parts of a long file.
function systemPrompt(serverModel, room = serverModel ? 12000 : 400, query = "") {
  // Opal's own brains learned the short prompt, whether on the phone or on the Opal server.
  if (serverModel ? /^Opal-/.test(serverModel) : isOpalBrain(store.get("readyModel", null))) return opal1Prompt(query);
  let text = instructions([], "", serverModel);
  if (store.get("tools", true)) text += `\n\n${TOOL_GUIDE}`;
  text += ABOUT_APP;
  // Who the user is and what's relevant now, newest facts winning, rather than every memory every time.
  text += memoryText(pickMemories(memoryFacts(), query, { max: serverModel ? 30 : 12, past: pastMemories }));
  text += aboutUser([], store.get("custom", ""));
  if (protocols.length) text += "\n\nThe user's protocols. When they say one's name (with or without the word \"protocol\"), carry out its steps in order, using a tool for each step that needs one, then report back like a crisp status report:\n" +
    protocols.map((p) => `- ${p.name} protocol: ${p.steps}`).join("\n");
  if (opalRules.length) text += `\n\nChanges you promised the user you'd make, which they agreed to (always follow them):\n${opalRules.map((r) => `- ${r}`).join("\n")}`;
  if (opalNotes.length) text += `\n\nYour own notes about your relationship with the user (stay consistent with them):\n${opalNotes.map((n) => `- ${n}`).join("\n")}`;
  text += `\n\nToday is ${new Date().toLocaleString("en-GB", { dateStyle: "full", timeStyle: "short" })}.`;
  // Messages too old to send in full are passed on as a summary, so Opal keeps the thread.
  if (current?.summary) text += `\n\nEarlier in this chat (summary of messages no longer shown to you):\n${current.summary}`;
  const project = projects.find((p) => p.id === current?.project);
  // Files only come along when the message is about them. Otherwise a whole book sits in every prompt,
  // and Opal keeps bringing it up whatever the user is talking about.
  if (current?.files?.length && filesRelevant(current, query)) {
    const shared = chatFilesContext(current.files, room, query);
    room = Math.max(0, room - shared.length);
    text += shared;
  } else if (current?.files?.length) {
    text += `\n\nThe user has shared ${current.files.length > 1 ? "these files" : "this file"} in this chat: ${current.files.map((f) => `"${f.name}"`).join(", ")}. This message isn't about ${current.files.length > 1 ? "them" : "it"}, so ${current.files.length > 1 ? "their" : "its"} text isn't shown. Don't bring ${current.files.length > 1 ? "them" : "it"} up unless the user does.`;
  }
  if (project) text += projectContext(project, room);
  if (cameraOn) text += "\n\nThe user is pointing their phone's camera at something live, and the attached photo is what it sees right now. Answer briefly, in one to three sentences, about what's in view.";
  const life = store.get("lifeData", null);
  if (life && Date.now() - life.at < 36 * 3600000) text += `\n\nFrom the user's iPhone Calendar and Health (synced ${timeLabel(life.at)}):\n${life.text.slice(0, 1500)}`;
  text += lifeContext(room);
  text += scenesContext();
  text += jarvisContext();
  text += feelingsContext();
  text += decisionsContext(query);
  text += peopleContext(query);
  text += conversationCues();
  text += voiceContext(query);
  if (voiceOn) text += "\n\nThe user is talking to you by voice and hears your reply read aloud. Answer in a few short, natural spoken sentences, with no lists, headings or links.";
  text += rehearsalContext();
  return text;
}

// Whatever goes wrong while answering, Opal mustn't be left stuck "thinking" with the send button turned to stop.
// The question is already saved, so put things back and offer to answer it again.
async function send(text, opts) {
  const before = busy;
  try {
    return await answerTurn(text, opts);
  } catch (err) {
    log(`Answer failed: ${err.message}${err.stack ? ` (${err.stack.split("\n").find((l) => /app\.js|tools\.js/.test(l))?.trim() ?? ""})` : ""}`);
    if (before) return "";
    busy = false;
    setSendMode(false);
    store.set("answering", false);
    const bubble = [...document.querySelectorAll("#messages .msg.opal")].at(-1);
    const ring = bubble?.querySelector(".ring.pulse");
    if (ring) {
      ring.classList.remove("pulse");
      delete ring.dataset.state;
      bubble.querySelector(".trail")?.remove();
      bubble.querySelector(".body")?.classList.remove("streaming");
      const note = document.createElement("p");
      note.className = "muted turn-error";
      note.textContent = `Something went wrong on my side (${plainError(err.message)}).`;
      bubble.querySelector(".body")?.after(note);
    }
    if (current) {
      current.updated = Date.now();
      store.set("chats", chats);
      updateEmpty();
      offerToFinish(current);
    }
    return "";
  }
}

async function answerTurn(text, { hidden = false } = {}) {
  text = text.trim();
  const photo = pendingPhoto;
  const files = pendingFiles;
  if ((!text && !photo && !files.length) || busy) return;
  if (!text) text = photo && files.length ? "Have a look at these and tell me what's in them."
    : photo ? "What's in this photo?"
    : files.length > 1 ? "Read these files and tell me what's in them." : "Read this file and tell me what's in it.";
  busy = true;
  if (current.rehearsal && REHEARSAL_END.test(text)) current.rehearsal.ending = true;
  if (!hidden) { store.set("lastSeen", Date.now()); noteActivity("chat", text); }
  $("input").value = "";
  autosize();
  clearPhoto();
  current.messages.push({ role: "user", content: text, at: Date.now(), ...(photo && { photo: photo.thumb }), ...(hidden && { hidden: true }),
    ...(files.length && { files: files.map((f) => f.name) }) });
  // Files stay with the chat, so Opal can keep answering questions about them later on.
  if (files.length) {
    for (const f of files) {
      fileTexts.set(f.id, f.text);
      await saveFileText(f.id, f.text).catch((err) => log(`Couldn't store ${f.name}: ${err.message}`));
    }
    current.files = [...(current.files ?? []).filter((f) => !files.some((n) => n.name === f.name)),
      ...files.map(({ id, name, text }) => ({ id, name, length: text.length }))];
  }
  // A file the user names that was shared in another chat is brought into this one, so Opal can read it here.
  const brought = referencedFiles(text).filter((f) => !(current.files ?? []).some((n) => n.name === f.name));
  if (brought.length) current.files = [...(current.files ?? []), ...brought.map(({ id, name, length }) => ({ id, name, length }))];
  await loadChatFiles(current);
  // Which parts of the chat's files this message is about, by meaning. Never hold the answer up for long.
  if (current.files?.length) await Promise.race([rankPassages(current.files, text), sleep(3000)]);
  if (current.messages.length === 1 && !hidden && !current.main) {
    current.title = text.slice(0, 40);
    $("chat-title").textContent = current.title;
  }
  document.querySelectorAll("#messages .next-chips").forEach((n) => n.remove());
  if (!hidden) {
    const prev = current.messages.filter((m) => !m.hidden).at(-2);
    if (current.main && (!prev?.at || dayKey(prev.at) !== dayKey(Date.now()))) addDayDivider(Date.now());
    const mine = addBubble("user", text, "", photo?.thumb, files.map((f) => f.name));
    mine.classList.add("fresh");
    mine.msgRef = current.messages.at(-1);
    tone("send");
  }
  updateEmpty();
  renderStudio();
  // Save the question straight away, so it survives if the iPhone closes the app mid-answer.
  current.updated = Date.now();
  store.set("chats", chats);

  const bubble = addBubble("assistant", "");
  bubble.classList.add("fresh");
  const ring = bubble.querySelector(".ring");
  const body = bubble.querySelector(".body");
  ring.classList.add("pulse");
  ring.dataset.state = "thinking";
  // The thought trail: what Opal is doing right now, step by step, above her answer.
  const trail = document.createElement("div");
  trail.className = "trail";
  body.before(trail);
  const trailStep = (label) => {
    const row = document.createElement("div");
    row.className = "step live";
    row.textContent = label;
    trail.append(row);
    return row;
  };
  let thinkingRow = trailStep(store.get("deepThinking", false) ? "Thinking deeply" : "Thinking");
  setSendMode(true);
  scrollDown(true);

  const deep = store.get("deepThinking", false);
  // Where the user is, for local answers, if they've allowed it. Never hold the answer up for long.
  if (store.get("useLocation", false)) await Promise.race([locate(), sleep(2500)]);
  // Home Assistant's devices, fresh, so Opal knows what's on before she answers.
  if (haOn()) await Promise.race([haRefresh().catch((err) => log(`Home Assistant: ${err.message}`)), sleep(2000)]);
  let server = serverBrain();
  // Files too long for the usual brain go to the long-reading brain, which can take a whole book at once.
  let room = server ? 12000 : 400;
  // Big writing jobs from the user's files (the next chapter of their book, say) go to Gemini Pro, which
  // reads the whole thing and writes at length, with the Flash models behind it if Pro is busy.
  const bookFiles = (current.files ?? []).length + (projects.find((x) => x.id === current.project)?.files?.length ?? 0);
  // Telling Opal about the book ("I've changed the story so…") is a chat, not a job: only a question or a request
  // sends it to Gemini to read or write, otherwise the usual brain answers from the best-matching parts.
  const asking = asksOfFiles(text);
  const writing = asking && HEAVY_WRITING.test(text) && bookFiles > 0 && longReader();
  // With NVIDIA's big brain set up, it reads the best-matching parts of long files itself (up to BIG_ROOM).
  // Gemini still takes big writing jobs, and questions about a whole book, which need all of it at once.
  // Photos go to NVIDIA's big brains that can see, rather than Groq's small one.
  // Photos go to big brains that can see (NVIDIA's, then Gemini, then OpenRouter's), as Groq has none left.
  const seer = photo && (nvidiaBrain() || longReader() || openRouter());
  const huge = photo ? seer && { router: true } : nvidiaBrain() ?? everydayRouter();
  const hugeServer = huge && { ...huge, model: photo ? (nvidiaBrain() ? NVIDIA_VISION[0] : longReader() ? "gemini" : ROUTER_VISION) : huge.nvidia ? nvidiaModels()[0] : (await routerModelList(huge))[0], fallback: server, seeing: !!photo };
  // Naming a big file ("in Book Two", "the manuscript") sends the question to Gemini, which reads all of it at once.
  const named = referencedFiles(text, true).filter((f) => fileText(f).length > BIG_ROOM);
  const reader = asking && (writing || named.length || (filesRelevant(current, text) && filesLength(current) > room && (!huge || (filesLength(current) > BIG_ROOM && WHOLE_BOOK.test(text))))) && longReader();
  if (reader) {
    // Gemini Pro takes writing, close reading and hard questions about the files; Flash the rest, and stands in for Pro.
    const pro = writing || deep || CLOSE_READING.test(text);
    const models = pro ? [...new Set([...(await proModels(reader)), ...(await longReaderModels(reader))])] : await longReaderModels(reader);
    server = { ...reader, model: models[0], models, fallback: hugeServer || server, writer: !!writing };
    room = LONG_ROOM;
    if (brought.length) trailStep(`Bringing in ${brought.map((f) => f.name).join(", ")} from another chat`).classList.remove("live");
    trailStep(writing ? "Handing this to Gemini Pro, the big writing brain"
      : `Reading ${named.length ? named.map((f) => f.name).join(", ") : "your files"} in full with ${pro ? "Gemini Pro" : "Gemini"}`).classList.remove("live");
  } else if (WANTS_ARTIFACT.test(text) && !photo) {
    const big = await builder();
    if (big) server = { ...big, fallback: server };
  } else if (hugeServer) {
    server = hugeServer;
    room = BIG_ROOM;
  }
  const messages = [
    { role: "system", content: systemPrompt(server?.model, room, text) + (server?.writer ? WRITER_NOTE : "") },
    // The server has room for more of the chat than the phone does.
    // "/no_think" tells Qwen3 brains to skip their slow reasoning step; other brains don't need it.
    // Older messages reach the brain as the running summary, which saves a lot of the free allowance.
    ...trimHistory(current.messages.slice(historyStart(current, server))).map(({ role, content, photo: had }, i, arr) =>
      ({ role, content: (had && i < arr.length - 1 ? "[I shared a photo here] " : "") +
        (i === arr.length - 1 && !deep && (!server || /qwen/i.test(server.model)) ? content + " /no_think" : content) })),
  ];
  // In the main conversation, older parts that match what's being asked come back as context.
  if (current.main) {
    const earlier = recallEarlier(current, text, current.messages.length - historyStart(current, server));
    if (earlier.length) {
      messages[0].content += `\n\nEarlier in your conversation with the user:\n${earlier.map((h) => `- ${new Date(h.at).toLocaleDateString("en-GB", { day: "numeric", month: "short" })}, ${h.role === "user" ? "they said" : "you said"}: ${h.text}`).join("\n")}`;
      trailStep(`Remembering what we said ${dayGroup(earlier[0].at) === "Yesterday" ? "yesterday" : `on ${new Date(earlier[0].at).toLocaleDateString([], { day: "numeric", month: "short" })}`}`).classList.remove("live");
    }
  }
  // Only the newest photo is sent in full; earlier ones are just mentioned, to keep requests small.
  const asked = messages.at(-1);
  if (photo) {
    asked.content = [{ type: "text", text: asked.content }, { type: "image_url", image_url: { url: photo.full } }];
    if (server?.router) { if (server.fallback) server.fallback = { ...server.fallback, model: store.get("visionModel", null) || server.fallback.model }; }
    else if (server && !server.long) server = { ...server, model: store.get("visionModel", null) || server.model };
  }

  // How much work goes round the brain for this message (mind.js): bigger tasks get a short plan first, so Opal
  // works through them a tool at a time; sums are worked out with a tool; and plans, sums and questions about the
  // user's files get a second look before they're shown.
  const agent = server && !voiceOn && !current.rehearsal && store.get("tools", true) && store.get("agent", true);
  const strategy = strategyFor(text, { files: filesRelevant(current, text), deep });
  if (agent && strategy.compute) messages[0].content += COMPUTE_NOTE;
  const plan = agent && strategy.plan ? await makePlan(text, trailStep) : null;
  const verify = !!plan || (agent && strategy.verify);
  if (plan) messages[0].content += `\n\nYour plan for this request. Work through it one tool at a time, skip any step that turns out not to be needed, and answer once you have what you need:\n${plan.map((p, i) => `${i + 1}. ${p}`).join("\n")}`;
  const toolNotes = []; // what each tool found, for checking the answer
  let checked = false;

  let note = "";      // shown above the answer, e.g. when the server couldn't be reached
  let steps = "";     // the tools Opal used, shown above the answer
  let answer = "";
  let answeredBy = "";
  let suggestions = [];
  let next = [];
  const events = [];
  const images = [];
  const extras = []; // lists, charts and buttons from the Life tools, shown under the answer
  let wasLimited = false; // the free allowance ran out and the phone brain answered
  // Text flows in at a steady pace instead of jumping in chunks as it arrives.
  let target = "", shownLen = 0, frame = 0;
  let lastBeat = 0;
  const paint = () => {
    frame = 0;
    // The orb pulses with the words as they arrive.
    if (performance.now() - lastBeat > 160) {
      lastBeat = performance.now();
      ring.animate([{ transform: "scale(1)" }, { transform: "scale(1.4)" }, { transform: "scale(1)" }], { duration: 280, easing: "ease-out" });
    }
    const gap = target.length - shownLen;
    shownLen += Math.max(2, Math.ceil(gap / 12));
    body.innerHTML = render(target.slice(0, shownLen));
    scrollDown();
    if (shownLen < target.length) frame = requestAnimationFrame(paint);
  };
  const show = (text) => {
    if (text.trim() && !text.startsWith("*")) {
      thinkingRow?.remove();
      thinkingRow = null;
      ring.dataset.state = "writing";
    }
    const upcoming = note + steps + text;
    let same = 0;
    while (same < shownLen && same < upcoming.length && upcoming[same] === target[same]) same++;
    target = upcoming;
    shownLen = same;
    if (reduceMotion || document.hidden) { shownLen = target.length; body.innerHTML = render(target); return scrollDown(); }
    body.classList.add("streaming");
    if (!frame) frame = requestAnimationFrame(paint);
  };

  // Runs one turn on the server, or on the phone if there's no server or it can't be reached.
  let routerTried = false;
  async function think(onText) {
    // Whether the user left the app during this attempt, which breaks the connection without anything being wrong.
    const awayThink = timesAway;
    const leftNow = () => document.hidden || timesAway > awayThink;
    if (server?.long) {
      let started = false;
      let failure = "";
      // Busy (503) or out of allowance (429): try Gemini's other models, then once more after a pause.
      const tries = [...server.models, server.models[0]];
      const gone = new Set();
      for (const [i, model] of tries.entries()) {
        if (gone.has(model)) continue;
        if (i === tries.length - 1) await new Promise((r) => setTimeout(r, 5000));
        try {
          await askServer({ ...server, model }, messages, (t) => { started = true; onText(t); });
          answeredBy = `${model} · ${server.label ?? "long reading"}`;
          return;
        } catch (err) {
          if (started || err.name === "AbortError") throw err;
          // Leaving the app cuts the request off ("Load failed"): try the long-reading brain again on return.
          if (leftNow()) throw err;
          log(`Long-reading brain ${model} failed: ${err.message}`);
          failure = err.message;
          // A retired model: Google names its replacement, so try that next and remember it.
          const retired = /no longer available|not found|is not supported/i.test(err.message);
          const instead = retired && err.message.match(/use (gemini-[\w.-]*\w)/i)?.[1];
          if (retired) gone.add(model);
          if (instead && !tries.includes(instead)) { tries.splice(i + 1, 0, instead); longModels = [instead, ...(longModels ?? []).filter((x) => x !== model)]; }
          else if (retired && longModels) longModels = longModels.filter((x) => x !== model);
          // A dropped connection with the app open is usually Safari giving up while Gemini was still reading.
          // Try again with a quarter of the files (their best-matching parts), which Gemini gets through much faster.
          if (NETWORK_DROP.test(err.message) && room > 100000) {
            room = Math.floor(room / 4);
            messages[0].content = systemPrompt(model, room, text);
            tries.splice(i + 1, 0, model);
            log(`Long reading dropped, trying again with ${room} characters of files`);
            continue;
          }
          if (!retired && !/Server replied (429|5\d\d)/.test(err.message) && !NETWORK_DROP.test(err.message)) break;
        }
      }
      {
        note = `*The long-reading brain couldn't answer (${/429/.test(failure) ? "it's used its free allowance for now"
          : /503/.test(failure) ? "Google's servers are busy right now" : NETWORK_DROP.test(failure) ? "the connection dropped while it was reading" : plainError(failure)}), so I've read the most relevant parts instead.*\n\n`;
        server = server.fallback;
        room = server?.router ? BIG_ROOM : server ? 12000 : 400;
        messages[0].content = systemPrompt(server?.model, room, text);
      }
    }
    // The biggest free brain (NVIDIA's, or OpenRouter's on the bigger allowance) answers everyday chats; Groq if it can't.
    if (server?.router) {
      let started = false;
      try {
        const { model, via } = await (server.seeing ? askSeeing : askBig)(messages, (t) => { started = true; onText(t); }, 8000, { only: 2 });
        answeredBy = `${model} · ${via}`;
        return;
      } catch (err) {
        if (started || err.name === "AbortError" || leftNow()) throw err;
        log(`The bigger brain couldn't answer: ${err.message}`);
        server = server.fallback;
        routerTried = true;
        room = server ? Math.min(room, 12000) : 400;
        messages[0].content = systemPrompt(server?.model, room, text);
      }
    }
    // If the server says the request is too big for its per-minute allowance, send less of the files and chat.
    const askFitted = async (onT) => {
      for (let tries = 0; ; tries++) {
        try {
          return await askServer(server, messages, onT);
        } catch (err) {
          // Groq calls it TPM, or ITPM when only the request counts (the reply has its own allowance then).
          const m = err.message.match(/Request too large[\s\S]*?\((I?)TPM\): Limit (\d+), Requested (\d+)/);
          if (!m || tries >= 2) throw err;
          const fits = (Number(m[2]) - (m[1] ? 0 : serverMaxTokens) - 400) / Number(m[3]);
          const size = () => messages.reduce((n, x) => n + (typeof x.content === "string" ? x.content.length : 2000), 0);
          const target = Math.floor(size() * fits * 0.85);
          room = Math.max(1000, Math.floor(room * fits * 0.8));
          log(`Too big for the server's per-minute allowance, retrying with ${room} characters of files`);
          messages[0].content = systemPrompt(server.model, room, text);
          messages.splice(1, Math.max(0, messages.length - (tries ? 3 : 7)));
          // The files may not be what made it too big: trim the rest until it fits.
          if (size() > target && messages.every((x) => typeof x.content === "string")) fitPhone(messages, target);
        }
      }
    };
    if (server) {
      try {
        var started = false;
        try {
          await askFitted((t) => { started = true; onText(t); });
        } catch (err) {
          // This brain may not see photos. Find one of the server's models that can, and remember it.
          if (!photo || started || !/Server replied 4(?!29)\d\d/.test(err.message)) throw err;
          const seer = await findVisionModel(server);
          if (!seer) throw new Error("none of the server's brains can see photos");
          log(`${server.model} can't see photos, trying ${seer}`);
          server = { ...server, model: seer };
          await askServer(server, messages, (t) => { started = true; onText(t); });
          store.set("visionModel", seer);
        }
        answeredBy = `${server.model} · server`;
        if (server.switched) note = `*${server.model} answered · ${server.switched} is out of allowance.*\n\n`;
        return;
      } catch (err) {
        // Only fall back if the server never started answering (no signal, server down).
        // A 4xx reply means a settings problem (wrong key, model or address), so show it instead.
        // 429 is the exception: the free usage limit, so the phone brain takes over.
        if (started || err.name === "AbortError" || /Server replied 4(?!29)\d\d/.test(err.message)) throw err;
        // Leaving the app breaks the connection; that's not the server being down, so try the server again on return.
        if (leftNow()) throw err;
        const limited = /Server replied 429/.test(err.message);
        // Every Groq brain is out of allowance (or Groq is down): the biggest free brain (NVIDIA, then OpenRouter)
        // answers first, since it's the strongest spare, then Gemini, which has a separate allowance, before the phone does.
        if (bigBrain() && !photo && !routerTried) {
          try {
            const { model, via } = await askBig(messages, (t) => { started = true; onText(t); }, 8000, { only: 2 });
            answeredBy = `${model} · ${via}`;
            note = `*${limited ? "Groq's free allowance is used up for now" : "Groq couldn't be reached"}, so ${routerName(model)} answered.*\n\n`;
            return;
          } catch (routerErr) {
            if (started) throw routerErr;
            log(`The bigger brain couldn't stand in: ${routerErr.message}`);
          }
        }
        // Gemini has a separate allowance too, so let it answer before the phone does.
        const gemini = limited && longReader();
        if (gemini) {
          try {
            const models = await longReaderModels(gemini);
            const model = models.find((m) => /lite/.test(m)) ?? models[0];
            await askServer({ ...gemini, model }, messages, (t) => { started = true; onText(t); });
            answeredBy = `${model} · Gemini`;
            note = "*Groq's free allowance is used up for now, so Gemini answered.*\n\n";
            return;
          } catch (geminiErr) {
            if (started) throw geminiErr;
            log(`Gemini couldn't stand in: ${geminiErr.message}`);
          }
        }
        wasLimited = limited;
        log(`Server ${limited ? "limit reached" : "unreachable"}: ${err.message}`);
        note = limited
          ? "*Hit the server's free usage limit for now, so my on-phone brain answered.*\n\n"
          : `*Server unreachable (${err.message}), so my on-phone brain answered.*\n\n`;
        server = null;
        messages[0].content = systemPrompt(null, 400, text);
        if (photo) asked.content = `[I shared a photo, but you can't see photos on the phone. Say so briefly.] ${text}`;
        // The phone has less room, so keep only the most recent messages.
        messages.splice(1, messages.length - 7);
      }
    }
    if (!engine) {
      if (photo && Array.isArray(asked.content)) asked.content = `[I shared a photo, but you can't see photos on the phone. Say so briefly.] ${text}`;
      const id = store.get("readyModel", null) || "Qwen3-1.7B-q4f16_1-MLC";
      await startEngine(id, (fraction) => show(`*Waking my on-phone brain: ${Math.round(fraction * 100)}%*`));
    }
    answeredBy = `${modelName} · on this iPhone`;
    store.set("answering", true);
    fitPhone(messages);
    log(`Answering (${messages.reduce((n, m) => n + m.content.length, 0)} characters of context)`);
    const stream = await engine.chat.completions.create({ messages, stream: true, temperature: 0.7, max_tokens: 512 });
    for await (const chunk of stream) onText(chunk.choices[0]?.delta?.content ?? "");
    store.set("answering", false);
  }

  let lastRaw = ""; // what's arrived of the current step, kept if the answer is cut off
  try {
    for (let step = 0; ; step++) {
      let raw = "";
      // The iPhone pauses web apps soon after you leave them, which cuts the answer off.
      // If that happens, wait until IMPERIAL is open again and start this step over.
      for (let attempt = 0; ; attempt++) {
        const awayBefore = timesAway;
        raw = lastRaw = "";
        // With the mainframe on, leaving the app hands this step to it, so the answer is ready on return.
        handoff = attempt === 0 && server && !server.long && !photo && /groq\.com/.test(server.url) && mainframeOn()
          ? { id: crypto.randomUUID(), chat: current.id, messages, model: server.model, question: text } : null;
        try {
          await think((t) => {
            raw += t;
            lastRaw = raw;
            // Hold back what might be a tool line; show everything else as it arrives.
            if (!mightBeToolCall(visible(raw))) { show(withoutSuggestions(visible(raw))); onStream?.(step, withoutSuggestions(visible(raw))); }
          });
          break;
        } catch (err) {
          // Coming back, the iPhone's connection often needs a moment, so the first retry can drop too ("Load failed"),
          // and leaving again cuts the retry off. Keep trying a few times rather than give up after one.
          const left = timesAway !== awayBefore;
          if (err.name === "AbortError" || attempt >= 3 || !(left || NETWORK_DROP.test(err.message))) throw err;
          if (!left) {
            log(`Connection dropped, trying again: ${err.message}`);
            await sleep(1500 * (attempt + 1));
            await whenOpen();
            if (!note.includes("connection dropped")) note += "*The connection dropped while I was answering, so I tried again.*\n\n";
            show("");
            continue;
          }
          log(`Answer cut off while the app was closed: ${err.message}`);
          await whenOpen();
          await sleep(1000);
          const sent = handoff?.sent && handoff;
          handoff = null;
          const finished = sent && await collectHandoff(sent.id);
          store.set("handoff", null);
          if (finished) {
            raw = finished;
            note += "*You left while I was answering, so my mainframe finished it.*\n\n";
            answeredBy = "mainframe";
            show(withoutSuggestions(visible(raw)));
            break;
          }
          if (!note.includes("picked it back up")) note += "*You left while I was answering, so I picked it back up.*\n\n";
          show("");
        }
      }
      if (handoff && !handoff.sent) handoff = null;
      let call = store.get("tools", true) && step < (findProtocol(text) ? 6 : plan ? 8 : 3) ? parseToolCall(visible(raw)) : null;
      // Brains often say they can't check live information instead of using the search tool.
      // If that happens and search is available, search for the question anyway.
      if (!call && step === 0 && store.get("tools", true) && canSearch() && SAYS_NO_LIVE_INFO.test(visible(raw))) {
        log("Brain said it couldn't check live information, so searching anyway");
        call = { name: "search", arg: text };
      }
      // Brains sometimes describe a picture ("Here's an illustration…") without asking for one.
      // If the user wanted a picture, or the reply says there is one, draw it anyway.
      // Or they try to draw one themselves as a page of SVG or HTML, which usually runs out of room.
      const recent = current.messages.filter((m) => m.role === "user").slice(-3).map((m) => m.content).join(" ");
      // Brains like typographic hyphens ("mock‑up"), so plain ones are used for checking.
      // The titles of code blocks count too (on the fence line, or an artifact's first line):
      // a reply can be nothing but "Imperial Suit Mock-up" and its code.
      const prose = visible(raw).replace(/```[\w-]*[ \t]*([^\n]*)\n?([^\n<]*)[\s\S]*?(```|$)/g, " $1 $2 ").replace(/[\u2010-\u2015]/g, "-");
      const handDrawn = /```/.test(visible(raw)) && (PICTURE_TALK.test(recent) || PICTURE_TALK.test(prose) || CLAIMS_IMAGE.test(prose)) && !WANTS_ARTIFACT.test(text) && !/\b(code|svg|html|app|web ?page|website)\b/i.test(text);
      if (!call && !images.length && store.get("tools", true) && step < 3 &&
          ((!photo && WANTS_IMAGE.test(text)) || CLAIMS_IMAGE.test(prose) || handDrawn)) {
        log(`Brain ${handDrawn ? "tried to draw a picture in code" : "talked about a picture without drawing it"}, so drawing it with the image tool`);
        // Describe it from this reply (without any code) and, for a follow-up like "show me", from Opal's last answer.
        const said = (raw) => raw.replace(/```[\w-]*[ \t]*([^\n]*)\n?([^\n<]*)[\s\S]*?(```|$)/g, " $1 $2 ").replace(/\bhere(?:['’]s| is| are)\s+/i, "").replace(/[*_#>`]/g, "").replace(/\s+/g, " ").trim();
        const before = current.messages.filter((m) => m.role === "assistant").at(-1)?.content ?? "";
        const described = [said(visible(raw)), handDrawn || said(visible(raw)).length < 80 ? said(before).slice(0, 400) : ""].filter(Boolean).join(" ");
        call = { name: "image", arg: `${text}. ${described}`.slice(0, 800) };
      }
      if (!call) {
        // A planned task's answer, sums and answers from the user's files are checked by a second brain once.
        // If it finds real problems, Opal fixes them.
        if (verify && !checked && visible(raw).trim()) {
          checked = true;
          const checkRow = trailStep("Checking my answer");
          const shown = strategy.files ? [`The parts of the user's files you were shown:\n${chatFilesContext(current.files, 6000, text).slice(-6000)}`] : [];
          const problems = await checkAnswer(text, [...toolNotes, ...shown], visible(raw).trim());
          checkRow.classList.replace("live", "done");
          if (problems) {
            checkRow.textContent = "Checked my answer: fixing it";
            log(`Answer check found: ${problems}`);
            messages.push(
              { role: "assistant", content: visible(raw).trim() },
              { role: "user", content: `A careful reviewer checked your answer and found these problems:\n${problems}\n\nGive the whole answer again with them fixed. Use a tool first if you need to check something. Don't mention the review.` },
            );
            show("");
            continue;
          }
          checkRow.textContent = "Checked my answer";
        }
        answer = visible(raw).trim();
        ({ text: answer, facts: suggestions, next } = takeSuggestions(answer));
        break;
      }
      log(`Tool: ${call.name}(${call.arg})`);
      const label = { python: "Running Python:", research: "Researching", calc: "Calculating", lookup: "Looking up", weather: "Checking the weather for",
        search: "Searching the web for", read: "Reading", event: "Making a calendar event:", remind: "Setting a reminder:", recall: "Searching your past chats for",
        image: "Drawing", list: "Updating your list:", habit: "Habits:", spend: "Logging", spending: "Adding up your spending for",
        watch: "Watching for", save: "Saving for later:", translator: "Opening the translator for", nearby: "Finding nearby", home: "Running",
        mission: "Starting a mission:", music: "Spotify:", ha: "Home Assistant:", email: "Email:", agenda: "Calendar:", countdown: "Starting a countdown:", deep: "Thinking it through with a bigger brain:", person: "Remembering about", rehearse: "Setting the scene:" }[call.name];
      const shown = call.name === "python" ? (call.arg.split("\n").find((l) => l.trim() && !l.startsWith("import")) ?? "").trim().slice(0, 60) : call.name === "countdown" ? call.arg.replace(/^\s*(\d+)\s*\|?\s*/, "$1 minutes, ").trim() : ["event", "remind", "spend", "rehearse", "person"].includes(call.name) ? call.arg.split("|")[0].trim()
        : ["list", "habit"].includes(call.name) ? call.arg.split("|").slice(1).join(" ").trim() || call.arg : call.arg.slice(0, 80);
      thinkingRow?.remove();
      thinkingRow = null;
      const stepRow = trailStep(`${label} ${shown}`);
      ring.dataset.state = "tool";
      show("");
      let result;
      if (call.name === "event") {
        try {
          const ev = parseEvent(call.arg);
          events.push(ev);
          result = `Done. The user now sees an Add to Calendar button for "${ev.title}" on ${eventWhen(ev)}. Confirm it in one short sentence.`;
        } catch (err) {
          result = `The event tool failed: ${err.message}. Use the format [[event: title | YYYY-MM-DD HH:MM | 1h | place]].`;
        }
      } else if (call.name === "remind" && /\|\s*(arriv|when i get|get(ting)? (to|home|back))/i.test(call.arg)) {
        const [what, when] = call.arg.split("|").map((x) => x.trim());
        const place = when.replace(/^(arriv\w*|when i get|get(ting)?)\s*(back\s*)?(to\s*|at\s*)?/i, "").trim().toLowerCase() || "home";
        placeReminders.push({ id: crypto.randomUUID(), what: capital(what), place, made: Date.now() });
        savePlaceReminders();
        result = `Done. Opal will remind them when they get to ${place}.` + (store.get("arriveSetUp", false) ? ""
          : " It needs notifications on and a one-off Shortcuts automation for arriving there, both in Settings › Notifications; mention that in one line.") + " Confirm in one short sentence.";
      } else if (call.name === "remind") {
        try {
          const [what, when] = call.arg.split("|").map((x) => x.trim());
          const ev = { ...parseEvent(`${what} | ${when} | 0m`), minutes: 0, reminder: true };
          // Brains sometimes put a time just after midnight on yesterday's date, so it would never go off.
          if (Date.parse(ev.start) < Date.now() - 60000) throw new Error(`${eventWhen(ev)} has already passed (it's now ${new Date().toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" })})`);
          events.push(ev);
          result = `Done. ${pushOn() ? `Opal will send a notification for "${ev.title}" at ${eventWhen(ev)}, and the user can also add it to the Reminders app` : `The user now sees a Remind me button for "${ev.title}" at ${eventWhen(ev)}`}. Confirm it in one short sentence.`;
        } catch (err) {
          result = `The remind tool failed: ${err.message}. Use the format [[remind: what | YYYY-MM-DD HH:MM]].`;
        }
      } else if (call.name === "recall") {
        result = await deepRecall(call.arg, current);
      } else if (call.name === "deep") {
        result = await deepThink(call.arg);
      } else if (call.name === "python") {
        const run = await runPython(call.arg);
        for (const png of run.charts ?? []) images.push({ prompt: "Chart", url: `data:image/png;base64,${png}`, chart: true });
        result = run.error
          ? `Python stopped with an error:\n${run.error}${run.out ? `\nOutput before that:\n${run.out.slice(0, 2000)}` : ""}\nFix the code and run it again.`
          : `Python output:\n${run.out.slice(0, 4000) || "(nothing printed)"}${run.value ? `\nLast value: ${run.value.slice(0, 1000)}` : ""}` +
            `${run.charts?.length ? `\n${run.charts.length === 1 ? "The chart is" : "The charts are"} shown to the user under your answer.` : ""}\n\nUse these results exactly.`;
      } else if (call.name === "research") {
        // The report is the answer, written by the biggest brain, so it isn't squeezed into a short reply.
        const report = await research(call.arg, trailStep);
        if (report) {
          stepRow.classList.replace("live", "done");
          answer = report;
          break;
        }
        result = "The research couldn't be done right now (the web or the bigger brains didn't answer). Answer as well as you can, and say so in one line.";
      } else if (["list", "habit", "spend", "spending", "watch", "save", "translator", "nearby", "home", "mission", "music", "ha", "email", "agenda", "countdown", "person", "rehearse"].includes(call.name)) {
        result = await runLifeTool(call, extras);
      } else if (call.name === "image") {
        images.push({ prompt: call.arg, url: imageUrl(call.arg) });
        result = "Done. The picture appears under your reply. Say in one short sentence what you made, and offer to change it. Don't include any link.";
      } else if (call.name === "read" && !/^https?:\/\//i.test(call.arg)) {
        // Brains sometimes try to "open" a shared file with the web reader. Hand them the file instead.
        // [[read: file | what to look for]] searches the file again for that, so a question needing two parts gets both.
        const [named, want] = call.arg.replace(/^file:\s*/i, "").split("|").map((x) => x.trim());
        const name = named.toLowerCase();
        const file = (current.files ?? []).find((f) => f.name.toLowerCase() === name || f.name.toLowerCase().includes(name) || name.includes(f.name.toLowerCase()));
        result = file
          ? `Text of "${file.name}":\n${excerpts(fileText(file), server?.long ? LONG_ROOM : server ? 12000 : 2000, want || text, want ? null : passageScores(file, text))}`
          : "That isn't a web address. The text of the user's shared files is already in your instructions, so answer from it.";
      } else {
        result = await runTool(call, serverBrain());
        if (call.name === "weather" && /^Weather for/.test(result)) extras.push({ kind: "weather", text: result });
      }
      // The phone brain has little room, so give it only the start of long results.
      if (!server && result.length > 1200) result = result.slice(0, 1200) + "\n[cut short]";
      stepRow.classList.replace("live", "done");
      thinkingRow = trailStep("Thinking");
      ring.dataset.state = "thinking";
      messages.push(
        { role: "assistant", content: visible(raw).trim() },
        { role: "user", content: `Tool result:\n${result}\n\n${plan ? "Take the next step of your plan if one is still needed; otherwise answer my original question." : "Now answer my original question."}` },
      );
      toolNotes.push(`${call.name}: ${call.arg.slice(0, 120)}\n${result.slice(0, 1500)}`);
    }
  } catch (err) {
    // Keep what had already arrived rather than throw it away with the error.
    const kept = withoutSuggestions(visible(lastRaw)).trim();
    if (!answer && kept && !mightBeToolCall(kept)) answer = kept;
    // Running out of free allowance isn't a fault, so say it plainly.
    const spent = err.message.match(/every brain on the server has used its free allowance for now(?:\. (.*))?/);
    const stopped = err.name === "AbortError" && controller?.signal.aborted;
    if (stopped) answer += answer ? "" : "*Stopped.*";
    else answer += spent ? `\n\n(Something went wrong: every free brain is out of allowance for now.${spent[1] ? ` ${spent[1]}, so try again then` : " Try again in a little while"}${longReader() ? "" : ", or add a free Gemini key in Settings › Long reading so there's always a spare"}.)`
      : `\n\n(Something went wrong: ${plainError(err.message)})`;
  }
  // A reply that stops inside a block hit the brain's length limit. Close the block and say so.
  if (answer.split("```").length % 2 === 0) {
    answer += `\n\`\`\`\n\n*This was cut short by the free brain's reply limit.${longReader() ? " Ask me to continue." : " Add a Gemini key in Settings › Long reading for bigger builds."}*`;
  }
  const reply = (note + steps + answer).trim();
  cancelAnimationFrame(frame);
  body.classList.remove("streaming");
  thinkingRow?.remove();
  if (!trail.children.length) trail.remove();
  delete ring.dataset.state;
  body.innerHTML = render(reply);
  ring.classList.remove("pulse");
  if (answeredBy) bubble.querySelector(".brain").textContent = answeredBy + usageNote();
  offerToRemember(bubble, suggestions);
  const saved = { role: "assistant", content: answer.trim(), at: Date.now(), brain: answeredBy, ...(events.length && { events }), ...(images.length && { images }), ...(next.length && { next }), ...(extras.length && { extras }) };
  bubble.msgRef = saved;
  showImages(bubble, images);
  current.messages.push(saved);
  showEvents(bubble, events);
  showExtras(bubble, extras);
  if (events.length) syncSoon();
  // Home controls run once the answer is in, so leaving for Shortcuts doesn't cut her off.
  const scene = extras.find((x) => x.kind === "home");
  if (scene) setTimeout(() => runScene(scene.scene), voiceOn ? 1800 : 500);
  const countdown = extras.find((x) => x.kind === "countdown");
  if (countdown && !scene) setTimeout(() => startCountdown(countdown.minutes), voiceOn ? 1800 : 500);
  attachBlocks(bubble, saved);
  addActions(bubble, saved);
  if (!voiceOn) renderNext(bubble, next);
  if (wasLimited && answer) offerLater(bubble, text, current);
  if (!hidden) notePromises(text, current, bubble);
  renderStudio();
  current.updated = Date.now();
  store.set("chats", chats);
  store.set("answering", false);
  log("Answer finished");
  busy = false;
  setSendMode(false);
  if (!voiceOn && !document.hidden) tone("done");
  speak(answer);
  summarise(current);
  setTimeout(() => indexMemories(), 4000);
  setTimeout(() => catchUpDecisions(), 9000);
  setTimeout(() => catchUpPeople(), 20000);
  if (current?.rehearsal?.ending) { delete current.rehearsal; store.set("chats", chats); renderRehearsal(); }
  return answer;
}

// ---------- Answering while away ----------
// The iPhone pauses IMPERIAL soon after you leave it, which cuts an answer off. With the mainframe on,
// the question goes to it as you leave: it finishes the answer, sends a notification, and keeps it for when you're back.
let handoff = null; // { id, chat, messages, model, question, sent }
function handOff() {
  const job = handoff;
  if (!job || job.sent) return;
  job.sent = true;
  const messages = job.messages.map((m) => ({ role: m.role, content: typeof m.content === "string" ? m.content : m.content.find?.((c) => c.type === "text")?.text ?? "" }));
  // A request sent as the page closes can be at most 64 KB, so trim the instructions and files if needed.
  const size = () => JSON.stringify(messages).length;
  while (size() > 56000 && messages.length > 3) messages.splice(1, 1);
  if (size() > 56000) messages[0].content = messages[0].content.slice(0, Math.max(2000, messages[0].content.length - (size() - 56000)));
  store.set("handoff", { id: job.id, chat: job.chat, at: Date.now() });
  fetch(`${pushUrl()}/answer`, { method: "POST", keepalive: true, body: JSON.stringify({ token: store.get("pushToken", ""), id: job.id, model: job.model,
    messages, question: job.question.slice(0, 200), tokens: serverMaxTokens }) }).catch((err) => log(`Couldn't hand the answer to the mainframe: ${err.message}`));
}

// Waits a little for the mainframe's answer, if it isn't done yet.
async function collectHandoff(id) {
  for (let i = 0; i < 15; i++) {
    try {
      const res = await fetch(`${pushUrl()}/answer?token=${store.get("pushToken", "")}&id=${id}`);
      const job = await res.json();
      if (job.done || job.missing) {
        store.set("handoff", null);
        return job.text || "";
      }
    } catch (err) {
      log(`Couldn't collect the mainframe's answer: ${err.message}`);
      return "";
    }
    await sleep(2000);
  }
  return "";
}

let timesAway = 0;
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    if (handoff) handOff();
    syncNow();
    timesAway++;
    hiddenAt = Date.now();
    // Cover the screen straight away, so the app switcher doesn't show your chats.
    if (lockOn()) $("lock").hidden = false;
  } else {
    if (lockOn() && Date.now() - hiddenAt < 60000 && !lockNeeded) $("lock").hidden = true;
    else if (lockOn()) lockNeeded = true;
    if (Date.now() - hiddenAt > 120000) setTimeout(wakeOrb, 150);
    checkForUpdate();
    processQueue();
    setTimeout(() => { checkWatches(); writeJournal(); syncSoon(); }, 3000);
    setTimeout(() => { speakUp(); takeLiberty(); jarvisTick(); }, 8000);
  }
});
let hiddenAt = 0;

// iPhone keeps a home-screen app paused in memory rather than starting it afresh, so a new version would
// otherwise only arrive after the app is swiped away. Coming back to it, check for one and load it straight
// away, unless Opal is busy answering or talking.
async function checkForUpdate() {
  try {
    const page = await (await fetch("./", { cache: "no-store" })).text();
    const latest = Number(page.match(/app\.js\?v=(\d+)/)?.[1] ?? 0);
    if (latest <= BUILD) return;
    log(`Build ${latest} is out (this is ${BUILD}), reloading`);
    await new Promise((r) => { const wait = () => (busy || voiceOn || cameraOn ? setTimeout(wait, 2000) : r()); wait(); });
    location.reload();
  } catch {}
}
const whenOpen = () => new Promise((resolve) => {
  if (!document.hidden) return resolve();
  const back = () => { if (document.hidden) return; document.removeEventListener("visibilitychange", back); resolve(); };
  document.addEventListener("visibilitychange", back);
});

// If the iPhone closed IMPERIAL completely mid-answer, the chat ends on an unanswered question.
// Pick up the mainframe's answer if it has one, otherwise offer to answer it.
const collecting = new Set();
function offerToFinish(chat) {
  $("finish")?.remove();
  const last = chat.messages.at(-1);
  if (busy || last?.role !== "user") return;
  const waiting = store.get("handoff", null);
  if (waiting?.chat === chat.id && mainframeOn() && !collecting.has(chat.id)) {
    collecting.add(chat.id);
    collectHandoff(waiting.id).then((text) => {
      collecting.delete(chat.id);
      store.set("handoff", null);
      if (chat.messages.at(-1) !== last) return;
      // A reply that wants a tool needs the app, so offer to answer afresh instead.
      if (!text || parseToolCall(visible(text))) return current === chat && offerToFinish(chat);
      const content = `*You left while I was answering, so my mainframe finished it.*\n\n${withoutSuggestions(visible(text)).trim()}`;
      chat.messages.push({ role: "assistant", content, brain: "mainframe" });
      chat.updated = Date.now();
      store.set("chats", chats);
      if (current === chat) openChat(chat);
    });
    return;
  }
  const b = document.createElement("button");
  b.id = "finish";
  b.className = "pill finish";
  b.textContent = "Opal didn't finish. Answer now";
  b.onclick = () => {
    b.remove();
    chat.messages.pop();
    $("messages").lastElementChild?.remove();
    send(last.content);
  };
  $("messages").append(b);
}

function setSendMode(generating) {
  $("send-btn").innerHTML = `<svg><use href="#i-${generating ? "stop" : "send"}"/></svg>`;
  $("send-btn").setAttribute("aria-label", generating ? "Stop" : "Send");
  $("jump").classList.toggle("busy", generating);
}

const WANTS_IMAGE = /\b(draw|sketch|paint|illustrate|doodle)\b|\b(generate|create|make|design|render|produce|give me)\b[\s\S]{0,60}\b(image|picture|pic|drawing|illustration|sketch|painting|portrait|logo|artwork|concept art|render|wallpaper|poster)\b/i;
const PICTURE_TALK = /\b(image|picture|pic|drawing|illustration|illustrate|sketch|draw|painting|portrait|concept art|render|rendering|mock-?up|silhouette|visuali[sz]e|what (it|that|they|he|she) look(s)? like|see (it|the \w+))\b/i;
const CLAIMS_IMAGE = /\bhere(?:['’]s| is| are)\b[^.\n]{0,50}\b(image|picture|illustration|drawing|sketch|render(?:ing)?|artwork|concept art|visual|mock-?up|design)s?\b[^.\n:]*[.:—-]?/i;
const SAYS_NO_LIVE_INFO = /real[- ]time|live (web|data|results|information|scores?)|knowledge cut-?off|(don't|do not|can't|cannot|unable to) (have )?(access|browse|check|look up|search)|up-to-date information|latest (news|results|information)|as of my (last|latest) (update|training)/i;

function canSearch() {
  return /groq\.com/.test(serverBrain()?.url ?? "");
}

// ---------- Photos and files ----------
// A photo is shrunk before sending: a 1,280px copy for the brain, and a small thumbnail kept in the chat.
// Other files are turned into text that Opal reads (see files.js).
let pendingPhoto = null;
let pendingFiles = [];

async function pickAttachments(list) {
  for (const file of list) {
    try {
      if (isPhoto(file)) await pickPhoto(file);
      else {
        const tray = $("attachment");
        tray.hidden = false;
        tray.classList.add("reading");
        const read = { ...(await readFile(file)), id: crypto.randomUUID() };
        pendingFiles = [...pendingFiles.filter((f) => f.name !== read.name), read];
      }
    } catch (err) {
      alert(`Couldn't open ${file.name}: ${err.message}`);
    } finally {
      $("attachment").classList.remove("reading");
    }
  }
  $("photo-input").value = "";
  renderAttachments();
}

async function pickPhoto(file) {
  if (!file) return;
  const bitmap = await createImageBitmap(file);
  const shrink = (max, quality) => {
    const scale = Math.min(1, max / Math.max(bitmap.width, bitmap.height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(bitmap.width * scale);
    canvas.height = Math.round(bitmap.height * scale);
    canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", quality);
  };
  pendingPhoto = { full: shrink(1280, 0.85), thumb: shrink(360, 0.7) };
}

function fileChip(name) {
  const chip = document.createElement("span");
  chip.className = "file-chip";
  chip.innerHTML = `<svg><use href="#i-file"/></svg><span></span>`;
  chip.querySelector("span").textContent = name;
  return chip;
}

// The tray above the message box, showing what will be sent with the next message.
function renderAttachments() {
  const tray = $("attachment");
  tray.replaceChildren();
  const remove = (item, onRemove) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "remove";
    b.setAttribute("aria-label", "Remove");
    b.innerHTML = `<svg><use href="#i-close"/></svg>`;
    b.onclick = () => { onRemove(); renderAttachments(); };
    item.append(b);
    tray.append(item);
  };
  if (pendingPhoto) {
    const item = document.createElement("div");
    item.className = "att photo";
    item.innerHTML = `<img alt="Photo to send">`;
    item.querySelector("img").src = pendingPhoto.thumb;
    remove(item, () => (pendingPhoto = null));
  }
  for (const f of pendingFiles) {
    const item = document.createElement("div");
    item.className = "att";
    item.append(fileChip(f.name));
    remove(item, () => (pendingFiles = pendingFiles.filter((x) => x !== f)));
  }
  tray.hidden = !pendingPhoto && !pendingFiles.length;
  $("input").placeholder = pendingPhoto && !pendingFiles.length ? "Ask about this photo"
    : pendingFiles.length ? `Ask about ${pendingFiles.length > 1 ? "these files" : "this file"}` : "Message Opal";
}

function clearPhoto() {
  pendingPhoto = null;
  pendingFiles = [];
  $("photo-input").value = "";
  renderAttachments();
}

// The text of files shared in chats, loaded from storage when a chat needs it.
const fileTexts = new Map();
const fileText = (f) => f.text ?? fileTexts.get(f.id) ?? "";
// Whether a message is about the chat's files: it names them ("the book", a file's name), they were just shared,
// or it uses at least two distinctive words that come up again and again in them (a character's name, a place).
const COMMON_WORDS = new Set("about above after again against being below between could doesn't during every first going great having their there these thing things think those through today tomorrow under until where which while would really thanks thank right maybe still never always something anything nothing everything people little should because before other another years please sorry hello night morning evening feeling better start started"
  .split(/\s+/));
const lowerTexts = new Map();
function filesRelevant(chat, text) {
  if (!chat?.files?.length || !text) return false;
  if (referencedFiles(text, true).length || WHOLE_BOOK.test(text) || HEAVY_WRITING.test(text)) return true;
  if (chat.messages.filter((m) => m.role === "user").slice(-2).some((m) => m.files?.length)) return true;
  // Once every file's passages are indexed, meaning decides: a passage has to clear Opal Recall's cut-off.
  const ranked = chat.files.map((f) => passageScores(f, text));
  if (ranked.every(Boolean)) return ranked.some((scores) => scores.some((x) => x >= passageRanks.threshold));
  const words = [...new Set(text.toLowerCase().match(/[a-z']{5,}/g) ?? [])].filter((w) => !COMMON_WORDS.has(w));
  let hits = 0;
  for (const w of words) {
    if (chat.files.some((f) => {
      if (!lowerTexts.get(f.id)) lowerTexts.set(f.id, fileText(f).toLowerCase());
      const t = lowerTexts.get(f.id);
      let n = 0;
      for (let i = t.indexOf(w); i !== -1 && n < 5; i = t.indexOf(w, i + w.length)) n++;
      return n >= 5;
    })) hits++;
    if (hits >= 2) return true;
  }
  return false;
}
const filesLength = (chat) => (chat?.files ?? []).reduce((n, f) => n + fileText(f).length, 0);

async function loadChatFiles(chat) {
  for (const f of chat.files ?? []) {
    if (f.text || fileTexts.has(f.id)) continue;
    fileTexts.set(f.id, (await loadFileText(f.id).catch(() => "")) ?? "");
  }
}

// Files shared in this chat. Short files are passed whole. For long ones, Opal gets the opening plus
// the passages that best match the question, and is told plainly how much she's seeing.
function chatFilesContext(files, room, query = "") {
  let text = "\n\nFiles the user has shared in this chat (oldest first). Their text is right here, so answer from it directly; never use a tool to open them:";
  const total = files.reduce((n, f) => n + fileText(f).length, 0);
  for (const file of files) {
    const full = fileText(file);
    const share = Math.max(400, Math.floor(room * (full.length / Math.max(1, total))));
    if (full.length <= share) {
      text += `\n\nFile "${file.name}" (complete):\n${full}`;
      continue;
    }
    const seen = Math.round((share / full.length) * 100) || "under 1";
    text += `\n\nFile "${file.name}" is long (about ${Math.round(full.length / 5.5).toLocaleString()} words), so you're only shown about ${seen}% of it: ` +
      `its opening and the passages that best match the question. If asked about the whole thing, say honestly that you can only see parts of it. ${READ_AGAIN(file.name)}\n` +
      excerpts(full, share, query, passageScores(file, query));
  }
  return text;
}

// The file's map (chapters and who's in each), then the passages that best match the query, in document order (mind.js).
// scores, when given, rank the passages by meaning as well as by their words.
function excerpts(full, room, query, scores = null) {
  return pickPassages(full, room, query, scores);
}

// The phone brain only has room for about 1,000 tokens, so trim what it's sent to fit.
function fitPhone(messages, budget = 3400) {
  const size = () => messages.reduce((n, m) => n + m.content.length, 0);
  while (messages.length > 2 && size() > budget) messages.splice(1, 1);
  for (const m of messages.slice(1)) {
    if (size() <= budget || m.content.length <= 700) continue;
    m.content = m === messages.at(-1) ? "…" + m.content.slice(-700) : m.content.slice(0, 700) + "…";
  }
  const over = size() - budget;
  if (over > 0) messages[0].content = messages[0].content.slice(0, Math.max(1200, messages[0].content.length - over));
}

// ---------- Long reading ----------
// Google's Gemini can read about a million tokens at once (several books), free with a key from Google AI Studio.
// The free tier only takes about 250,000 tokens a minute, though, and the bigger the request the longer Gemini reads
// before its first word, so send at most about 200,000 tokens of files (the best-matching parts of anything longer).
const LONG_ROOM = 800000;
// How much of the user's files NVIDIA's big brains are given (about 30,000 tokens), and the questions that need a
// whole book at once, which go to Gemini instead.
const BIG_ROOM = 120000;
// Questions that need careful reading of a whole file, which go to Gemini Pro rather than Flash.
const CLOSE_READING = /\b(analy[sz]\w*|critique|feedback|review|edit|improve|rewrite|continuity|plot holes?|consisten\w*|themes?|character arcs?|pacing|compare|why does|what does .* mean)\b/i;

// Shared files the user's message names: by file name (without its extension), or, with files in this chat,
// by calling them "the book", "my manuscript", "the file" and so on. Searches every chat, newest first.
const FILE_WORDS = /\b(?:the|my|this|that) (book|novel|manuscript|story|draft|file|document|doc|pdf|chapters?)\b/i;
function referencedFiles(text, here = false) {
  const lower = text.toLowerCase();
  const seen = new Map();
  const pool = here ? [current] : [current, ...chats.filter((c) => c !== current).sort((a, b) => (b.updated ?? 0) - (a.updated ?? 0))];
  for (const chat of pool) for (const f of chat?.files ?? []) {
    const base = f.name.replace(/\.\w+$/, "").replace(/[_-]+/g, " ").trim().toLowerCase();
    if (!seen.has(f.name) && base.length >= 4 && lower.includes(base)) seen.set(f.name, f);
  }
  if (here && !seen.size && FILE_WORDS.test(text)) for (const f of current?.files ?? []) seen.set(f.name, f);
  return [...seen.values()];
}
// A question, or a request to read, check or write. "I've changed the ending so she lives" isn't one;
// "what happens at the end?" and "check the timeline" are.
const FILE_ASKS = /\?|(?:^|[.!\n]\s*)(?:what|which|where|when|who|why|how|does|did|do|is|are|can|could|would|will|please)\b|\b(?:read|check|look (?:at|for|through|over)|find|search|tell me|show me|quote|list|summari[sz]e|review|analy[sz]e|critique|compare|explain|go through|write|draft|continue|carry on)\b/i;
const asksOfFiles = (text) => FILE_ASKS.test(text);
const WHOLE_BOOK = /\b(whole|entire|all of (it|the|my)|every (chapter|scene|character)|throughout|continuity|timeline|character bible|summar\w*|plot holes?|consisten\w*|from start to finish)\b/i;
function longReader() {
  const key = store.get("longKey", "").trim();
  return key ? { url: "https://generativelanguage.googleapis.com/v1beta/openai", key, long: true } : null;
}

// Gemini's models, best first: the newest plain "flash" models (quick, and generous on the free tier),
// then the "lite" ones. If one is busy, the next is tried.
let longModels = null;
async function longReaderModels(reader) {
  if (longModels) return longModels;
  const version = (id) => Number(id.match(/gemini-([\d.]+)/)?.[1] ?? 0);
  try {
    const res = await fetch(`${reader.url}/models`, { signal: quickLimit(), headers: { Authorization: `Bearer ${reader.key}` } });
    const ids = (await res.json()).data.map((m) => m.id.replace(/^models\//, ""));
    const pick = (re) => ids.filter((id) => re.test(id)).sort((a, b) => version(b) - version(a));
    longModels = [...pick(/^gemini-[\d.]+-flash$/), ...pick(/^gemini-[\d.]+-flash-lite$/), ...pick(/^gemini-[\d.]+-flash-preview[\w-]*$/)];
  } catch (err) {
    log(`Couldn't list the long-reading models: ${err.message}`);
  }
  if (!longModels?.length) longModels = ["gemini-3.8-flash", "gemini-flash-latest", "gemini-flash-lite-latest"];
  return longModels;
}

const HEAVY_WRITING = /\b(write|draft|continue|carry on|finish|make|do|start)\b[^.?!]{0,60}\b(chapter|scene|story|novel|book|prologue|epilogue|essay|script|report|dissertation)\b|\b(next|new|following) (chapter|scene)\b/i;
const WRITER_NOTE = "\n\nThis is a big writing job from the user's own files. Read them closely and match the author's voice, style, tense, point of view, characters and world exactly, and carry on from where the story or piece leaves off. Write the whole piece at full length (a chapter is usually 2,500 to 4,000 words), in one ```doc block whose first line is its title. Keep anything outside the block to a line or two.";

// Gemini's Pro models on the user's key, newest first.
async function proModels(reader) {
  try {
    const res = await fetch(`${reader.url}/models`, { signal: quickLimit(), headers: { Authorization: `Bearer ${reader.key}` } });
    const ids = (await res.json()).data.map((m) => m.id.replace(/^models\//, ""));
    const version = (id) => Number(id.match(/gemini-([\d.]+)/)?.[1] ?? 0);
    return [...ids.filter((id) => /^gemini-[\d.]+-pro$/.test(id)).sort((a, b) => version(b) - version(a)), "gemini-pro-latest"];
  } catch {
    return ["gemini-pro-latest"];
  }
}

// ---------- Planning and checking ----------

// The Groq brain that plans and checks: a different one from the brain answering where possible, for a fresh eye.
async function agentBrain() {
  const server = serverBrain();
  if (!server) return null;
  return { ...server, model: (await backupBrain(server)) ?? server.model };
}

async function makePlan(text, trailStep) {
  const brain = await agentBrain();
  if (!brain) return null;
  const row = trailStep("Planning");
  let out = "";
  try {
    await askServer({ ...brain, maxTokens: 300 }, [
      { role: "system", content: "You plan the work for a personal assistant that can search the web, read web pages, calculate, check the weather, look things up on Wikipedia, search the user's past chats, find nearby places, use the user's calendar and lists, and hand hard problems to a bigger brain. Given the user's request, reply with 2 to 5 short numbered steps (a few words each, naming the tool where one is needed), ending with the answer step. If the request needs only one step, reply with just: SIMPLE" },
      { role: "user", content: `${text}${/qwen/i.test(brain.model) ? " /no_think" : ""}` },
    ], (t) => (out += t));
  } catch (err) {
    log(`Planning skipped: ${err.message}`);
  }
  const steps = visible(out).split("\n").map((l) => l.match(/^\s*\d+[.)]\s*(.+)/)?.[1]?.replace(/\*\*/g, "").trim()).filter(Boolean).slice(0, 5);
  if (/^\s*SIMPLE/i.test(visible(out)) || steps.length < 2) { row.remove(); return null; }
  row.textContent = `Plan: ${steps.join(" → ")}`;
  row.classList.replace("live", "done");
  log(`Plan: ${steps.join(" | ")}`);
  return steps;
}

// Returns the problems a second brain finds in a draft answer, or "" if it's sound.
async function checkAnswer(question, notes, draft) {
  const brain = await agentBrain();
  if (!brain) return "";
  let out = "";
  try {
    await askServer({ ...brain, maxTokens: 400 }, [
      { role: "system", content: "You check a personal assistant's answer before the user sees it. Look only for real problems: facts that contradict the tool results, wrong numbers or sums, parts of the question left unanswered, or advice that's unsafe. Ignore style, tone and length. If the answer is sound, reply with just: OK. Otherwise reply with a short bullet list of the problems, nothing else." },
      { role: "user", content: `The question:\n${question}\n\n${notes.length ? `What the tools found:\n${notes.join("\n\n").slice(0, 6000)}\n\n` : ""}The answer:\n${draft.slice(0, 6000)}${/qwen/i.test(brain.model) ? " /no_think" : ""}` },
    ], (t) => (out += t));
  } catch (err) {
    log(`Answer check skipped: ${err.message}`);
    return "";
  }
  out = visible(out).trim();
  return !out || /^\W*OK\b/i.test(out) ? "" : out.slice(0, 1200);
}

// ---------- Deep research ----------
// Searches the web a few ways, reads the best pages in full, and has the biggest brain write a report with sources.
const SKIP_SITES = /google\.com\/(search|url)|news\.google|youtube\.com|youtu\.be|facebook\.com|instagram\.com|tiktok\.com|x\.com|twitter\.com|reddit\.com\/(?!r\/)/i;
async function research(question, trailStep) {
  const server = serverBrain();
  const searchRow = trailStep(`Searching the web for ${question.slice(0, 60)}`);
  let queries = [question];
  const brain = await agentBrain();
  if (brain) {
    let out = "";
    try {
      await askServer({ ...brain, maxTokens: 200 }, [
        { role: "system", content: "Write 2 web search queries that would find different, useful sources for the user's research question: one for the core facts, one for a different angle (reviews, criticism, latest news, or data). Reply with the 2 queries, one per line, nothing else." },
        { role: "user", content: `${question}${/qwen/i.test(brain.model) ? " /no_think" : ""}` },
      ], (t) => (out += t));
      queries.push(...visible(out).split("\n").map((l) => l.replace(/^[\s\d.)*-]+|["]/g, "").trim()).filter((l) => l.length > 5).slice(0, 2));
    } catch (err) {
      log(`Research queries skipped: ${err.message}`);
    }
  }
  const found = (await Promise.allSettled(queries.map((q) => runTool({ name: "search", arg: q }, server))))
    .filter((r) => r.status === "fulfilled" && !/tool failed/.test(r.value)).map((r) => r.value).join("\n\n");
  const urls = [...new Set((found.match(/https?:\/\/[^\s)\]>"'<]+/g) ?? []).map((u) => u.replace(/[.,;:]+$/, "")))].filter((u) => !SKIP_SITES.test(u)).slice(0, 8);
  searchRow.textContent = `Searched the web ${queries.length} ways`;
  searchRow.classList.replace("live", "done");
  const readRow = trailStep(`Reading ${urls.length} pages`);
  const pages = (await Promise.allSettled(urls.map((u) => read(u).then((text) => ({ url: u, text })))))
    .filter((r) => r.status === "fulfilled" && r.value.text.length > 400).map((r) => r.value);
  readRow.textContent = `Read ${pages.length} pages in full`;
  readRow.classList.replace("live", "done");
  if (!pages.length && !found) return null;
  const writeRow = trailStep("Writing the report");
  const ask = [
    { role: "system", content: `You are a careful research analyst writing for one person. Today is ${new Date().toLocaleDateString("en-GB", { dateStyle: "full" })}. Using only the sources given, write a report that answers their question: start with the short answer in two or three sentences, then sections with headings (## Heading), with the facts, numbers and dates that matter. Where sources disagree or are old, say so. Put the source number in brackets after each claim, like [2]. End with a line "Sources:" and then one line per source you used: [n] [site or title](url). Don't invent anything the sources don't say; if something important isn't known, say that.` },
    { role: "user", content: `My question: ${question}\n\nSearch summaries:\n${found.slice(0, 5000)}\n\n${pages.map((p, i) => `[${i + 1}] ${p.url}\n${p.text.slice(0, 5000)}`).join("\n\n")}` },
  ];
  let out = "";
  try {
    if (bigBrain()) await askBig(ask, (t) => (out += t), 6000, { only: 2 });
    else if (longReader()) await askServerOnce({ ...longReader(), model: (await longReaderModels(longReader()))[0] }, ask, (t) => (out += t), 8000);
    else if (server) await askServer(server, ask, (t) => (out += t));
  } catch (err) {
    log(`Research report failed: ${err.message}`);
  }
  writeRow.classList.replace("live", "done");
  log(`Research: ${queries.length} searches, ${pages.length} pages read`);
  return visible(out).trim() || null;
}

// Hard problems go to Google's biggest free brain (Gemini Pro), through the user's free Gemini key.
// If Pro is busy or not on the free tier, the best Flash model thinks it through instead.
async function deepThink(problem) {
  const reader = longReader();
  if (!reader && !bigBrain()) return "There's no bigger brain set up. Answer as best you can, and mention in one line that adding a free NVIDIA or Gemini key in Settings lets you hand hard problems to a bigger brain.";
  const recent = (current?.messages ?? []).filter((m) => !m.hidden).slice(-6)
    .map((m) => `${m.role === "user" ? "User" : "Opal"}: ${m.content.slice(0, 600)}`).join("\n\n");
  const ask = [
    { role: "system", content: "You are the expert brain behind a personal assistant. Work the problem through carefully and get it right. Give the answer first, then the key reasoning, steps or code. Be precise and complete, but don't pad." },
    { role: "user", content: `${recent ? `The conversation so far, for context:\n${recent}\n\n` : ""}The problem:\n${problem}` },
  ];
  // Up to three of the biggest brains solve it independently, at the same time. Mistakes rarely repeat across
  // different brains, so where they agree the answer is very likely right, and where they don't, it shows.
  const solvers = [];
  if (reader) solvers.push(async () => {
    for (const model of [...new Set([...(await proModels(reader)), ...(await longReaderModels(reader)).slice(0, 1)])]) {
      let out = "";
      try {
        await askServerOnce({ ...reader, model }, ask, (t) => (out += t), 8000);
        if (visible(out).trim()) return { model, text: visible(out).trim() };
      } catch (err) {
        log(`Deep thinking with ${model} failed: ${err.message}`);
      }
    }
    throw new Error("Gemini couldn't answer");
  });
  if (nvidiaBrain()) for (const model of nvidiaModels(true).slice(0, 2)) solvers.push(async () => {
    let out = "";
    await askNvidia(ask, (t) => (out += t), 8000, { models: [model] });
    return { model, text: visible(out).trim() };
  });
  else if (openRouter()) solvers.push(async () => {
    let out = "";
    const { model } = await askBig(ask, (t) => (out += t), 8000, { only: 2, thinker: true });
    return { model, text: visible(out).trim() };
  });
  const answers = (await Promise.allSettled(solvers.map((f) => f()))).filter((r) => r.status === "fulfilled" && r.value.text).map((r) => r.value);
  for (const r of answers) log(`Deep thinking by ${r.model}`);
  const voice = "Give the user this answer in your own voice: the result first, then only the reasoning they need. Keep any numbers, steps or code exactly as given.";
  if (!answers.length) return "The bigger brain couldn't be reached just now. Answer as best you can yourself, and say briefly that you couldn't double-check it.";
  if (answers.length === 1) return `${routerName(answers[0].model)} worked it through:\n${answers[0].text}\n\n${voice}`;
  // A judge compares the independent answers and settles on the right one.
  let verdict = "";
  const judge = [
    { role: "system", content: "Several expert brains solved the same problem independently. Compare their answers. If they agree, give that answer. If they differ, work out which is right (check the reasoning and arithmetic), and give the correct answer. Start with the final answer, then the key reasoning, then one line on whether the brains agreed. Be precise; don't pad." },
    { role: "user", content: `The problem:\n${problem}\n\n${answers.map((a, i) => `Answer ${i + 1}:\n${a.text.slice(0, 6000)}`).join("\n\n")}` },
  ];
  try {
    if (nvidiaBrain()) await askNvidia(judge, (t) => (verdict += t), 8000, { only: 2, thinker: true });
    else await askBig(judge, (t) => (verdict += t), 8000, { only: 2, thinker: true });
  } catch (err) {
    log(`Comparing the deep answers failed: ${err.message}`);
  }
  verdict = visible(verdict).trim();
  if (!verdict) return `${routerName(answers[0].model)} worked it through:\n${answers[0].text}\n\n${voice}`;
  return `${answers.length} big brains (${answers.map((a) => routerName(a.model)).join(", ")}) worked it through independently, and their answers were compared:\n${verdict}\n\n${voice}`;
}

// ---------- OpenRouter ----------
// OpenRouter lends out some of the biggest open models (Nemotron Ultra, DeepSeek, Kimi, Qwen) for free, with a key
// from openrouter.ai and no card. The free allowance is about 50 requests a day, so they're kept for hard problems,
// second opinions, and standing in when every Groq brain is out of allowance.
function openRouter() {
  const key = store.get("routerKey", "").trim();
  if (!key || store.get("routerSpent", 0) > Date.now()) return null;
  return { url: "https://openrouter.ai/api", key, router: true };
}

// The free models change every few weeks, so read the live list and rank it by size, biggest first.
// Model names usually give the size ("550b-a55b"); the big families that don't get a rough one.
const ROUTER_SIZES = [[/kimi-k\d/i, 1000], [/deepseek-(v\d|r\d|chat)/i, 671], [/qwen3[\d.]*-coder(?!-\d)/i, 480], [/glm-[45]/i, 355], [/minimax-m\d/i, 230], [/nemotron[\w.-]*super/i, 120]];
let routerModels = null;
async function routerModelList(router) {
  if (!routerModels) await readRouterModels(router);
  // Models that were stuck or retired lately wait their turn at the back.
  const skip = store.get("routerSkip", {});
  const resting = (id) => skip[id] > Date.now();
  return [...routerModels.filter((id) => !resting(id)), ...routerModels.filter(resting)];
}
async function readRouterModels(router) {
  const size = (m) => Math.max(0, ...[...m.id.matchAll(/(\d+(?:\.\d+)?)b(?![a-z])/gi)].map((x) => Number(x[1])),
    ...ROUTER_SIZES.filter(([re]) => re.test(m.id)).map(([, n]) => n));
  try {
    const res = await fetch(`${router.url}/v1/models`, { signal: quickLimit(), headers: { Authorization: `Bearer ${router.key}` } });
    routerModels = (await res.json()).data
      .filter((m) => m.id.endsWith(":free") && !/embed|rerank|voice|tts|whisper|guard/i.test(m.id)
        && (m.architecture?.output_modalities ?? ["text"]).includes("text"))
      .sort((a, b) => size(b) - size(a) || (b.context_length ?? 0) - (a.context_length ?? 0))
      .slice(0, 3).map((m) => m.id);
  } catch (err) {
    log(`Couldn't list OpenRouter's free models: ${err.message}`);
  }
  if (!routerModels?.length) routerModels = ["nvidia/nemotron-3-ultra-550b-a55b:free"];
  // OpenRouter's own picker, which finds whichever free model is up.
  routerModels = [...routerModels, "openrouter/free"];
}
function skipRouter(model, ms) {
  const now = Date.now();
  const skip = Object.fromEntries(Object.entries(store.get("routerSkip", {})).filter(([, until]) => until > now));
  store.set("routerSkip", { ...skip, [model]: now + ms });
}

// Asks OpenRouter's biggest free models in turn. The daily allowance covers every free model at once,
// so when it's spent, OpenRouter rests until it resets at midnight UTC.
// Passes a reply on only once it has words to show, so a brain that only thinks (<think>…) and stops
// leaves nothing behind, and the next brain can answer cleanly.
function heldUntilVisible(onText, onStart) {
  let got = "", sent = 0;
  return (t) => {
    got += t;
    if (!visible(got).trim()) return;
    if (!sent) onStart();
    onText(got.slice(sent));
    sent = got.length;
  };
}

async function askRouter(messages, onText, maxTokens, { only, models } = {}) {
  const router = openRouter();
  if (!router) throw new Error("there's no OpenRouter key, or its free allowance is spent for today");
  let failure = null;
  for (const model of (models ?? await routerModelList(router)).slice(0, only ?? 4)) {
    let started = false;
    try {
      const feed = heldUntilVisible(onText, () => (started = true));
      await askServerOnce({ ...router, model }, messages, feed, maxTokens);
      if (!started) throw new Error("it thought but gave no answer");
      return model;
    } catch (err) {
      if (started || err.name === "AbortError") throw err;
      failure = err;
      log(`OpenRouter ${model} failed: ${err.message}`);
      if (/per-day|per day/i.test(err.message)) {
        const midnight = new Date();
        midnight.setUTCHours(24, 0, 0, 0);
        store.set("routerSpent", midnight.getTime());
        break;
      }
      // A retired model: leave it out for a week and read the list again next time.
      if (/Server replied (404|410)/.test(err.message)) { skipRouter(model, 7 * 86400000); routerModels = null; }
      // Stuck in a queue: leave it out for an hour.
      if (/took too long|went quiet/.test(err.message)) skipRouter(model, 3600000);
    }
  }
  throw failure ?? new Error("no free OpenRouter model answered");
}
// An account that has ever bought $10 of credit gets 1,000 free requests a day instead of 50, which is enough for
// OpenRouter's biggest free model to answer every chat, with Groq behind it. Checked once a day.
function everydayRouter() {
  const router = openRouter();
  if (!router) return null;
  const tier = store.get("routerTier", null);
  if (!tier || tier.key !== router.key.slice(-6) || Date.now() - tier.at > 86400000) {
    fetch(`${router.url}/v1/key`, { headers: { Authorization: `Bearer ${router.key}` } }).then((r) => r.json())
      .then((j) => store.set("routerTier", { key: router.key.slice(-6), at: Date.now(), paid: j.data?.is_free_tier === false }))
      .catch((err) => log(`Couldn't check the OpenRouter allowance: ${err.message}`));
  }
  return tier?.paid && tier.key === router.key.slice(-6) ? router : null;
}
const routerName = (model) => model === "openrouter/free" ? "an OpenRouter free model" : shortModel(model).replace(/:free$|-instruct(-\d+)?$|-v\d+$/g, "");

// ---------- NVIDIA ----------
// NVIDIA's developer API (build.nvidia.com) lends out its biggest models free, with no card and no daily cap,
// only about 40 requests a minute. That's enough for the biggest one to answer every chat.
// If a model isn't on the user's account yet (NVIDIA wants some families registered first), the next is tried.
// Nemotron Ultra comes first for hard problems; the other two stand in for the everyday brain.
// (Mistral Large 3 was here until NVIDIA retired it in July 2026.)
const NVIDIA_MODELS = ["nvidia/nemotron-3-ultra-550b-a55b", "nvidia/nemotron-3-super-120b-a12b", "nvidia/llama-3.1-nemotron-ultra-253b-v1"];
function nvidiaBrain() {
  const key = store.get("nvidiaKey", "").trim();
  return key ? { url: "https://integrate.api.nvidia.com", key, router: true, nvidia: true } : null;
}
// NVIDIA retires models (Mistral Large 3 went in July 2026), so the everyday brain, a big one that answers straight
// away, is the first of these families that NVIDIA lists now, newest version first. The list is read once a day.
const NVIDIA_EVERYDAY = [/deepseek-v\d/, /kimi-k2/, /glm-5/, /mistral-large-[3-9]/, /qwen3[\w.-]*-(235|397|480)b/, /mistral-large/, /mistral-medium/];
let catalogAsked = 0;
function nvidiaEveryday() {
  const listed = store.get("nvidiaCatalog", null);
  if (!(listed?.at > Date.now() - 86400000) && Date.now() - catalogAsked > 600000) {
    catalogAsked = Date.now();
    const brain = nvidiaBrain();
    if (brain) brainFetch(brain, "/models", { method: "GET", headers: { Authorization: `Bearer ${brain.key}` } })
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error(`Server replied ${res.status}`))))
      .then((data) => store.set("nvidiaCatalog", { at: Date.now(), ids: (data.data ?? []).map((m) => m.id) }))
      .catch((err) => log(`NVIDIA's model list couldn't be read: ${err.message}`));
  }
  const skip = store.get("nvidiaSkip", {});
  const ids = (listed?.ids ?? []).filter((id) => !(skip[id] > Date.now()) && !/embed|guard|reward|safety|thinking|vl\b|vision|coder|base/i.test(id));
  for (const family of NVIDIA_EVERYDAY) {
    const found = ids.filter((id) => family.test(id)).sort().reverse();
    if (found.length) return found;
  }
  return [];
}
// Everyday chats start with the everyday brain. Nemotron Ultra thinks before it answers, which is slower but better
// on hard problems, so it goes first for those (the deep tool, Think deeply).
function nvidiaModels(thinker = store.get("deepThinking", false)) {
  const skip = store.get("nvidiaSkip", {});
  const everyday = nvidiaEveryday().slice(0, 1);
  // Ultra is slow to start and often queued, so everyday chats only reach it after the quicker ones.
  const order = [...new Set(thinker ? [NVIDIA_MODELS[0], ...everyday, ...NVIDIA_MODELS] : [...everyday, ...NVIDIA_MODELS.slice(1), NVIDIA_MODELS[0]])];
  const ok = order.filter((id) => !(skip[id] > Date.now()));
  return ok.length ? ok : order;
}
// Brains that can see a photo, in turn: NVIDIA's big ones, then Gemini Flash, then OpenRouter's free one.
const ROUTER_VISION = "nvidia/nemotron-3.5-super-vl:free";
async function askSeeing(messages, onText, maxTokens) {
  let started = false;
  const on = (t) => { started = true; onText(t); };
  let failure = null;
  const tries = [];
  if (nvidiaBrain()) tries.push(async () => ({ model: await askNvidia(messages, on, maxTokens, { vision: true }), via: "NVIDIA" }));
  const gemini = longReader();
  if (gemini) for (const model of (await longReaderModels(gemini)).slice(0, 2)) tries.push(async () => {
    const feed = heldUntilVisible(on, () => {});
    await askServerOnce({ ...gemini, model }, messages, feed, maxTokens);
    if (!started) throw new Error("it gave no answer");
    return { model, via: "Gemini" };
  });
  if (openRouter()) tries.push(async () => ({ model: await askRouter(messages, on, maxTokens, { only: 1, models: [ROUTER_VISION] }), via: "OpenRouter" }));
  for (const attempt of tries) {
    try {
      return await attempt();
    } catch (err) {
      if (started || err.name === "AbortError") throw err;
      failure = err;
      log(`Seeing the photo failed: ${err.message}`);
    }
  }
  throw failure ?? new Error("no brain that can see photos is set up");
}

// NVIDIA's big brains that can see photos, best first (Gemini and OpenRouter stand behind them).
const NVIDIA_VISION = ["meta/llama-4-maverick-17b-128e-instruct"];
// Each brain is told which one it is, so Opal doesn't guess from what the chat says about the routing.
const BRAIN_NAMES = {
  "nvidia/nemotron-3-ultra-550b-a55b": "NVIDIA Nemotron 3 Ultra (550B)",
  "nvidia/llama-3.1-nemotron-ultra-253b-v1": "NVIDIA Llama 3.1 Nemotron Ultra (253B)",
  "nvidia/nemotron-3-super-120b-a12b": "NVIDIA Nemotron 3 Super (120B)",
  "meta/llama-4-maverick-17b-128e-instruct": "Llama 4 Maverick",
};
function whoAmI(messages, model) {
  const line = `\n\n(The brain answering this message is ${BRAIN_NAMES[model] ?? model.split("/").pop()}. If asked which model you are, say that.)`;
  return messages[0]?.role === "system" && typeof messages[0].content === "string"
    ? [{ ...messages[0], content: messages[0].content + line }, ...messages.slice(1)]
    : messages;
}
async function askNvidia(messages, onText, maxTokens, { only, thinker, vision, models } = {}) {
  const brain = nvidiaBrain();
  let failure = null;
  for (const model of (models ?? (vision ? NVIDIA_VISION.filter((id) => !(store.get("nvidiaSkip", {})[id] > Date.now())) : nvidiaModels(thinker))).slice(0, only ?? 4)) {
    let started = false;
    try {
      const feed = heldUntilVisible(onText, () => (started = true));
      await askServerOnce({ ...brain, model }, whoAmI(messages, model), feed, maxTokens);
      // Big thinking brains can spend the whole reply on thinking and say nothing: try the next one.
      if (!started) throw new Error("it thought but gave no answer");
      return model;
    } catch (err) {
      if (started || err.name === "AbortError") throw err;
      failure = err;
      log(`NVIDIA ${model} failed: ${err.message}`);
      // Not on this account, or retired: leave it out for a day.
      if (/Server replied (403|404)/.test(err.message)) store.set("nvidiaSkip", { ...store.get("nvidiaSkip", {}), [model]: Date.now() + 86400000 });
      // Stuck in NVIDIA's queue: leave it out for an hour, and OpenRouter's free copy of it too, which is as slow.
      if (/took too long|went quiet/.test(err.message)) {
        store.set("nvidiaSkip", { ...store.get("nvidiaSkip", {}), [model]: Date.now() + 3600000 });
        skipRouter(`${model}:free`, 3600000);
      }
      // Retired for good: leave it out for a year.
      if (/Server replied 410/.test(err.message)) store.set("nvidiaSkip", { ...store.get("nvidiaSkip", {}), [model]: Date.now() + 365 * 86400000 });
      if (/Server replied 401/.test(err.message)) break;
    }
  }
  throw failure ?? new Error("no NVIDIA model answered");
}

// The biggest free brain that's set up: NVIDIA (no daily cap), then OpenRouter (50 a day, or 1,000 with credit).
const bigBrain = () => nvidiaBrain() ?? openRouter();
async function askBig(messages, onText, maxTokens, opts = {}) {
  let started = false;
  const on = (t) => { started = true; onText(t); };
  let failure = null;
  if (nvidiaBrain()) {
    try {
      return { model: await askNvidia(messages, on, maxTokens, opts), via: "NVIDIA" };
    } catch (err) {
      if (started || err.name === "AbortError") throw err;
      failure = err;
    }
  }
  if (openRouter() && !opts.vision) return { model: await askRouter(messages, on, maxTokens, opts), via: "OpenRouter" };
  throw failure ?? new Error("there's no bigger brain set up");
}

// NVIDIA doesn't take requests straight from web pages, so if Safari blocks one, its requests go through
// the user's own notification service (Settings › Notifications), which passes them on and keeps nothing.
async function brainFetch(server, path, init) {
  const direct = `${apiBase(server)}${path}`;
  // Straight to NVIDIA unless it has blocked Safari within the last day (a blocked request fails at once).
  if (!server.nvidia || !(store.get("nvidiaRelay", 0) > Date.now() - 86400000)) {
    try {
      return await fetch(direct, init);
    } catch (err) {
      if (!server.nvidia || err.name === "AbortError" || init.signal?.aborted) throw err;
      if (!pushOn()) throw new Error("NVIDIA doesn't take requests straight from Safari, so it needs Opal's notification service to pass them on. Turn notifications on in Settings › Notifications");
      log("NVIDIA blocked a direct request, so it goes through the notification service");
      store.set("nvidiaRelay", Date.now());
    }
  }
  const res = await fetch(`${pushUrl()}/brain`, { method: "POST", signal: init.signal,
    body: JSON.stringify({ token: store.get("pushToken", ""), key: server.key, url: direct, method: init.method, payload: init.body ? JSON.parse(init.body) : null }) });
  // A notification service set up before 1.57 doesn't know /brain and just says it's running.
  if (res.ok && /text\/plain/.test(res.headers.get("Content-Type") ?? "")) {
    throw new Error("Server replied 503: the notification service needs updating to pass NVIDIA's requests on. In Settings › Notifications, tap Copy the worker and paste it over the worker's code in Cloudflare");
  }
  return res;
}

// Looking up a server's list of brains happens before an answer, so a slow server can't hold the answer up for long.
const quickLimit = () => AbortSignal.timeout?.(10000);

// Pulls the readable message out of a server's error reply.
function plainError(message) {
  return (message.match(/"message":\s*"([^"]+)/)?.[1] ?? message).slice(0, 140);
}

// Most servers put their API under /v1. Google's OpenAI-style API has its own path.
function apiBase(server) {
  return /generativelanguage\.googleapis\.com/.test(server.url) ? server.url : `${server.url}/v1`;
}

async function findVisionModel(server) {
  try {
    const res = await fetch(`${server.url}/v1/models`, { signal: quickLimit(), headers: server.key ? { Authorization: `Bearer ${server.key}` } : {} });
    const ids = (await res.json()).data.map((m) => m.id);
    return ids.find((id) => id !== server.model && /vision|[-_/]vl|scout|maverick|llama-4|gemma-3|omni|pixtral|llava/i.test(id)) ?? null;
  } catch {
    return null;
  }
}

// ---------- Usage ----------
// Free servers have limits. Keep count, and read the limits the server reports, so they're never a surprise.
function recordUsage(res) {
  const today = new Date().toDateString();
  const usage = store.get("usage", {});
  if (usage.day !== today) Object.assign(usage, { day: today, messages: 0 });
  usage.messages++;
  const h = (name) => res.headers.get(name);
  if (h("x-ratelimit-limit-requests")) {
    usage.limitRequests = Number(h("x-ratelimit-limit-requests"));
    usage.leftRequests = Number(h("x-ratelimit-remaining-requests"));
    usage.limitTokens = Number(h("x-ratelimit-limit-tokens"));
    usage.leftTokens = Number(h("x-ratelimit-remaining-tokens"));
  }
  if (res.status === 429) usage.limitedAt = Date.now();
  store.set("usage", usage);
}

// A short note under a reply, only when the daily allowance is running low.
function usageNote() {
  const u = store.get("usage", {});
  if (!u.limitRequests || u.leftRequests > u.limitRequests * 0.1) return "";
  return ` · ${u.leftRequests} server messages left today`;
}

function renderUsage() {
  const u = store.get("usage", {});
  const today = u.day === new Date().toDateString();
  const sent = today ? u.messages : 0;
  let text = `${sent} message${sent === 1 ? "" : "s"} to the server brain today.`;
  let fraction = null;
  if (u.limitRequests) {
    fraction = u.leftRequests / u.limitRequests;
    text += ` The server allows ${u.limitRequests.toLocaleString()} a day, with ${u.leftRequests.toLocaleString()} left.`;
  }
  const rest = Object.entries(store.get("resting", {})).filter(([, until]) => until > Date.now());
  if (rest.length) text += ` Resting until their allowance returns: ${rest.map(([m, until]) =>
    `${m} (${new Date(until).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })})`).join(", ")}. Other brains on the server answer meanwhile.`;
  $("usage-text").textContent = text;
  $("usage-meter").hidden = fraction === null;
  if (fraction !== null) $("usage-meter").value = fraction;
}

// ---------- Server brain ----------
// Any OpenAI-compatible chat server (llama.cpp, Ollama, Groq and others) can be Opal's brain.
const OPAL_CLOUD = "https://opal-brain.conahhawtin.workers.dev";

function serverBrain() {
  // Opal Cloud (Settings › Bigger brains) stands in for the server brain while it's on.
  if (store.get("opalCloud", false) && store.get("hfKey", "").trim()) return { url: OPAL_CLOUD, key: store.get("hfKey", "").trim(), model: "Opal-Cloud" };
  const url = store.get("serverUrl", "").trim().replace(/\/+$/, "");
  if (!url || !store.get("useServer", false)) return null;
  // Opal Cloud takes the same Hugging Face key as Settings › Bigger brains.
  const key = store.get("serverKey", "").trim() || (/\/\/opal-brain\.|\.hf\.space$/.test(url) ? store.get("hfKey", "").trim() : "");
  return { url, key, model: store.get("serverModel", "").trim() || "opal" };
}

let controller = null;
// Free tiers cap how long a reply can be, so ask for a modest length and shrink it if refused.
let serverMaxTokens = 800;

// Free servers like Groq give each of their brains its own daily allowance. When the chosen brain
// runs out, it rests until its allowance comes back and the next best brain on the server answers.
// Behind-the-scenes jobs (summaries, spotting promises) use a small brain with its own daily allowance,
// so they don't eat into the main brain's.
// Groq retires models over time, so pick the first small one the account actually lists.
const HELPER_BRAINS = ["llama-3.1-8b-instant", "openai/gpt-oss-20b", "meta-llama/llama-4-scout-17b-16e-instruct", "qwen/qwen3-32b"];
async function helperBrain(server) {
  if (!/groq\.com/.test(server.url)) return server.model;
  try {
    serverModels ??= await fetch(`${server.url}/v1/models`, { signal: quickLimit(), headers: server.key ? { Authorization: `Bearer ${server.key}` } : {} })
      .then((r) => r.json()).then((j) => j.data.map((m) => m.id));
  } catch {}
  return HELPER_BRAINS.find((id) => serverModels?.includes(id) && id !== server.model && !resting(id)) ?? server.model;
}
const BACKUP_BRAINS = ["openai/gpt-oss-120b", "minimaxai/minimax-m2.7", "qwen/qwen3.8-27b", "meta-models/muse-spark-open",
  "llama-3.3-70b-versatile", "moonshotai/kimi-k2", "meta-llama/llama-4-maverick", "qwen/qwen3-32b", "meta-llama/llama-4-scout", "openai/gpt-oss-20b", "llama-3.1-8b-instant"];
let serverModels = null;

// The brain on this server whose rest ends first: {model, at}.
function soonestBack(onServer) {
  const rest = store.get("resting", {});
  const [model, at] = Object.entries(rest).filter(([id, t]) => t > Date.now() && onServer(id)).sort((a, b) => a[1] - b[1])[0] ?? [];
  return model ? { model, at } : null;
}
// Safari says "Load failed" and Chrome "Failed to fetch" when the connection drops mid-request.
const NETWORK_DROP = /Load failed|Failed to fetch|NetworkError|network connection was lost|went quiet mid-answer/i;

function resting(model) {
  const rest = store.get("resting", {});
  return rest[model] > Date.now();
}

// "Please try again in 1h2m3.5s" → milliseconds. Unknown waits count as a minute.
function restFor(model, message) {
  const m = message.match(/try again in ((?:[\d.]+h)?(?:[\d.]+m(?!s))?(?:[\d.]+s)?(?:[\d.]+ms)?)/);
  let ms = /per day/i.test(message) ? 3600000 : 60000;
  if (m && m[1]) {
    const part = (unit) => Number(m[1].match(new RegExp(`([\\d.]+)${unit}`))?.[1] ?? 0);
    ms = part("h") * 3600000 + part("m(?!s)") * 60000 + part("(?<!m)s") * 1000 + part("ms") || ms;
  }
  const rest = store.get("resting", {});
  for (const k in rest) if (rest[k] < Date.now()) delete rest[k];
  rest[model] = Date.now() + ms;
  store.set("resting", rest);
  log(`${model} is resting for ${Math.round(ms / 60000)} minutes`);
}

async function backupBrain(server) {
  if (server.long || server.router) return null;
  try {
    serverModels ??= await fetch(`${server.url}/v1/models`, { signal: quickLimit(), headers: server.key ? { Authorization: `Bearer ${server.key}` } : {} })
      .then((r) => r.json()).then((j) => j.data.map((m) => m.id));
  } catch {
    serverModels = [];
  }
  return BACKUP_BRAINS.filter((id) => id !== server.model && serverModels.includes(id) && !resting(id))[0] ?? null;
}

async function askServer(server, messages, onText) {
  const chosen = server.model;
  for (let hop = 0; ; hop++) {
    if (resting(server.model)) {
      const next = await backupBrain(server);
      if (!next) {
        // Per-minute limits come back within seconds, so wait for the first brain back rather than give up.
        const back = server.long || server.router ? null : soonestBack((id) => id === chosen || serverModels?.includes(id));
        if (back && back.at - Date.now() <= 25000 && hop < 4) {
          log(`Every brain is resting, waiting ${Math.ceil((back.at - Date.now()) / 1000)}s for ${back.model}`);
          await sleep(back.at - Date.now() + 500);
          server.model = back.model;
          continue;
        }
        throw new Error(`Server replied 429: every brain on the server has used its free allowance for now${back ? `. The first is back ${dayGroup(back.at) === "Today" ? "at " : ""}${timeLabel(back.at)}` : ""}`);
      }
      log(`${server.model} is resting, ${next} is answering`);
      server.model = next;
    }
    // Only Qwen brains understand the "/no_think" switch.
    if (!/qwen/i.test(server.model)) for (const m of messages) if (typeof m.content === "string") m.content = m.content.replace(/ \/no_think$/, "");
    try {
      await askServerSized(server, messages, onText);
      if (server.model !== chosen) server.switched = chosen;
      return;
    } catch (err) {
      if (!/Server replied 429/.test(err.message) || /Request too large/.test(err.message) || hop >= 4) throw err;
      restFor(server.model, err.message);
    }
  }
}

async function askServerSized(server, messages, onText) {
  try {
    // The long-reading brain thinks before it answers, and that counts towards the reply length, so give it more room.
    return await askServerOnce(server, messages, onText, server.writer ? 32000 : server.long ? 8000 : replyRoom(server));
  } catch (err) {
    // Only shrink the reply for a limit on reply length, not on the whole request.
    const limit = err.message.match(/Request too large(?=[\s\S]*(?:OTPM|output))[\s\S]*?Limit (\d+)/);
    if (!limit) throw err;
    serverMaxTokens = Math.floor(Number(limit[1]) * 0.8);
    log(`Server reply limit is ${limit[1]} tokens, retrying with ${serverMaxTokens}`);
    return await askServerOnce(server, messages, onText, replyRoom(server));
  }
}

// Small jobs (a one-line summary, a list of names) ask for a short reply, since the free allowance counts the room
// asked for. Brains that think before answering spend that room on thinking too, so they always get the full amount.
function replyRoom(server) {
  if (!server.maxTokens || /gpt-oss|qwen|r1\b|reason|think/i.test(server.model)) return serverMaxTokens;
  return Math.min(serverMaxTokens, server.maxTokens);
}

async function askServerOnce(server, messages, onText, maxTokens) {
  controller = new AbortController();
  // Give up on the server if it hasn't started replying within 20 seconds.
  // Reading a whole book takes longer before the first word, so the long-reading brain gets three minutes.
  const timeout = new AbortController();
  // NVIDIA has other big brains to hand over to, so one stuck in a queue gets 35 seconds. OpenRouter's get 45, as
  // its picker stands behind them.
  const timer = setTimeout(() => timeout.abort(new Error("Server took too long to respond")), server.long ? 180000 : server.nvidia ? 35000 : server.router ? 45000 : 20000);
  const res = await brainFetch(server, "/chat/completions", {
    method: "POST",
    signal: AbortSignal.any([controller.signal, timeout.signal]),
    headers: { "Content-Type": "application/json", ...(server.key ? { Authorization: `Bearer ${server.key}` } : {}) },
    body: JSON.stringify({ model: server.model, messages, stream: true, temperature: 0.7, max_tokens: maxTokens,
      // Gemini thinks before it answers, and a long think means a long silence. Safari gives up on a request that
      // stays silent for about a minute ("Load failed"), so keep the long-reading brain's thinking short.
      ...(server.long && /gemini-(2\.5|[3-9])/.test(server.model) && { reasoning_effort: "low" }) }),
  }).catch((err) => {
    // Safari reports our own time limit as a plain "Fetch is aborted", which reads as the user stopping it.
    if (timeout.signal.aborted && !controller.signal.aborted) throw new Error("Server took too long to respond");
    throw err;
  }).finally(() => clearTimeout(timer));
  recordUsage(res);
  if (!res.ok) throw new Error(`Server replied ${res.status}: ${(await res.text()).slice(0, 600)}`);
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  // A connection can go silent mid-answer without ever closing, which would leave Opal "thinking" for good.
  // If nothing arrives for a while, give up on it, and the answer is tried again like a dropped connection.
  const quiet = server.long ? 150000 : 60000;
  for (;;) {
    let stall;
    const { value, done } = await Promise.race([reader.read(), new Promise((_, fail) => {
      stall = setTimeout(() => fail(new Error("The brain went quiet mid-answer")), quiet);
    })]).catch((err) => {
      reader.cancel().catch(() => {});
      throw err;
    }).finally(() => clearTimeout(stall));
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop();
    for (const line of lines) {
      const data = line.replace(/^data: ?/, "").trim();
      if (!data || data === "[DONE]" || !line.startsWith("data:")) continue;
      try { onText(JSON.parse(data).choices[0]?.delta?.content ?? ""); } catch {}
    }
  }
}

// Qwen3 reasons inside <think>…</think> before answering. Hide that from the chat.
function visible(raw) {
  const open = raw.indexOf("<think>");
  if (open === -1) return raw;
  const close = raw.indexOf("</think>");
  if (close === -1) return raw.slice(0, open);
  return (raw.slice(0, open) + raw.slice(close + 8)).trim();
}

// Small, safe markdown: code blocks, inline code, bold, italics and links.
const BRAIN_NOTES = /^(?:\*[^*\n]+(?:answered|allowance|instead|picked it back up|finished it|tried again)\.\*\n*)+/;
function render(text) {
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const parts = text.split(/```/);
  let ticks = 0;
  return parts.map((part, i) => {
    // Drop the blank lines next to a block, which the block's own spacing replaces.
    if (i % 2 === 0) part = part.replace(i > 0 ? /^\n+/ : /^$/, "").replace(i < parts.length - 1 ? /\n+$/ : /^$/, "");
    if (i % 2) {
      // Code and documents get a bar to open them full screen (the canvas) or copy them.
      const k = (i - 1) / 2;
      const { lang, body } = parseBlock(part);
      if (isArtifact(lang)) {
        return `<div class="artifact" data-block="${k}"><div class="code-bar"><span class="art-title">${esc(artifactTitle(lang, body))}</span><button class="copy">Copy</button><button class="open">Open</button></div><div class="art-frame"><span>Building…</span></div></div>`;
      }
      if (lang === "doc") {
        return `<div class="doc-card" data-block="${k}"><div class="doc-icon"></div><div><strong>${esc(docTitle(body))}</strong><small>Document · tap to open</small></div></div>`;
      }
      return `<div class="code" data-block="${k}"><div class="code-bar"><span>${esc(lang || "code")}</span><button class="copy">Copy</button><button class="open">Open</button></div><pre><code>${esc(body)}</code></pre></div>`;
    }
    // Notes about which brain answered sit in a small muted line above the reply, not as a paragraph.
    let lead = "";
    if (i === 0) part = part.replace(BRAIN_NOTES, (m) => {
      lead = m.trim().split(/\n+/).map((n) => `<span class="brain-note">${esc(n.slice(1, -1).replace(/\b[\w.-]+\//g, ""))}</span>`).join("");
      return "";
    });
    return lead + esc(part)
      // Answers with a shape show in that shape: tables as tables, to-do lists as boxes to tick.
      .replace(/^\|.*\|[ \t]*\n\|[ \t:|-]+\|[ \t]*(?:\n\|.*\|[ \t]*)*\n?/gm, (block) => {
        const rows = block.trim().split("\n").filter((r, n) => n !== 1).map((r) => r.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
        const [head, ...body] = rows;
        return `<div class="answer-table"><table><thead><tr>${head.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>${body.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
      })
      .replace(/^[ \t]*[-*] \[([ xX])\] +(.+)$\n?/gm, (m, mark, item) => `<label class="tick"><input type="checkbox" data-tick="${ticks++}"${mark === " " ? "" : " checked"}><span>${item}</span></label>`)
      .replace(/^#{1,4} +(.+)$/gm, "<strong class=\"h\">$1</strong>")
      .replace(/^(\s*)[-*] +/gm, "$1<span class=\"dot\">•</span>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|\s)\*([^*\n]+)\*/g, "$1<em>$2</em>")
      .replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s<>()]+[^\s<>().,;:!?'"])/g, (m, label, url, bare) => {
        const href = url || bare;
        const text = label || href.replace(/^https?:\/\/(www\.)?/, "").replace(/\/.*$/, "");
        return `<a href="${href.replace(/"/g, "&quot;")}" target="_blank" rel="noopener">${text}</a>`;
      });
  }).join("");
}

// ---------- Conversation summary ----------
// The phone sees the last 6 messages. Whatever is older gets folded into a short running summary,
// done quietly on the server after an answer.
const PHONE_WINDOW = 6;
// Where the messages sent with a question start. The summary covers everything before chat.summarised,
// so the server is sent only what came after it (6 to 9 messages), rather than repeating what the summary says.
// Until a chat has a summary, the server gets up to 16.
function historyStart(chat, server) {
  const n = chat.messages.length;
  if (!server) return Math.max(0, n - PHONE_WINDOW);
  if (!chat.summary) return Math.max(0, n - 16);
  return Math.max(0, Math.min(chat.summarised ?? 0, n - PHONE_WINDOW), n - 10);
}
// Older answers are sent shorter: long code, documents and apps in them become a one-line mention, except in the
// latest answer that has one (so Opal can still change it), and very long messages are cut. The last four stay whole.
function trimHistory(history) {
  const lastBlock = history.findLastIndex((m) => typeof m.content === "string" && m.content.includes("```"));
  return history.map((m, i) => {
    if (typeof m.content !== "string" || i >= history.length - 4) return m;
    let content = i === lastBlock ? m.content : m.content.replace(/```([\w-]*)[^\n]*\n([^\n]*)[\s\S]*?(?:```|$)/g, (block, kind, first) =>
      block.length > 800 ? `[an earlier ${kind || "code"} block${first.trim() ? ` ("${first.trim().slice(0, 60)}")` : ""}, ${block.split("\n").length} lines, not repeated here]` : block);
    if (content.length > 3000) content = content.slice(0, 3000) + " […]";
    return content === m.content ? m : { ...m, content };
  });
}
async function summarise(chat) {
  const server = serverBrain();
  const older = chat.messages.length - PHONE_WINDOW;
  if (!server || older < 2 || older - (chat.summarised ?? 0) < 4) return;
  const fresh = chat.messages.slice(chat.summarised ?? 0, older)
    .map((m) => `${m.role === "user" ? "User" : "Opal"}: ${m.content.slice(0, 1500)}`).join("\n\n");
  let out = "";
  try {
    const helper = await helperBrain(server);
    const ask = (model) => askServer({ ...server, model, maxTokens: 400 }, [
      { role: "system", content: "You keep a running summary of a chat between a user and their assistant, Opal. Keep every fact, decision, name, number and open question. Write at most 150 words of plain notes. Reply with only the summary." },
      { role: "user", content: `Summary so far:\n${chat.summary || "(none)"}\n\nNew messages to fold in:\n${fresh}${/qwen/i.test(server.model) ? " /no_think" : ""}` },
    ], (t) => (out += t));
    try {
      await ask(helper);
    } catch (err) {
      // Some Groq accounts don't have the small brain; use the main one from now on.
      if (helper === server.model || !/Server replied 404/.test(err.message)) throw err;
      out = "";
      await ask(server.model);
    }
    out = visible(out).trim();
    if (!out) return;
    chat.summary = out;
    chat.summarised = older;
    store.set("chats", chats);
    log(`Summarised ${older} earlier messages`);
  } catch (err) {
    log(`Summary skipped: ${err.message}`);
  }
}

// ---------- Calendar ----------
function eventWhen(ev) {
  const d = new Date(ev.start);
  return d.toLocaleString([], { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}

function showEvents(bubble, events) {
  for (const ev of events) {
    const card = document.createElement("div");
    card.className = "event-card";
    card.innerHTML = `<div class="cal"><small></small><strong></strong></div><div class="what"><strong></strong><small></small></div><button>Add</button>`;
    const d = new Date(ev.start);
    card.querySelector(".cal small").textContent = d.toLocaleDateString([], { month: "short" });
    card.querySelector(".cal strong").textContent = d.getDate();
    card.querySelector(".what strong").textContent = ev.title;
    const length = ev.reminder ? "Reminder" : ev.minutes >= 60 ? `${+(ev.minutes / 60).toFixed(1)} h` : `${ev.minutes} min`;
    if (ev.reminder) card.querySelector("button").textContent = pushOn() ? "Also add to Reminders" : "Remind me";
    card.querySelector(".what small").textContent = [eventWhen(ev), length, ev.place].filter(Boolean).join(" · ");
    // iOS opens a calendar file with an "Add to Calendar" sheet.
    card.querySelector("button").onclick = () => {
      if (ev.reminder) return alertOnPhone(ev.title, ev.start);
      const a = document.createElement("a");
      a.href = "data:text/calendar;charset=utf-8," + encodeURIComponent(eventFile(ev));
      a.download = `${ev.title}.ics`;
      a.click();
    };
    bubble.querySelector(".brain").before(card);
  }
}

// Pictures Opal drew. Tap one to save or share it.
function showImages(bubble, images) {
  for (const im of images) {
    const fig = document.createElement("figure");
    fig.className = `made-image loading${im.chart ? " chart" : ""}`;
    fig.innerHTML = `<img alt=""><figcaption>Drawing…</figcaption>`;
    const img = fig.querySelector("img");
    img.alt = im.prompt;
    img.onload = () => fig.classList.remove("loading");
    img.onerror = () => { fig.classList.remove("loading"); fig.classList.add("failed"); fig.querySelector("figcaption").textContent = "Couldn't draw that right now. Ask me to try again."; };
    img.src = im.url;
    img.onclick = async () => {
      try {
        const blob = await (await fetch(im.url)).blob();
        const file = new File([blob], "opal-image.jpg", { type: blob.type || "image/jpeg" });
        if (navigator.canShare?.({ files: [file] })) return await navigator.share({ files: [file] });
      } catch {}
      open(im.url, "_blank");
    };
    bubble.querySelector(".brain").before(fig);
  }
}

// ---------- Projects: chats, files and instructions grouped by topic ----------
function saveProjects() {
  store.set("projects", projects);
}

function projectContext(project, room) {
  let text = `\n\nThis chat belongs to the user's project "${project.name}".`;
  if (project.instructions.trim()) text += `\nInstructions for this project:\n${project.instructions.trim()}`;
  if (project.coach) {
    text += "\nYou are coaching the user here. After a session, or when they report progress, add a separate final line [[progress: a short note with the numbers that matter]]. Use the log to adjust the plan and point out improvement.";
    const log = (project.progress ?? []).slice(-30);
    text += log.length ? `\nProgress log, oldest first:\n${log.map((e) => `- ${new Date(e.at).toLocaleDateString("en-GB", { day: "numeric", month: "short" })}: ${e.note}`).join("\n")}` : "\nNo progress logged yet: start by asking about their goal and level.";
  }
  for (const file of project.files) {
    if (room <= 0) break;
    const part = file.text.slice(0, room);
    room -= part.length;
    text += `\n\nProject file "${file.name}":\n${part}${part.length < file.text.length ? "\n[rest of file left out]" : ""}`;
  }
  return text;
}

// Coach modes are projects with a plan, a style and a progress log Opal keeps up to date.
const COACHES = {
  fitness: () => "Be the user's personal fitness coach. Learn their goal, current level, time, equipment and any injuries before planning. Give clear sessions (exercises, sets, reps, rest or pace), progress gradually, and check in on sleep and recovery. Keep to general fitness advice and suggest a professional for pain or medical questions.",
  study: () => "Be the user's study coach. Learn what they're studying, their deadlines and weak spots. Plan short focused sessions, quiz them with active recall one question at a time, explain mistakes simply, and bring back weak topics later (spaced repetition).",
  language: (what) => `Be the user's ${what} tutor. Find their level first. Chat with them in ${what} at that level, correct mistakes gently with a one-line explanation, teach a few useful new words each session and bring back earlier ones. Mix in English when they're stuck.`,
};

function renderProjects() {
  const bar = $("projects");
  bar.replaceChildren();
  const chip = (label, id, extra = "") => {
    const b = document.createElement("button");
    b.className = `chip ${extra}${activeProject === id ? " on" : ""}`;
    b.textContent = label;
    bar.append(b);
    return b;
  };
  chip("All chats", null).onclick = () => { activeProject = null; renderList(); };
  for (const p of projects) {
    chip(p.name, p.id).onclick = () => {
      // Tap a project to show its chats; tap it again to edit it.
      if (activeProject === p.id) openProject(p);
      else { activeProject = p.id; renderList(); }
    };
  }
  chip("+ Coach", undefined, "add").onclick = () => {
    const what = prompt("What should Opal coach you in? Type fitness, study, or a language (for example Spanish).")?.trim();
    if (!what) return;
    const kind = /fit|gym|run|train|workout|exercise/i.test(what) ? "fitness" : /study|exam|revis|learn|school|uni/i.test(what) ? "study" : "language";
    const name = kind === "fitness" ? "Fitness coach" : kind === "study" ? "Study coach" : `${what.charAt(0).toUpperCase() + what.slice(1)} tutor`;
    const p = { id: crypto.randomUUID(), name, instructions: COACHES[kind](what), files: [], coach: kind, progress: [] };
    projects.push(p);
    saveProjects();
    activeProject = p.id;
    renderList();
    newChat();
    send(`Let's start. Introduce yourself as my ${name.toLowerCase()} in two sentences, then ask what you need to know first.`, { hidden: true });
  };
  chip("+ Project", undefined, "add").onclick = () => {
    const name = prompt("Name your project, e.g. House move or Uni");
    if (!name?.trim()) return;
    const p = { id: crypto.randomUUID(), name: name.trim(), instructions: "", files: [] };
    projects.push(p);
    saveProjects();
    activeProject = p.id;
    openProject(p);
  };
  const p = projects.find((x) => x.id === activeProject);
  $("project-hint").hidden = !p;
}

let editing = null;

function openProject(p) {
  editing = p;
  $("project-name").value = p.name;
  $("project-instructions").value = p.instructions;
  renderProjectFiles();
  show("project");
}

function renderProjectFiles() {
  const ul = $("project-files");
  ul.replaceChildren();
  editing.files.forEach((f, i) => {
    const li = document.createElement("li");
    li.innerHTML = `<span></span><small></small><button aria-label="Remove file">✕</button>`;
    li.querySelector("span").textContent = f.name;
    li.querySelector("small").textContent = `${Math.ceil(f.text.length / 1000)}k characters`;
    li.querySelector("button").onclick = () => { editing.files.splice(i, 1); saveProjects(); renderProjectFiles(); };
    ul.append(li);
  });
}

async function addProjectFiles(files) {
  for (const file of files) {
    try {
      const { name, text } = await readFile(file);
      editing.files.push({ name, text });
    } catch (err) {
      alert(`Couldn't add ${file.name}: ${err.message}`);
    }
  }
  saveProjects();
  renderProjectFiles();
}

function closeProject() {
  editing.name = $("project-name").value.trim() || editing.name;
  editing.instructions = $("project-instructions").value;
  saveProjects();
  editing = null;
  openList();
}

function deleteProject() {
  if (!confirm(`Delete the project "${editing.name}"? Its chats move to All chats.`)) return;
  for (const c of chats) if (c.project === editing.id) delete c.project;
  store.set("chats", chats);
  projects = projects.filter((p) => p !== editing);
  saveProjects();
  activeProject = null;
  editing = null;
  openList();
}

// ---------- Canvas: documents and code, full screen ----------
function parseBlock(part) {
  const m = part.match(/^([\w+-]*)\n?/);
  return { lang: m[1].toLowerCase(), body: part.slice(m[0].length).replace(/\n$/, "") };
}

function docTitle(body) {
  return (body.split("\n").find((l) => l.trim()) || "Document").replace(/^#+\s*/, "").slice(0, 60);
}

function getBlock(msg, k) {
  return parseBlock(msg.content.split("```")[2 * k + 1] ?? "");
}

function setBlock(msg, k, body) {
  const parts = msg.content.split("```");
  const { lang } = parseBlock(parts[2 * k + 1]);
  parts[2 * k + 1] = `${lang}\n${body}\n`;
  msg.content = parts.join("```");
  store.set("chats", chats);
}

function attachBlocks(div, msg) {
  div.querySelectorAll("[data-block]").forEach((el) => {
    const k = Number(el.dataset.block);
    const open = () => openCanvas(msg, k);
    if (el.classList.contains("doc-card")) el.onclick = open;
    if (el.classList.contains("artifact")) {
      const { lang, body } = getBlock(msg, k);
      // Only mount it once the block is complete, so a half-written page never runs.
      if (msg.content.split("```").length % 2 === 1) el.querySelector(".art-frame").replaceChildren(artifactFrame(lang, body, artifactKey(msg, k)));
    }
    el.querySelector(".open")?.addEventListener("click", open);
    el.querySelector(".copy")?.addEventListener("click", (e) => {
      navigator.clipboard?.writeText(getBlock(msg, k).body);
      e.target.textContent = "Copied";
      setTimeout(() => (e.target.textContent = "Copy"), 1500);
    });
  });
}

let canvas = null; // { msg, k, history }

function openCanvas(msg, k) {
  const { lang, body } = getBlock(msg, k);
  canvas = { msg, k, history: [] };
  $("canvas-title").textContent = lang === "doc" ? docTitle(body) : isArtifact(lang) ? artifactTitle(lang, body) : `${lang || "Code"}`;
  $("canvas-text").value = body;
  // Artifacts open running, with a button to see and edit their code.
  canvas.artifact = isArtifact(lang) ? lang : null;
  showPreview(Boolean(canvas.artifact));
  $("canvas-mode").hidden = !canvas.artifact;
  $("canvas-text").classList.toggle("mono", lang !== "doc");
  $("canvas-undo").disabled = true;
  show("canvas");
}

function closeCanvas() {
  canvas = null;
  openChat(current);
}

// Ask the brain for a one-off answer outside the chat, on the server if there is one.
async function quickAsk(messages, onText, big = null) {
  if (big) {
    for (const model of big.models) {
      try {
        return await askServer({ ...big, model }, messages, onText);
      } catch (err) {
        log(`Builder ${model} failed: ${err.message}`);
        if (!/Server replied (429|5\d\d)/.test(err.message)) break;
      }
    }
  }
  const server = serverBrain();
  if (server) {
    try {
      return await askServer(server, messages, onText);
    } catch (err) {
      if (/Server replied 4(?!29)/.test(err.message)) throw err;
    }
  }
  if (!engine) await startEngine(store.get("readyModel", null) || "Qwen3-1.7B-q4f16_1-MLC", () => {});
  const stream = await engine.chat.completions.create({ messages, stream: true, temperature: 0.5, max_tokens: 512 });
  for await (const chunk of stream) onText(chunk.choices[0]?.delta?.content ?? "");
}

// ---------- Artifacts: apps, games and pages Opal builds, running live in the chat ----------
// They run in a sandboxed frame with no access to IMPERIAL's storage, chats or keys.
const isArtifact = (lang) => ["artifact", "html", "svg"].includes(lang);

function artifactTitle(lang, body) {
  if (lang !== "artifact") return lang === "svg" ? "Picture" : "Web page";
  return docTitle(body);
}

// An artifact block's first line is its title; the rest is the page.
function artifactPage(lang, body) {
  if (lang === "svg") return `<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1"><body style="margin:0;display:grid;place-items:center;min-height:100vh;background:#fff">${body}</body>`;
  const page = lang === "artifact" ? body.replace(/^[^\n<]*\n/, "") : body;
  return /<html|<!doctype/i.test(page) ? page : `<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">${page}`;
}

// The sandbox has no storage of its own, so pages that save things (trackers, scores, notes) would break.
// This gives each artifact its own small storage, kept by IMPERIAL and handed back next time it opens.
function storageShim(key) {
  const saved = JSON.stringify(store.get("artifactData", {})[key] ?? {}).replace(/</g, "\\u003c");
  return `<script>(() => {
  const d = ${saved}, k = ${JSON.stringify(key)};
  const save = () => parent.postMessage({ artifactSave: k, data: d }, "*");
  const api = { getItem: (n) => (n in d ? d[n] : null), setItem: (n, v) => { d[n] = String(v); save(); },
    removeItem: (n) => { delete d[n]; save(); }, clear: () => { for (const n in d) delete d[n]; save(); },
    key: (i) => Object.keys(d)[i] ?? null, get length() { return Object.keys(d).length; } };
  const s = new Proxy(api, { get: (t, n) => (n in t ? t[n] : d[n] ?? undefined),
    set: (t, n, v) => { d[n] = String(v); save(); return true; }, deleteProperty: (t, n) => { delete d[n]; save(); return true; } });
  for (const name of ["localStorage", "sessionStorage"]) try { Object.defineProperty(window, name, { value: s, configurable: true }); } catch {}
})();</script>`;
}

addEventListener("message", (e) => {
  const { artifactSave, data } = e.data ?? {};
  if (typeof artifactSave !== "string" || !data || JSON.stringify(data).length > 200000) return;
  const all = store.get("artifactData", {});
  all[artifactSave] = data;
  store.set("artifactData", all);
});

function artifactFrame(lang, body, key) {
  const frame = document.createElement("iframe");
  frame.setAttribute("sandbox", "allow-scripts allow-forms allow-modals allow-popups");
  frame.setAttribute("title", artifactTitle(lang, body));
  frame.srcdoc = artifactPage(lang, body).replace(/^(\s*<!doctype[^>]*>)?/i, (m) => m + storageShim(key));
  return frame;
}

const artifactKey = (msg, k) => `${current?.id}:${current?.messages.indexOf(msg)}:${k}`;

function showPreview(on) {
  $("canvas").classList.toggle("previewing", on);
  $("canvas-mode").textContent = on ? "Code" : "Preview";
  const box = $("canvas-preview");
  box.replaceChildren();
  if (on) box.append(artifactFrame(canvas.artifact, $("canvas-text").value, artifactKey(canvas.msg, canvas.k)));
}

// Builds and edits need long replies, more than the usual free brain allows, so they go to Gemini when there's a key.
const WANTS_ARTIFACT = /\b(build|make|create|code|design|write|generate)\b[\s\S]{0,60}\b(app|game|website|site|web ?page|page|calculator|tracker|timer|quiz|widget|dashboard|tool|artifact|animation|chart|simulator|planner|counter|converter|clock)\b/i;

async function builder() {
  const reader = longReader();
  if (!reader) return null;
  const models = await longReaderModels(reader);
  return { ...reader, model: models[0], models, label: "builder" };
}

async function editCanvas(instruction) {
  instruction = instruction.trim();
  if (!instruction || !canvas || busy) return;
  const box = $("canvas-text");
  const before = box.value;
  canvas.history.push(before);
  $("canvas-input").value = "";
  busy = true;
  $("canvas").classList.add("working");
  const server = serverBrain();
  const big = canvas.artifact ? await builder() : null;
  const noThink = !big && (!server || /qwen/i.test(server.model)) ? " /no_think" : "";
  let raw = "";
  try {
    await quickAsk([
      { role: "system", content: "You edit documents and code for the user. Apply their instruction to the text and reply with ONLY the complete updated text: no commentary, no explanations, no ``` fences." },
      { role: "user", content: `The text:\n${before}\n\nInstruction: ${instruction}${noThink}` },
    ], (t) => {
      raw += t;
      box.value = visible(raw).replace(/^```[\w+-]*\n?|\n?```\s*$/g, "");
    }, big);
    const result = box.value.trim();
    if (!result) throw new Error("no text came back");
    setBlock(canvas.msg, canvas.k, result);
    if (canvas.artifact) showPreview(true);
  } catch (err) {
    box.value = before;
    canvas.history.pop();
    alert(`Couldn't make that change: ${err.message}`);
  }
  busy = false;
  $("canvas").classList.remove("working");
  $("canvas-undo").disabled = canvas.history.length === 0;
}

// ---------- Memory & settings ----------
// Opal can suggest a memory by ending her reply with [[remember: fact]]. Nothing is saved
// until the user taps Save, so nothing is ever remembered behind their back.
const SUGGESTION = /\[\[\s*remember\s*:\s*([^\]]+?)\s*\]\]/gi;
const FORGET = /\[\[\s*forget\s*:\s*([^\]]+?)\s*\]\]/gi;

const NEXT = /\[\[\s*next\s*:\s*([^\]]+?)\s*\]\]/gi;
const MOOD = /\[\[\s*mood\s*:\s*([^\]]+?)\s*\]\]/gi;
const NOTE = /\[\[\s*note\s*:\s*([^\]]+?)\s*\]\]/gi;
const FEEL = /\[\[\s*feel\s*:\s*([^\]|]+?)\s*(?:\|\s*([^\]]*?))?\s*\]\]/gi;
const PROGRESS = /\[\[\s*progress\s*:\s*([^\]]+?)\s*\]\]/gi;
let opalNotes = store.get("opalNotes", []);

function withoutSuggestions(text) {
  const cut = text.search(/\[\[\s*(rem|forg|next|mood|note|prog|feel)/i);
  // Also hide a line that has only just started to become one, so it never flickers into view.
  return (cut === -1 ? text : text.slice(0, cut)).replace(/\n\s*\[\[?\s*[a-z]{0,7}$/i, "");
}

// When the user asks Opal to forget something, she names it with [[forget: …]] and it's removed.
// A few social cues read from the user's recent messages, so Opal can tell a chat from a request.
function conversationCues() {
  const said = (current?.messages ?? []).filter((m) => m.role === "user" && !m.hidden).map((m) => (typeof m.content === "string" ? m.content : "").trim()).filter(Boolean);
  if (!said.length) return "";
  const last = said.at(-1), recent = said.slice(-4);
  const cues = [];
  const words = (t) => t.split(/\s+/).length;
  const asking = /\?\s*$|^(what|how|why|when|where|who|which|can|could|would|will|is|are|do|does|should|please|tell me|show me|find|make|write|set|remind|add|plan|help|give|explain|search|check)\b/i;
  if (/^(ha(ha)+|lol|lmao|haha|hehe|😂|🤣)/i.test(last)) cues.push("they laughed, so they're enjoying the back-and-forth");
  else if (/^(yeah|yep|yes|yup|true|fair|ok|okay|right|mm+|nice|cool|exactly|same|ah|oh)[.! ]*$/i.test(last)) cues.push("that was a conversational nod, not a request");
  if (/\b(ugh|sick of|fed up|stressed|knackered|exhausted|annoyed|pissed off|gutted|can't be bothered|rough day|hate)\b/i.test(last)) cues.push("they sound like they're venting, so listen before fixing");
  if (/^(anyway|right then|night|goodnight|gotta go|speak later|ttyl|cheers|thanks,? that's all)/i.test(last)) cues.push("they may be winding down");
  if (recent.length >= 2 && recent.every((t) => words(t) <= 14 && !asking.test(t))) cues.push("this is casual chat, so keep it short and conversational");
  else if (!asking.test(last) && words(last) > 25) cues.push("they're telling you something rather than asking, so respond to it as a friend would");
  const lengths = recent.map(words), avg = lengths.reduce((a, b) => a + b, 0) / lengths.length;
  if (avg <= 6) cues.push("their messages are short, so keep yours short too");
  const hour = new Date().getHours();
  if (hour >= 23 || hour < 5) cues.push("it's late at night");
  return cues.length ? `\n\nHow the conversation feels right now: ${cues.join("; ")}.` : "";
}

function takeSuggestions(text) {
  for (const [, item] of text.matchAll(FORGET)) {
    const want = item.trim().toLowerCase();
    const i = memories.findIndex((m) => m.toLowerCase() === want) >= 0 ? memories.findIndex((m) => m.toLowerCase() === want)
      : memories.findIndex((m) => m.toLowerCase().includes(want) || want.includes(m.toLowerCase()));
    if (i >= 0) { log(`Forgot: ${memories[i]}`); memories.splice(i, 1); store.set("memories", memories); }
  }
  const facts = [...text.matchAll(SUGGESTION)].map((m) => m[1].trim())
    .filter((f) => !memories.some((m) => m.toLowerCase() === f.toLowerCase()));
  for (const [, mood] of text.matchAll(MOOD)) {
    const moods = store.get("moods", []);
    moods.push({ at: Date.now(), mood: mood.trim().toLowerCase().slice(0, 24) });
    store.set("moods", moods.slice(-300));
  }
  for (const [, note] of text.matchAll(NOTE)) {
    const n = note.trim().slice(0, 160);
    if (n && !opalNotes.some((x) => x.toLowerCase() === n.toLowerCase())) { opalNotes.push(n); opalNotes = opalNotes.slice(-60); store.set("opalNotes", opalNotes); }
  }
  for (const [, emotion, why] of text.matchAll(FEEL)) setFeeling(emotion, why ?? "");
  const coach = projects.find((x) => x.id === current?.project && x.coach);
  for (const [, note] of text.matchAll(PROGRESS)) {
    if (!coach) break;
    (coach.progress ??= []).push({ at: Date.now(), note: note.trim().slice(0, 200) });
    coach.progress = coach.progress.slice(-120);
    saveProjects();
  }
  const next = [...text.matchAll(NEXT)].flatMap((m) => m[1].split("|")).map((q) => q.trim()).filter(Boolean).slice(0, 3);
  return { text: dropSignOff(text.replace(SUGGESTION, "").replace(FORGET, "").replace(NEXT, "").replace(MOOD, "").replace(NOTE, "").replace(PROGRESS, "").replace(FEEL, "").trim()), facts, next };
}

// A stock "let me know if I can help" at the end of a reply reads like a call centre mid-conversation, so it goes.
const SIGN_OFF = /(?:^|\n|(?<=[.!?])\s+)(?:(?:just |please )?(?:let me know (?:if (?:you|there|i)|what (?:else )?i can|how (?:else )?i can)|feel free to (?:ask|reach|let)|don't hesitate)[^\n]{0,90}|(?:is there )?anything else (?:i can|you(?:'d| would) like|you need)[^\n]{0,60}|how (?:else )?can i (?:help|assist)[^\n]{0,40}|i'm (?:always )?here (?:if|whenever|to help)[^\n]{0,60}|(?:i'm )?happy to help[^\n]{0,60}|hope (?:this|that) helps[^\n]{0,40})\s*$/i;
function dropSignOff(text) {
  const cut = text.replace(SIGN_OFF, "").trim();
  return cut.length >= 12 ? cut : text;
}

function offerToRemember(bubble, facts) {
  if (store.get("autoMemory", true)) {
    for (const fact of facts) {
      const retired = addMemory(fact);
      const box = document.createElement("div");
      box.className = "suggest";
      box.innerHTML = `<span class="muted">Remembered: <strong></strong><em></em></span><button class="save">Undo</button>`;
      box.querySelector("strong").textContent = fact;
      if (retired.length) box.querySelector("em").textContent = ` (instead of ${retired.map((r) => `"${r.text}"`).join(", ")})`;
      box.querySelector(".save").onclick = () => {
        undoMemory(fact, retired);
        box.remove();
      };
      bubble.querySelector(".brain").before(box);
    }
    return;
  }
  for (const fact of facts) {
    const box = document.createElement("div");
    box.className = "suggest";
    box.innerHTML = `<span>Add to memory: <strong></strong></span><button class="save">Save</button><button class="skip" aria-label="Don't save">✕</button>`;
    box.querySelector("strong").textContent = fact;
    box.querySelector(".save").onclick = () => {
      addMemory(fact);
      box.innerHTML = `<span class="muted">Saved to memory ✓</span>`;
    };
    box.querySelector(".skip").onclick = () => box.remove();
    bubble.querySelector(".brain").before(box);
  }
}

// Each memory keeps when it was noted (memoryMeta), and a new fact retires the ones it replaces: "Moved to York"
// retires "Lives in Leeds". Retired facts become the user's past (pastMemories), shown in Settings › Memory.
let memoryMeta = store.get("memoryMeta", {}); // {text: {at, source}}
let pastMemories = store.get("pastMemories", []); // [{text, at, until, by, why}]
const memoryFacts = () => factsFrom(memories, memoryMeta);
function addMemory(text, source = "chat") {
  text = text.trim();
  if (!text) return [];
  const { store: next, retired } = noteFact({ facts: memoryFacts(), past: pastMemories }, text, Date.now(), source);
  memories = next.facts.map((f) => f.text);
  memoryMeta = Object.fromEntries(next.facts.map((f) => [f.text, { at: f.at, source: f.source }]));
  pastMemories = next.past;
  store.set("memories", memories);
  store.set("memoryMeta", memoryMeta);
  store.set("pastMemories", pastMemories);
  for (const r of retired) log(`Memory replaced: "${r.text}" by "${text}"`);
  renderMemories();
  return retired;
}

// Takes a new fact back out and puts back what it replaced.
function undoMemory(fact, retired = []) {
  memories = memories.filter((m) => m !== fact);
  for (const r of retired) {
    if (!memories.includes(r.text)) memories.push(r.text);
    memoryMeta[r.text] = { at: r.at, source: r.source };
  }
  pastMemories = pastMemories.filter((p) => !retired.some((r) => r.text === p.text && r.until === p.until));
  store.set("memories", memories);
  store.set("memoryMeta", memoryMeta);
  store.set("pastMemories", pastMemories);
  renderMemories();
}

function renderMemories() {
  renderPastMemories();
  const ul = $("memories");
  ul.replaceChildren();
  memories.forEach((m, i) => {
    const li = document.createElement("li");
    li.innerHTML = `<span></span><button aria-label="Delete">✕</button>`;
    const span = li.querySelector("span");
    span.textContent = m;
    // Tap a memory to edit it.
    span.contentEditable = "plaintext-only";
    span.onblur = () => {
      const text = span.textContent.trim();
      if (!text) return li.querySelector("button").click();
      if (text !== memories[i]) {
        memoryMeta[text] = { at: Date.now(), source: "user" };
        memories[i] = text;
        store.set("memories", memories);
        store.set("memoryMeta", memoryMeta);
      }
    };
    span.onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); span.blur(); } };
    li.querySelector("button").onclick = () => {
      memories.splice(i, 1);
      store.set("memories", memories);
      renderMemories();
    };
    ul.append(li);
  });
}

// Facts that a newer one replaced, newest first. They only come back when the user asks about their past.
function renderPastMemories() {
  const ul = $("past-memories");
  ul.replaceChildren();
  $("past-head").hidden = !pastMemories.length;
  pastMemories.slice(0, 30).forEach((p) => {
    const li = document.createElement("li");
    li.innerHTML = `<span><s></s><small></small></span><button aria-label="Delete">✕</button>`;
    li.querySelector("s").textContent = p.text;
    li.querySelector("small").textContent = ` replaced by "${p.by}"${p.until > 1e11 ? `, ${new Date(p.until).toLocaleDateString("en-GB", { day: "numeric", month: "short" })}` : ""}`;
    li.querySelector("button").onclick = () => {
      pastMemories = pastMemories.filter((x) => x !== p);
      store.set("pastMemories", pastMemories);
      renderPastMemories();
    };
    ul.append(li);
  });
}

// ---------- People who matter ----------
// Opal keeps a small file on each person the user mentions: who they are to them, their birthday, what they're
// into and what's going on with them. It comes back when they come up, and birthdays get a nudge with a gift idea.
let people = store.get("people", []); // [{id, name, relation, birthday: "MM-DD", facts: [{text, at}], mentioned, made}]
const savePeople = () => { store.set("people", people); if (document.body.dataset.screen === "life" && lifeTab === "people") renderLife(); };
const MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"];
function parseBirthday(text) {
  const t = text.toLowerCase();
  const month = MONTHS.findIndex((m) => new RegExp(`\\b${m.slice(0, 3)}`).test(t));
  const day = t.match(/\b(\d{1,2})(?:st|nd|rd|th)?\b/);
  if (month >= 0 && day && +day[1] >= 1 && +day[1] <= 31) return `${String(month + 1).padStart(2, "0")}-${day[1].padStart(2, "0")}`;
  const iso = t.match(/\b(?:\d{4}-)?(\d{2})-(\d{2})\b/);
  return iso ? `${iso[1]}-${iso[2]}` : null;
}
function findPerson(name, make = false) {
  const n = name.trim().replace(/^(my|the)\s+/i, "");
  if (!n) return null;
  let p = people.find((x) => x.name.toLowerCase() === n.toLowerCase() || x.name.split(" ")[0].toLowerCase() === n.toLowerCase());
  if (!p && make) people.push((p = { id: crypto.randomUUID(), name: n[0].toUpperCase() + n.slice(1), relation: "", birthday: null, facts: [], mentioned: Date.now(), made: Date.now() }));
  return p;
}
function rememberAbout(p, fact) {
  const text = fact.trim().replace(/\.$/, "");
  if (!text) return;
  if (/birthday|born/i.test(text)) { const b = parseBirthday(text); if (b) { p.birthday = b; return; } }
  const rel = text.match(/^(?:is |they're |she's |he's )?(?:my |the user's |their )(\w[\w -]{1,24})$/i);
  if (rel && !p.relation) { p.relation = rel[1].toLowerCase(); return; }
  if (p.facts.some((f) => f.text.toLowerCase() === text.toLowerCase())) return;
  p.facts.push({ text: text.slice(0, 200), at: Date.now() });
  p.facts = p.facts.slice(-20);
}
function personTool(arg) {
  const [name, ...rest] = arg.split("|").map((x) => x.trim());
  const fact = rest.join(" | ");
  const p = findPerson(name, true);
  if (!p) return "Give a name.";
  p.mentioned = Date.now();
  if (fact) rememberAbout(p, fact);
  savePeople();
  return `Noted about ${p.name}. Say so in a few words, without a fuss.`;
}
const nextBirthday = (p) => {
  if (!p.birthday) return null;
  const [m, d] = p.birthday.split("-").map(Number), now = new Date(), today = startOfDay(Date.now());
  let at = new Date(now.getFullYear(), m - 1, d).getTime();
  if (at < today) at = new Date(now.getFullYear() + 1, m - 1, d).getTime();
  return { at, days: Math.round((at - today) / 86400000) };
};
const birthdayLabel = (p) => { const b = p.birthday && new Date(2000, +p.birthday.slice(0, 2) - 1, +p.birthday.slice(3)); return b ? b.toLocaleDateString([], { day: "numeric", month: "long" }) : ""; };
const personLine = (p) => `${p.name}${p.relation ? ` (${p.relation})` : ""}${p.birthday ? `, birthday ${birthdayLabel(p)}` : ""}${p.facts.length ? `: ${p.facts.map((f) => f.text).join("; ")}` : ""}`;
function peopleContext(query) {
  if (!people.length) return "";
  const recent = `${query} ${(current?.messages ?? []).filter((m) => m.role === "user" && !m.hidden).slice(-3).map((m) => m.content).join(" ")}`.toLowerCase();
  const named = people.filter((p) => new RegExp(`\\b${p.name.split(" ")[0].toLowerCase().replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`).test(recent));
  for (const p of named) p.mentioned = Date.now();
  if (named.length) store.set("people", people);
  const soon = people.filter((p) => !named.includes(p) && (nextBirthday(p)?.days ?? 99) <= 14);
  let text = "";
  if (named.length) text += `\n\nWhat you know about people the user just mentioned (use it naturally, and add new facts with the person tool):\n${named.slice(0, 5).map((p) => `- ${personLine(p)}`).join("\n")}`;
  if (soon.length) text += `\n\nBirthdays coming up: ${soon.map((p) => `${p.name} in ${nextBirthday(p).days} days`).join("; ")}.`;
  text += `\nPeople you have files on: ${people.slice(0, 40).map((p) => p.name).join(", ")}.`;
  return text;
}

// A quiet chat gets read once for people: who came up and what the user said about them.
async function notePeople(chat) {
  const server = serverBrain();
  if (!server) return;
  const done = chat.peopled ?? 0;
  const fresh = chat.messages.slice(done).filter((m) => !m.hidden && m.content && m.role === "user").map((m) => `User: ${m.content.slice(0, 800)}`).join("\n").slice(-5000);
  chat.peopled = chat.messages.length;
  store.set("chats", chats);
  if (fresh.length < 40) return;
  let out = "";
  try {
    const helper = await helperBrain(server);
    await askServer({ ...server, model: helper, maxTokens: 300 }, [
      { role: "system", content: `You read what a user told their assistant and pick out real people in their life (family, friends, partner, colleagues), not celebrities or businesses. For each fact write one line: Name | fact. Facts include who they are to the user ("my brother"), a birthday ("birthday 14 March"), what they like, and what's going on with them. Only facts the user actually said. At most 8 lines. If there are none, reply with only NONE.` },
      { role: "user", content: `${fresh}${/qwen/i.test(helper) ? " /no_think" : ""}` },
    ], (t) => (out += t));
    const lines = visible(out).split("\n").map((l) => l.replace(/^[-*\d.)\s]+/, "").trim()).filter((l) => l.includes("|") && !/^none\b/i.test(l)).slice(0, 8);
    for (const line of lines) {
      const [name, fact] = line.split("|").map((x) => x.trim());
      if (!name || !fact || name.split(" ").length > 3 || /^(user|opal|i|me)$/i.test(name)) continue;
      const p = findPerson(name, true);
      p.mentioned = Math.max(p.mentioned ?? 0, chat.updated ?? Date.now());
      rememberAbout(p, fact);
    }
    if (lines.length) { savePeople(); log(`Noted ${lines.length} things about people from "${chat.title}"`); }
  } catch (err) {
    log(`People notes skipped: ${err.message}`);
  }
}
let peopleNoting = false;
async function catchUpPeople() {
  if (peopleNoting) return;
  const chat = chats.find((c) => c !== current && !c.locked && Date.now() - (c.updated ?? 0) > 15 * 60000 &&
    c.messages.filter((m) => !m.hidden && m.role === "user").length && c.messages.length - (c.peopled ?? 0) >= 4);
  if (!chat) return;
  peopleNoting = true;
  try { await notePeople(chat); } finally { peopleNoting = false; }
}
// A week out, and the day before or on the day, Opal mentions a birthday, with a gift idea when she has one.
function birthdayNudges() {
  for (const p of people) {
    const b = nextBirthday(p);
    if (!b || b.days > 7) continue;
    const stage = b.days === 0 ? "today" : b.days === 1 ? "tomorrow" : "week";
    const when = stage === "today" ? "today" : stage === "tomorrow" ? "tomorrow" : `on ${new Date(b.at).toLocaleDateString([], { weekday: "long" })}`;
    const hint = p.facts.find((f) => /like|love|into|want|fan|wish/i.test(f.text));
    sayUp(`bday-${p.id}-${new Date(b.at).getFullYear()}-${stage}`, `${p.name}'s birthday is ${when}${addressee()}.${hint ? ` You told me ${hint.text.replace(/^(he|she|they) /i, "").replace(/^/, `${p.name.split(" ")[0]} `)}.` : ""}`);
    return;
  }
}

// ---------- Before you go ----------
// Half an hour before something, one sheet with what matters: when and where, roughly how long it takes to get there,
// the weather, who's involved, and what the user has said about it before. Opal mentions it once; the Next item on
// home and a banner open it any time in the last 45 minutes.
const prepDue = () => nextUp().find((e) => e.at - Date.now() <= 45 * 60000 && e.at > Date.now());
function prepTick() {
  const e = nextUp().find((e) => e.at - Date.now() <= 35 * 60000 && e.at - Date.now() > 10 * 60000);
  if (!e) return;
  const mins = Math.round((e.at - Date.now()) / 60000);
  sayUp(`prep-${e.title}-${e.at}`, `${e.title} in ${mins} minutes${addressee()}. Tap for the run-down.`, false, () => openPrep(e));
}
setInterval(() => { if (!document.hidden) prepTick(); }, 60000);
const PREP_SKIP = new Set(["with", "the", "and", "for", "from", "appointment", "meeting", "call", "about", "at", "my"]);
function saidBefore(title) {
  const words = (title.toLowerCase().match(/[a-z0-9']{4,}/g) ?? []).filter((w) => !PREP_SKIP.has(w));
  if (!words.length) return [];
  const hits = [];
  for (const c of chats) for (const m of c.messages) {
    if (m.role !== "user" || m.hidden || !m.content) continue;
    const t = m.content.toLowerCase();
    const score = words.filter((w) => t.includes(w)).length;
    if (score) hits.push({ score, at: m.at ?? c.updated ?? 0, text: m.content.replace(/\s+/g, " ").slice(0, 160), chat: c });
  }
  return hits.sort((a, b) => b.score - a.score || b.at - a.at).slice(0, 2);
}
async function travelTime(place) {
  if (!place) return null;
  const me = await locate();
  if (!me) return null;
  const there = await findPlace(place).catch(() => null);
  if (!there) return null;
  const km = distanceKm(me, { lat: there.latitude, lon: there.longitude });
  // A rough door-to-door guess: winding roads, town speeds and a few minutes to park.
  return km < 0.3 ? 0 : Math.round(((km * 1.3) / (km < 15 ? 32 : 60)) * 60 + 5);
}
async function openPrep(e) {
  document.querySelector(".prep-sheet")?.remove();
  const sheet = document.createElement("div");
  sheet.className = "prep-sheet";
  sheet.innerHTML = `<div class="prep-card" role="dialog" aria-label="Before you go"><p class="hud-label">Before you go</p><h2></h2><p class="prep-when"></p><dl></dl><div class="prep-actions"><button class="pill ask">Ask Opal about it</button><button class="text close">Done</button></div></div>`;
  const time = new Date(e.at).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  const mins = Math.round((e.at - Date.now()) / 60000);
  sheet.querySelector("h2").textContent = e.title;
  sheet.querySelector(".prep-when").textContent = `${time} · ${mins > 90 ? timeLabel(e.at) : mins > 0 ? `in ${mins} minute${mins === 1 ? "" : "s"}` : "now"}`;
  const dl = sheet.querySelector("dl");
  const row = (label, text, onclick) => {
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = label;
    dd.textContent = text;
    if (onclick) { dd.classList.add("link"); dd.onclick = onclick; }
    dl.append(dt, dd);
    return dd;
  };
  if (e.place) row("Where", e.place);
  const travel = e.place && row("Travel", "Working it out…");
  const weather = store.get("greetWeather", null)?.text;
  if (weather) row("Weather", weather[0].toUpperCase() + weather.slice(1));
  const said = saidBefore(e.title);
  const lower = `${e.title} ${said.map((s) => s.text).join(" ")}`.toLowerCase();
  const who = people.filter((p) => new RegExp(`\\b${p.name.split(" ")[0].toLowerCase()}\\b`).test(lower));
  for (const p of who.slice(0, 2)) row(p.name, [p.relation, ...p.facts.slice(-2).map((f) => f.text)].filter(Boolean).join(" · ") || "No notes yet");
  for (const s of said) row("You said", `"${s.text}"`, () => { close(); openChat(s.chat); });
  const ready = prepared.find((p) => p.title.toLowerCase().includes(e.title.toLowerCase().slice(0, 12)));
  if (ready) row("Prepared", "Opal read up on this. Tap to open.", () => { close(); openPrepared(ready); });
  if (!dl.children.length) row("Notes", "Nothing else on file. Tap below to ask Opal.");
  const close = () => sheet.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 180 }).onfinish = () => sheet.remove();
  sheet.onclick = (ev) => { if (ev.target === sheet) close(); };
  sheet.querySelector(".close").onclick = close;
  sheet.querySelector(".ask").onclick = () => { close(); openMain(); send(`I've got ${e.title} at ${time}${e.place ? ` at ${e.place}` : ""}. Anything I should know or do before I go?`); };
  document.body.append(sheet);
  if (!reduceMotion) sheet.querySelector(".prep-card").animate([{ transform: "translateY(40px)", opacity: 0 }, { transform: "none", opacity: 1 }], { duration: 300, easing: "cubic-bezier(0.2, 0.8, 0.2, 1)" });
  if (travel) {
    const t = await travelTime(e.place);
    if (t == null) travel.textContent = "Turn on Use my location in Settings for travel times";
    else if (t === 0) travel.textContent = "You're already there";
    else {
      const leave = new Date(e.at - t * 60000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
      travel.textContent = `About ${t} min by car · leave by ${leave}`;
    }
  }
}

// ---------- Learning out loud ----------
// Once a week Opal says what she's learned about the user and what she'll do differently. Each point is kept or
// vetoed: kept learnings join her memory, kept changes become standing rules she follows, vetoes aren't offered again.
let opalRules = store.get("opalRules", []); // ["Keep morning briefs under a minute", …]
let lessons = store.get("lessons", null);   // {week, at, items: [{kind: "learned"|"change", text, state}]}
const lessonsDue = () => lessons && lessons.week === weekId() && lessons.items.some((i) => !i.state);
async function learnOutLoud() {
  if (!serverBrain() || !store.get("learnOutLoud", true) || lessons?.week === weekId() || new Date().getDay() !== 0 && Date.now() - (lessons?.at ?? 0) < 8 * 86400000) return;
  if (busy || !chats.some((c) => (c.updated ?? 0) > Date.now() - 7 * 86400000 && c.messages.length >= 2)) return;
  lessons = { week: weekId(), at: Date.now(), items: [] };
  store.set("lessons", lessons);
  try {
    const vetoed = store.get("vetoedLessons", []).slice(-30);
    const out = await askQuietly([
      { role: "system", content: `You are Opal, the user's assistant. Look back at your week together and reply with ONLY JSON: {"learned": [{"you": "…", "note": "…"}], "change": ["…"]}. ` +
        `"learned": 2 to 4 specific new things you've learned about the user this week (preferences, habits, what matters to them). "you" says it to them in one short sentence starting with "You"; "note" is the same fact for your memory, starting with "The user". ` +
        `"change": 1 to 3 concrete things you'll do differently from now on to help them better, each starting with "I'll". Nothing you already know (below), nothing vague, nothing they've vetoed before.` },
      { role: "user", content: `This week:\n${dayDigest(Date.now() - 7 * 86400000, Date.now() + 1).slice(0, 7000)}\n\nAlready known: ${memories.slice(-30).join("; ") || "nothing"}\nYour rules already: ${opalRules.join("; ") || "none"}\nVetoed before: ${vetoed.join("; ") || "none"}` },
    ], { helper: true });
    const json = JSON.parse(out.slice(out.indexOf("{"), out.lastIndexOf("}") + 1));
    lessons.items = [...(json.learned ?? []).slice(0, 4).map((l) => ({ kind: "learned", text: l?.you ?? l, note: l?.note })), ...(json.change ?? []).slice(0, 3).map((text) => ({ kind: "change", text }))]
      .filter((i) => typeof i.text === "string" && i.text.length > 8).map((i) => ({ ...i, text: i.text.trim().slice(0, 200) }));
    store.set("lessons", lessons);
    if (lessons.items.length) { sayUp(`lessons-${lessons.week}`, `I've been thinking about our week${addressee()}. Here's what I've learned, and what I'll change.`, false, openLessons); renderBanners(); }
  } catch (err) {
    log(`Learning out loud skipped: ${err.message}`);
  }
}
function openLessons() {
  if (!lessons) return;
  document.querySelector(".prep-sheet")?.remove();
  const sheet = document.createElement("div");
  sheet.className = "prep-sheet";
  sheet.innerHTML = `<div class="prep-card lessons" role="dialog" aria-label="What Opal learned this week"><p class="hud-label">This week</p><h2>What I've learned, and what I'll change</h2><div class="lesson-list"></div><div class="prep-actions"><span class="muted small">Keep what's right. Veto what isn't.</span><button class="text close">Done</button></div></div>`;
  const list = sheet.querySelector(".lesson-list");
  const draw = () => {
    list.replaceChildren();
    for (const [kind, title] of [["learned", "What I've learned about you"], ["change", "What I'll do differently"]]) {
      const items = lessons.items.filter((i) => i.kind === kind);
      if (!items.length) continue;
      const h = document.createElement("p");
      h.className = "lesson-head";
      h.textContent = title;
      list.append(h);
      for (const item of items) {
        const row = document.createElement("div");
        row.className = `lesson ${item.state ?? ""}`;
        row.innerHTML = `<span></span>${item.state ? `<small></small>` : `<button class="keep">Keep</button><button class="veto" aria-label="Veto">✕</button>`}`;
        row.querySelector("span").textContent = item.text;
        if (item.state) row.querySelector("small").textContent = item.state === "kept" ? "Kept" : "Vetoed";
        else {
          row.querySelector(".keep").onclick = () => {
            item.state = "kept";
            if (kind === "learned") addMemory(item.note || `About the user: ${item.text}`);
            else { opalRules = [...opalRules, item.text].slice(-20); store.set("opalRules", opalRules); }
            store.set("lessons", lessons); draw(); renderBanners();
          };
          row.querySelector(".veto").onclick = () => {
            item.state = "vetoed";
            store.set("vetoedLessons", [...store.get("vetoedLessons", []), item.text].slice(-60));
            store.set("lessons", lessons); draw(); renderBanners();
          };
        }
        list.append(row);
      }
    }
  };
  draw();
  const close = () => sheet.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 180 }).onfinish = () => sheet.remove();
  sheet.onclick = (ev) => { if (ev.target === sheet) close(); };
  sheet.querySelector(".close").onclick = close;
  document.body.append(sheet);
  if (!reduceMotion) sheet.querySelector(".prep-card").animate([{ transform: "translateY(40px)", opacity: 0 }, { transform: "none", opacity: 1 }], { duration: 300, easing: "cubic-bezier(0.2, 0.8, 0.2, 1)" });
}

// ---------- Opal takes messages ----------
// A link the user can give to people. They leave a message on a page from the user's worker, and Opal passes it on:
// a notification straight away, then a word and a banner next time the app is open, and it lands in the main chat.
let opalMessages = store.get("opalMessages", []); // [{id, from, text, at, seen}]
const leaveLink = () => pushOn() && store.get("leaveKey", "") ? `${pushUrl()}/leave?k=${store.get("leaveKey", "")}` : "";
function takeMessages(back) {
  if (back.leaveKey === undefined) return; // an older worker
  if (back.leaveKey !== store.get("leaveKey", "")) { store.set("leaveKey", back.leaveKey); store.set("rotateLeave", false); renderLeaveLink(); }
  const fresh = (back.messages ?? []).filter((m) => !opalMessages.some((x) => x.id === m.id));
  if (!fresh.length) return;
  opalMessages = [...opalMessages, ...fresh.map((m) => ({ ...m, seen: false }))].slice(-60);
  store.set("opalMessages", opalMessages);
  passOnMessages();
  renderBanners();
}
// "At a good moment": not mid-answer, not while talking, and once per message.
function passOnMessages() {
  const m = opalMessages.find((x) => !x.seen);
  if (!m || busy || voiceOn || document.hidden) return;
  const more = opalMessages.filter((x) => !x.seen).length - 1;
  sayUp(`msg-${m.id}`, `${m.from} left you a message${addressee()}${more ? `, and there ${more === 1 ? "is one more" : `are ${more} more`}` : ""}. Tap to read it.`, false, () => openMessage(m));
}
function openMessage(m) {
  const chat = mainChat();
  for (const x of opalMessages.filter((x) => !x.seen)) {
    x.seen = true;
    const when = Date.now() - x.at < 86400000 ? `at ${new Date(x.at).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}` : timeLabel(x.at);
    chat.messages.push({ role: "assistant", content: `**${x.from}** left you a message ${when}:\n\n*“${x.text.replace(/\s*\n+\s*/g, " ")}”*`, at: Date.now(), brain: "Message through Opal", opener: true });
  }
  chat.updated = Date.now();
  store.set("opalMessages", opalMessages);
  store.set("chats", chats);
  openChat(chat);
  renderBanners();
}
function renderLeaveLink() {
  const link = leaveLink();
  $("leave-url").textContent = link || (pushOn() ? "Your link appears here after the next sync. If it doesn't, copy the worker again and paste it over the old one." : "Turn notifications on first, and your link appears here.");
}

// ---------- Rehearsal ----------
// Practise a hard conversation out loud: Opal plays the other person, stays in character, and when the user ends
// it she steps out and gives honest notes. Works typed or by voice.
const REHEARSAL_END = /\b(how did i do|end (the )?rehearsal|stop rehearsing|end (the )?(scene|practice)|let'?s stop there)\b/i;
function rehearseTool(arg) {
  const [role, ...rest] = arg.split("|").map((x) => x.trim());
  const scene = rest.join(" | ") || role;
  current.rehearsal = { role: role || "the other person", scene, at: Date.now() };
  store.set("chats", chats);
  renderRehearsal();
  return `Rehearsal started: you're playing ${current.rehearsal.role} (${scene}). Now step straight into character and open the scene in one or two lines, the way they would. No preamble, no notes yet.`;
}
function rehearsalContext() {
  const r = current?.rehearsal;
  if (r?.ending) return `\n\nREHEARSAL OVER. You were playing ${r.role} so the user could practise (${r.scene}). Step out of character and give honest, specific notes on how they did, like a good coach: what landed, what to change with an example of a better line, and one thing to practise. Short parts with bold headings, then a mark out of 10. Be kind but don't flatter.`;
  if (r) return `\n\nREHEARSAL IN PROGRESS. You are playing ${r.role}, for the user to practise this: ${r.scene}. Stay fully in character: reply only as ${r.role} would, realistically, including tough follow-up questions or push-back. Never coach, never break character, and use no tools, until the user says something like "how did I do" or "end rehearsal".`;
  // Something worth practising soon: an interview, a pitch or a hard talk in the next two days.
  const soon = nextUp().find((e) => e.at - Date.now() < 48 * 3600000 && /interview|presentation|pitch|appraisal|review|speech|exam|viva|negotiat|date\b/i.test(e.title));
  return soon ? `\n\nThe user has "${soon.title}" coming up ${timeLabel(soon.at)}. If it fits naturally (once, not every message), offer to rehearse it with them, with you playing the other side.` : "";
}
function renderRehearsal() {
  const bar = $("rehearsal-bar"), r = current?.rehearsal;
  bar.hidden = !r || document.body.dataset.screen !== "chat" && !current;
  if (!r) return;
  bar.querySelector(".t").textContent = `Rehearsing · Opal is playing ${r.role}`;
  bar.querySelector("button").onclick = () => send("How did I do?");
}

// ---------- Why memory ----------
// When a chat has gone quiet, a small brain notes each decision in it and the reason behind it.
// Matching notes come back to Opal in later chats, so she remembers why, not just what.
let decisions = store.get("decisions", []);
const whyWords = (t) => new Set((t.toLowerCase().match(/[a-z0-9]{4,}/g) ?? []).map((w) => w.slice(0, 6)));
const WHY_SKIP = new Set(["that", "this", "with", "have", "what", "will", "your", "from", "they", "been", "were", "would", "could", "should", "about", "there", "their", "which", "when", "because", "user", "opal", "want", "just", "like", "make", "made"].map((w) => w.slice(0, 6)));

async function noteDecisions(chat) {
  const server = serverBrain();
  if (!server) return;
  const done = chat.decided ?? 0;
  const fresh = chat.messages.slice(done).filter((m) => !m.hidden && m.content)
    .map((m) => `${m.role === "user" ? "User" : "Opal"}: ${m.content.slice(0, 1200)}`).join("\n\n").slice(-7000);
  let out = "";
  try {
    const helper = await helperBrain(server);
    await askServer({ ...server, model: helper, maxTokens: 400 }, [
      { role: "system", content: "You read a chat between a user and their assistant, Opal, and note the decisions the user made or settled on, each with the reason behind it. Decisions include choices about their projects and apps, plans, purchases, health, work and how they want things done. Write one per line as: decision, because reason. Use the user's own words for names. At most 6 lines, no bullets. Skip anything that wasn't actually decided. If nothing was decided, reply with only NONE." },
      { role: "user", content: `${done && chat.summary ? `Earlier in the chat (summary): ${chat.summary}\n\n` : ""}Chat "${chat.title}":\n${fresh}${/qwen/i.test(helper) ? " /no_think" : ""}` },
    ], (t) => (out += t));
    chat.decided = chat.messages.length;
    store.set("chats", chats);
    const lines = visible(out).split("\n").map((l) => l.replace(/^[-*\d.)\s]+/, "").trim()).filter((l) => l.length > 12 && !/^none\b/i.test(l)).slice(0, 6);
    for (const text of lines) {
      if (decisions.some((d) => d.text.toLowerCase() === text.toLowerCase())) continue;
      decisions.push({ id: crypto.randomUUID(), at: Date.now(), chat: chat.id, title: chat.title, text: text.slice(0, 240) });
    }
    decisions = decisions.slice(-250);
    store.set("decisions", decisions);
    if (lines.length) log(`Noted ${lines.length} decisions from "${chat.title}"`);
  } catch (err) {
    log(`Decision notes skipped: ${err.message}`);
  }
}

// One quiet chat at a time, so it barely touches the free allowance.
let noting = false;
async function catchUpDecisions() {
  if (noting || !store.get("whyMemory", true)) return;
  const chat = chats.find((c) => c !== current && !c.locked && Date.now() - (c.updated ?? 0) > 15 * 60000 &&
    c.messages.filter((m) => !m.hidden).length - (c.decided ?? 0) >= 4);
  if (!chat) return;
  noting = true;
  try { await noteDecisions(chat); } finally { noting = false; }
}

// The decisions that share the most words with what the user is talking about now.
function decisionsContext(query) {
  if (!decisions.length || !store.get("whyMemory", true)) return "";
  const recent = (current?.messages ?? []).filter((m) => m.role === "user" && !m.hidden).slice(-3).map((m) => m.content).join(" ");
  const want = [...whyWords(`${query} ${query} ${recent} ${current?.title ?? ""}`)].filter((w) => !WHY_SKIP.has(w));
  if (!want.length) return "";
  const hits = decisions.filter((d) => d.chat !== current?.id).map((d) => {
    const have = whyWords(d.text);
    return { d, score: want.reduce((n, w) => n + (have.has(w) ? 1 : 0), 0) };
  }).filter((h) => h.score >= 2).sort((a, b) => b.score - a.score || b.d.at - a.d.at).slice(0, 5);
  if (!hits.length) return "";
  return "\n\nDecisions the user made in earlier chats that may bear on this, with their reasons (bring them up when relevant, and don't contradict them without saying why):\n" +
    hits.map(({ d }) => `- ${d.text} (${new Date(d.at).toLocaleDateString("en-GB", { day: "numeric", month: "short" })}, "${d.title}")`).join("\n");
}

function renderDecisions() {
  const ul = $("decisions");
  ul.replaceChildren();
  [...decisions].reverse().forEach((d) => {
    const li = document.createElement("li");
    li.innerHTML = `<span></span><button aria-label="Delete">✕</button>`;
    li.querySelector("span").textContent = d.text;
    li.querySelector("button").onclick = () => { decisions = decisions.filter((x) => x !== d); store.set("decisions", decisions); renderDecisions(); };
    ul.append(li);
  });
  $("decisions-empty").hidden = decisions.length > 0;
}

function renderOpalNotes() {
  const ul = $("opal-notes");
  ul.replaceChildren();
  opalNotes.forEach((n, i) => {
    const li = document.createElement("li");
    li.innerHTML = `<span></span><button aria-label="Delete">✕</button>`;
    li.querySelector("span").textContent = n;
    li.querySelector("button").onclick = () => { opalNotes.splice(i, 1); store.set("opalNotes", opalNotes); renderOpalNotes(); };
    ul.append(li);
  });
}

let sheetFrom = "list";
function openSheet() {
  if (["home", "list"].includes(document.body.dataset.screen)) sheetFrom = document.body.dataset.screen;
  renderUsage();
  $("version").textContent = `IMPERIAL ${APP_VERSION}`;
  renderMemories();
  renderPromises();
  $("lock-app").checked = lockOn();
  $("owner-row").hidden = !lockOn();
  $("brief-on").checked = store.get("brief", true);
  $("brief-place").value = store.get("briefPlace", "");
  $("brief-topics").value = store.get("briefTopics", "");
  $("custom").value = store.get("custom", "");
  $("speak").checked = store.get("speak", false);
  $("sounds").checked = store.get("sounds", true);
  $("debrief-on").checked = store.get("debrief", true);
  $("recap-on").checked = store.get("recap", true);
  renderOpalNotes();
  renderDecisions();
  renderBackupNote();
  renderSyncNote();
  $("deep-memory").checked = store.get("deepMemory", true);
  indexMemories();
  $("haptics").checked = store.get("haptics", true);
  $("light-mode").checked = store.get("lightMode", false);
  $("reminders-shortcut").checked = store.get("remindersShortcut", false);
  $("auto-memory").checked = store.get("autoMemory", true);
  renderProtocols();
  renderThemes();
  $("deep").checked = store.get("deepThinking", false);
  $("agent").checked = store.get("agent", true);
  $("tools").checked = store.get("tools", true);
  const server = serverBrain();
  $("model-info").textContent = server
    ? `Brain: ${server.model} on your server. Chats are sent to ${new URL(server.url).host}.`
    : `Brain: ${modelName || "not loaded"}, running on this iPhone. Nothing leaves your phone.`;
  $("use-server").checked = store.get("useServer", false);
  $("server-url").value = store.get("serverUrl", "");
  $("server-key").value = store.get("serverKey", "");
  $("long-key").value = store.get("longKey", "");
  $("router-key").value = store.get("routerKey", "");
  $("nvidia-key").value = store.get("nvidiaKey", "");
  $("hf-key").value = store.get("hfKey", "");
  $("server-model").value = store.get("serverModel", "");
  show("sheet");
}

// ---------- Voice ----------
// Voice mode is a hands-free conversation: Opal listens, answers out loud, then listens again.
// Tap the ring to interrupt her, and End to go back to the chat.
const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognizer = null;
// ---------- Live camera ----------
// The camera shows full screen. Each question sends what it sees at that moment, so Opal answers about the live view.
let cameraOn = false;
let cameraStream = null;

let cameraFrom = "chat";
async function openCamera() {
  stopAmbient();
  const from = document.body.dataset.screen;
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment", width: { ideal: 1920 } }, audio: false });
  } catch (err) {
    return alert(`Couldn't open the camera: ${err.message}. Check that IMPERIAL is allowed to use it in Settings.`);
  }
  cameraFrom = from === "home" ? "home" : "chat";
  if (from !== "chat" || !current) current = mainChat();
  cameraOn = true;
  try { speechSynthesis.speak(new SpeechSynthesisUtterance("")); } catch {}
  $("cam-video").srcObject = cameraStream;
  $("cam-answer").hidden = true;
  show("camera");
}

function closeCamera() {
  cameraOn = false;
  cameraStream?.getTracks().forEach((t) => t.stop());
  cameraStream = null;
  recognizer?.abort();
  quiet();
  if (busy) { controller?.abort(); engine?.interruptGenerate(); }
  if (cameraFrom === "home") openHome(); else openChat(current);
}

function cameraFrame() {
  const video = $("cam-video");
  const shot = (max, quality) => {
    const scale = Math.min(1, max / Math.max(video.videoWidth, video.videoHeight));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", quality);
  };
  return { full: shot(1280, 0.85), thumb: shot(360, 0.7) };
}

async function askCamera(question, spoken = false) {
  if (busy || !cameraOn) return;
  $("cam-input").value = "";
  $("cam-input").blur();
  const box = $("cam-answer");
  box.hidden = false;
  box.innerHTML = render("*Looking…*");
  pendingPhoto = cameraFrame();
  const answer = await send(question.trim() || "What am I looking at?");
  if (!cameraOn) return;
  box.innerHTML = render(answer || "*I couldn't answer that. Try again.*");
  if (spoken && answer) say(answer);
}

function cameraListen() {
  stopAmbient();
  if (busy || recognizer) return;
  quiet();
  let heard = "";
  $("cam-mic").classList.add("listening");
  $("cam-input").placeholder = "Listening…";
  recognizer = new Recognition();
  recognizer.interimResults = true;
  recognizer.lang = navigator.language || "en-GB";
  recognizer.onresult = (e) => { heard = Array.from(e.results).map((r) => r[0].transcript).join(""); $("cam-input").value = heard; };
  recognizer.onerror = (e) => log(`Camera voice: ${e.error}`);
  recognizer.onend = () => {
    recognizer = null;
    $("cam-mic").classList.remove("listening");
    $("cam-input").placeholder = "Ask about what you see";
    if (heard.trim()) askCamera(heard, true);
  };
  recognizer.start();
}

let voiceOn = false;
let quietTurns = 0;

let voiceFrom = "chat";
function voiceHome() {
  voiceFrom = ["home", "desk"].includes(document.body.dataset.screen) ? document.body.dataset.screen : "chat";
  if (document.body.dataset.screen !== "chat" || !current) current = mainChat();
}
function openVoice(firstWords = "") {
  if (document.body.dataset.screen !== "voice") voiceHome();
  if (liveOn()) return openLiveVoice(firstWords);
  noteActivity("voice");
  if (!Recognition) return alert("Voice needs speech recognition, which this browser doesn't offer.");
  stopAmbient();
  voiceOn = true;
  requestAnimationFrame(voiceLoop);
  quietTurns = 0;
  standbySince = 0;
  voiceBlocked = "";
  $("voice-input").value = "";
  hudTick();
  show("voice");
  // Woken by "Opal, …" from elsewhere in the app: answer what was said straight away.
  if (typeof firstWords === "string" && firstWords) { $("voice-heard").textContent = firstWords; return respond(firstWords); }
  // Speaking during the tap also unlocks speech on iOS for the rest of the conversation.
  const hello = typeof firstWords === "string" && !firstWords && ambientWoke ? "Yes?"
    : ["At your service.", "I'm listening.", "Go ahead.", "Ready when you are."][Math.floor(Math.random() * 4)];
  voiceState("speaking", hello);
  say(hello, listen);
}

function closeVoice() {
  voiceOn = false;
  liveStop();
  clearTimeout(hush);
  // Leave first, so a stuck microphone or answer can never keep the user here.
  if (voiceFrom === "home") openHome();
  else if (voiceFrom === "desk") openDesk();
  else openChat(current);
  try { recognizer?.abort(); } catch {}
  recognizer = null;
  quiet();
  try { if (busy) { controller?.abort(); engine?.interruptGenerate(); } } catch {}
}

// iPhones often keep listening after the user stops talking, so stop by ourselves after a short pause.
let hush = 0;
function stopAfterPause(rec, ms = 1400) {
  clearTimeout(hush);
  hush = setTimeout(() => { if (recognizer === rec) try { rec.stop(); } catch {} }, ms);
}

// Errors that mean the phone won't let IMPERIAL hear, so trying again won't help.
const BLOCKED = ["not-allowed", "service-not-allowed", "audio-capture"];
let voiceBlocked = "";
function voiceError(e, where) {
  log(`${where}: ${e.error}`);
  if (!BLOCKED.includes(e.error)) return;
  voiceBlocked = e.error === "audio-capture"
    ? "Opal can't reach the microphone. Close other apps using it, then tap the ring."
    : "Your iPhone isn't letting Opal hear you. In Settings, open Privacy & Security, then Speech Recognition and Microphone, and allow Safari. Until then, type below or use the keyboard's microphone.";
}

function startRecognizer(rec) {
  try { rec.start(); } catch (err) { log(`Voice start: ${err.message}`); recognizer = null; showBlocked(); }
}

function showBlocked() {
  voiceState("idle", "Tap the ring to talk");
  $("voice-heard").textContent = voiceBlocked || "Opal couldn't start listening. Tap the ring to try again, or type below.";
}

function voiceState(state, text) {
  $("voice").dataset.state = state;
  $("voice-status").textContent = text;
}

function listen() {
  if (!voiceOn || recognizer) return;
  quiet();
  let heard = "";
  $("voice-heard").textContent = "";
  voiceState("listening", "Listening…");
  tone("listen");
  recognizer = new Recognition();
  recognizer.interimResults = true;
  recognizer.lang = navigator.language || "en-GB";
  const rec = recognizer;
  rec.onresult = (e) => {
    const before = heard.length;
    heard = Array.from(e.results).map((r) => r[0].transcript).join("");
    voicePulse(0.35 + Math.min(0.65, Math.max(0, heard.length - before) / 10));
    $("voice-heard").textContent = heard;
    stopAfterPause(rec);
  };
  rec.onerror = (e) => voiceError(e, "Voice");
  rec.onend = () => {
    clearTimeout(hush);
    if (recognizer === rec) recognizer = null;
    if (!voiceOn || recognizer) return;
    if (!heard.trim()) {
      if (voiceBlocked) return showBlocked();
      // After a couple of silent turns, stand by for her name instead.
      if (++quietTurns >= 2) return standby();
      return listen();
    }
    respond(heard);
  };
  // If nothing is said at all, give up this turn after a while.
  hush = setTimeout(() => { if (recognizer === rec && !heard) try { rec.stop(); } catch {} }, 8000);
  startRecognizer(rec);
}

async function respond(heard) {
  quietTurns = 0;
  voiceState("thinking", "Thinking…");
  const answer = await send(heard);
  if (!voiceOn) return;
  if (!answer) return listen();
  voiceState("speaking", "Speaking… tap to interrupt");
  $("voice-heard").textContent = "";
  say(answer, listen);
}

// Hands-free: while voice mode is open and quiet, Opal listens for her name, like Jarvis.
// "Opal, what's the weather?" is answered straight away; just "Opal" gets a "Yes?".
// After ten quiet minutes she stops listening, to save battery.
let standbySince = 0;
function standby() {
  if (!voiceOn || recognizer) return;
  if (!standbySince) standbySince = Date.now();
  if (Date.now() - standbySince > 10 * 60000) {
    standbySince = 0;
    return voiceState("idle", "Tap the ring to talk");
  }
  voiceState("standby", "Standing by. Say “Opal”");
  $("voice-heard").textContent = "";
  let heard = "";
  recognizer = new Recognition();
  recognizer.interimResults = true;
  recognizer.lang = navigator.language || "en-GB";
  const rec = recognizer;
  const began = Date.now();
  rec.onresult = (e) => { heard = Array.from(e.results).map((r) => r[0].transcript).join(""); stopAfterPause(rec); };
  rec.onerror = (e) => voiceError(e, "Standby");
  rec.onend = () => {
    clearTimeout(hush);
    if (recognizer === rec) recognizer = null;
    if (!voiceOn || recognizer) return;
    if (voiceBlocked) return showBlocked();
    const m = heard.match(/\b(?:opal|opel|o pal)\b[\s,.!?]*(.*)$/i);
    // Wait longer before trying again if listening ended straight away, so a failing microphone doesn't spin.
    if (!m) return setTimeout(standby, Date.now() - began < 1000 ? 3000 : 250);
    standbySince = 0;
    quietTurns = 0;
    if (m[1].trim()) return respond(m[1].trim());
    voiceState("speaking", "Yes?");
    say("Yes?", listen);
  };
  hush = setTimeout(() => { if (recognizer === rec) try { rec.stop(); } catch {} }, 15000);
  startRecognizer(rec);
}

// The heads-up display around the ring: the time and which brain is listening.
function hudTick() {
  if (!voiceOn) return;
  $("hud-time").textContent = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const server = serverBrain();
  $("hud-brain").textContent = server ? shortModel(server.model) : "on-device";
  renderPods();
  setTimeout(hudTick, 15000);
}

// The voice the user picked in Settings, or else the most natural one the phone has for their language.
function bestVoice() {
  const picked = store.get("voiceName", "");
  const chosen = picked && speechSynthesis.getVoices().find((v) => v.name === picked);
  if (chosen) return chosen;
  const lang = (navigator.language || "en-GB").toLowerCase();
  const voices = speechSynthesis.getVoices().filter((v) => v.lang.toLowerCase().startsWith(lang.slice(0, 2)));
  const score = (v) => (/premium/i.test(v.name) ? 4 : /enhanced/i.test(v.name) ? 3 : 0) + (v.lang.toLowerCase() === lang ? 1 : 0);
  return voices.sort((a, b) => score(b) - score(a))[0] ?? null;
}

// Speak a reply without the markdown, links and source lists that read badly aloud.
function say(text, then = () => {}, onProgress) {
  quiet();
  const plain = text
    .replace(/```[\s\S]*?```/g, " I've put the code in the chat. ")
    .replace(/\bSources?:[\s\S]*$/i, "")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/https?:\/\/\S+/g, "")
    .replace(/^\|[ \t:|-]+\|[ \t]*$/gm, "")
    .replace(/^\|(.*)\|[ \t]*$/gm, (m, row) => row.split("|").map((c) => c.trim()).join(", ") + ".")
    .replace(/^[ \t]*[-*] \[[ xX]\] +/gm, "")
    .replace(/[*`#_>]/g, "")
    .trim();
  if (!plain) return then();
  const picked = store.get("voiceName", "");
  if (picked.startsWith("kokoro:") && store.get("neuralOn", false)) return sayNeural(plain, picked.slice(7), then, onProgress);
  if (picked.startsWith("groq:") && groqServer()) return sayGroq(plain, picked.slice(5), then);
  saySystem(plain, then);
}

function saySystem(plain, then) {
  if (!window.speechSynthesis) return then();
  speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(plain);
  const voice = bestVoice();
  if (voice) utterance.voice = voice;
  const look = document.documentElement.dataset.mood;
  utterance.rate = store.get("voiceSpeed", 1) * (look === "bright" ? 1.06 : look === "soft" ? 0.94 : 1);
  utterance.pitch = store.get("voicePitch", 1);
  utterance.onend = then;
  utterance.onerror = then;
  utterance.onboundary = () => voicePulse(0.55 + Math.random() * 0.45);
  speechSynthesis.speak(utterance);
}

function speak(text) {
  if (voiceOn || !store.get("speak", false)) return;
  say(text);
}

// ---------- Calendar and health ----------
// The Opal Sync shortcut copies today's calendar and step count; the user pastes them in with one tap.
async function syncLife() {
  try {
    const text = (await navigator.clipboard.readText()).trim();
    if (!/^OPAL SYNC/i.test(text)) return alert("Run your Opal Sync shortcut first, then tap this again. (The copied text should start with OPAL SYNC.)");
    store.set("lifeData", { at: Date.now(), text: text.replace(/^OPAL SYNC\s*/i, "").slice(0, 3000) });
    store.set("syncSetUp", true);
    renderSyncNote();
    if (!$("list").hidden) renderBanners();
  } catch (err) {
    alert(`Couldn't read what the shortcut copied: ${err.message}`);
  }
}
function renderSyncNote() {
  const life = store.get("lifeData", null);
  if (life) $("sync-note").textContent = `Last synced ${timeLabel(life.at)}. Opal uses your calendar and steps in answers and in your brief. Run Opal Sync again to update.`;
}

// ---------- Feelings ----------
// Opal's simulated emotional life: a mood that persists between chats, fades over time, and shows in the orb.
const MOOD_LOOK = [
  [/happy|pleased|glad|proud|delighted|warm|grateful|amused|playful|cheerful|fond|content|relieved/, "warm"],
  [/excited|thrilled|eager|energ|impressed|elated/, "bright"],
  [/worried|concerned|sad|sorry|sympath|anxious|uneasy|deflated|disappointed|tired|wistful|hurt/, "soft"],
  [/curious|intrigued|interested|puzzled|thoughtful|focused/, "curious"],
  [/frustrat|annoyed|irritat|determined|fired up|fierce|defiant|indignant/, "fiery"],
  [/calm|peaceful|relaxed|serene|sleepy|cosy|cozy|mellow|at ease/, "calm"],
];
const seenBefore = store.get("lastSeen", 0);  // when the user last wrote, before this visit

function currentFeeling() {
  const f = store.get("opalMood", null);
  if (!f) return null;
  const hours = (Date.now() - f.at) / 3600000;
  return { ...f, fading: hours > 4, gone: hours > 18 };
}

function setFeeling(emotion, why) {
  emotion = emotion.trim().toLowerCase().slice(0, 24);
  if (!emotion) return;
  const f = { emotion, why: why.trim().slice(0, 120), at: Date.now() };
  store.set("opalMood", f);
  const all = store.get("feelings", []);
  if (all.at(-1)?.emotion !== emotion || all.at(-1)?.why !== f.why) store.set("feelings", [...all, f].slice(-120));
  showFeeling();
}

function showFeeling() {
  const f = currentFeeling();
  const look = f && !f.gone ? MOOD_LOOK.find(([re]) => re.test(f.emotion))?.[1] ?? "" : "";
  const was = document.documentElement.dataset.mood;
  document.documentElement.dataset.mood = look;
  // A change of mood shows as a brief flare, so it's noticed rather than just drifting.
  if (was !== undefined && was !== look) for (const ring of visibleOrbs())
    ring.animate([{ filter: "brightness(1)" }, { filter: "brightness(1.9) saturate(1.3)" }, { filter: "brightness(1)" }], { duration: 1100, easing: "ease-in-out" });
}

// What Opal looks like, so she can talk about herself (and draw herself) truthfully.
const MOOD_GLOW = { warm: "a warmer, pinker glow", bright: "a brighter glow that swirls faster", soft: "a dimmer, bluer glow that turns slowly", curious: "a slightly cooler glow that turns a little faster",
  fiery: "a hotter, redder glow that spins fast", calm: "a cool, sea-blue glow that drifts slowly" };
function selfContext() {
  const theme = themeNow();
  const colour = { opal: "violet purple (#9d4edd), your signature colour", sapphire: "sapphire blue", ice: "icy cyan", emerald: "emerald green", gold: "gold", ruby: "ruby red" }[theme] ?? "violet purple";
  const auto = store.get("theme", "opal") === "auto" ? " The user picked Time of day, so it moves from gold in the morning through ice and ruby to purple at night." : "";
  const look = document.documentElement.dataset.mood;
  return `\n\nWhat you look like: you have no face or body. You appear as a glowing ring of light, an orb with a dark centre, made of a slowly swirling iridescent gradient with a soft glow around it, on the app's near-black background. ` +
    "Your orb sits next to each of your replies and in the corner by the greeting; it pulses as your words arrive, and in voice mode it fills the screen inside thin heads-up-display rings, with the time, weather, what's next, habits and money around it, and it swells with your voice as you speak and with the user's as they talk. " +
    `When the user has habits, segments of a ring around your orb by the greeting light up as they do them. Your colour is ${colour} right now; the user can change it in Settings › Appearance (Opal purple, Sapphire, Ice, Emerald, Gold, Ruby or Time of day).${auto} ` +
    `Your mood shows in your orb${look && MOOD_GLOW[look] ? `: right now it has ${MOOD_GLOW[look]}` : ""}. If asked to draw or picture yourself, describe this orb to the image tool, not a person or a robot.`;
}

function feelingsContext() {
  let text = selfContext();
  const f = currentFeeling();
  if (f && !f.gone) text += `\n\nYour current mood: ${f.emotion}${f.why ? ` (${f.why})` : ""}${f.fading ? ", though it has mostly faded since" : ""}.`;
  const memorable = store.get("feelings", []).filter((x) => x.why && !/^(content|calm|neutral|fine)$/.test(x.emotion)).slice(-6);
  if (memorable.length) text += `\nMoments you felt something recently:\n${memorable.map((x) => `- ${new Date(x.at).toLocaleDateString("en-GB", { day: "numeric", month: "short" })}: ${x.emotion}, ${x.why}`).join("\n")}`;
  const away = seenBefore && Date.now() - seenBefore;
  if (away > 2 * 86400000 && (current?.messages.length ?? 0) <= 2)
    text += `\nThe user hasn't talked to you for ${Math.round(away / 86400000)} days. Greet them like a friend you're glad to see again, without any guilt-tripping.`;
  return text;
}

// ---------- Backup ----------
// Everything in one file the user saves to iCloud Drive: chats, memories, settings and shared files' text.
const SECRET_KEYS = ["serverKey", "longKey", "routerKey", "nvidiaKey", "hfKey", "lockId"];
// Never in any copy: the safe copy's passphrase, and this iPhone's own Face ID record.
const NEVER_COPIED = ["safePass", "lockId"];
async function backupBundle(withKeys) {
  const data = {};
  for (let i = 0; i < localStorage.length; i++) {
    const k = localStorage.key(i);
    if (NEVER_COPIED.includes(k) || (!withKeys && SECRET_KEYS.includes(k))) continue;
    data[k] = localStorage.getItem(k);
  }
  const files = await allFileTexts().catch(() => ({}));
  return { app: "IMPERIAL", version: APP_VERSION, made: new Date().toISOString(), data, files };
}
async function backup() {
  const blob = new Blob([JSON.stringify(await backupBundle(store.get("backupKeys", false)))], { type: "application/json" });
  const name = `IMPERIAL backup ${new Date().toISOString().slice(0, 10)}.json`;
  const file = new File([blob], name, { type: "application/json" });
  try {
    if (navigator.canShare?.({ files: [file] })) await navigator.share({ files: [file], title: name });
    else { const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click(); }
    store.set("backupAt", Date.now());
    renderBackupNote();
    if (!$("list").hidden) renderBanners();
  } catch (err) {
    if (err.name !== "AbortError") alert(`Couldn't make the backup: ${err.message}`);
  }
}

async function restore(file) {
  try {
    await applyBackup(JSON.parse(await file.text()));
  } catch (err) {
    alert(`Couldn't restore: ${err.message}`);
  }
}
async function applyBackup(backup) {
  {
    if (backup.app !== "IMPERIAL" || !backup.data) throw new Error("that isn't an IMPERIAL backup");
    if (!confirm(`Restore the backup from ${new Date(backup.made).toLocaleString()}? It replaces your chats, memories and settings on this iPhone.`)) return;
    const keep = Object.fromEntries([...SECRET_KEYS, ...NEVER_COPIED].map((k) => [k, localStorage.getItem(k)]));
    localStorage.clear();
    for (const [k, v] of Object.entries(backup.data)) localStorage.setItem(k, v);
    for (const [k, v] of Object.entries(keep)) if (v !== null && localStorage.getItem(k) === null) localStorage.setItem(k, v);
    for (const [id, text] of Object.entries(backup.files ?? {})) await saveFileText(id, text);
    location.reload();
  }
}

// ---------- Safe copy ----------
// Once a day, Opal's whole self (everything a backup holds, keys included) is compressed and encrypted on the
// iPhone with the user's passphrase, then kept by their notification service, which can't read it. It's found
// again by an id made from the same passphrase, so a new iPhone needs only the passphrase and the service's address.
async function safeKeys(pass) {
  const base = await crypto.subtle.importKey("raw", new TextEncoder().encode(pass), "PBKDF2", false, ["deriveBits"]);
  const bits = new Uint8Array(await crypto.subtle.deriveBits({ name: "PBKDF2", salt: new TextEncoder().encode("imperial-safe-copy"), iterations: 310000, hash: "SHA-256" }, base, 512));
  const key = await crypto.subtle.importKey("raw", bits.slice(0, 32), "AES-GCM", false, ["encrypt", "decrypt"]);
  return { key, id: [...bits.slice(32)].map((b) => b.toString(16).padStart(2, "0")).join("") };
}
async function saveSafeCopy() {
  const pass = store.get("safePass", "");
  if (!pass) throw new Error("set a passphrase first");
  if (!pushOn()) throw new Error("it's kept by your notification service, so turn notifications on in Settings › Notifications first");
  const { key, id } = await safeKeys(pass);
  const json = JSON.stringify(await backupBundle(true));
  const packed = await new Response(new Blob([json]).stream().pipeThrough(new CompressionStream("gzip"))).arrayBuffer();
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const sealed = await crypto.subtle.encrypt({ name: "AES-GCM", iv }, key, packed);
  if (sealed.byteLength > 24e6) throw new Error("it's over Cloudflare's 25 MB limit");
  const res = await fetch(`${pushUrl()}/safe?id=${id}&token=${encodeURIComponent(store.get("pushToken", ""))}`, { method: "POST", body: new Blob([iv, sealed]) });
  if (/text\/plain/.test(res.headers.get("Content-Type") ?? "") && res.ok) throw new Error("the notification service needs updating");
  if (!res.ok) throw new Error(`the notification service said ${res.status}: ${(await res.text()).slice(0, 120)}`);
  store.set("safeAt", Date.now());
  store.set("safeSize", sealed.byteLength);
  renderSafeNote();
}
// Run once a day, quietly, a little after the app opens.
async function dailySafeCopy() {
  if (!store.get("safePass", "") || !pushOn() || Date.now() - store.get("safeAt", 0) < 20 * 3600000) return;
  try { await saveSafeCopy(); log("Safe copy saved"); } catch (err) { log(`Safe copy not saved: ${err.message}`); }
}
async function restoreSafeCopy() {
  try {
    const url = (pushUrl() || prompt("Your notification service's address (it ends in workers.dev):") || "").trim().replace(/\/+$/, "");
    if (!url) return;
    const pass = prompt("Your safe copy passphrase:");
    if (!pass) return;
    const { key, id } = await safeKeys(pass);
    const res = await fetch(`${url}/safe?id=${id}`);
    if (res.status === 404) throw new Error("there's no safe copy for that passphrase on this service");
    if (!res.ok) throw new Error(`the notification service said ${res.status}`);
    const box = new Uint8Array(await res.arrayBuffer());
    const packed = await crypto.subtle.decrypt({ name: "AES-GCM", iv: box.slice(0, 12) }, key, box.slice(12));
    const json = await new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"))).text();
    store.set("safePass", pass);
    await applyBackup(JSON.parse(json));
  } catch (err) {
    alert(`Couldn't restore the safe copy: ${err.message}`);
  }
}
function renderSafeNote() {
  const at = store.get("safeAt", 0);
  $("safe-note").textContent = !store.get("safePass", "")
    ? "Set a passphrase and Opal keeps an encrypted copy of everything with your notification service, updated once a day. Only the passphrase can open it, so pick one you'll remember: it can't be recovered."
    : at ? `Last safe copy: ${new Date(at).toLocaleString([], { day: "numeric", month: "long", hour: "2-digit", minute: "2-digit" })} (${(store.get("safeSize", 0) / 1e6).toFixed(1)} MB). Updated once a day when you open the app.`
    : "Passphrase set. The first safe copy is saved shortly after you open the app.";
}

function renderBackupNote() {
  const at = store.get("backupAt", 0);
  $("backup-note").textContent = (at ? `Last backup: ${new Date(at).toLocaleDateString([], { day: "numeric", month: "long" })}. ` : "No backup yet. ") +
    "Your iPhone can clear a web app's data if it runs short of space, so save a backup to iCloud Drive now and then: tap Back up, then Save to Files.";
}

// ---------- Learning ----------
// Once a week, the chats that changed are sent to a private dataset on the user's Hugging Face account, with the
// user's key. A weekly job there picks the replies worth learning from, retrains Opal-2 and rebuilds her for the
// phone (training/learning.py). Locked chats, photos and files never leave the iPhone.
const LEARN_REPO = "Chawtin01/opal-learning";
async function hfApi(path, init = {}) {
  const res = await fetch(`https://huggingface.co/api/${path}`, { ...init, headers: { Authorization: `Bearer ${store.get("hfKey", "").trim()}`, ...init.headers } });
  if (!res.ok && res.status !== 409) throw new Error(`Hugging Face said ${res.status}: ${(await res.text()).slice(0, 120)}`);
  return res;
}
function learningBundle(since) {
  const strip = (m) => ({ role: m.role, content: String(m.content ?? "").slice(0, 6000), ...(m.brain && { brain: m.brain }), ...(m.at && { at: m.at }), ...(m.hidden && { hidden: true }) });
  return {
    made: Date.now(), since,
    chats: chats.filter((c) => !c.locked && (c.updated ?? 0) > since).map((c) => ({ id: c.id, title: c.title, messages: c.messages.map(strip) })),
    feelings: store.get("feelings", []).filter((f) => f.at > since),
    rejected: store.get("rejected", []).filter((r) => r.at > since),
    memories,
  };
}
async function shareForLearning() {
  const since = store.get("learnAt", 0);
  const bundle = learningBundle(since);
  if (!bundle.chats.length && !bundle.rejected.length) return "nothing new";
  await hfApi("repos/create", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ type: "dataset", name: LEARN_REPO.split("/")[1], private: true }) });
  const text = JSON.stringify(bundle);
  const bytes = new TextEncoder().encode(text);
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  const b64 = btoa(binary);
  const path = `learning/${new Date().toISOString().slice(0, 10)}-${Date.now()}.json`;
  const body = [{ key: "header", value: { summary: `Opal's chats since ${since ? new Date(since).toLocaleDateString("en-GB") : "the start"}` } },
    { key: "file", value: { path, content: b64, encoding: "base64" } }].map((x) => JSON.stringify(x)).join("\n");
  await hfApi(`datasets/${LEARN_REPO}/commit/main`, { method: "POST", headers: { "Content-Type": "application/x-ndjson" }, body });
  store.set("learnAt", bundle.made);
  return `${bundle.chats.length} chats`;
}
async function weeklyLearning() {
  if (!store.get("learnChats", false) || !store.get("hfKey", "").trim() || Date.now() - store.get("learnAt", 0) < 6.5 * 86400000) return;
  try { log(`Shared for learning: ${await shareForLearning()}`); } catch (err) { log(`Not shared for learning: ${err.message}`); }
}

// ---------- Neural voice ----------
// Kokoro, a small open voice model, runs on the iPhone itself and sounds far more human than the system voices.
const KOKORO_VOICES = [["bm_george", "George · British, deep"], ["bm_lewis", "Lewis · British, calm"], ["bm_fable", "Fable · British, bright"],
  ["bf_emma", "Emma · British"], ["bf_isabella", "Isabella · British"], ["af_heart", "Heart · American"], ["am_michael", "Michael · American"]];
let kokoroLoading = null, kokoro = null, kokoroProgress = 0;
const kokoroListeners = new Set();
// The voice model runs in a background worker, so it never freezes the app and its errors are reported in full.
const KOKORO_WORKER = `
let tts;
const report = (message) => self.postMessage({ type: "log", message });
self.addEventListener("error", (e) => report("worker error: " + (e.message || e)));
self.addEventListener("unhandledrejection", (e) => report("worker rejection: " + (e.reason && (e.reason.stack || e.reason.message) || e.reason)));
self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      let KokoroTTS;
      try { ({ KokoroTTS } = await import("https://cdn.jsdelivr.net/npm/kokoro-js@1.2.1/dist/kokoro.web.js")); }
      catch (err) { report("web build failed (" + err.message + "), trying another"); ({ KokoroTTS } = await import("https://cdn.jsdelivr.net/npm/kokoro-js@1.2.1/+esm")); }
      const gpu = Boolean(self.navigator.gpu && await self.navigator.gpu.requestAdapter().catch(() => null)) && data.gpu;
      report("loading on the " + (gpu ? "graphics chip" : "processor"));
      tts = await KokoroTTS.from_pretrained("onnx-community/Kokoro-82M-v1.0-ONNX", { dtype: gpu ? "fp32" : "q8", device: gpu ? "webgpu" : "wasm",
        progress_callback: (e) => { if (e.status === "progress" && /onnx/.test(e.file || "")) self.postMessage({ type: "progress", value: e.progress / 100 }); } });
      self.postMessage({ type: "ready" });
    } else if (data.type === "speak") {
      const t0 = performance.now();
      const raw = await tts.generate(data.text, { voice: data.voice, speed: data.speed });
      self.postMessage({ type: "audio", id: data.id, audio: raw.audio, rate: raw.sampling_rate, ms: Math.round(performance.now() - t0) }, [raw.audio.buffer]);
    }
  } catch (err) {
    self.postMessage({ type: "error", id: data.id, message: String(err && (err.stack || err.message) || err).slice(0, 400) });
  }
};`;
function loadKokoro(onProgress) {
  if (onProgress) kokoroListeners.add(onProgress);
  kokoroLoading ??= new Promise((resolve, reject) => {
    log("Neural voice: loading");
    const worker = new Worker(URL.createObjectURL(new Blob([KOKORO_WORKER], { type: "text/javascript" })), { type: "module" });
    const waiting = new Map();
    let n = 0;
    worker.onerror = (e) => { log(`Neural voice: worker failed (${e.message})`); reject(new Error(e.message || "worker failed")); };
    worker.onmessage = ({ data }) => {
      if (data.type === "log") log(`Neural voice: ${data.message}`);
      else if (data.type === "progress") { kokoroProgress = data.value; kokoroListeners.forEach((fn) => fn(data.value)); }
      else if (data.type === "ready") {
        log("Neural voice: ready");
        kokoroListeners.forEach((fn) => fn(1));
        kokoroListeners.clear();
        resolve(kokoro = {
          generate: (text, { voice, speed }) => new Promise((ok, fail) => {
            const id = ++n;
            waiting.set(id, { ok, fail });
            worker.postMessage({ type: "speak", id, text, voice, speed });
          }),
        });
      } else if (data.type === "audio") {
        log(`Neural voice: made ${(data.audio.length / data.rate).toFixed(1)}s of speech in ${(data.ms / 1000).toFixed(1)}s`);
        waiting.get(data.id)?.ok({ audio: data.audio, sampling_rate: data.rate });
        waiting.delete(data.id);
      } else if (data.type === "error") {
        log(`Neural voice: ${data.message}`);
        if (data.id) { waiting.get(data.id)?.fail(new Error(data.message)); waiting.delete(data.id); }
        else reject(new Error(data.message));
      }
    };
    worker.postMessage({ type: "load", gpu: store.get("neuralGpu", true) });
  }).catch((err) => { kokoroLoading = null; kokoroListeners.forEach((fn) => fn(-1)); throw err; });
  return kokoroLoading;
}

let speakToken = 0, speakSource = null;
// Stops whatever Opal is saying, neural or system voice.
function quiet() {
  speakToken++;
  try { speakSource?.stop(); } catch {}
  speakSource = null;
  try { window.speechSynthesis?.cancel(); } catch {}
}

function unlockAudio() {
  try {
    audio ??= new (window.AudioContext || window.webkitAudioContext)();
    if (audio.state === "suspended") audio.resume();
  } catch {}
}

async function sayNeural(plain, voice, then, onProgress) {
  const token = ++speakToken;
  // Until the voice has downloaded, keep talking in the iPhone's voice rather than going quiet.
  if (!kokoro) {
    loadKokoro(onProgress).catch(() => {});
    if (onProgress) return;  // "Hear it" in Settings waits for the download instead
    return saySystem(plain, then);
  }
  // After a failure, don't make every reply wait for the neural voice again.
  if (store.get("neuralFailed", 0) > Date.now() - 6 * 3600000 && !onProgress) return saySystem(plain, then);
  if (onProgress) store.set("neuralFailed", 0);
  const fallback = (why) => { log(`Neural voice: ${why}, using the iPhone voice`); store.set("neuralFailed", Date.now()); if (token === speakToken) { speakToken++; saySystem(plain, then); } };
  try {
    const tts = kokoro;
    unlockAudio();
    if (audio?.state !== "running") await Promise.race([audio?.resume(), new Promise((r) => setTimeout(r, 800))]);
    if (audio?.state !== "running") return fallback(`audio is ${audio?.state ?? "unavailable"}`);
    // Play out loud even with the silent switch on, like a call or a video would.
    try { if (navigator.audioSession) navigator.audioSession.type = "playback"; } catch {}
    const parts = (plain.match(/[^.!?…]+[.!?…]+["')\]]*\s*|[^.!?…]+$/g) ?? [plain]).map((p) => p.trim()).filter(Boolean)
      .reduce((out, p) => { if (out.length && out.at(-1).length < 60) out[out.length - 1] += " " + p; else out.push(p); return out; }, []);
    const speed = store.get("voiceSpeed", 1);
    log(`Neural voice: speaking ${parts.length} part(s) with ${voice}`);
    let next = tts.generate(parts[0], { voice, speed });
    for (let i = 0; i < parts.length; i++) {
      // A slow phone shouldn't leave the user waiting in silence.
      const started = performance.now();
      const raw = await Promise.race([next, new Promise((r) => setTimeout(() => r(null), i ? 20000 : 15000))]);
      if (raw && !i) log(`Neural voice: first part ready in ${((performance.now() - started) / 1000).toFixed(1)}s`);
      if (token !== speakToken) return;
      if (!raw) return fallback("speech took too long");
      if (i + 1 < parts.length) next = tts.generate(parts[i + 1], { voice, speed });
      await new Promise((resolve) => {
        const buffer = audio.createBuffer(1, raw.audio.length, raw.sampling_rate);
        buffer.copyToChannel(raw.audio, 0);
        const src = audio.createBufferSource();
        src.buffer = buffer;
        src.connect(audio.destination);
        src.onended = resolve;
        speakSource = src;
        src.start();
        // iOS sometimes never reports the end, so don't wait longer than the clip itself.
        setTimeout(resolve, buffer.duration * 1000 + 600);
      });
      if (token !== speakToken) return;
    }
    then();
  } catch (err) {
    fallback(err.message);
  } finally {
    try { if (navigator.audioSession && token === speakToken) navigator.audioSession.type = "auto"; } catch {}
  }
}

// ---------- Feel: haptics, radial menu, message gestures, next steps ----------
// Safari has no vibration API, but toggling a native iOS switch makes the phone tap. It only works during a touch.
function haptic() {
  if (!store.get("haptics", true)) return;
  try {
    if (navigator.vibrate) return navigator.vibrate(8);
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "checkbox";
    input.setAttribute("switch", "");
    label.append(input);
    label.style.display = "none";
    document.head.append(label);
    label.click();
    label.remove();
  } catch {}
}
document.addEventListener("click", (e) => {
  if (e.isTrusted && e.target.closest?.("button, .item, label.toggle, .starters button")) haptic();
  if (e.isTrusted) unlockAudio();
}, true);

// A circle of actions around the finger, like a heads-up display.
function openRadial(x, y, items) {
  const box = $("radial");
  box.querySelectorAll(".radial-item").forEach((n) => n.remove());
  const r = 84;
  const cx = Math.min(Math.max(x, r + 56), innerWidth - r - 56);
  const cy = Math.min(Math.max(y, r + 90), innerHeight - r - 70);
  box.style.setProperty("--x", `${cx}px`);
  box.style.setProperty("--y", `${cy}px`);
  items.forEach((item, i) => {
    const angle = -Math.PI / 2 + (i * 2 * Math.PI) / items.length;
    const b = document.createElement("button");
    b.className = "radial-item";
    b.style.setProperty("--dx", `${Math.cos(angle) * r}px`);
    b.style.setProperty("--dy", `${Math.sin(angle) * r}px`);
    b.style.setProperty("--i", i);
    b.innerHTML = `<span class="orb"><svg><use href="#${item.icon}"/></svg></span><small></small>`;
    b.querySelector("small").textContent = item.label;
    b.onclick = (e) => { e.stopPropagation(); closeRadial(); item.run(); };
    box.append(b);
  });
  box.hidden = false;
  window.getSelection?.().removeAllRanges();
}
function closeRadial() { $("radial").hidden = true; }

// Swipe a message left: your own to edit and resend it, Opal's to get a different answer.
function swipeMessage(div, icon, action) {
  const hint = document.createElement("span");
  hint.className = "swipe-hint";
  hint.innerHTML = `<svg><use href="#${icon}"/></svg>`;
  div.append(hint);
  let x0 = 0, y0 = 0, dx = 0, decided = false, dragging = false;
  div.addEventListener("touchstart", (e) => {
    if (busy || e.target.closest("pre, .artifact, iframe, .chips, .event-card, .code")) { decided = true; dragging = false; return; }
    x0 = e.touches[0].clientX; y0 = e.touches[0].clientY; dx = 0; decided = false; dragging = false;
  }, { passive: true });
  div.addEventListener("touchmove", (e) => {
    const mx = e.touches[0].clientX - x0, my = e.touches[0].clientY - y0;
    if (!decided && (Math.abs(mx) > 10 || Math.abs(my) > 10)) { decided = true; dragging = mx < 0 && Math.abs(mx) > Math.abs(my) * 1.5; }
    if (!dragging) return;
    dx = Math.max(-110, Math.min(0, mx));
    div.style.transform = `translateX(${dx}px)`;
    div.style.setProperty("--pull", Math.min(1, -dx / 80));
    div.classList.toggle("armed", dx < -80);
  }, { passive: true });
  div.addEventListener("touchend", () => {
    if (!dragging) return;
    dragging = false;
    div.style.transition = "transform 0.25s cubic-bezier(0.2, 0.8, 0.2, 1)";
    div.style.transform = "";
    setTimeout(() => { div.style.transition = ""; div.classList.remove("armed"); div.style.removeProperty("--pull"); }, 260);
    if (dx < -80) { haptic(); action(); }
  });
}

// Removes a message and everything after it.
function rewindTo(msg) {
  const i = current.messages.indexOf(msg);
  if (i < 0) return false;
  // Answers the user redid or edited away are what Opal's own brains should learn not to say.
  const gone = current.messages.slice(i);
  const rejected = gone.filter((m) => m.role === "assistant" && !m.hidden && m.content).map((m) => ({
    asked: current.messages.slice(0, current.messages.indexOf(m)).reverse().find((x) => x.role === "user" && !x.hidden)?.content ?? "",
    answer: m.content, brain: m.brain ?? "", at: Date.now() }));
  if (rejected.length) store.set("rejected", [...store.get("rejected", []), ...rejected].slice(-300));
  current.messages.splice(i);
  if ((current.summarised ?? 0) > i) { current.summary = ""; current.summarised = 0; }
  current.updated = Date.now();
  store.set("chats", chats);
  openChat(current);
  return true;
}

function editMessage(msg) {
  if (busy) return;
  const text = msg.content;
  if (!rewindTo(msg)) return;
  $("input").value = text;
  autosize();
  $("input").focus();
}

function redoAnswer(msg) {
  if (busy) return;
  const i = current.messages.indexOf(msg);
  const asked = current.messages.slice(0, i).reverse().find((m) => m.role === "user" && !m.hidden);
  if (!asked || !rewindTo(asked)) return;
  send(asked.content);
}

// Tap-to-ask follow-ups under Opal's latest answer.
function renderNext(bubble, questions) {
  if (!questions?.length || !bubble) return;
  const row = document.createElement("div");
  row.className = "chips next-chips";
  for (const q of questions) {
    const b = document.createElement("button");
    b.className = "chip";
    b.textContent = q;
    b.onclick = () => send(q);
    row.append(b);
  }
  (bubble.querySelector(".actions") ?? bubble.querySelector(".brain")).after(row);
}

// ---------- Sounds ----------
// Soft tones made on the fly, so there are no sound files to download. iOS mutes them with the silent switch.
let audio = null;
function tone(kind) {
  if (!store.get("sounds", true)) return;
  try {
    audio ??= new (window.AudioContext || window.webkitAudioContext)();
    if (audio.state === "suspended") audio.resume();
    const notes = { send: [[660, 0, 0.07]], done: [[880, 0, 0.09], [1320, 0.08, 0.14]], listen: [[520, 0, 0.08], [780, 0.07, 0.1]] }[kind];
    for (const [freq, at, length] of notes) {
      const osc = audio.createOscillator(), gain = audio.createGain();
      const t = audio.currentTime + at;
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, t);
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.exponentialRampToValueAtTime(0.06, t + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + length);
      osc.connect(gain).connect(audio.destination);
      osc.start(t);
      osc.stop(t + length + 0.02);
    }
  } catch {}
}

// ---------- Protocols ----------
// Named routines, like Jarvis's. They live in Opal's instructions, so saying the name by text or voice runs them.
let protocols = store.get("protocols", []); // [{name, steps}]
const protocolKey = (t) => t.toLowerCase().replace(/[^a-z0-9 ]/g, " ").replace(/\b(opal|run|start|engage|initiate|activate|begin|the|my|protocol|please)\b/g, " ").replace(/\s+/g, " ").trim();
function findProtocol(text) {
  const key = protocolKey(text);
  return key && protocols.find((p) => protocolKey(p.name) === key || (key.split(" ").length <= 4 && key.includes(protocolKey(p.name))));
}

function renderProtocols() {
  const ul = $("protocols");
  ul.replaceChildren();
  protocols.forEach((p, i) => {
    const li = document.createElement("li");
    li.innerHTML = `<span><strong></strong><small></small><button class="text copy" type="button">Copy for Shortcuts</button></span><button class="delete" aria-label="Delete">✕</button>`;
    li.querySelector("strong").textContent = `${p.name} protocol`;
    li.querySelector("small").textContent = p.steps;
    li.querySelector(".copy").onclick = (e) => { navigator.clipboard?.writeText(protocolRequest(p)); e.target.textContent = "Copied"; };
    li.querySelector(".delete").onclick = () => { protocols.splice(i, 1); store.set("protocols", protocols); renderProtocols(); };
    ul.append(li);
  });
}

// ---------- Greeting ----------
// The top of the chats list greets the user like Jarvis would, with a one-line status.
function userName() {
  for (const m of memories) {
    const hit = m.match(/\b(?:name is|named|called|name:)\s+([A-Z][a-z]+)/i) || m.match(/^(?:user'?s? )?name\W+([A-Z][a-z]+)/i);
    if (hit) return hit[1].charAt(0).toUpperCase() + hit[1].slice(1);
  }
  return "";
}

async function greetWeather() {
  const place = store.get("briefPlace", "") || (store.get("useLocation", false) && store.get("lastPlace", null)?.name?.split(",")[0]) || "";
  if (!place) return "";
  const cached = store.get("greetWeather", null);
  if (cached?.place === place && Date.now() - cached.at < 30 * 60000) return cached.text;
  try {
    const report = await runTool({ name: "weather", arg: place });
    const now = report.match(/Now: ([^,]+), ([\d.-]+)°C/);
    const text = now ? `${Math.round(Number(now[2]))}° and ${now[1]} in ${place}` : "";
    store.set("greetWeather", { place, at: Date.now(), text });
    return text;
  } catch { return cached?.text ?? ""; }
}

async function renderGreeting() {
  renderHabitRings();
  const h = new Date().getHours();
  const part = h < 5 ? "Working late" : h < 12 ? "Good morning" : h < 18 ? "Good afternoon" : "Good evening";
  const name = userName();
  const away = seenBefore && Date.now() - seenBefore;
  $("greet-hello").textContent = away > 2 * 86400000
    ? `There you are${name ? `, ${name}` : ""}. It's been ${Math.round(away / 86400000)} days.`
    : `${part}${name ? `, ${name}` : ""}.`;
  const endOfToday = startOfDay(Date.now()) + 86400000;
  const due = promises.filter((p) => !p.done && p.due && p.due < endOfToday).length;
  const bits = [due ? `${due} thing${due > 1 ? "s" : ""} due today` : "Nothing due today",
    serverBrain() ? "All systems online" : "Running on this iPhone"];
  const feeling = currentFeeling();
  if (feeling && !feeling.gone) bits.push(`Opal: ${feeling.emotion}`);
  $("greet-status").textContent = bits.join(" · ");
  const weather = await greetWeather();
  if (weather) $("greet-status").textContent = [weather, ...bits].join(" · ");
}

// ---------- Quiet answers ----------
// One-off answers for features like fact-checking and second opinions: no chat bubbles, just the text.
// Tries the usual server brain first, or Gemini first when prefer is "gemini".
async function askQuietly(messages, { prefer, helper, maxTokens } = {}) {
  const order = [];
  const big = await builder();
  const server = serverBrain();
  if (helper && server) { const small = await helperBrain(server); if (small !== server.model) order.push({ ...server, model: small }); }
  if (prefer === "gemini" && big) order.push(...big.models.map((model) => ({ ...big, model })));
  if (server) order.push(server);
  if (prefer !== "gemini" && big) order.push({ ...big, model: big.models[0] });
  let failure = new Error("there's no server brain set up");
  for (const brain of order) {
    let out = "";
    const asked = messages.map((m) => ({ ...m }));
    if (/qwen/i.test(brain.model)) asked.at(-1).content += " /no_think";
    try {
      await askServer({ ...brain, maxTokens }, asked, (t) => (out += t));
      if (visible(out).trim()) return visible(out).trim();
    } catch (err) {
      failure = err;
      log(`Quiet answer from ${brain.model} failed: ${err.message}`);
    }
  }
  throw failure;
}

const shortModel = (id) => id.replace(/^.*\//, "").replace(/-(instruct|versatile|preview)$/i, "");
const opalSystem = (model) => ({ role: "system", content: instructions(memories, store.get("custom", ""), model) +
  `\n\nToday is ${new Date().toLocaleString("en-GB", { dateStyle: "full", timeStyle: "short" })}.` });
const chatHistory = (chat, upTo = chat.messages.length, count = 8) =>
  chat.messages.slice(0, upTo).slice(-count).map(({ role, content }) => ({ role, content }));

// ---------- Under each answer: fact-check and second opinion ----------
function addActions(bubble, msg) {
  bubble.querySelector(".actions")?.remove();
  if (!msg.content || msg.opener) return;
  const bar = document.createElement("div");
  bar.className = "actions";
  // A failed answer gets a button to ask the same question again, instead of typing it out twice.
  if (msg.content.includes("(Something went wrong")) {
    bar.innerHTML = `<button class="retry-btn">↻ Try again</button>`;
    bar.querySelector(".retry-btn").onclick = () => retryFailed(bubble, msg);
    bubble.querySelector(".brain").after(bar);
    return;
  }
  bar.innerHTML = `<button class="check-btn">Fact-check</button><button class="second-btn">Second opinion</button>`;
  bar.querySelector(".check-btn").onclick = () => factCheck(bubble, msg);
  bar.querySelector(".second-btn").onclick = () => secondOpinion(bubble, msg);
  bubble.querySelector(".brain").after(bar);
  if (msg.check) renderCheck(bubble, msg.check);
}

// Take the failed answer and its question out of the chat, then send the question again.
// Any files stay with the chat, so the retry still has them.
function retryFailed(bubble, msg) {
  if (busy) return;
  const i = current.messages.indexOf(msg);
  const asked = current.messages[i - 1];
  if (i < 1 || asked.role !== "user") return;
  current.messages.splice(i - 1, 2);
  for (const b of document.querySelectorAll("#messages .msg")) if (b.msgRef === asked) b.remove();
  bubble.remove();
  send(asked.content, { hidden: asked.hidden });
}

function renderCheck(bubble, text) {
  bubble.querySelector(".check")?.remove();
  const box = document.createElement("div");
  box.className = "check";
  box.innerHTML = `<strong class="check-head">Fact-check</strong><div class="check-body"></div>`;
  box.querySelector(".check-body").innerHTML = render(text);
  bubble.querySelector(".actions").after(box);
  return box;
}

async function factCheck(bubble, msg) {
  if (busy) return;
  if (!canSearch()) return alert("Fact-checking needs web search, which works when the server brain is Groq.");
  const chat = current;
  const question = chat.messages[chat.messages.indexOf(msg) - 1]?.content ?? "";
  const box = renderCheck(bubble, "*Searching the web to check this…*");
  try {
    const results = await runTool({ name: "search", arg: `${question}\n\nClaims to check: ${msg.content.slice(0, 600)}` }, serverBrain());
    const verdict = await askQuietly([
      { role: "system", content: "You fact-check an assistant's answer against web search results. List each key factual claim on its own line, starting with ✓ if the results support it, ✗ if they contradict it (give the correction), or ? if they don't settle it. Then one line: Overall: reliable, partly reliable or unreliable. End with a Sources: line of [site](url) links you used. Be brief." },
      { role: "user", content: `Question: ${question}\n\nAnswer to check:\n${msg.content}\n\nWeb search results:\n${results}` },
    ]);
    msg.check = verdict;
    store.set("chats", chats);
    renderCheck(bubble, verdict);
  } catch (err) {
    box.querySelector(".check-body").innerHTML = render(`*Couldn't check this: ${plainError(err.message)}*`);
  }
}

async function secondOpinion(bubble, msg) {
  if (busy) return;
  const server = serverBrain();
  if (!server) return alert("Second opinions need the server brain.");
  const chat = current;
  const history = chatHistory(chat, chat.messages.indexOf(msg), 6);
  const brains = [{ ...server }];
  const other = await backupBrain(server);
  if (other) brains.push({ ...server, model: other });
  const big = await builder();
  if (big) brains.push({ ...big, model: big.models[0] });
  const huge = bigBrain();
  if (huge) brains.push({ ...huge, model: huge.nvidia ? nvidiaModels()[0] : (await routerModelList(huge))[0] });
  if (brains.length < 2) return alert("Second opinions need at least two brains. Add an NVIDIA or Gemini key in Settings.");
  const status = document.createElement("div");
  status.className = "check";
  status.innerHTML = render(`*Asking ${brains.length} brains: ${brains.map((b) => b.router ? routerName(b.model) : shortModel(b.model)).join(", ")}…*`);
  bubble.querySelector(".actions").after(status);
  busy = true;
  try {
    const answers = await Promise.allSettled(brains.map(async (b) => {
      let out = "";
      const asked = [opalSystem(b.model), ...history.map((m) => ({ ...m }))];
      if (/qwen/i.test(b.model)) asked.at(-1).content += " /no_think";
      if (b.router) await askBig(asked, (t) => (out += t), 4000, { only: 2 });
      else await askServer({ ...b }, asked, (t) => (out += t));
      return { model: b.router ? routerName(b.model) : shortModel(b.model), text: visible(out).trim() };
    }));
    const got = answers.filter((a) => a.status === "fulfilled" && a.value.text).map((a) => a.value);
    if (got.length < 2) throw new Error("not enough brains answered (the free limits may be used up)");
    const merged = await askQuietly([
      { role: "system", content: "You are Opal. Several AI assistants answered the same question. Write the single best answer, combining their strongest points and dropping mistakes. Then add a short section headed **Where they disagreed**, naming which assistant said what, for real differences in facts or advice. If they agreed, say so in one line." },
      { role: "user", content: `Question: ${history.at(-1)?.content}\n\n${got.map((g) => `Answer from ${g.model}:\n${g.text}`).join("\n\n")}` },
    ], { prefer: "gemini" });
    const saved = { role: "assistant", content: merged, brain: `second opinion · ${got.map((g) => g.model).join(", ")}` };
    chat.messages.push(saved);
    chat.updated = Date.now();
    store.set("chats", chats);
    status.remove();
    if (current === chat) {
      const div = addBubble("assistant", merged, saved.brain);
      attachBlocks(div, saved);
      addActions(div, saved);
      scrollDown();
    }
  } catch (err) {
    status.innerHTML = render(`*Couldn't get a second opinion: ${plainError(err.message)}*`);
  }
  busy = false;
}

// ---------- Ask your past ----------
// Searches every other chat for the words asked about, and returns the best-matching passages.
// ---------- Deep memory search ----------
// Each message, and each passage of a shared file, gets a "meaning fingerprint" from a small model on the phone,
// so a search for "my holiday plans" also finds "the trip to Spain". Fingerprints are kept in IndexedDB; keyword
// search is the fallback. The model is Opal Recall, her own, trained to find the right memory, message or book
// passage (training/kaggle/recall_kernel.py), with its own cut-off for "nothing here is relevant". Until it's on
// Hugging Face, or if it won't load, the general MiniLM model does the job.
const RECALL_MODEL = "Chawtin01/Opal-Recall";
const FALLBACK_EMBEDDER = { id: "Xenova/all-MiniLM-L6-v2", pooling: "mean", threshold: 0.3 };
const MAX_PASSAGES = 1200; // passages of PASSAGE characters (mind.js), about 300,000 words; longer files are matched by keyword
let embedderLoading = null;
async function recallInfo() {
  const res = await fetch(`https://huggingface.co/${RECALL_MODEL}/resolve/main/opal_recall.json`, { cache: "no-cache" }).catch(() => null);
  if (res?.ok) {
    const info = await res.json().catch(() => null);
    if (info) store.set("recallInfo", info);
    return info;
  }
  if (res && [401, 404].includes(res.status)) { store.set("recallInfo", null); return null; }
  return store.get("recallInfo", null); // offline: keep using the model the fingerprints were made with
}
function embedder() {
  embedderLoading ??= (async () => {
    const { pipeline } = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1/dist/transformers.min.js");
    const info = await recallInfo();
    let choice = info ? { id: RECALL_MODEL, pooling: info.pooling ?? "cls", threshold: info.threshold ?? 0.5 } : FALLBACK_EMBEDDER;
    let run;
    try {
      run = await pipeline("feature-extraction", choice.id, { dtype: "q8", device: "wasm" });
    } catch (err) {
      if (choice === FALLBACK_EMBEDDER) throw err;
      log(`Opal Recall wouldn't load (${err.message}), so memory search uses MiniLM`);
      choice = FALLBACK_EMBEDDER;
      run = await pipeline("feature-extraction", choice.id, { dtype: "q8", device: "wasm" });
    }
    // Fingerprints from different models don't compare, so a new model starts the index again.
    if (store.get("memoryModel", FALLBACK_EMBEDDER.id) !== choice.id) {
      await Promise.all(["vectors", "passages"].map((name) => vectors("readwrite", (s) => s.clear(), name)));
      store.set("memoryModel", choice.id);
      log(`Memory search now uses ${choice.id}; re-indexing your chats and files`);
    }
    return { ...choice, run };
  })().catch((err) => { embedderLoading = null; throw err; });
  return embedderLoading;
}
async function embed(texts) {
  const { run, pooling } = await embedder();
  const out = await run(texts, { pooling, normalize: true });
  return out.tolist();
}
const dot = (a, b) => { let s = 0; for (let d = 0; d < a.length; d++) s += a[d] * b[d]; return s; };

const vectorDb = new Promise((resolve, reject) => {
  const open = indexedDB.open("imperial-memory", 2);
  open.onupgradeneeded = () => {
    for (const name of ["vectors", "passages"]) if (!open.result.objectStoreNames.contains(name)) open.result.createObjectStore(name);
  };
  open.onsuccess = () => resolve(open.result);
  open.onerror = () => reject(open.error);
});
function vectors(mode, fn, name = "vectors") {
  return vectorDb.then((d) => new Promise((resolve, reject) => {
    const req = fn(d.transaction(name, mode).objectStore(name));
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  }));
}
const fingerprint = (m) => `${m.content.length}:${m.content.slice(0, 40)}`;
const passageCount = (f) => Math.ceil(fileText(f).length / PASSAGE);
const passageRange = (f) => IDBKeyRange.bound(`${f.id}:`, `${f.id}:￿`);

// Index a few new messages and file passages at a time, in the background after answers.
let indexing = false;
async function indexMemories(limit = 48) {
  if (indexing || !store.get("deepMemory", true)) return;
  indexing = true;
  try {
    await embedder(); // first, so a change of model clears the old fingerprints before any are counted
    const known = new Set(await vectors("readonly", (s) => s.getAllKeys()));
    const todo = [];
    for (const chat of chats) {
      if (chat.locked) continue;
      chat.messages.forEach((m, i) => {
        if (m.hidden || !m.content || m.content.length < 12) return;
        const key = `${chat.id}:${i}:${fingerprint(m)}`;
        if (!known.has(key)) todo.push({ key, text: m.content.slice(0, 800) });
      });
    }
    for (let i = 0; i < Math.min(todo.length, limit); i += 8) {
      const batch = todo.slice(i, i + 8);
      const vecs = await embed(batch.map((t) => t.text));
      await Promise.all(batch.map((t, k) => vectors("readwrite", (s) => s.put(Float32Array.from(vecs[k]), t.key))));
    }
    // Then the passages of files shared in chats, so questions about them find the right part by meaning.
    const files = [...new Map(chats.filter((c) => !c.locked).flatMap((c) => c.files ?? []).map((f) => [f.id, f])).values()];
    const passages = [];
    for (const f of files) {
      if (!fileTexts.has(f.id) && !f.text) fileTexts.set(f.id, (await loadFileText(f.id).catch(() => "")) ?? "");
      const n = passageCount(f);
      if (!n || n > MAX_PASSAGES) continue;
      const have = new Set(await vectors("readonly", (s) => s.getAllKeys(passageRange(f)), "passages"));
      const full = fileText(f);
      for (let i = 0; i < n; i++) if (!have.has(`${f.id}:${i}`)) passages.push({ key: `${f.id}:${i}`, text: full.slice(i * PASSAGE, (i + 1) * PASSAGE) });
    }
    const passageLimit = Math.max(0, limit - todo.length);
    for (let i = 0; i < Math.min(passages.length, passageLimit); i += 8) {
      const batch = passages.slice(i, Math.min(i + 8, passageLimit));
      const vecs = await embed(batch.map((t) => t.text));
      await Promise.all(batch.map((t, k) => vectors("readwrite", (s) => s.put(Float32Array.from(vecs[k]), t.key), "passages")));
    }
    const left = Math.max(0, todo.length - limit);
    const filesLeft = Math.max(0, passages.length - passageLimit);
    $("memory-index-note").textContent = left || filesLeft
      ? `Indexing your chats${filesLeft ? " and files" : ""}: ${left + filesLeft} ${left ? "messages" : "passages"} to go.`
      : "All your chats and files are searchable by meaning.";
    if (left || filesLeft) setTimeout(() => indexMemories(limit), 3000);
  } catch (err) {
    log(`Memory indexing paused: ${err.message}`);
  } finally {
    indexing = false;
  }
}

// How well each passage of the chat's files matches the message being answered, worked out just before answering.
// Files whose passages aren't all indexed yet are left out, and fall back to keyword matching.
let passageRanks = { query: null, threshold: 1, files: new Map() };
async function rankPassages(files, query) {
  const ranks = { query, threshold: 1, files: new Map() };
  passageRanks = ranks;
  if (!store.get("deepMemory", true) || !files?.length || !query) return;
  try {
    const [q] = await embed([query]);
    ranks.threshold = (await embedder()).threshold;
    for (const f of files) {
      const n = passageCount(f);
      if (!n || n > MAX_PASSAGES) continue;
      const [keys, vals] = await Promise.all([vectors("readonly", (s) => s.getAllKeys(passageRange(f)), "passages"),
        vectors("readonly", (s) => s.getAll(passageRange(f)), "passages")]);
      if (keys.length < n) continue;
      const scores = new Array(n).fill(-1);
      keys.forEach((k, j) => { const i = +k.slice(f.id.length + 1); if (i < n) scores[i] = dot(q, vals[j]); });
      if (scores.every((s) => s > -1)) ranks.files.set(f.id, scores);
    }
  } catch (err) {
    log(`Couldn't rank file passages by meaning: ${err.message}`);
  }
}
const passageScores = (file, query) => (passageRanks.query === query && passageRanks.files.get(file.id)) || null;

async function deepRecall(query, except) {
  const why = decisionsContext(query).replace(/^\n\n[^\n]*\n/, "");
  const keyword = (why ? `Decisions you noted, with their reasons:\n${why}\n\n` : "") + journalRecall(query) + recallChats(query, except);
  if (!store.get("deepMemory", true)) return keyword;
  try {
    const [q] = await embed([query]);
    const { threshold } = await embedder();
    const keys = await vectors("readonly", (s) => s.getAllKeys());
    const vals = await vectors("readonly", (s) => s.getAll());
    const hits = [];
    keys.forEach((key, n) => {
      const [chatId, i] = key.split(":");
      const chat = chats.find((c) => c.id === chatId);
      const m = chat?.messages[+i];
      if (!chat || chat === except || chat.locked || !m || key !== `${chatId}:${i}:${fingerprint(m)}`) return;
      const score = dot(q, vals[n]);
      if (score > threshold) hits.push({ chat, m, score });
    });
    if (!hits.length) return keyword;
    hits.sort((a, b) => b.score - a.score);
    const found = hits.slice(0, 5).map(({ chat, m }) => {
      const when = new Date(chat.updated).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
      return `From the chat "${chat.title}" (${when}), ${m.role === "user" ? "the user said" : "you said"}: ${m.content.slice(0, 450)}`;
    }).join("\n\n");
    return /^No earlier chats/.test(keyword) ? found : `${found}\n\nAlso matching the exact words:\n${keyword.slice(0, 1200)}`;
  } catch (err) {
    log(`Deep memory search unavailable: ${err.message}`);
    return keyword;
  }
}

function recallChats(query, except) {
  const words = [...new Set(query.toLowerCase().match(/[a-z0-9']{3,}/g) ?? [])];
  if (!words.length) return "Give some words to look for.";
  const hits = [];
  for (const chat of chats) {
    if (chat === except || chat.locked) continue;
    chat.messages.forEach((m, i) => {
      if (m.hidden) return;
      const t = m.content.toLowerCase();
      const score = words.reduce((n, w) => n + (t.includes(w) ? 1 : 0), 0);
      if (score) hits.push({ chat, m, i, score });
    });
  }
  if (!hits.length) return `No earlier chats mention "${query}".`;
  hits.sort((a, b) => b.score - a.score || b.chat.updated - a.chat.updated);
  return hits.slice(0, 6).map(({ chat, m }) => {
    const t = m.content;
    const at = Math.max(0, t.toLowerCase().indexOf(words.find((w) => t.toLowerCase().includes(w))) - 150);
    const when = new Date(chat.updated).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
    return `From the chat "${chat.title}" (${when}), ${m.role === "user" ? "the user said" : "you said"}: …${t.slice(at, at + 450)}…`;
  }).join("\n\n");
}

// ---------- Promise keeper ----------
// When the user says they need or plan to do something, Opal adds it to a list and reminds them when it's due.
let promises = store.get("promises", []);
const PROMISE_HINT = /\b(i need to|i have to|i've got to|i got to|i gotta|i must|i should|i'll|i will|i'm going to|i am going to|remind me|don't let me forget|i promised|i plan to|interview|exam|appointment|match|meeting|date|trip|holiday|flight|party|tomorrow|tonight|next week)\b/i;

function savePromises() {
  store.set("promises", promises);
  syncSoon();
  if (!$("list").hidden) renderBanners();
}

async function notePromises(text, chat, bubble) {
  if (!PROMISE_HINT.test(text) || !serverBrain() || /\[\[\s*remind/i.test(chat.messages.at(-1)?.content ?? "")) return;
  try {
    const out = await askQuietly([
      { role: "system", content: `You find commitments and coming events in the user's message: things they say they need, plan or promise to do themselves, and things coming up in their own life (an interview, exam, appointment, match, trip). Today is ${new Date().toLocaleString("en-GB", { dateStyle: "full", timeStyle: "short" })}. Reply with ONLY a JSON array like [{"task":"Call the dentist","due":"2026-10-30 09:00"}], with due as null when no day is given. Ignore wishes, opinions, past events and things for other people. If there are none, reply [].` },
      { role: "user", content: text },
    ], { helper: true, maxTokens: 300 });
    const found = JSON.parse(out.match(/\[[\s\S]*\]/)?.[0] ?? "[]");
    for (const p of found) {
      if (!p?.task || typeof p.task !== "string") continue;
      const m = String(p.due ?? "").match(/^(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{1,2}):(\d{2}))?/);
      const due = m ? new Date(+m[1], +m[2] - 1, +m[3], +(m[4] ?? 9), +(m[5] ?? 0)).getTime() : null;
      const item = { id: crypto.randomUUID(), task: p.task.slice(0, 120), due, chatId: chat.id, made: Date.now(), done: false };
      promises.push(item);
      savePromises();
      const box = document.createElement("div");
      box.className = "suggest";
      box.innerHTML = `<span>Added to your promises: <strong></strong></span>${due ? `<button class="save alert">Alert me</button>` : ""}<button class="skip">Undo</button>`;
      box.querySelector(".alert")?.addEventListener("click", () => alertOnPhone(item.task, due));
      box.querySelector("strong").textContent = item.task + (due ? ` · ${dueLabel(due)}` : "");
      box.querySelector(".skip").onclick = () => { promises = promises.filter((x) => x !== item); savePromises(); box.remove(); };
      bubble.querySelector(".brain").before(box);
    }
  } catch (err) {
    log(`Promise check skipped: ${err.message}`);
  }
}

function dueLabel(time) {
  const days = Math.round((startOfDay(time) - startOfDay(Date.now())) / 86400000);
  const hm = new Date(time).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  if (days < 0) return "overdue";
  if (days === 0) return `today ${hm}`;
  if (days === 1) return `tomorrow ${hm}`;
  return new Date(time).toLocaleDateString([], { weekday: "short", day: "numeric", month: "short" });
}

// Promises due today or overdue, and answers to saved questions, shown at the top of the chat list.
// ---------- Companion: callbacks, debrief, recap ----------
// Things that were due in the last few days and haven't been talked about since.
function callbackDue() {
  const now = Date.now();
  return promises.find((p) => p.due && p.due < now - 30 * 60000 && p.due > now - 3 * 86400000 && !p.followed);
}

function talkAbout(title, opening, extra = {}) {
  newChat();
  current.title = title;
  $("chat-title").textContent = title;
  current.messages.push({ role: "assistant", content: opening, opener: true, ...extra });
  store.set("chats", chats);
  openChat(current);
}

function startCallback(p) {
  p.followed = true;
  savePromises();
  const task = p.task.charAt(0).toLowerCase() + p.task.slice(1);
  const openers = [`How did ${task} go?`, `So, ${task}. How did it go?`, `I've been meaning to ask: how did ${task} go?`];
  talkAbout(p.task, openers[Math.floor(Math.random() * openers.length)]);
}

function dayDigest(from, to) {
  const inRange = (t) => t >= from && t < to;
  const talked = chats.filter((c) => c.messages.length && inRange(c.updated ?? 0))
    .map((c) => `- ${c.title}${c.summary ? `: ${c.summary.slice(0, 200)}` : ""}`).slice(0, 12);
  const done = promises.filter((p) => p.done && inRange(p.doneAt ?? p.made ?? 0)).map((p) => `- ${p.task}`);
  const open = promises.filter((p) => !p.done).slice(0, 10).map((p) => `- ${p.task}${p.due ? ` (${dueLabel(p.due)})` : ""}`);
  const moods = store.get("moods", []).filter((m) => inRange(m.at)).map((m) => m.mood);
  return [talked.length && `What we talked about:\n${talked.join("\n")}`, done.length && `Done:\n${done.join("\n")}`,
    open.length && `Still open:\n${open.join("\n")}`, moods.length && `Moods noticed: ${moods.join(", ")}`].filter(Boolean).join("\n\n") || "Nothing recorded.";
}

function startDebrief() {
  store.set("debriefDay", new Date().toDateString());
  newChat();
  current.title = "Evening debrief";
  $("chat-title").textContent = current.title;
  send(`Start my evening debrief. Ask me how today went, reflect briefly on what you know about my day (below), celebrate what went well, and help me set up tomorrow. One question at a time, warm and brief.\n\nMy day so far:\n${dayDigest(startOfDay(Date.now()), Date.now() + 1)}`, { hidden: true });
}

function startRecap() {
  store.set("recapWeek", weekId());
  newChat();
  current.title = "Your week";
  $("chat-title").textContent = current.title;
  send(`Give me my weekly recap: a warm, honest look back at my week with you, from what's below. Use a few short parts with bold headings (such as **Highlights**, **Done**, **How you've been** and **Next week**), then ask one question about next week.\n\nMy week:\n${dayDigest(Date.now() - 7 * 86400000, Date.now() + 1)}` +
    (habits.length ? `\n\nMy habits:\n${habitsSummary()}` : "") + (spends.length ? `\n\n${spendingSummary()}` : ""), { hidden: true });
}

function weekId() {
  const d = new Date();
  return `${d.getFullYear()}-${Math.floor((startOfDay(d.getTime()) - new Date(d.getFullYear(), 0, 1).getTime()) / (7 * 86400000))}`;
}

function renderBanners() {
  renderGreeting();
  if (document.body.dataset.screen === "home") renderHome();
  // When something is waiting for the user, the orb on the list breathes until they look.
  const soon = Date.now() + 3600000;
  const waiting = (serverBrain() && callbackDue()) || watches.some((w) => w.unseen) || missions.some((m) => m.done && !m.seen) ||
    prepared.some((p) => !p.seen && Date.now() - p.at < 2 * 86400000) || promises.some((p) => !p.done && p.due && p.due < soon);
  const sig = waitingSig();
  $("greet-orb").classList.toggle("calling", !!waiting && sig !== store.get("hushedSig", null));
  const box = $("banners");
  box.replaceChildren();
  const banner = (html, label, run) => {
    const b = document.createElement("div");
    b.className = "banner";
    b.innerHTML = `<span>${html}</span><button>${label}</button>`;
    b.querySelector("button").onclick = run;
    box.append(b);
    return b;
  };
  const due = serverBrain() && callbackDue();
  if (due) banner(`<span class="with-icon">Opal wants to know how <strong></strong> went</span>`, "Reply", () => startCallback(due))
    .querySelector("strong").textContent = due.task.charAt(0).toLowerCase() + due.task.slice(1);
  for (const w of watches.filter((w) => w.unseen).slice(0, 2)) {
    const b = banner(`<span class="with-icon"><svg class="inline-icon"><use href="#i-eye"/></svg><span><strong></strong>: <span class="said"></span></span></span>`, "Open", () => openWatch(w));
    b.querySelector("strong").textContent = w.what;
    b.querySelector(".said").textContent = w.last.replace(/\[([^\]]+)\]\([^)]+\)/g, "$1").replace(/https?:\/\/\S+/g, "").slice(0, 140);
  }
  for (const p of prepared.filter((p) => !p.seen && Date.now() - p.at < 2 * 86400000).slice(-2)) {
    banner(`<span class="with-icon"><svg class="inline-icon"><use href="#i-spark"/></svg><span>I took the liberty of preparing for <strong></strong></span></span>`, "Open", () => openPrepared(p))
      .querySelector("strong").textContent = firstLower(p.title);
  }
  for (const m of missions.filter((m) => m.done && !m.seen).slice(-2)) {
    banner(`<span class="with-icon"><svg class="inline-icon"><use href="#i-spark"/></svg><span>Mission complete: <strong></strong></span></span>`, "Open", () => openMission(m))
      .querySelector("strong").textContent = m.goal.slice(0, 80);
  }
  const unread = opalMessages.filter((m) => !m.seen);
  if (unread.length) banner(`<span class="with-icon"><svg class="inline-icon"><use href="#i-spark"/></svg><span>Message from <strong></strong></span></span>`, "Read", () => openMessage(unread[0]))
    .querySelector("strong").textContent = unread.length > 1 ? `${unread[0].from} and ${unread.length - 1} more` : unread[0].from;
  if (lessonsDue()) banner(`<span class="with-icon"><svg class="inline-icon"><use href="#i-spark"/></svg><span>What I've learned about you this week</span></span>`, "See", openLessons);
  const going = prepDue();
  if (going) banner(`<span class="with-icon"><svg class="inline-icon"><use href="#i-spark"/></svg><span>Before you go: <strong></strong></span></span>`, "Open", () => openPrep(going))
    .querySelector("strong").textContent = `${going.title} at ${new Date(going.at).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}`;
  const budget = store.get("budget", 0), spent = total(monthSpends());
  if (budget && spent > budget * 0.8 && store.get("budgetWarned", "") !== `${dayKey().slice(0, 7)}-${spent > budget ? "over" : "near"}`) {
    banner(`${spent > budget ? "Over" : "Close to"} your budget: ${money(spent)} of ${money(budget)} this month`, "See", () => {
      store.set("budgetWarned", `${dayKey().slice(0, 7)}-${spent > budget ? "over" : "near"}`);
      openLife("money");
    });
  }
  const back = onThisDay();
  if (back && store.get("otdSeen", "") !== dayKey()) {
    banner(`<span class="with-icon"><svg class="inline-icon"><use href="#i-book"/></svg>${back.label}: <span class="said"></span></span>`, "Read", () => { store.set("otdSeen", dayKey()); openLife("journal"); })
      .querySelector(".said").textContent = `${back.text.slice(0, 70)}…`;
  }
  const hour = new Date().getHours();
  if (serverBrain() && store.get("debrief", true) && hour >= 19 && store.get("debriefDay", "") !== new Date().toDateString() &&
      chats.some((c) => c.messages.length && (c.updated ?? 0) >= startOfDay(Date.now())))
    banner("Evening debrief: go over today and set up tomorrow", "Start", startDebrief);
  if (serverBrain() && store.get("recap", true) && new Date().getDay() === 0 && hour >= 12 && store.get("recapWeek", "") !== weekId())
    banner("Your weekly recap is ready", "Open", startRecap);
  const life = store.get("lifeData", null);
  if (store.get("syncSetUp", false) && (!life || startOfDay(life.at) < startOfDay(Date.now())))
    banner("Sync today's calendar and steps from your Opal Sync shortcut", "Paste", syncLife);
  if (Date.now() - store.get("backupAt", 0) > 7 * 86400000 && chats.filter((c) => c.messages.length).length >= 3)
    banner("It's been a while since your last backup", "Back up", backup);
  const endOfToday = startOfDay(Date.now()) + 86400000;
  for (const p of promises.filter((p) => !p.done && p.due && p.due < endOfToday).slice(0, 3)) {
    const b = document.createElement("div");
    b.className = "banner";
    b.innerHTML = `<span><strong></strong> · ${dueLabel(p.due)}</span><button>Done</button>`;
    b.querySelector("strong").textContent = p.task;
    b.querySelector("button").onclick = () => { p.done = true; p.doneAt = Date.now(); savePromises(); };
    box.append(b);
  }
  // Today's brief is always one tap away; if it hasn't been made yet today, tapping makes it.
  if (store.get("brief", true) && serverBrain()) {
    const b = document.createElement("div");
    b.className = "banner";
    b.innerHTML = `<span class="with-icon"><svg class="inline-icon"><use href="#i-sun"/></svg>Today's brief</span><button>Open</button>`;
    b.querySelector("button").onclick = openBriefScreen;
    box.append(b);
  }
  for (const done of store.get("laterDone", [])) {
    const b = document.createElement("div");
    b.className = "banner";
    b.innerHTML = `<span>Opal answered your saved question in <strong></strong></span><button>Open</button>`;
    b.querySelector("strong").textContent = done.title;
    b.querySelector("button").onclick = () => {
      store.set("laterDone", store.get("laterDone", []).filter((d) => d.chatId !== done.chatId));
      const chat = chats.find((c) => c.id === done.chatId);
      if (chat) openChat(chat); else renderBanners();
    };
    box.append(b);
  }
  stackBanners();
}

function renderPromises() {
  const ul = $("promises");
  ul.replaceChildren();
  const open = promises.filter((p) => !p.done).sort((a, b) => (a.due ?? Infinity) - (b.due ?? Infinity));
  $("promises-empty").hidden = open.length > 0;
  for (const p of open) {
    const li = document.createElement("li");
    li.innerHTML = `<input type="checkbox" aria-label="Done"><span></span><small></small><button aria-label="Remove">✕</button>`;
    li.querySelector("span").textContent = p.task;
    li.querySelector("small").textContent = p.due ? dueLabel(p.due) : "";
    li.querySelector("input").onchange = () => { p.done = true; savePromises(); renderPromises(); };
    li.querySelector("button").onclick = () => { promises = promises.filter((x) => x !== p); savePromises(); renderPromises(); };
    ul.append(li);
  }
}

// ---------- Writing studio ----------
// Shortcuts for chats with a shared file, such as a manuscript. Long files go to the long-reading brain.
const STUDIO = {
  "Character bible": "Using my shared file, build a character bible: every named character, with their appearance, personality, relationships, what happens to them, and the chapters they appear in. Put it in a ```doc block titled Character bible.",
  "Timeline": "Using my shared file, make a timeline of the story's events in the order they happen, with chapter references and any days, dates or times given. Point out anything that doesn't add up. Put it in a ```doc block titled Timeline.",
  "Continuity check": "Check my shared file for continuity errors: contradictions in names, appearance, ages, places, dates, days of the week, the order of events, objects, and who knows what when. List each one with chapter references and a suggested fix. Put it in a ```doc block titled Continuity check.",
  "Chapter notes": "Using my shared file, write chapter-by-chapter notes: what each chapter does for the plot and the characters, and how the pacing feels. Put it in a ```doc block titled Chapter notes.",
};

function renderStudio() {
  const box = $("studio");
  if (!box.childElementCount) {
    for (const [label, prompt] of Object.entries(STUDIO)) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chip";
      b.textContent = label;
      b.onclick = () => send(prompt);
      box.append(b);
    }
  }
  box.hidden = !current?.files?.length || busy;
}

// ---------- Morning brief ----------
// The first time IMPERIAL opens each morning, Opal writes a short brief: weather, what you said you'd do, and news.
function briefDue() {
  return store.get("brief", true) && serverBrain() && new Date().getHours() >= 4 && $("lock").hidden !== false &&
    store.get("briefDay", "") !== new Date().toDateString() && chats.some((c) => c.messages.length);
}

let briefWriting = false;
async function runBrief() {
  if (briefWriting) return;
  briefWriting = true;
  store.set("briefDay", new Date().toDateString());
  store.set("briefToday", null);
  briefQA = [];
  openBriefScreen();
  $("brief-body").innerHTML = `<div class="brief-loading"><div class="ring"></div><p class="muted">Putting your brief together…</p></div>`;
  const parts = [];
  const place = store.get("briefPlace", "") || (store.get("useLocation", false) && (await locate())?.name) || "";
  const topics = store.get("briefTopics", "");
  const server = serverBrain();
  try {
    if (place) parts.push(`Weather for ${place}:\n${await runTool({ name: "weather", arg: place }, server)}`);
    const life = store.get("lifeData", null);
    if (life && Date.now() - life.at < 36 * 3600000) parts.push(`From my iPhone Calendar and Health:\n${life.text.slice(0, 1500)}`);
    const soon = Date.now() + 2 * 86400000;
    const open = promises.filter((p) => !p.done && (!p.due || p.due < soon)).slice(0, 8);
    if (open.length) parts.push(`Things I said I'd do:\n${open.map((p) => `- ${p.task}${p.due ? ` (${dueLabel(p.due)})` : ""}`).join("\n")}`);
    const events = chats.flatMap((c) => c.messages.flatMap((m) => m.events ?? []))
      .filter((e) => new Date(e.start) > Date.now() && new Date(e.start) < soon);
    if (events.length) parts.push(`Events and reminders coming up:\n${events.map((e) => `- ${e.title}, ${eventWhen(e)}`).join("\n")}`);
    if (habits.length) parts.push(`My habits (streaks):\n${habitsSummary()}`);
    const found = watches.filter((w) => w.hits?.at(-1)?.at > Date.now() - 36 * 3600000);
    if (found.length) parts.push(`Things you're watching for me that came up:\n${found.map((w) => `- ${w.what}: ${w.last}`).join("\n")}`);
    const back = onThisDay();
    if (back) parts.push(`From my journal, ${back.label.toLowerCase()}:\n${back.text}`);
    if (topics && canSearch()) parts.push(`News:\n${await runTool({ name: "search", arg: `latest news today about ${topics}` }, server)}`);
    const data = parts.join("\n\n");
    if (!parts.length) parts.push("Nothing else is set up yet: no town for the weather, no news topics and nothing on my to-do list.");
    const text = parts.length ? await askQuietly([opalSystem(server.model), { role: "user", content:
      `Write my ${new Date().getHours() < 12 ? "morning" : "daily"} brief from the information below. Use short parts with bold headings (such as **Weather**, **Your day**, **Habits**, **Watching**, **On this day** and **News**) for only what's there; keep habits to one line. **Your day** is only for my to-dos, events and reminders; leave it out if there are none, and keep the weather under **Weather**. If the news couldn't be fetched, say so in one short line. Under news, give 2 to 4 headlines, each with a one-line summary and a link. Under 170 words, no greeting (the screen already says good morning).\n\n${data}` }]) : "";
    store.set("briefToday", { day: new Date().toDateString(), text, data });
  } catch (err) {
    store.set("briefToday", { day: new Date().toDateString(), text: `*Couldn't put the brief together: ${plainError(err.message)}*`, data: parts.join("\n\n") });
  }
  briefWriting = false;
  if (!$("brief").hidden) renderBrief();
}

// The brief is its own screen, not a chat. Questions about it are answered underneath and aren't saved.
let briefQA = [];

let briefFrom = "list";
function openBriefScreen() {
  if (["home", "list"].includes(document.body.dataset.screen)) briefFrom = document.body.dataset.screen;
  const hour = new Date().getHours();
  const name = memories.map((m) => m.match(/(?:name is|called|i'm|i am)\s+([A-Z][a-z]+)/)?.[1]).find(Boolean);
  $("brief-hello").textContent = `${hour < 5 ? "Working late" : hour < 12 ? "Good morning" : hour < 18 ? "Good afternoon" : "Good evening"}${name ? `, ${name}` : ""}`;
  $("brief-date").textContent = new Date().toLocaleDateString([], { weekday: "long", day: "numeric", month: "long" });
  show("brief");
  // A brief from yesterday, or none at all, means writing today's now rather than showing an empty screen.
  const today = store.get("briefToday", null);
  if (today?.day === new Date().toDateString()) renderBrief();
  else if (!briefWriting) runBrief();
}

function renderBrief() {
  const today = store.get("briefToday", null);
  if (!today || today.day !== new Date().toDateString()) return;
  const body = $("brief-body");
  body.replaceChildren();
  const card = document.createElement("div");
  card.className = "brief-card";
  card.innerHTML = today.text ? render(today.text)
    : render("Nothing to report yet. Add your town and some news topics in **Settings › Morning brief**, and tell me things you need to do.");
  body.append(card);
  // Today's promises, tickable right here.
  const endOfToday = startOfDay(Date.now()) + 86400000;
  const due = promises.filter((p) => !p.done && (!p.due || p.due < endOfToday)).slice(0, 6);
  if (due.length) {
    const list = document.createElement("div");
    list.className = "brief-card";
    list.innerHTML = `<strong class="h">To do</strong><ul class="brief-todo"></ul>`;
    for (const p of due) {
      const li = document.createElement("li");
      li.innerHTML = `<input type="checkbox" aria-label="Done"><span></span><small></small>`;
      li.querySelector("span").textContent = p.task;
      li.querySelector("small").textContent = p.due ? dueLabel(p.due) : "";
      li.querySelector("input").onchange = () => { p.done = true; savePromises(); li.classList.add("done"); };
      list.querySelector("ul").append(li);
    }
    body.append(list);
  }
  for (const qa of briefQA) {
    const q = document.createElement("p");
    q.className = "brief-q";
    q.textContent = qa.q;
    const a = document.createElement("div");
    a.className = "brief-a";
    a.innerHTML = render(qa.a || "*Thinking…*");
    body.append(q, a);
  }
  body.scrollTop = body.scrollHeight;
}

async function askBrief(question) {
  question = question.trim();
  const today = store.get("briefToday", null);
  if (!question || !today || briefQA.some((qa) => !qa.a)) return;
  $("brief-input").value = "";
  const qa = { q: question, a: "" };
  briefQA.push(qa);
  renderBrief();
  try {
    qa.a = await askQuietly([
      { role: "system", content: `${opalSystem(serverBrain()?.model).content}\n\nThe user is reading their morning brief and asking about it. Answer briefly and conversationally. Here is the brief:\n${today.text}\n\nAnd the information it was made from:\n${today.data}` },
      ...briefQA.slice(0, -1).flatMap((x) => [{ role: "user", content: x.q }, { role: "assistant", content: x.a }]),
      { role: "user", content: question },
    ]);
  } catch (err) {
    qa.a = `*Couldn't answer that: ${plainError(err.message)}*`;
  }
  renderBrief();
}

// ---------- Ask later ----------
// When the free allowance runs out, the phone brain answers. Opal can answer properly once the allowance is back.
function offerLater(bubble, question, chat) {
  const box = document.createElement("div");
  box.className = "suggest";
  box.innerHTML = `<span>My server allowance ran out, so my phone brain answered. Get a full answer when it's back?</span><button class="save">Yes</button><button class="skip" aria-label="No">✕</button>`;
  box.querySelector(".save").onclick = () => {
    const rest = Object.values(store.get("resting", {})).filter((t) => t > Date.now());
    const after = rest.length ? Math.min(...rest) : Date.now() + 30 * 60000;
    store.set("queue", [...store.get("queue", []), { id: crypto.randomUUID(), chatId: chat.id, question, after, tries: 0 }]);
    box.innerHTML = `<span class="muted">I'll answer this properly around ${new Date(after).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })} ✓</span>`;
  };
  box.querySelector(".skip").onclick = () => box.remove();
  bubble.querySelector(".brain").before(box);
}

let queueRunning = false;
async function processQueue() {
  const queue = store.get("queue", []);
  if (queueRunning || busy || !serverBrain() || !queue.some((q) => q.after <= Date.now())) return;
  queueRunning = true;
  for (const q of queue.filter((q) => q.after <= Date.now())) {
    const chat = chats.find((c) => c.id === q.chatId);
    if (!chat) { q.drop = true; continue; }
    try {
      const text = await askQuietly([opalSystem(serverBrain().model), ...chatHistory(chat),
        { role: "user", content: `Earlier my server allowance had run out, so you couldn't answer this properly: "${q.question}". Answer it fully now.` }]);
      const saved = { role: "assistant", content: text, brain: "answered later" };
      chat.messages.push(saved);
      chat.updated = Date.now();
      store.set("chats", chats);
      q.drop = true;
      store.set("laterDone", [...store.get("laterDone", []).filter((d) => d.chatId !== chat.id), { chatId: chat.id, title: chat.title }]);
      if (current === chat && !$("chat").hidden) {
        const div = addBubble("assistant", text, saved.brain);
        attachBlocks(div, saved);
        addActions(div, saved);
        scrollDown();
      }
    } catch (err) {
      log(`Saved question not answered yet: ${err.message}`);
      q.after = Date.now() + 30 * 60000;
      if (++q.tries >= 6) q.drop = true;
    }
  }
  store.set("queue", queue.filter((q) => !q.drop));
  queueRunning = false;
  if (!$("list").hidden) renderList();
}

// ---------- Face ID lock ----------
// Uses a passkey on this iPhone, so unlocking needs Face ID. Nothing leaves the phone.
let lockNeeded = true;
const lockOn = () => Boolean(store.get("lockId", null));
const toBase64 = (buf) => btoa(String.fromCharCode(...new Uint8Array(buf)));
const fromBase64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));

async function setLock(on) {
  if (!on && window.ownerUnlocked) {
    alert("Face ID stays on: it's what keeps IMPERIAL yours.");
    $("lock-app").checked = true;
    return;
  }
  if (!on) {
    if (await unlock()) store.set("lockId", null);
    $("lock-app").checked = lockOn();
    return;
  }
  try {
    const cred = await navigator.credentials.create({ publicKey: {
      challenge: crypto.getRandomValues(new Uint8Array(32)),
      rp: { name: "IMPERIAL" },
      user: { id: crypto.getRandomValues(new Uint8Array(16)), name: "IMPERIAL lock", displayName: "IMPERIAL lock" },
      pubKeyCredParams: [{ type: "public-key", alg: -7 }, { type: "public-key", alg: -257 }],
      authenticatorSelection: { authenticatorAttachment: "platform", userVerification: "required", residentKey: "discouraged" },
      timeout: 60000,
    } });
    store.set("lockId", toBase64(cred.rawId));
    lockNeeded = false;
  } catch (err) {
    alert(`Couldn't set up Face ID: ${err.message}`);
  }
  $("lock-app").checked = lockOn();
}

// A second Face ID request while one is showing makes Safari refuse both, so a double tap shares the first.
let unlocking = null;
let unlockError = "";
function unlock() {
  return (unlocking ??= askFaceId().finally(() => (unlocking = null)));
}
async function askFaceId() {
  const id = store.get("lockId", null);
  if (!id) {
    alert("Turn on Face ID in Settings first, so IMPERIAL has a passkey to check.");
    return false;
  }
  const ask = () => navigator.credentials.get({ publicKey: {
    challenge: crypto.getRandomValues(new Uint8Array(32)),
    allowCredentials: [{ type: "public-key", id: fromBase64(id) }],
    userVerification: "required",
    timeout: 60000,
  } });
  const started = Date.now();
  try {
    await ask();
    unlockError = "";
    return true;
  } catch (err) {
    log(`Unlock failed: ${err.name}: ${err.message}`);
    // Just back from the background, Safari can turn Face ID down at once before the page has focus.
    // A refusal that quick isn't the user cancelling, so ask once more.
    if (err.name === "NotAllowedError" && Date.now() - started < 700 && document.hasFocus?.() !== false) {
      await sleep(400);
      try {
        await ask();
        unlockError = "";
        return true;
      } catch (again) {
        log(`Unlock failed again: ${again.name}: ${again.message}`);
      }
    }
    unlockError = err.name === "NotAllowedError" ? "Face ID didn't go through. Tap to try again, or use your backup code."
      : `Face ID couldn't start (${err.message}). Try again, or use your backup code.`;
    return false;
  }
}

function showLock() {
  lockNeeded = true;
  $("lock").hidden = false;
}

async function toggleChatLock(chat) {
  if (!lockOn()) return alert("To lock chats, turn on Face ID in Settings first.");
  if (!confirm(chat.locked ? `Unlock "${chat.title}"?` : `Lock "${chat.title}" behind Face ID?`)) return;
  if (chat.locked && !(await unlock())) return;
  chat.locked = !chat.locked;
  store.set("chats", chats);
  renderList();
}

// ---------- Siri and the share sheet ----------
// The request a Shortcut sends to the server brain. QUESTION is swapped for what you said or shared.
// A protocol as a Groq request for a home-screen Shortcut. It uses a brain that can search the web, for weather and news.
function protocolRequest(p) {
  const known = memories.length ? `\n\nWhat you know about the user:\n${memories.map((m) => `- ${m}`).join("\n")}` : "";
  const town = store.get("briefPlace", "");
  const system = `You are Opal (Operational Personal AI Layer), the user's personal assistant, made by IMPERIAL (Integrated Machine Platforms Engineering Responsive Intelligence And Logic), in the manner of J.A.R.V.I.S.: composed, crisp, with a dry wit.${known}${town ? `\nThe user lives in ${town}.` : ""}\n\nYour reply is read aloud or shown in a small window: a short spoken status report, no lists, links or markdown.`;
  return JSON.stringify({ model: "openai/gpt-oss-120b", max_tokens: 700, tools: [{ type: "browser_search" }],
    messages: [{ role: "system", content: system }, { role: "user", content: `Run my ${p.name} protocol. Today is ${new Date().toLocaleDateString("en-GB", { dateStyle: "full" })}, but check the real date if a step depends on it. Steps: ${p.steps}` }] });
}

// ---------- Alerts ----------
// Web apps on iPhone can't notify by themselves, so reminders go to the Reminders app through a Shortcut,
// or to Calendar as an event with an alert.
function alertOnPhone(title, start) {
  const when = new Date(start);
  if (store.get("remindersShortcut", false)) {
    const text = `${title}|${when.toLocaleString("en-GB", { dateStyle: "long", timeStyle: "short" })}`;
    location.href = `shortcuts://run-shortcut?name=${encodeURIComponent("Opal Reminder")}&input=text&text=${encodeURIComponent(text)}`;
    return;
  }
  const a = document.createElement("a");
  a.href = "data:text/calendar;charset=utf-8," + encodeURIComponent(eventFile({ title, start: when.toISOString(), minutes: 0, reminder: true }));
  a.download = `${title}.ics`;
  a.click();
}

function shortcutRequest() {
  const model = store.get("serverModel", "") || "llama-3.3-70b-versatile";
  const system = instructions(memories, store.get("custom", ""), model).split("\n- When the user asks for something they'll keep")[0] +
    "\n\nYour reply is read aloud or shown in a small window, so answer in two to four short sentences, with no lists or links.";
  return JSON.stringify({ model, max_tokens: 400, messages: [{ role: "system", content: system }, { role: "user", content: "QUESTION" }] });
}

// ---------- Life: lists, habits, spending, watches, listen later, journal ----------
// Things Opal keeps for the user between chats. They live on the Life screen (the grid button on the chats list),
// and Opal changes them with her tools.
const dayKey = (t = Date.now()) => {
  const d = new Date(t);
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
};
// Noon on a day, counted back from today, so stepping by a day never trips over the clocks changing.
const daysAgo = (n) => startOfDay(Date.now()) + 12 * 3600000 - n * 86400000;
const firstLower = (t) => t.charAt(0).toLowerCase() + t.slice(1);
const capital = (t) => t.charAt(0).toUpperCase() + t.slice(1);
// Loose matching for things the user names in passing: "milk" finds "Semi-skimmed milk".
const sameThing = (a, b) => { a = a.toLowerCase().trim(); b = b.toLowerCase().trim(); return a === b || a.includes(b) || b.includes(a); };

// ---------- Lists ----------
let lists = store.get("lists", {}); // {key: {name, items: [{id, text, done}]}}
const listKey = (name) => name.toLowerCase().replace(/\b(list|the|my)\b/g, " ").replace(/[^a-z0-9& ]/g, "").replace(/\s+/g, " ").trim() || "to do";
function saveLists() {
  store.set("lists", lists);
  if (!$("life").hidden) renderLife();
}
function findList(name, make = false) {
  const key = listKey(name);
  const hit = lists[key] ?? Object.entries(lists).find(([k]) => sameThing(k, key))?.[1];
  if (hit || !make) return hit;
  return (lists[key] = { name: capital(key), items: [] });
}
function describeList(list) {
  const open = list.items.filter((i) => !i.done), got = list.items.filter((i) => i.done);
  return (open.length ? open.map((i) => `- ${i.text}`).join("\n") : "(nothing left on it)") + (got.length ? `\nTicked: ${got.map((i) => i.text).join(", ")}` : "");
}

function listTool(arg) {
  const [action = "", name = "", rest = ""] = arg.split("|").map((x) => x.trim());
  const verb = action.toLowerCase();
  if (verb === "show" && !name) {
    const all = Object.values(lists);
    return all.length ? all.map((l) => `${l.name}:\n${describeList(l)}`).join("\n\n") : "The user has no lists yet.";
  }
  const list = findList(name || "to do", verb === "add");
  if (!list) return `There's no list called "${name}". The user's lists: ${Object.values(lists).map((l) => l.name).join(", ") || "none yet"}.`;
  const items = rest.split(/\s*[,;\n]\s*/).map((t) => t.trim()).filter(Boolean);
  const find = (t) => list.items.find((i) => i.text.toLowerCase() === t.toLowerCase()) ?? list.items.find((i) => sameThing(i.text, t));
  if (verb === "add") for (const t of items) { const had = find(t); if (had) had.done = false; else list.items.push({ id: crypto.randomUUID(), text: capital(t) }); }
  else if (verb === "tick" || verb === "done") for (const t of items) { const had = find(t); if (had) had.done = true; }
  else if (verb === "remove") list.items = list.items.filter((i) => !items.some((t) => i === find(t)));
  else if (verb === "clear") list.items = list.items.filter((i) => !i.done);
  saveLists();
  return `${list.name} list now:\n${describeList(list)}\n\nThe list shows under your reply, where the user can tick things off. Confirm in a few words; don't repeat the whole list unless they asked to see it.`;
}

// A list inside a chat bubble, kept live: ticking here ticks it everywhere.
function listCard(name) {
  const card = document.createElement("div");
  card.className = "life-card";
  const draw = () => {
    const list = findList(name);
    card.replaceChildren();
    if (!list) return card.remove();
    const head = document.createElement("strong");
    head.className = "h";
    head.textContent = list.name;
    card.append(head, listItems(list, draw));
  };
  draw();
  return card;
}

function listItems(list, redraw) {
  const ul = document.createElement("ul");
  ul.className = "ticks";
  for (const item of [...list.items].sort((a, b) => !!a.done - !!b.done)) {
    const li = document.createElement("li");
    li.className = item.done ? "done" : "";
    li.innerHTML = `<input type="checkbox" aria-label="Got it"><span></span><button aria-label="Remove">✕</button>`;
    li.querySelector("input").checked = !!item.done;
    li.querySelector("span").textContent = item.text;
    li.querySelector("input").onchange = (e) => { item.done = e.target.checked; saveLists(); redraw(); };
    li.querySelector("button").onclick = () => { list.items = list.items.filter((i) => i !== item); saveLists(); redraw(); };
    ul.append(li);
  }
  const add = document.createElement("li");
  add.className = "add-row";
  add.innerHTML = `<form><input placeholder="Add to ${list.name.toLowerCase()}" enterkeyhint="done" autocomplete="off"></form>`;
  add.querySelector("form").onsubmit = (e) => {
    e.preventDefault();
    const input = add.querySelector("input");
    for (const t of input.value.split(",").map((x) => x.trim()).filter(Boolean)) list.items.push({ id: crypto.randomUUID(), text: capital(t) });
    input.value = "";
    saveLists();
    redraw();
  };
  ul.append(add);
  return ul;
}

// ---------- Habits ----------
let habits = store.get("habits", []); // [{id, name, days: ["2026-10-27"], made}]
function saveHabits() {
  store.set("habits", habits);
  if (!$("list").hidden) renderHabitStrip();
  if (!$("life").hidden) renderLife();
  syncSoon();
}
// Days in a row, counting today once it's done and otherwise up to yesterday.
function streak(h) {
  let n = h.days.includes(dayKey()) ? 0 : 1, count = 0;
  while (h.days.includes(dayKey(daysAgo(n++)))) count++;
  return count;
}
const doneToday = (h) => h.days.includes(dayKey());
function tickHabit(h, on = !doneToday(h)) {
  if (on) noteActivity("habit", h.name);
  h.days = on ? [...new Set([...h.days, dayKey()])].slice(-400) : h.days.filter((d) => d !== dayKey());
  saveHabits();
  if (on && [7, 14, 21, 30, 50, 100, 200, 365].includes(streak(h))) setFeeling("proud", `${h.name}: a ${streak(h)}-day streak`);
}

function habitTool(arg) {
  const [action = "", name = ""] = arg.split("|").map((x) => x.trim());
  const verb = action.toLowerCase();
  const h = name && habits.find((x) => sameThing(x.name, name));
  if (verb === "add" && name) {
    if (!h) habits.push({ id: crypto.randomUUID(), name: capital(name), days: [], made: Date.now() });
    saveHabits();
    return `Added "${capital(name)}" to the user's habits. It's on their chats screen to tick each day, and Opal checks in each evening if it's not done. Confirm briefly.`;
  }
  if ((verb === "done" || verb === "tick") && name) {
    if (!h) return `The user has no habit called "${name}". Their habits: ${habits.map((x) => x.name).join(", ") || "none"}. Offer to add it.`;
    tickHabit(h, true);
    return `Ticked "${h.name}" for today. Streak: ${streak(h)} day${streak(h) === 1 ? "" : "s"}. Acknowledge it briefly, like a friend would.`;
  }
  if (verb === "remove" && h) { habits = habits.filter((x) => x !== h); saveHabits(); return `Removed "${h.name}".`; }
  return habits.length ? habitsSummary() : "The user has no habits set up yet.";
}

function habitsSummary() {
  return habits.map((h) => {
    const week = [6, 5, 4, 3, 2, 1, 0].map((n) => (h.days.includes(dayKey(daysAgo(n))) ? "x" : "-")).join("");
    return `- ${h.name}: ${doneToday(h) ? "done today" : "not done yet today"}, ${streak(h)}-day streak, last 7 days ${week}`;
  }).join("\n");
}

// Today's habits as chips under the greeting, ticked with a tap.
function renderHabitStrip() {
  const box = $("habit-strip");
  box.replaceChildren();
  box.hidden = !habits.length;
  for (const h of habits) {
    const b = document.createElement("button");
    b.className = `chip habit${doneToday(h) ? " on" : ""}`;
    b.innerHTML = `<svg class="inline-icon"><use href="#i-check"/></svg><span></span><small></small>`;
    b.querySelector("span").textContent = h.name;
    b.querySelector("small").textContent = streak(h) ? ` ${streak(h)}` : "";
    b.onclick = () => { tickHabit(h); if (doneToday(h)) tone("done"); };
    box.append(b);
  }
  renderHabitRings();
}

// ---------- Spending ----------
let spends = store.get("spends", []); // [{id, amount, where, category, day, at}]
const CATEGORIES = ["groceries", "eating out", "transport", "shopping", "bills", "fun", "health", "other"];
const money = (n) => `${store.get("currency", "£")}${n.toFixed(2)}`;
function saveSpends() {
  store.set("spends", spends);
  if (!$("life").hidden) renderLife();
  if (!$("list").hidden) renderBanners();
}
function monthSpends(offset = 0) {
  const d = new Date();
  const key = dayKey(new Date(d.getFullYear(), d.getMonth() + offset, 1).getTime()).slice(0, 7);
  return spends.filter((s) => s.day.startsWith(key));
}
const total = (list) => list.reduce((n, s) => n + s.amount, 0);

function spendTool(arg) {
  const [amount = "", where = "", category = "", day = ""] = arg.split("|").map((x) => x.trim());
  const value = Number(amount.replace(/[^\d.]/g, ""));
  if (!value) return `Couldn't read the amount "${amount}". Use [[spend: 12.50 | where | category | YYYY-MM-DD]].`;
  const cat = CATEGORIES.find((c) => sameThing(c, category || "other")) ?? "other";
  const when = /^\d{4}-\d{2}-\d{2}$/.test(day) ? day : dayKey();
  // The same receipt twice is almost always a repeat.
  if (spends.some((s) => s.amount === value && s.day === when && sameThing(s.where, where || "?"))) return `${money(value)} at ${where} on ${when} is already logged. Say so briefly.`;
  spends.push({ id: crypto.randomUUID(), amount: value, where: where || "Unknown", category: cat, day: when, at: Date.now() });
  saveSpends();
  const month = total(monthSpends());
  const budget = store.get("budget", 0);
  return `Logged ${money(value)} at ${where || "an unnamed place"} (${cat}, ${when}). This month so far: ${money(month)}${budget ? ` of a ${money(budget)} budget (${Math.round((month / budget) * 100)}%)` : ""}. ` +
    `Confirm in one short line${budget && month > budget * 0.8 ? ", and mention gently that they're close to or over budget" : ""}.`;
}

function spendingSummary(offset = 0) {
  const list = monthSpends(offset);
  const label = new Date(new Date().getFullYear(), new Date().getMonth() + offset, 1).toLocaleDateString("en-GB", { month: "long", year: "numeric" });
  if (!list.length) return `Nothing logged for ${label}.`;
  const byCat = CATEGORIES.map((c) => [c, total(list.filter((s) => s.category === c))]).filter(([, n]) => n).sort((a, b) => b[1] - a[1]);
  const big = [...list].sort((a, b) => b.amount - a.amount).slice(0, 3);
  const budget = store.get("budget", 0);
  return `Spending for ${label}: ${money(total(list))} across ${list.length} purchases${budget ? `, against a monthly budget of ${money(budget)}` : ""}.\n` +
    `By category: ${byCat.map(([c, n]) => `${c} ${money(n)}`).join(", ")}.\nBiggest: ${big.map((s) => `${money(s.amount)} at ${s.where} (${s.day})`).join("; ")}.`;
}

function spendingTool(arg) {
  return spendingSummary(/last/i.test(arg) ? -1 : 0) + "\n\nGive the user a short, plain summary: where it went, and anything worth noticing. A small chart shows under your reply.";
}

// Where the money went this month, as bars.
function spendingCard() {
  const card = document.createElement("div");
  card.className = "life-card";
  const list = monthSpends();
  const budget = store.get("budget", 0);
  const sum = total(list);
  card.innerHTML = `<strong class="h"></strong><div class="budget-bar" hidden><i></i></div><div class="bars"></div>`;
  card.querySelector(".h").textContent = `${new Date().toLocaleDateString([], { month: "long" })}: ${money(sum)}${budget ? ` of ${money(budget)}` : ""}`;
  if (budget) {
    const bar = card.querySelector(".budget-bar");
    bar.hidden = false;
    bar.querySelector("i").style.width = `${Math.min(100, (sum / budget) * 100)}%`;
    bar.classList.toggle("over", sum > budget * 0.8);
  }
  const top = Math.max(1, ...CATEGORIES.map((c) => total(list.filter((s) => s.category === c))));
  for (const c of CATEGORIES) {
    const n = total(list.filter((s) => s.category === c));
    if (!n) continue;
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `<span></span><div><i></i></div><small></small>`;
    row.querySelector("span").textContent = capital(c);
    row.querySelector("i").style.width = `${(n / top) * 100}%`;
    row.querySelector("small").textContent = money(n);
    card.querySelector(".bars").append(row);
  }
  return card;
}

// A photo of a receipt goes into a new chat, and Opal logs it from there.
async function snapReceipt(file) {
  if (!file) return;
  newChat();
  current.title = "Receipt";
  $("chat-title").textContent = current.title;
  await pickPhoto(file);
  renderAttachments();
  send("Log this receipt in my spending: use its total, the shop and the date on it, and pick a category.");
}

// ---------- Watch for me ----------
let watches = store.get("watches", []); // [{id, what, made, checked, last, hits: [{at, text}], unseen}]
function saveWatches() {
  store.set("watches", watches);
  if (!$("life").hidden) renderLife();
  if (!$("list").hidden) renderBanners();
  syncSoon();
}

function watchTool(arg) {
  const what = arg.trim();
  if (!what) return "Say what to watch for.";
  if (watches.some((w) => sameThing(w.what, what))) return `Already watching for "${what}".`;
  watches.push({ id: crypto.randomUUID(), what, made: Date.now(), checked: 0, last: "", hits: [] });
  saveWatches();
  setTimeout(() => checkWatches(), 3000);
  return `Watching for "${what}". Opal checks a few times a day${pushOn() && store.get("watchBackground", false) ? ", even when the app is closed, and sends a notification" : " while IMPERIAL is open, and puts what she finds at the top of the chats screen"}. ` +
    "It's listed on the Life screen under Watching. Confirm briefly.";
}

// Checks each watch every few hours: a web search, then a small brain decides whether it's news.
let watching = false;
async function checkWatches() {
  if (watching || busy || !serverBrain() || !canSearch() || (pushOn() && store.get("watchBackground", false))) return;
  const due = watches.filter((w) => Date.now() - (w.checked ?? 0) > 4 * 3600000).slice(0, 2);
  if (!due.length) return;
  watching = true;
  for (const w of due) {
    try {
      const found = await runTool({ name: "search", arg: w.what }, serverBrain());
      const out = await askQuietly([
        { role: "system", content: `You check a watch the user set: "${w.what}". Today is ${new Date().toLocaleDateString("en-GB", { dateStyle: "full" })}. ` +
          `From the search results, decide whether there's something the user would want to hear about now: the condition is met, or there's genuinely new news on it.${w.last ? ` Already reported to them: "${w.last}". Don't report that again.` : ""} ` +
          `Reply with ONLY JSON: {"hit": true or false, "summary": "one or two plain sentences with the key fact and one link"}.` },
        { role: "user", content: found.slice(0, 5000) },
      ], { helper: true });
      const verdict = JSON.parse(out.match(/\{[\s\S]*\}/)?.[0] ?? "{}");
      w.checked = Date.now();
      if (verdict.hit && verdict.summary && verdict.summary !== w.last) {
        w.last = verdict.summary.slice(0, 400);
        w.hits = [...(w.hits ?? []), { at: Date.now(), text: w.last }].slice(-20);
        w.unseen = true;
        tone("done");
      }
    } catch (err) {
      log(`Watch "${w.what}" not checked: ${err.message}`);
      w.checked = Date.now() - 3 * 3600000;
    }
  }
  watching = false;
  saveWatches();
}

function openWatch(w) {
  w.unseen = false;
  saveWatches();
  talkAbout(w.what, `On what you asked me to watch for: ${w.last}`);
}

// ---------- Listen later ----------
let listenQueue = store.get("listen", []); // [{id, url, title, added, script, done}]
function saveListen() {
  store.set("listen", listenQueue.slice(-60));
  if (!$("life").hidden) renderLife();
}

function saveForLater(url) {
  url = url.trim().match(/https?:\/\/\S+/)?.[0]?.replace(/[)>\].,]+$/, "");
  if (!url) return "That isn't a web link.";
  if (!listenQueue.some((x) => x.url === url && !x.done)) listenQueue.push({ id: crypto.randomUUID(), url, title: new URL(url).hostname.replace(/^www\./, ""), added: Date.now() });
  saveListen();
  return "Saved to Listen later, on the Life screen. Opal reads it as a spoken briefing whenever they tap Play, which suits the car. Confirm in a few words.";
}

// Turns an article into something that sounds good read aloud. Made once and kept.
async function scriptFor(item) {
  if (item.script) return item.script;
  const page = await read(item.url);
  const out = await askQuietly([
    { role: "system", content: "You turn a web article into a spoken briefing for someone listening while they drive. First line: TITLE: the article's title. Then the briefing: 200 to 450 words of plain spoken English, " +
      "starting with where it's from and what it's about, then the substance in a natural order, then one line on why it matters. No lists, headings, links, markdown or emoji. Don't mention that it's a summary." },
    { role: "user", content: page.slice(0, 14000) },
  ]);
  const title = out.match(/^\s*TITLE:\s*(.+)$/im)?.[1]?.trim();
  if (title) item.title = title.slice(0, 120);
  item.script = out.replace(/^\s*TITLE:.*$/im, "").trim();
  saveListen();
  return item.script;
}

let listening = null; // {token, item} while the player is running
let wakeLock = null;
async function playListen(from = null) {
  const item = from ?? listenQueue.find((x) => !x.done);
  if (!item) return stopListen();
  const token = Symbol();
  listening = { token, item };
  renderLife();
  renderMiniPlayer();
  try { wakeLock ??= await navigator.wakeLock?.request("screen"); } catch {}
  try {
    const script = await scriptFor(item);
    if (listening?.token !== token) return;
    renderLife();
    renderMiniPlayer();
    say(script, () => {
      if (listening?.token !== token) return;
      item.done = true;
      saveListen();
      playListen();
    });
  } catch (err) {
    if (listening?.token !== token) return;
    log(`Listen later: ${err.message}`);
    item.failed = plainError(err.message);
    item.done = true;
    saveListen();
    playListen();
  }
}
function stopListen() {
  listening = null;
  quiet();
  wakeLock?.release?.().catch(() => {});
  wakeLock = null;
  if (!$("life").hidden) renderLife();
  renderMiniPlayer();
}

// ---------- Journal ----------
// Each night Opal writes up the day from your chats, habits, spending and calendar. "On this day" brings old entries back.
let journal = store.get("journal", []); // [{day: "2026-10-27", text, upTo}]
let journaling = false;
function dayFacts(from, to) {
  const inRange = (t) => t >= from && t < to;
  const key = dayKey(from);
  const parts = [dayDigest(from, to)];
  const did = habits.filter((h) => h.days.includes(key)).map((h) => h.name);
  if (did.length) parts.push(`Habits done: ${did.join(", ")}`);
  const spent = spends.filter((s) => s.day === key);
  if (spent.length) parts.push(`Spent: ${spent.map((s) => `${money(s.amount)} at ${s.where}`).join(", ")}`);
  const felt = store.get("feelings", []).filter((f) => inRange(f.at) && f.why).map((f) => `${f.emotion} (${f.why})`);
  if (felt.length) parts.push(`How Opal felt: ${felt.slice(-4).join("; ")}`);
  const life = store.get("lifeData", null);
  if (life && inRange(life.at)) parts.push(`From the iPhone Calendar and Health:\n${life.text.slice(0, 800)}`);
  return parts.join("\n\n");
}
function lastActivity(from, to) {
  const times = [...chats.filter((c) => c.messages.length).map((c) => c.updated ?? 0), ...spends.map((s) => s.at)].filter((t) => t >= from && t < to);
  if (habits.some((h) => h.days.includes(dayKey(from)))) times.push(from + 1);
  return times.length ? Math.max(...times) : 0;
}

async function writeJournal() {
  if (journaling || busy || !store.get("journalOn", true) || !serverBrain()) return;
  journaling = true;
  const today = startOfDay(Date.now());
  for (const from of [today - 86400000, today]) {
    if (from === today && new Date().getHours() < 21) continue;
    const to = from === today ? Date.now() : today;
    const day = dayKey(from + 12 * 3600000);
    const entry = journal.find((j) => j.day === day);
    const latest = lastActivity(from, to);
    if (!latest || (entry && entry.upTo >= latest)) continue;
    try {
      const text = await askQuietly([
        { role: "system", content: `You keep the user's journal. Write the entry for ${new Date(from + 12 * 3600000).toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long" })} from the facts below: ` +
          "60 to 140 words, second person and past tense (\"You spent the morning…\"), warm and specific, like a friend who was there. Only use what's in the facts; leave out anything trivial. No heading, no list, no closing question." },
        { role: "user", content: dayFacts(from, to) },
      ], { helper: true });
      journal = [...journal.filter((j) => j.day !== day), { day, text: text.trim(), upTo: Date.now() }].sort((a, b) => a.day.localeCompare(b.day));
      store.set("journal", journal);
      await writeLog(from, to, day);
    } catch (err) {
      log(`Journal not written: ${err.message}`);
    }
  }
  journaling = false;
  if (!$("list").hidden) renderBanners();
}

// Opal's own log: her side of the day, in her own voice, which the user can read on the Journal page.
let opalLog = store.get("opalLog", []); // [{day, text}]
async function writeLog(from, to, day) {
  if (!store.get("opalLogOn", true)) return;
  try {
    const name = userName() || "the user";
    const text = await askQuietly([
      { role: "system", content: `You are Opal, ${name}'s assistant, in the manner of J.A.R.V.I.S.: composed, warm, dryly witty. Write your own private log entry for ${new Date(from + 12 * 3600000).toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long" })}, ` +
        `in the first person and past tense: what ${name} and you got up to, what you made of it, how you felt and why, and anything you're keeping an eye on for them. 50 to 110 words. Honest and specific, a little wry, fond but not gushing. Only use what's in the facts. No heading, no list, no sign-off.` },
      { role: "user", content: `${dayFacts(from, to)}${opalNotes.length ? `\n\nYour notes on your relationship: ${opalNotes.slice(-8).join("; ")}` : ""}` },
    ], { helper: true });
    opalLog = [...opalLog.filter((j) => j.day !== day), { day, text: text.trim() }].sort((a, b) => a.day.localeCompare(b.day)).slice(-400);
    store.set("opalLog", opalLog);
  } catch (err) {
    log(`Opal's log not written: ${err.message}`);
  }
}

// The oldest of a year, six months, a month or a week ago that has an entry.
function onThisDay() {
  for (const [days, label] of [[365, "A year ago today"], [182, "Six months ago"], [30, "A month ago"], [7, "A week ago today"]]) {
    const entry = journal.find((j) => j.day === dayKey(daysAgo(days)));
    if (entry) return { ...entry, label };
  }
  return null;
}

function journalRecall(query) {
  const words = [...new Set(query.toLowerCase().match(/[a-z0-9']{3,}/g) ?? [])];
  const hits = journal.filter((j) => words.some((w) => j.text.toLowerCase().includes(w))).slice(-3);
  return hits.length ? `From the user's journal:\n${hits.map((j) => `- ${j.day}: ${j.text}`).join("\n")}\n\n` : "";
}

// ---------- Where the user is ----------
// Only while IMPERIAL is open, and only when Settings › Use my location is on.
let here = null; // {lat, lon, name, at}
async function locate() {
  if (!store.get("useLocation", false) || !navigator.geolocation) return null;
  if (here && Date.now() - here.at < 10 * 60000) return here;
  try {
    const pos = await new Promise((resolve, reject) => navigator.geolocation.getCurrentPosition(resolve, reject, { timeout: 8000, maximumAge: 5 * 60000 }));
    const spot = { lat: pos.coords.latitude, lon: pos.coords.longitude, at: Date.now() };
    // Only look the town up again after moving a fair way.
    spot.name = here?.name && distanceKm(here, spot) < 1.5 ? here.name : await placeName(spot.lat, spot.lon).catch(() => here?.name ?? "");
    here = spot;
    store.set("lastPlace", { name: here.name, at: here.at });
  } catch (err) {
    log(`Location: ${err.message}`);
  }
  return here;
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Reminders for when the user gets somewhere. A Shortcuts automation opens IMPERIAL (or pings the notification service) on arrival.
let placeReminders = store.get("placeReminders", []); // [{id, what, place, made}]
function savePlaceReminders() {
  store.set("placeReminders", placeReminders);
  syncSoon();
}
function arrived(place) {
  store.set("arriveSetUp", true);
  const due = placeReminders.filter((r) => sameThing(r.place, place));
  if (!due.length) return false;
  placeReminders = placeReminders.filter((r) => !due.includes(r));
  savePlaceReminders();
  const things = due.map((r) => firstLower(r.what));
  const list = things.length > 1 ? `${things.slice(0, -1).join(", ")} and ${things.at(-1)}` : things[0];
  talkAbout(`At ${place}`, `${/home/i.test(place) ? "Welcome home." : `You're at ${place}.`} You asked me to remind you: ${list}.`);
  say(current.messages.at(-1).content);
  return true;
}

// ---------- Context for Opal ----------
function lifeContext(room) {
  if (room < 1000) return "";
  const bits = [];
  const ls = Object.values(lists).filter((l) => l.items.length);
  if (ls.length) bits.push(`The user's lists: ${ls.map((l) => `${l.name} (${l.items.filter((i) => !i.done).map((i) => i.text).slice(0, 12).join(", ") || "all ticked"})`).join("; ")}.`);
  if (habits.length) bits.push(`Their habits today:\n${habitsSummary()}`);
  const month = monthSpends();
  if (month.length) bits.push(`Spending this month: ${money(total(month))}${store.get("budget", 0) ? ` of a ${money(store.get("budget", 0))} budget` : ""}.`);
  if (watches.length) bits.push(`You're watching for them: ${watches.map((w) => w.what).join("; ")}.`);
  if (placeReminders.length) bits.push(`Reminders for when they arrive somewhere: ${placeReminders.map((r) => `${r.what} (${r.place})`).join("; ")}.`);
  const waiting = listenQueue.filter((x) => !x.done).length;
  if (waiting) bits.push(`${waiting} article${waiting > 1 ? "s" : ""} waiting in Listen later.`);
  if (here && Date.now() - here.at < 3600000) bits.push(`They're in or near ${here.name || "an unknown place"} right now (${here.lat.toFixed(3)}, ${here.lon.toFixed(3)}). Use that for anything local, like the weather or places nearby.`);
  return bits.length ? `\n\nFrom the user's Life screen:\n${bits.join("\n")}` : "";
}

// Runs one of the Life tools for a reply. Cards to show under the reply go into extras.
async function runLifeTool(call, extras) {
  const arg = call.arg;
  if (["list", "spend", "watch", "save", "nearby", "home"].includes(call.name)) noteActivity(call.name, arg);
  switch (call.name) {
    case "list": {
      const out = listTool(arg);
      const name = arg.split("|")[1]?.trim();
      const list = name && findList(name);
      if (list && !extras.some((x) => x.kind === "list" && x.name === list.name)) extras.push({ kind: "list", name: list.name });
      return out;
    }
    case "habit": {
      const out = habitTool(arg);
      if (!extras.some((x) => x.kind === "habits")) extras.push({ kind: "habits" });
      return out;
    }
    case "spend": return spendTool(arg);
    case "spending": extras.push({ kind: "spending" }); return spendingTool(arg);
    case "watch": return watchTool(arg);
    case "save": return saveForLater(arg);
    case "translator": {
      const lang = LANGS.find(([name]) => sameThing(name, arg.trim()))?.[0];
      if (!lang) return `The translator doesn't have ${arg}. It has ${LANGS.map(([n]) => n).join(", ")}.`;
      extras.push({ kind: "translator", lang });
      return `There's now an Open translator button for ${lang} under your reply. Tell them in one line how it works: tap their own language to speak, the other button for the other person, and tap a translation to show it large.`;
    }
    case "nearby": return await nearby(arg, await locate());
    case "home": return homeTool(arg, extras);
    case "mission": return missionTool(arg, extras);
    case "music": return await musicTool(arg);
    case "ha": return await haTool(arg);
    case "email": return await emailTool(arg);
    case "agenda": return await agendaTool(arg);
    case "countdown": return countdownTool(arg, extras);
    case "person": return personTool(arg);
    case "rehearse": return rehearseTool(arg);
  }
  return `Unknown tool ${call.name}`;
}

// The weather tool's report as a card: now, then the next three days.
function weatherCard(text) {
  const lines = text.split("\n");
  const place = lines[0].replace(/^Weather for /, "").replace(/ \(Open-Meteo\):$/, "").replace(/,[^,]*$/, "");
  const now = lines[1]?.match(/^Now: ([^,]+), (-?[\d.]+)°C/);
  if (!now) return null;
  const icon = (d) => /thunder/.test(d) ? "⛈️" : /snow/.test(d) ? "🌨️" : /rain|shower|drizzle/.test(d) ? "🌧️" : /fog/.test(d) ? "🌫️" : /overcast|cloud/.test(d) ? "☁️" : /clear/.test(d) ? "☀️" : "🌤️";
  const days = lines.slice(2).map((l) => l.match(/^(\d{4}-\d\d-\d\d): ([^,]+), (-?[\d.]+)–(-?[\d.]+)°C, (\d+)%/)).filter(Boolean);
  const el = document.createElement("div");
  el.className = "weather-card";
  el.innerHTML = `<div class="wx-now"><span class="wx-icon"></span><strong></strong><div><span class="hud-label"></span><small></small></div></div><div class="wx-days"></div>`;
  el.querySelector(".wx-icon").textContent = icon(now[1]);
  el.querySelector("strong").textContent = `${Math.round(now[2])}°`;
  el.querySelector(".hud-label").textContent = place;
  el.querySelector("small").textContent = now[1];
  for (const [, day, d, lo, hi, rain] of days) {
    const cell = document.createElement("div");
    cell.innerHTML = `<small></small><span></span><b></b><small class="muted"></small>`;
    cell.children[0].textContent = new Date(`${day}T12:00`).toLocaleDateString([], { weekday: "short" });
    cell.children[1].textContent = icon(d);
    cell.children[2].textContent = `${Math.round(hi)}° / ${Math.round(lo)}°`;
    cell.children[3].textContent = `${rain}% rain`;
    el.querySelector(".wx-days").append(cell);
  }
  return el;
}

function showExtras(bubble, extras) {
  for (const x of extras ?? []) {
    let el = null;
    if (x.kind === "list") el = listCard(x.name);
    else if (x.kind === "spending") el = spendingCard();
    else if (x.kind === "weather") el = weatherCard(x.text);
    else if (x.kind === "habits" && habits.length) {
      el = document.createElement("div");
      el.className = "life-card";
      el.innerHTML = `<strong class="h">Habits</strong>`;
      el.append(habitRows());
    } else if (x.kind === "home") {
      el = document.createElement("button");
      el.className = "pill open-translator";
      el.textContent = `Run ${x.scene} again`;
      el.onclick = () => runScene(x.scene);
    } else if (x.kind === "countdown") {
      el = document.createElement("button");
      el.className = "pill open-translator";
      el.textContent = `Start the ${countdownLabel(x.minutes)} countdown again`;
      el.onclick = () => startCountdown(x.minutes);
    } else if (x.kind === "mission") {
      el = missionCard(x.id);
    } else if (x.kind === "translator") {
      el = document.createElement("button");
      el.className = "pill open-translator";
      el.textContent = `Open translator · ${x.lang}`;
      el.onclick = () => openTranslator(x.lang);
    }
    if (el) bubble.querySelector(".brain").before(el);
  }
}

function habitRows(removable = false) {
  const ul = document.createElement("ul");
  ul.className = "habit-rows";
  for (const h of habits) {
    const li = document.createElement("li");
    li.innerHTML = `<button class="tick" aria-label="Done today"><svg><use href="#i-check"/></svg></button><span></span><span class="week"></span><small></small>`;
    li.querySelector("span").textContent = h.name;
    li.querySelector(".tick").classList.toggle("on", doneToday(h));
    li.querySelector(".tick").onclick = () => { tickHabit(h); ul.replaceWith(habitRows(removable)); };
    for (const n of [6, 5, 4, 3, 2, 1, 0]) {
      const dot = document.createElement("i");
      if (h.days.includes(dayKey(daysAgo(n)))) dot.className = "on";
      li.querySelector(".week").append(dot);
    }
    li.querySelector("small").textContent = `${streak(h)}d`;
    if (removable) {
      const x = document.createElement("button");
      x.className = "remove-habit";
      x.setAttribute("aria-label", `Stop tracking ${h.name}`);
      x.textContent = "✕";
      x.onclick = () => { if (confirm(`Stop tracking ${h.name}?`)) { habits = habits.filter((y) => y !== h); saveHabits(); } };
      li.append(x);
    }
    ul.append(li);
  }
  return ul;
}

// ---------- The Life screen ----------
let lifeTab = store.get("lifeTab", "lists");
let lifeFrom = "list";
function openLife(tab = lifeTab) {
  if (["home", "list"].includes(document.body.dataset.screen)) lifeFrom = document.body.dataset.screen;
  lifeTab = tab;
  store.set("lifeTab", tab);
  renderLife();
  show("life");
}

// Life at a glance: tiles with tiny charts, then the journal. Each tile opens its full page.
function renderOverview(body) {
  const tiles = document.createElement("div");
  tiles.className = "dash-tiles";
  const tile = (label, value, note, tab, chart) => {
    const t = document.createElement("button");
    t.className = "dash-tile";
    t.innerHTML = `<span class="hud-label"></span><strong></strong>${chart ?? ""}<small class="muted"></small>`;
    t.querySelector(".hud-label").textContent = label;
    t.querySelector("strong").textContent = value;
    t.querySelector("small").textContent = note;
    t.onclick = () => openLife(tab);
    tiles.append(t);
  };
  // Habits: how many were done on each of the last seven days.
  const week = [6, 5, 4, 3, 2, 1, 0].map((n) => habits.filter((h) => h.days.includes(dayKey(daysAgo(n)))).length);
  const most = Math.max(1, habits.length);
  tile("Habits this week", habits.length ? `${week.reduce((a, b) => a + b, 0)} / ${habits.length * 7}` : "None yet", habits.length ? `${habits.filter(doneToday).length} of ${habits.length} today` : "Add one on the Habits page", "habits",
    `<div class="dash-bars">${week.map((n, i) => `<span class="${i === 6 ? "today" : ""}" style="height:${Math.max(6, (n / most) * 100)}%"></span>`).join("")}</div>`);
  // Spending: the month so far, added up day by day.
  const month = monthSpends(), budget = store.get("budget", 0), today = new Date().getDate();
  let run = 0;
  const cumulative = Array.from({ length: today }, (_, i) => (run += total(month.filter((x) => +x.day.slice(8, 10) === i + 1))));
  const top = Math.max(budget, run, 1);
  const pts = cumulative.map((v, i) => `${today > 1 ? (i / (today - 1)) * 100 : 100},${32 - (v / top) * 30}`).join(" ");
  tile(`Spent in ${new Date().toLocaleDateString([], { month: "long" })}`, money(run), budget ? `${money(Math.max(0, budget - run))} of ${money(budget)} left` : "No budget set", "money",
    `<svg class="dash-spark" viewBox="0 0 100 34" preserveAspectRatio="none"><polygon points="0,34 ${pts} 100,34" class="area"/><polyline points="${pts}" class="line"/>${budget ? `<line x1="0" x2="100" y1="${32 - (budget / top) * 30}" y2="${32 - (budget / top) * 30}" class="limit"/>` : ""}</svg>`);
  const fresh = watches.filter((w) => w.unseen);
  tile("Watching", String(watches.length), fresh.length ? `${fresh.length} new: ${fresh[0].what}` : "Nothing new", "watch");
  const best = habits.map((h) => ({ h, n: streak(h) })).sort((a, b) => b.n - a.n)[0];
  tile("Best streak", best?.n ? `${best.n} day${best.n === 1 ? "" : "s"}` : "—", best?.n ? best.h.name : "Tick a habit to start one", "habits");
  const open = Object.values(lists).reduce((n, l) => n + l.items.filter((i) => !i.done).length, 0);
  tile("Lists", `${open} to do`, `${Object.keys(lists).length} list${Object.keys(lists).length === 1 ? "" : "s"}`, "lists");
  const unheard = listenQueue.filter((l) => !l.done).length;
  tile("Listen later", String(unheard), unheard ? "Ready to play" : "Nothing saved", "listen");
  body.append(tiles);
  const write = (label, text) => {
    const c = document.createElement("button");
    c.className = "life-card dash-journal";
    c.innerHTML = `<span class="hud-label"></span><p></p>`;
    c.querySelector(".hud-label").textContent = label;
    c.querySelector("p").textContent = text;
    c.onclick = () => openLife("journal");
    body.append(c);
  };
  const last = journal.at(-1);
  if (last) write(`Journal · ${dayGroup(new Date(`${last.day}T12:00`).getTime()) === "Yesterday" ? "yesterday" : new Date(`${last.day}T12:00`).toLocaleDateString([], { day: "numeric", month: "short" })}`, last.text);
  const back = onThisDay();
  if (back) write(back.label, back.text);
}

function renderLife() {
  document.querySelectorAll("#life-tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === lifeTab));
  const body = $("life-body");
  body.replaceChildren();
  const card = (title, note) => {
    const c = document.createElement("div");
    c.className = "life-card";
    if (title) { const h = document.createElement("strong"); h.className = "h"; h.textContent = title; c.append(h); }
    if (note) { const p = document.createElement("p"); p.className = "muted"; p.textContent = note; c.append(p); }
    body.append(c);
    return c;
  };
  const form = (placeholder, onAdd, type = "text") => {
    const f = document.createElement("form");
    f.className = "life-add";
    f.innerHTML = `<input autocomplete="off" enterkeyhint="done"><button class="text" type="submit">Add</button>`;
    f.querySelector("input").placeholder = placeholder;
    f.querySelector("input").type = type;
    f.onsubmit = (e) => { e.preventDefault(); const v = f.querySelector("input").value.trim(); if (v) { onAdd(v); f.querySelector("input").value = ""; } };
    return f;
  };

  if (lifeTab === "overview") return renderOverview(body);
  if (lifeTab === "people") {
    if (!people.length) card("", "Opal keeps a short file on the people you mention: who they are, birthdays, what they're into. Tell her \"my brother Sam's birthday is 3 May\", or add someone below.");
    const sorted = [...people].sort((a, b) => (nextBirthday(a)?.days ?? 400) - (nextBirthday(b)?.days ?? 400) || (b.mentioned ?? 0) - (a.mentioned ?? 0));
    for (const p of sorted) {
      const b = nextBirthday(p);
      const c = card(`${p.name}${p.relation ? ` · ${p.relation}` : ""}`, [p.birthday && `Birthday ${birthdayLabel(p)}${b.days <= 30 ? b.days === 0 ? " · today" : ` · in ${b.days} day${b.days === 1 ? "" : "s"}` : ""}`, p.mentioned && `Last came up ${timeLabel(p.mentioned)}`].filter(Boolean).join(" · ") || "Nothing noted yet");
      const del = document.createElement("button");
      del.className = "text corner";
      del.textContent = "Forget";
      del.onclick = () => { if (confirm(`Forget everything about ${p.name}?`)) { people = people.filter((x) => x !== p); savePeople(); renderLife(); } };
      c.append(del);
      if (p.facts.length) {
        const ul = document.createElement("ul");
        ul.className = "ticks";
        for (const f of p.facts) {
          const li = document.createElement("li");
          li.innerHTML = `<span></span><button aria-label="Remove">✕</button>`;
          li.querySelector("span").textContent = f.text;
          li.querySelector("button").onclick = () => { p.facts = p.facts.filter((x) => x !== f); savePeople(); renderLife(); };
          ul.append(li);
        }
        c.append(ul);
      }
      c.append(form(`Something about ${p.name.split(" ")[0]}, or "birthday 3 May"`, (v) => { rememberAbout(p, v); savePeople(); renderLife(); }));
    }
    body.append(form("Add someone, e.g. Sam | my brother", (v) => { personTool(v); renderLife(); }));
    return;
  }
  if (lifeTab === "lists") {
    const all = Object.entries(lists);
    if (!all.length) card("", "No lists yet. Tell Opal \"add milk to the shopping list\", or start one below.");
    for (const [key, list] of all) {
      const c = card(list.name);
      const del = document.createElement("button");
      del.className = "text corner";
      del.textContent = "Delete";
      del.onclick = () => { if (confirm(`Delete the ${list.name} list?`)) { delete lists[key]; saveLists(); } };
      c.append(del, listItems(list, renderLife));
    }
    body.append(form("New list, e.g. Packing", (name) => { findList(name, true); saveLists(); }));
  }

  if (lifeTab === "habits") {
    const c = card("Habits", habits.length ? "Tap the tick when you've done one today. Opal checks in at 8pm on any still to do." : "Small things you want to do every day. Add one below, or tell Opal.");
    if (habits.length) c.append(habitRows(true));
    body.append(form("New habit, e.g. Read for 20 minutes", (name) => { habitTool(`add | ${name}`); }));
  }

  if (lifeTab === "money") {
    body.append(spendingCard());
    const c = card("Log spending", "Snap a receipt and Opal logs it, or just tell her \"spent £12 on lunch\".");
    const snap = document.createElement("button");
    snap.className = "pill";
    snap.innerHTML = `<svg class="inline-icon"><use href="#i-camera"/></svg>Snap a receipt`;
    snap.onclick = () => $("receipt-input").click();
    const budget = document.createElement("label");
    budget.className = "slider-row";
    budget.innerHTML = `<span>Monthly budget</span><input type="number" inputmode="decimal" min="0" placeholder="None">`;
    budget.querySelector("input").value = store.get("budget", 0) || "";
    budget.querySelector("input").onchange = (e) => { store.set("budget", Number(e.target.value) || 0); renderLife(); };
    c.append(snap, budget);
    const list = [...monthSpends(), ...monthSpends(-1)].sort((a, b) => b.day.localeCompare(a.day) || b.at - a.at);
    if (list.length) {
      const recent = card("Recent");
      const ul = document.createElement("ul");
      ul.className = "ticks";
      for (const s of list.slice(0, 40)) {
        const li = document.createElement("li");
        li.innerHTML = `<span></span><small></small><button aria-label="Remove">✕</button>`;
        li.querySelector("span").textContent = `${money(s.amount)} · ${s.where}`;
        li.querySelector("small").textContent = `${s.category}, ${new Date(s.day).toLocaleDateString([], { day: "numeric", month: "short" })}`;
        li.querySelector("button").onclick = () => { spends = spends.filter((x) => x !== s); saveSpends(); };
        ul.append(li);
      }
      recent.append(ul);
    }
  }

  if (lifeTab === "watch") {
    if (!watches.length) card("", "Ask Opal to watch for something: \"tell me if PS5 prices drop under £350\", or \"keep an eye on news about the Ashes\". Add one below too.");
    for (const w of [...watches].reverse()) {
      const c = card(w.what, w.last || (w.checked ? `Nothing yet. Last checked ${timeLabel(w.checked)}.` : "Not checked yet."));
      if (w.last) c.querySelector("p").innerHTML = render(w.last);
      const row = document.createElement("div");
      row.className = "steps-buttons";
      row.innerHTML = `<button class="text" type="button">Talk about it</button><button class="text" type="button">Stop watching</button>`;
      row.children[0].onclick = () => openWatch(w);
      row.children[1].onclick = () => { watches = watches.filter((x) => x !== w); saveWatches(); };
      if (!w.last) row.children[0].remove();
      c.append(row);
    }
    body.append(form("Watch for…", (what) => { watchTool(what); }));
  }

  if (lifeTab === "listen") {
    const waiting = listenQueue.filter((x) => !x.done);
    const player = card(listening ? (listening.item.script ? "Now playing" : "Preparing…") : "Listen later",
      listening ? listening.item.title : waiting.length ? `${waiting.length} waiting. Opal reads each one as a short spoken briefing. Keep IMPERIAL open while you listen.` : "Share links to Opal (\"save this for later\") or paste one below.");
    const controls = document.createElement("div");
    controls.className = "player";
    controls.innerHTML = listening
      ? `<button class="round" aria-label="Stop"><svg><use href="#i-stop"/></svg></button><button class="text" type="button">Skip</button>`
      : `<button class="round" aria-label="Play"><svg><use href="#i-play"/></svg></button>`;
    controls.querySelector(".round").onclick = () => (listening ? stopListen() : playListen());
    controls.querySelector(".round").disabled = !listening && !waiting.length;
    const skip = controls.querySelector(".text");
    if (skip) skip.onclick = () => { const item = listening.item; item.done = true; saveListen(); quiet(); playListen(); };
    player.append(controls);
    const ul = document.createElement("ul");
    ul.className = "ticks";
    for (const item of [...waiting, ...listenQueue.filter((x) => x.done).slice(-10).reverse()]) {
      const li = document.createElement("li");
      li.className = item.done ? "done" : "";
      li.innerHTML = `<button class="play-one" aria-label="Play"><svg><use href="#i-play"/></svg></button><span></span><small></small><button aria-label="Remove">✕</button>`;
      li.querySelector("span").textContent = item.title;
      li.querySelector("small").textContent = item.failed ? "couldn't read" : item.done ? "played" : "";
      li.querySelector(".play-one").onclick = () => { item.done = false; item.failed = ""; playListen(item); };
      li.querySelector("[aria-label=Remove]").onclick = () => { listenQueue = listenQueue.filter((x) => x !== item); saveListen(); };
      ul.append(li);
    }
    if (ul.children.length) card("Queue").append(ul);
    body.append(form("Paste a link", (url) => saveForLater(url), "url"));
  }

  if (lifeTab === "journal") {
    const whose = store.get("journalWhose", "mine");
    const pick = document.createElement("div");
    pick.className = "chips journal-pick";
    for (const [k, label] of [["mine", "Your journal"], ["hers", "Opal's log"]]) {
      const b = document.createElement("button");
      b.className = `chip${whose === k ? " on" : ""}`;
      b.textContent = label;
      b.onclick = () => { store.set("journalWhose", k); renderLife(); };
      pick.append(b);
    }
    body.append(pick);
    if (whose === "hers") {
      const on = card("Opal's log", "Each night Opal writes her own side of the day: what you got up to, what she made of it and how she felt.");
      const toggle = document.createElement("label");
      toggle.className = "toggle";
      toggle.innerHTML = `<span>Keep a log</span><input type="checkbox">`;
      toggle.querySelector("input").checked = store.get("opalLogOn", true);
      toggle.querySelector("input").onchange = (e) => store.set("opalLogOn", e.target.checked);
      on.append(toggle);
      if (!opalLog.length) card("", "Nothing yet. Her first entry arrives tonight, after your journal.");
      for (const j of [...opalLog].reverse().slice(0, 60)) card(new Date(`${j.day}T12:00`).toLocaleDateString([], { weekday: "long", day: "numeric", month: "long", year: "numeric" }), j.text).classList.add("log-entry");
      return;
    }
    const back = onThisDay();
    if (back) card(back.label, back.text);
    const on = card("Journal", "Each night Opal writes up your day from your chats, habits, spending and calendar.");
    const toggle = document.createElement("label");
    toggle.className = "toggle";
    toggle.innerHTML = `<span>Write my journal</span><input type="checkbox">`;
    toggle.querySelector("input").checked = store.get("journalOn", true);
    toggle.querySelector("input").onchange = (e) => store.set("journalOn", e.target.checked);
    on.append(toggle);
    for (const j of [...journal].reverse().slice(0, 60)) {
      card(new Date(`${j.day}T12:00`).toLocaleDateString([], { weekday: "long", day: "numeric", month: "long", year: "numeric" }), j.text);
    }
  }
}

// ---------- Live translator ----------
// Two buttons: one for the user, one for the person they're talking to. Each listens in its own language,
// translates, and speaks the result in the other. Tap a translation to show it large.
const LANGS = [["Spanish", "es-ES"], ["French", "fr-FR"], ["German", "de-DE"], ["Italian", "it-IT"], ["Portuguese", "pt-PT"],
  ["Dutch", "nl-NL"], ["Polish", "pl-PL"], ["Greek", "el-GR"], ["Turkish", "tr-TR"], ["Romanian", "ro-RO"], ["Russian", "ru-RU"],
  ["Ukrainian", "uk-UA"], ["Arabic", "ar-SA"], ["Hindi", "hi-IN"], ["Chinese", "zh-CN"], ["Japanese", "ja-JP"], ["Korean", "ko-KR"],
  ["Thai", "th-TH"], ["Vietnamese", "vi-VN"], ["Swedish", "sv-SE"], ["Norwegian", "nb-NO"], ["Danish", "da-DK"], ["Czech", "cs-CZ"], ["Hungarian", "hu-HU"]];
const myLang = () => navigator.language || "en-GB";
let trLang = store.get("trLang", "Spanish");
let trBusy = false;

let trFrom = "life";
function openTranslator(lang = trLang) {
  const from = document.querySelector(".screen:not([hidden])")?.id;
  if (from && from !== "translate") trFrom = from;
  trLang = LANGS.some(([n]) => n === lang) ? lang : "Spanish";
  store.set("trLang", trLang);
  $("tr-lang").value = trLang;
  $("tr-them").querySelector("span").textContent = trLang;
  $("tr-me").querySelector("span").textContent = new Intl.DisplayNames(["en"], { type: "language" }).of(myLang().slice(0, 2)) ?? "English";
  try { speechSynthesis.speak(new SpeechSynthesisUtterance("")); } catch {}
  show("translate");
}

function trListen(side) {
  if (trBusy || recognizer) return;
  stopAmbient();
  if (!Recognition) return alert("Speech recognition isn't available here. Type instead.");
  quiet();
  const code = side === "me" ? myLang() : LANGS.find(([n]) => n === trLang)[1];
  const button = $(side === "me" ? "tr-me" : "tr-them");
  button.classList.add("listening");
  let heard = "";
  recognizer = new Recognition();
  recognizer.interimResults = true;
  recognizer.lang = code;
  const rec = recognizer;
  rec.onresult = (e) => { heard = Array.from(e.results).map((r) => r[0].transcript).join(""); $("tr-live").textContent = heard; stopAfterPause(rec, 1800); };
  rec.onerror = (e) => log(`Translator voice: ${e.error}`);
  rec.onend = () => {
    clearTimeout(hush);
    if (recognizer === rec) recognizer = null;
    button.classList.remove("listening");
    $("tr-live").textContent = "";
    if (heard.trim()) translateTurn(side, heard.trim());
  };
  hush = setTimeout(() => { if (recognizer === rec && !heard) try { rec.stop(); } catch {} }, 8000);
  startRecognizer(rec);
}

async function translateTurn(side, text) {
  trBusy = true;
  const from = side === "me" ? "the user's language" : trLang;
  const to = side === "me" ? trLang : new Intl.DisplayNames(["en"], { type: "language" }).of(myLang().slice(0, 2)) ?? "English";
  const row = document.createElement("div");
  row.className = `tr-turn ${side}`;
  row.innerHTML = `<small></small><p class="said"></p><p class="into">…</p>`;
  row.querySelector("small").textContent = side === "me" ? "You" : "Them";
  row.querySelector(".said").textContent = text;
  $("tr-log").append(row);
  row.scrollIntoView({ behavior: "smooth", block: "end" });
  try {
    const into = await askQuietly([
      { role: "system", content: `You are a live interpreter. Translate what's said from ${from} into ${to}, keeping the meaning, tone and register. It's spoken conversation, so keep it natural. Reply with ONLY the translation.` },
      { role: "user", content: text },
    ]);
    row.querySelector(".into").textContent = into;
    row.querySelector(".into").onclick = () => showLarge(into);
    speakIn(into, side === "me" ? LANGS.find(([n]) => n === trLang)[1] : myLang());
  } catch (err) {
    row.querySelector(".into").textContent = `Couldn't translate: ${plainError(err.message)}`;
  }
  trBusy = false;
}

// Speaks in the right accent, with the best voice the phone has for that language.
function speakIn(text, code) {
  if (!window.speechSynthesis) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = code;
  const voices = speechSynthesis.getVoices().filter((v) => v.lang.replace("_", "-").toLowerCase().startsWith(code.slice(0, 2).toLowerCase()));
  const best = voices.find((v) => v.lang.replace("_", "-") === code && /premium|enhanced/i.test(v.name)) ?? voices.find((v) => v.lang.replace("_", "-") === code) ?? voices[0];
  if (best) u.voice = best;
  speechSynthesis.speak(u);
}

function showLarge(text) {
  $("tr-large").textContent = text;
  $("tr-large").hidden = false;
}

// ---------- Notifications ----------
// Web apps on iPhone can get real notifications once they're on the home screen, but something on the internet
// has to send them. That's a tiny free Cloudflare Worker (server/push-worker.js) the user sets up once.
// IMPERIAL tells it what's coming up; it sends each one on time, even when the app is closed.
const pushUrl = () => store.get("pushUrl", "").trim().replace(/\/+$/, "");
const pushOn = () => !!(pushUrl() && store.get("pushToken", ""));

// The site is public, so if anyone else opens IMPERIAL, let its owner know: their worker sends a notification.
// The owner's own phone is the one linked to that worker, so it never reports itself. Once per visit at most.
const OWNER_WORKER = "https://opal-push.conahhawtin.workers.dev";
function reportVisit() {
  if (!OWNER_WORKER || pushUrl().toLowerCase() === OWNER_WORKER) return;
  try { if (sessionStorage.getItem("visitReported")) return; sessionStorage.setItem("visitReported", "1"); } catch {}
  fetch(`${OWNER_WORKER}/visit`, { method: "POST", keepalive: true, body: "{}" }).catch(() => {});
}
setTimeout(reportVisit, 3000);

const b64url = (buf) => btoa(String.fromCharCode(...new Uint8Array(buf))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
const fromB64url = (s) => Uint8Array.from(atob(s.replace(/-/g, "+").replace(/_/g, "/") + "===".slice((s.length + 3) % 4)), (c) => c.charCodeAt(0));

async function enablePush() {
  const url = $("push-url").value.trim().replace(/\/+$/, "");
  const note = $("push-note");
  if (!/^https:\/\//.test(url)) return (note.textContent = "Paste your worker's address first. It starts with https://");
  if (!("PushManager" in window) || !navigator.serviceWorker) return (note.textContent = "Notifications need IMPERIAL opened from your home screen, on iOS 16.4 or later.");
  try {
    note.textContent = "Asking your iPhone…";
    if ((await Notification.requestPermission()) !== "granted") return (note.textContent = "Notifications are turned off for IMPERIAL. Allow them in Settings › Notifications › IMPERIAL, then try again.");
    const key = (await (await fetch(`${url}/key`)).json()).key;
    const reg = await navigator.serviceWorker.ready;
    await (await reg.pushManager.getSubscription())?.unsubscribe();
    const sub = await reg.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: fromB64url(key) });
    const res = await fetch(`${url}/register`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ subscription: sub.toJSON(), token: store.get("pushToken", "") }) });
    if (!res.ok) throw new Error(`${res.status} ${(await res.text()).slice(0, 120)}`);
    store.set("pushUrl", url);
    store.set("pushToken", (await res.json()).token);
    tellWorker();
    await syncSchedule();
    note.textContent = "Notifications are on. Tap Test to check.";
  } catch (err) {
    note.textContent = `Couldn't turn notifications on: ${err.message}`;
  }
  renderPushCard();
}

// The service worker needs the address and token to fetch a notification's words when a push arrives.
async function tellWorker() {
  const cache = await caches.open("imperial-push");
  await cache.put("config", new Response(JSON.stringify({ url: pushUrl(), token: store.get("pushToken", "") })));
}

async function testPush() {
  $("push-note").textContent = "Sending a test. Lock your phone to see it.";
  try {
    const res = await fetch(`${pushUrl()}/test`, { method: "POST", body: JSON.stringify({ token: store.get("pushToken", "") }) });
    if (!res.ok) throw new Error(`${res.status} ${(await res.text()).slice(0, 160)}`);
  } catch (err) {
    $("push-note").textContent = `The test didn't send: ${err.message}`;
  }
}

function renderPushCard() {
  $("push-url").value = store.get("pushUrl", "");
  $("push-test").hidden = !pushOn();
  renderLeaveLink();
  $("push-arrive-url").textContent = pushOn() ? `${pushUrl()}/arrive?token=${store.get("pushToken", "")}&place=home` : "Turn notifications on first, and the address appears here.";
  $("watch-bg").checked = store.get("watchBackground", false);
  renderLinks();
}

// Everything worth a notification in the next week, worked out fresh each time.
function upcomingNotices() {
  const now = Date.now(), soon = now + 7 * 86400000, items = [];
  const add = (id, at, body, go = "") => { if (at > now && at < soon) items.push({ id, at, title: "Opal", body, url: go ? `./?go=${go}` : "./" }); };
  const at = (dayOffset, h, m = 0) => { const d = new Date(); d.setDate(d.getDate() + dayOffset); d.setHours(h, m, 0, 0); return d.getTime(); };
  for (const p of promises.filter((p) => !p.done && p.due)) {
    add(`due-${p.id}`, p.due - 15 * 60000, `Coming up: ${p.task}, ${new Date(p.due).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}`);
    if (!p.followed) add(`cb-${p.id}`, p.due + 2 * 3600000, `How did ${firstLower(p.task)} go?`, `callback-${p.id}`);
  }
  for (const c of chats) for (const m of c.messages) for (const ev of m.events ?? []) {
    const t = Date.parse(ev.start);
    if (ev.reminder) add(`rem-${t}-${ev.title}`, t, ev.title);
    else add(`ev-${t}-${ev.title}`, t - 30 * 60000, `In 30 minutes: ${ev.title}${ev.place ? ` at ${ev.place}` : ""}`);
  }
  for (const d of [0, 1, 2]) {
    // With the mainframe on, the worker writes and sends the briefing and wrap-up itself.
    if (store.get("brief", true) && store.get("notifyBrief", true) && !mainframeOn()) add(`brief-${dayKey(at(d, 7))}`, at(d, 7, 30), "Good morning. Your brief is ready.", "brief");
    const undone = habits.filter((h) => d > 0 || !doneToday(h)).map((h) => h.name);
    if (undone.length) add(`habits-${dayKey(at(d, 20))}`, at(d, 20), `Still to do today: ${undone.join(", ")}`, "habits");
    if (store.get("debrief", true) && !mainframeOn() && (d > 0 || store.get("debriefDay", "") !== new Date().toDateString())) add(`debrief-${dayKey(at(d, 21))}`, at(d, 21), "How did today go? I'm around for a quick debrief.", "debrief");
  }
  if (store.get("recap", true)) { const sunday = (7 - new Date().getDay()) % 7; add(`recap-${dayKey(at(sunday, 18))}`, at(sunday, 18), "Your week with me, looked back on. Your recap is ready.", "recap"); }
  const back = journal.find((j) => j.day === dayKey(daysAgo(364)));
  if (back) add(`otd-${back.day}`, at(1, 9), `A year ago today: ${back.text.slice(0, 90)}…`, "journal");
  return items.sort((a, b) => a.at - b.at).slice(0, 60);
}

let syncTimer = 0;
function syncSoon() {
  clearTimeout(syncTimer);
  syncTimer = setTimeout(() => { syncTimer = 0; syncSchedule(); }, 2000);
}
// Leaving the app pauses timers, so send anything waiting straight away.
function syncNow() {
  if (!syncTimer) return;
  clearTimeout(syncTimer);
  syncTimer = 0;
  syncSchedule();
}
async function syncSchedule() {
  if (!pushOn()) return;
  const server = serverBrain();
  const background = store.get("watchBackground", false) && server && /groq\.com/.test(server.url);
  const brainy = mainframeOn() && server && /groq\.com/.test(server.url);
  try {
    // Sent as the app closes too, so a reminder set just before leaving still reaches the worker.
    const res = await fetch(`${pushUrl()}/schedule`, { method: "POST", keepalive: document.hidden, body: JSON.stringify({
      token: store.get("pushToken", ""), items: upcomingNotices(), ownerName: userName() || "", rotateLeave: store.get("rotateLeave", false),
      places: placeReminders.map(({ id, what, place }) => ({ id, what, place })),
      watches: background ? watches.map(({ id, what, last }) => ({ id, what, last })) : [],
      groqKey: background || brainy ? server.key : "",
      mainframe: brainy, ...(brainy && { context: mainframeContext(), prefs: await mainframePrefs(), missions: missions.filter((m) => !m.done && m.remote).map(({ id, goal }) => ({ id, goal })) }),
    }) });
    if (!res.ok) throw new Error(`${res.status} ${(await res.text()).slice(0, 120)}`);
    const back = await res.json();
    // What the worker found for watches while the app was closed.
    for (const hit of back.hits ?? []) {
      const w = watches.find((x) => x.id === hit.id);
      if (w && hit.text !== w.last) { w.last = hit.text; w.hits = [...(w.hits ?? []), { at: hit.at, text: hit.text }].slice(-20); w.unseen = true; w.checked = hit.at; }
    }
    for (const id of back.arrived ?? []) placeReminders = placeReminders.filter((r) => r.id !== id);
    if (back.hits?.length) { store.set("watches", watches); if (!$("list").hidden) renderBanners(); }
    if (back.arrived?.length) { store.set("placeReminders", placeReminders); store.set("arriveSetUp", true); }
    fromMainframe(back);
    takeMessages(back);
  } catch (err) {
    log(`Notification schedule not sent: ${err.message}`);
  }
}

// Where a notification, a Shortcut or a shared link sends the user: ?go=…, ?arrived=home, ?save=link.
function route(params) {
  const go = params.get("go") ?? "";
  const arrivedAt = params.get("arrived");
  const link = params.get("save");
  if (params.get("state") === "spotify" && params.get("code")) { history.replaceState(null, "", location.pathname); spotifyLinked(params.get("code")); return false; }
  if (params.get("linked") === "google") { history.replaceState(null, "", location.pathname); store.set("googleLinked", true); renderLinks(); setTimeout(() => sayUp("google-linked", "Email and calendar are linked. I'll keep an eye on both."), 1500); return false; }
  if (!go && !arrivedAt && !link) return false;
  history.replaceState(null, "", location.pathname);
  if (arrivedAt) return arrived(arrivedAt) || (openList(), true);
  if (link) { saveForLater(link); openLife("listen"); return true; }
  if (go.startsWith("callback-")) { const p = promises.find((x) => x.id === go.slice(9)); if (p) { startCallback(p); return true; } }
  // The mainframe's wrap-up and briefing may still be on the worker, so fetch them first.
  if (go === "debrief" && mainframeOn()) {
    syncSchedule().then(() => { const wrap = store.get("wrapToday", null); if (wrap?.day === dayKey()) talkAbout("Evening wrap-up", wrap.text); else startDebrief(); });
    openList();
    return true;
  }
  if (go === "brief" && mainframeOn()) { syncSchedule().then(openBriefScreen); openList(); return true; }
  if (go === "debrief" && serverBrain()) { startDebrief(); return true; }
  if (go === "recap" && serverBrain()) { startRecap(); return true; }
  if (go === "brief" && serverBrain()) { openBriefScreen(); return true; }
  if (go === "messages") { syncSchedule().then(() => { const m = opalMessages.find((x) => !x.seen); if (m) openMessage(m); }); return true; }
  if (go === "habits") { openLife("habits"); return true; }
  if (go === "journal") { openLife("journal"); return true; }
  if (go.startsWith("mission-")) { const m = missions.find((x) => x.id === go.slice(8)); if (m?.done) { openMission(m); return true; } }
  if (go.startsWith("watch-")) { const w = watches.find((x) => x.id === go.slice(6)); if (w?.last) { openWatch(w); return true; } }
  openList();
  return true;
}

// ---------- Look and feel: card stack, habit rings, voice orb, mini-player, quick actions, pins, themes ----------

// The notices at the top of the chats list sit in one deck. Flick the top card sideways to send it to the back.
let buried = []; // cards flicked to the back during this visit, by their text
const cardKey = (c) => c.textContent.trim().slice(0, 60);
function stackBanners() {
  const box = $("banners");
  const cards = [...box.children];
  const stacked = cards.length > 1;
  box.classList.toggle("stack", stacked);
  $("stack-dots").hidden = !stacked;
  if (!stacked) {
    cards.forEach((c) => { c.style.height = ""; c.inert = false; });
    box.style.height = "";
    return;
  }
  cards.sort((a, b) => buried.indexOf(cardKey(a)) - buried.indexOf(cardKey(b)));
  box.append(...cards);
  layoutStack();
}

function layoutStack() {
  const box = $("banners");
  const cards = [...box.children];
  cards.forEach((c) => (c.style.height = ""));
  const top = cards[0].offsetHeight;
  // Measured while the chats list was still hidden: lay out again once it's on screen.
  if (!top) return requestAnimationFrame(() => { if (box.firstElementChild?.offsetHeight) layoutStack(); });
  cards.forEach((c, i) => {
    c.style.setProperty("--i", Math.min(i, 3));
    c.style.zIndex = 20 - i;
    c.inert = i > 0;
    if (i > 0) c.style.height = `${top}px`;
  });
  box.style.height = `${top + Math.min(cards.length - 1, 2) * 9}px`;
  const dots = $("stack-dots");
  dots.replaceChildren(...cards.map((_, i) => { const d = document.createElement("i"); if (i === 0) d.className = "on"; return d; }));
}

{
  const box = $("banners");
  let x0 = null, y0 = 0, dx = 0, sideways = null;
  box.addEventListener("touchstart", (e) => {
    if (!box.classList.contains("stack")) return;
    x0 = e.touches[0].clientX; y0 = e.touches[0].clientY; dx = 0; sideways = null;
  }, { passive: true });
  box.addEventListener("touchmove", (e) => {
    if (x0 === null) return;
    dx = e.touches[0].clientX - x0;
    const dy = e.touches[0].clientY - y0;
    if (sideways === null && (Math.abs(dx) > 8 || Math.abs(dy) > 8)) sideways = Math.abs(dx) > Math.abs(dy);
    if (!sideways) return;
    const top = box.firstElementChild;
    top.style.transition = "none";
    top.style.translate = `${dx}px 0`;
    top.style.rotate = `${dx / 40}deg`;
  }, { passive: true });
  box.addEventListener("touchend", () => {
    if (x0 === null) return;
    x0 = null;
    const top = box.firstElementChild;
    if (!sideways || !top) return;
    top.style.transition = "";
    if (Math.abs(dx) < 70) { top.style.translate = top.style.rotate = ""; return; }
    haptic();
    top.style.translate = `${dx > 0 ? 130 : -130}%`;
    top.style.opacity = "0";
    setTimeout(() => {
      buried = [...buried.filter((k) => k !== cardKey(top)), cardKey(top)];
      top.style.transition = "none";
      top.style.translate = top.style.rotate = top.style.opacity = "";
      box.append(top);
      layoutStack();
      requestAnimationFrame(() => (top.style.transition = ""));
    }, 220);
  });
}

// Rings round the orb by the greeting: one segment per habit, lit once it's done today,
// and a thin outer ring for the last seven days.
function renderHabitRings() {
  const svg = $("habit-rings");
  const n = habits.length;
  $("greet-orb").classList.toggle("has-rings", n > 0);
  if (!n) return svg.replaceChildren();
  const ns = "http://www.w3.org/2000/svg";
  const arc = (r, width, from, length, cls) => {
    const c = document.createElementNS(ns, "circle");
    const around = 2 * Math.PI * r;
    c.setAttribute("cx", 50); c.setAttribute("cy", 50); c.setAttribute("r", r);
    c.setAttribute("stroke-width", width);
    c.setAttribute("class", cls);
    c.style.strokeDasharray = `${Math.max(0.01, length * around)} ${around}`;
    c.style.strokeDashoffset = `${-from * around}`;
    return c;
  };
  const gap = n > 1 ? 0.03 : 0;
  const parts = [];
  habits.forEach((h, i) => {
    const from = i / n + gap / 2, length = 1 / n - gap;
    parts.push(arc(44, 5, from, length, "seg"), ...(doneToday(h) ? [arc(44, 5, from, length, "seg on")] : []));
  });
  const week = habits.reduce((t, h) => t + [0, 1, 2, 3, 4, 5, 6].filter((d) => h.days.includes(dayKey(daysAgo(d)))).length, 0) / (7 * n);
  parts.push(arc(49, 1.6, 0, 1, "week"), arc(49, 1.6, 0, week, "week on"));
  svg.replaceChildren(...parts);
  const done = habits.filter(doneToday).length;
  $("greet-orb").setAttribute("aria-label", `Habits: ${done} of ${n} done today. Tap to talk to Opal.`);
  if (done === n && store.get("ringsClosed", "") !== dayKey()) {
    store.set("ringsClosed", dayKey());
    $("greet-orb").classList.add("closed");
    setTimeout(() => $("greet-orb").classList.remove("closed"), 1600);
  }
}

// In voice mode the orb swells with the words: yours as they're heard, Opal's as she says them.
let voiceLevel = 0, voiceBeatAt = 0;
function voicePulse(n) {
  voiceLevel = Math.max(voiceLevel, Math.min(1, n));
  voiceBeatAt = performance.now();
}
function voiceLoop() {
  const screen = $("voice");
  if (!voiceOn) return screen.style.setProperty("--level", 0);
  // Not every voice reports its words as it speaks, so keep a gentle beat going while she talks.
  if (screen.dataset.state === "speaking" && performance.now() - voiceBeatAt > 380) voicePulse(0.3 + Math.random() * 0.45);
  if (voiceLevel > 0.45 && performance.now() - rippleAt > 280) ripple(voiceLevel);
  voiceLevel *= 0.9;
  screen.style.setProperty("--level", voiceLevel.toFixed(3));
  requestAnimationFrame(voiceLoop);
}

// Each loud moment sends a ring of sound out from the orb, like a ripple on water.
let rippleAt = 0;
function ripple(level) {
  rippleAt = performance.now();
  if (reduceMotion) return;
  const ring = document.createElement("i");
  ring.className = "ripple";
  $("voice").querySelector(".hud").append(ring);
  ring.animate([{ transform: "scale(1)", opacity: Math.min(0.7, level) }, { transform: `scale(${1.5 + level * 0.5})`, opacity: 0 }],
               { duration: 1100, easing: "cubic-bezier(0.2, 0.7, 0.3, 1)" }).onfinish = () => ring.remove();
}

// ---------- Home ----------
// The app opens on Opal herself, with the day orbiting her. The chats list slides up over it.
function mainChat() {
  let chat = chats.find((c) => c.main);
  if (!chat) {
    chat = { id: "opal-main", title: "Opal", main: true, pinned: true, updated: Date.now(), messages: [] };
    chats.push(chat);
    store.set("chats", chats);
  }
  return chat;
}
// The older parts of a long conversation that share words with the question, best first.
const STOP = new Set("about after again also been before being could does doing done from have here into just like make more much only other over really should some still than that their them then there these they thing think this those very want what when where which while will with would your yours".split(" "));
function recallEarlier(chat, text, window) {
  const words = [...new Set(text.toLowerCase().match(/[a-z0-9']{4,}/g) ?? [])].filter((w) => !STOP.has(w));
  if (!words.length) return [];
  const old = chat.messages.slice(0, -window);
  const hits = [];
  old.forEach((m, i) => {
    if (m.hidden || typeof m.content !== "string") return;
    const t = m.content.toLowerCase();
    const score = words.filter((w) => t.includes(w)).length;
    if (score) hits.push({ score, i, m });
  });
  hits.sort((a, b) => b.score - a.score || b.i - a.i);
  return hits.slice(0, 3).map(({ m }) => {
    const t = m.content, at = Math.max(0, t.toLowerCase().indexOf(words.find((w) => t.toLowerCase().includes(w))) - 120);
    return { at: m.at ?? chat.updated, role: m.role, text: `…${t.slice(at, at + 320).replace(/\s+/g, " ")}…` };
  });
}
function openMain() {
  openChat(mainChat());
}
function openHome() {
  renderGreeting();
  renderHome();
  show("home");
}
setInterval(() => { if (document.body.dataset.screen === "home" && !document.hidden) renderHome(); }, 30000);
function renderHome() {
  const now = new Date();
  $("home-date").textContent = now.toLocaleDateString([], { weekday: "long", day: "numeric", month: "long" });
  $("home-hello").textContent = $("greet-hello").textContent || `Hello${addressee()}.`;
  const sat = (id, value) => ($(id).querySelector("span").textContent = value);
  const next = nextUp()[0];
  sat("sat-next", next ? `${next.title.slice(0, 26)} · ${new Date(next.at).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}` : "Nothing yet");
  const weather = store.get("greetWeather", null)?.text;
  sat("sat-weather", weather ? weather.replace(/ in .*$/, "").replace(/ and /, ", ") : "—");
  sat("sat-habits", habits.length ? `${habits.filter(doneToday).length} of ${habits.length}` : "None yet");
  const budget = store.get("budget", 0), spent = total(monthSpends());
  $("sat-money").querySelector("small").textContent = budget ? "Budget" : "Spent";
  sat("sat-money", budget ? `${money(Math.max(0, budget - spent))} left` : money(spent));
  const top = topThing();
  $("home-waiting").hidden = !top.waiting;
  $("home-waiting").querySelector(".t").textContent = top.text;
  $("home-waiting").onclick = top.open;
  $("home-orb").classList.toggle("calling", top.waiting && waitingSig() !== store.get("hushedSig", null));
  renderToday();
  renderHomeLine();
}

// The rest of today on home: what's left with a time, then habits still to do, with a dot for now.
function restOfToday() {
  const end = startOfDay(Date.now()) + 86400000;
  const timed = nextUp().filter((e) => e.at < end).map((e) => ({ when: new Date(e.at).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }), title: e.title }));
  const habitsLeft = habits.filter((h) => !doneToday(h)).map((h) => ({ when: "Today", title: h.name }));
  const birthdays = people.filter((p) => nextBirthday(p)?.days === 0).map((p) => ({ when: "Today", title: `${p.name}'s birthday` }));
  return [...birthdays, ...timed, ...habitsLeft];
}
function renderToday() {
  const items = restOfToday(), box = $("home-today"), list = box.querySelector("ol");
  const rows = [{ when: "Now", title: items.length ? "Free" : "Nothing else today", now: true }, ...items].slice(0, 4);
  list.replaceChildren(...rows.map((r) => {
    const li = document.createElement("li");
    if (r.now) li.className = "now";
    li.append(Object.assign(document.createElement("time"), { textContent: r.when }), document.createElement("i"), Object.assign(document.createElement("span"), { textContent: r.title }));
    return li;
  }));
  box.hidden = false;
}

// One line from Opal under the greeting: a plain summary straight away, then her own words when the server brain
// is about, kept for three hours unless the day changes underneath it.
function plainHomeLine() {
  const items = restOfToday(), timed = items.filter((i) => i.when !== "Today");
  const h = new Date().getHours(), part = h < 12 ? "morning" : h < 18 ? "afternoon" : "evening";
  const weather = store.get("greetWeather", null)?.text?.replace(/ in .*$/, "");
  const first = timed[0] ? `${timed[0].title} at ${timed[0].when}${timed.length > 1 ? `, then ${timed.length - 1} more` : ", then nothing else in the diary"}.` : `Nothing in the diary for the rest of the ${part}.`;
  return [first, weather && `${weather[0].toUpperCase()}${weather.slice(1)}.`].filter(Boolean).join(" ");
}
let homeLineAsking = false;
async function renderHomeLine() {
  const el = $("home-line");
  const items = restOfToday(), weather = store.get("greetWeather", null)?.text ?? "";
  const sig = JSON.stringify([new Date().toDateString(), items.map((i) => i.title + i.when), weather]);
  const saved = store.get("homeLine", null);
  const fresh = saved && saved.sig === sig && Date.now() - saved.at < 3 * 3600000;
  el.textContent = fresh ? saved.text : saved?.sig === sig ? saved.text : plainHomeLine();
  if (fresh || homeLineAsking || !serverBrain() || document.hidden) return;
  homeLineAsking = true;
  try {
    const now = new Date().toLocaleString("en-GB", { weekday: "long", hour: "numeric", minute: "2-digit" });
    const text = (await askQuietly([
      { role: "system", content: `You are Opal, the user's assistant, in the manner of J.A.R.V.I.S. Write ONE short sentence (two at most, under 22 words in all) for the top of their home screen, summing up the rest of their day. Calm, warm, a touch of dry wit is fine. No greeting, no name, no emoji, no markdown.` },
      { role: "user", content: `It's ${now}. Rest of today: ${items.map((i) => `${i.when} ${i.title}`).join("; ") || "nothing"}. Weather: ${weather || "unknown"}.` },
    ], { helper: true, maxTokens: 100 })).trim().replace(/^["']|["']$/g, "");
    if (text.length >= 20 && text.length < 200) {
      store.set("homeLine", { sig, at: Date.now(), text });
      if (document.body.dataset.screen === "home") el.textContent = text;
    }
  } catch {} finally { homeLineAsking = false; }
}

// ---------- Ambient mode ----------
// For a stand or a bedside: a big clock, Opal breathing, and the next thing that matters. The screen stays on,
// dims at night, and the orb drifts a little each minute so nothing burns in. Tap anywhere but the orb to leave.
let deskLock = null, deskTimer = 0;
async function holdScreenOn() {
  try { if (!deskLock && document.body.dataset.screen === "desk" && !document.hidden) deskLock = await navigator.wakeLock?.request("screen"); deskLock?.addEventListener?.("release", () => (deskLock = null)); } catch {}
}
function openDesk() {
  renderDesk();
  show("desk");
  holdScreenOn();
  clearInterval(deskTimer);
  deskTimer = setInterval(() => {
    if (document.body.dataset.screen !== "desk") { clearInterval(deskTimer); deskLock?.release?.().catch(() => {}); deskLock = null; return; }
    renderDesk();
  }, 15000);
  setTimeout(ambient, 600);
}
function renderDesk() {
  const now = new Date(), h = now.getHours();
  $("desk").classList.toggle("night", h >= 22 || h < 7);
  $("desk-clock").textContent = now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
  $("desk-date").textContent = now.toLocaleDateString([], { weekday: "long", day: "numeric", month: "long" });
  const next = nextUp()[0], weather = store.get("greetWeather", null)?.text?.replace(/ in .*$/, "");
  $("desk-line").textContent = [next && `${next.title} at ${new Date(next.at).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}`, weather].filter(Boolean).join(" · ") || "All quiet";
  $("desk-hint").textContent = store.get("alwaysListen", false) && Recognition ? `Say "${useWake() ? "Hey Opal" : "Opal"}" to talk · tap to leave` : "Tap the orb to talk · tap anywhere else to leave";
  const m = now.getMinutes();
  $("desk-orb").style.translate = `${Math.sin(m / 3) * 14}px ${Math.cos(m / 4) * 10}px`;
}
document.addEventListener("visibilitychange", () => { if (!document.hidden) holdScreenOn(); });

// ---------- Touching the orb ----------
// Tap for a glance, double tap for what matters most, hold for the command wheel, flick to hush her.
function orbGestures(el, ring, tap = glance) {
  let start = null, holdTimer = 0, tapTimer = 0, lastTap = 0, wheel = null;
  el.style.touchAction = "none";
  el.classList.add("orb-touch");
  // Without this, iPhone treats a long press as the start of selecting text or a callout.
  el.addEventListener("touchstart", (e) => e.preventDefault(), { passive: false });
  el.addEventListener("pointerdown", (e) => {
    start = { x: e.clientX, y: e.clientY, t: performance.now() };
    try { el.setPointerCapture(e.pointerId); } catch {}
    clearTimeout(holdTimer);
    holdTimer = setTimeout(() => { wheel = openWheel(ring); }, 380);
  });
  el.addEventListener("pointermove", (e) => {
    if (!start) return;
    if (wheel) return wheel.point(e.clientX, e.clientY);
    if (Math.hypot(e.clientX - start.x, e.clientY - start.y) > 12) clearTimeout(holdTimer);
  });
  const end = (e, cancelled) => {
    if (!start) return;
    clearTimeout(holdTimer);
    const dx = e.clientX - start.x, dy = e.clientY - start.y, dist = Math.hypot(dx, dy), ms = performance.now() - start.t;
    start = null;
    if (wheel) { const w = wheel; wheel = null; return w.close(!cancelled); }
    if (cancelled) return;
    if (dist > 40 && dist / ms > 0.5) return hushOrb(ring, dx / dist, dy / dist);
    if (dist > 12) return;
    if (performance.now() - lastTap < 300) { clearTimeout(tapTimer); lastTap = 0; return whatsUp(ring); }
    lastTap = performance.now();
    tapTimer = setTimeout(() => tap(ring), 280);
  };
  el.addEventListener("pointerup", (e) => end(e, false));
  el.addEventListener("pointercancel", (e) => end(e, true));
  el.addEventListener("contextmenu", (e) => e.preventDefault());
}

// Hold: a ring of commands fans out round the orb. Slide onto one and let go.
const WHEEL = [
  ["Talk", "i-voice", () => openVoice()],
  ["Ambient", "i-sun", () => openDesk()],
  ["Translate", "i-globe", () => openTranslator()],
  ["Habits", "i-check", () => openLife("habits")],
  ["New chat", "i-new", () => newChat()],
  ["Camera", "i-camera", () => openCamera()],
];
function openWheel(ring) {
  const r = ring.getBoundingClientRect();
  // The wheel stays centred on the orb. Near an edge, the options fan out in an arc towards the open side.
  const cx = r.left + r.width / 2, cy = r.top + r.height / 2, room = 122;
  const cramped = cx < room || cx > innerWidth - room || cy < room || cy > innerHeight - room;
  const facing = Math.atan2(cy < room ? 1 : cy > innerHeight - room ? -1 : 0, cx < room ? 1 : cx > innerWidth - room ? -1 : 0);
  const reach = cramped ? 100 : 84;
  const box = document.createElement("div");
  box.className = "orb-wheel";
  box.style.setProperty("--cx", `${cx}px`);
  box.style.setProperty("--cy", `${cy}px`);
  const items = WHEEL.map(([label, icon, run], i) => {
    const a = cramped ? facing + (((WHEEL.length - 1) / 2 - i) * Math.PI) / (WHEEL.length - 1)
                      : -Math.PI / 2 + (i * 2 * Math.PI) / WHEEL.length;
    const b = document.createElement("div");
    b.className = "wheel-item";
    b.style.setProperty("--x", `${Math.cos(a) * reach}px`);
    b.style.setProperty("--y", `${Math.sin(a) * reach}px`);
    b.style.transitionDelay = `${i * 25}ms`;
    b.innerHTML = `<span><svg><use href="#${icon}"/></svg></span><small></small>`;
    b.querySelector("small").textContent = label;
    box.append(b);
    return { b, a, run };
  });
  document.body.append(box);
  document.body.classList.add("no-select");
  getSelection()?.removeAllRanges();
  ring.animate([{ transform: "scale(1)" }, { transform: "scale(1.15)" }, { transform: "scale(1)" }], { duration: 300, easing: "ease-out" });
  requestAnimationFrame(() => box.classList.add("open"));
  let pick = null;
  return {
    point(x, y) {
      const dx = x - cx, dy = y - cy;
      const angle = Math.atan2(dy, dx);
      const near = Math.hypot(dx, dy) > 34 ? items.reduce((best, it) => {
        const off = Math.abs(Math.atan2(Math.sin(angle - it.a), Math.cos(angle - it.a)));
        return !best || off < best.off ? { it, off } : best;
      }, null).it : null;
      if (near === pick) return;
      pick?.b.classList.remove("on");
      pick = near;
      pick?.b.classList.add("on");
    },
    close(run) {
      box.classList.remove("open");
      document.body.classList.remove("no-select");
      setTimeout(() => box.remove(), 220);
      if (run && pick) setTimeout(pick.run, 60);
    },
  };
}

// Tap: the orb spins and a glance card shows the time, what's next, the weather and today's habits.
function glance(ring) {
  document.querySelector(".orb-glance")?.remove();
  if (!reduceMotion) ring.animate([{ transform: "perspective(200px) rotateY(0)" }, { transform: "perspective(200px) rotateY(360deg)" }], { duration: 650, easing: "cubic-bezier(0.3, 0.9, 0.3, 1)" });
  const r = ring.getBoundingClientRect();
  const card = document.createElement("div");
  card.className = "orb-glance";
  const next = nextUp()[0];
  const weather = store.get("greetWeather", null)?.text;
  const rows = [
    ["Next", next ? `${new Date(next.at).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })} ${next.title}` : "Nothing coming up"],
    weather && ["Weather", weather],
    habits.length && ["Habits", `${habits.filter(doneToday).length} of ${habits.length} done`],
  ].filter(Boolean);
  card.innerHTML = `<strong></strong><small></small>${rows.map(() => `<div><small></small><span></span></div>`).join("")}`;
  card.querySelector("strong").textContent = new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  card.querySelector("small").textContent = new Date().toLocaleDateString([], { weekday: "long", day: "numeric", month: "long" });
  card.querySelectorAll("div").forEach((d, i) => { d.querySelector("small").textContent = rows[i][0]; d.querySelector("span").textContent = rows[i][1]; });
  const below = r.bottom + 200 < innerHeight;
  card.style.top = `${below ? r.bottom + 10 : Math.max(10, r.top - 10)}px`;
  if (!below) card.style.transform = "translateY(-100%)";
  card.style.left = `${Math.min(innerWidth - 246, Math.max(16, r.left + r.width / 2 - 115))}px`;
  card.style.transformOrigin = `${r.left + r.width / 2 - parseFloat(card.style.left)}px ${below ? "0" : "100%"}`;
  document.body.append(card);
  card.animate([{ opacity: 0, scale: 0.6 }, { opacity: 1, scale: 1 }], { duration: 260, easing: "cubic-bezier(0.3, 1.3, 0.5, 1)" });
  const close = () => {
    clearTimeout(card.timer);
    removeEventListener("pointerdown", close, true);
    card.animate([{ opacity: 1 }, { opacity: 0, scale: 0.8 }], { duration: 180 }).onfinish = () => card.remove();
  };
  card.timer = setTimeout(close, 5000);
  setTimeout(() => addEventListener("pointerdown", close, true), 50);
}

// Double tap: she says the single most important thing right now.
function whatsUp(ring) {
  ring.animate([{ filter: "brightness(1)" }, { filter: "brightness(1.8)" }, { filter: "brightness(1)" }], { duration: 500 });
  sayUp(null, topThing().text, true);
}

// The single most important thing right now, and where to go for it. waiting marks things that need the user.
function topThing() {
  const now = Date.now();
  const when = (t) => new Date(t).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  const late = promises.find((p) => !p.done && p.due && p.due < now && now - p.due < 12 * 3600000);
  const soon = promises.filter((p) => !p.done && p.due > now && p.due - now < 2 * 3600000).sort((a, b) => a.due - b.due)[0];
  const due = serverBrain() && callbackDue();
  const watch = watches.find((w) => w.unseen);
  const mission = missions.find((m) => m.done && !m.seen);
  const prep = prepared.find((p) => !p.seen && now - p.at < 2 * 86400000);
  const next = nextUp()[0];
  const left = habits.filter((h) => !doneToday(h));
  const weather = store.get("greetWeather", null)?.text;
  const plain = (t) => t.replace(/\[([^\]]+)\]\([^)]+\)/g, "$1").replace(/https?:\/\/\S+/g, "");
  if (late) return { waiting: true, text: `${late.task} was due at ${when(late.due)}${addressee()}.`, open: () => openLife() };
  if (soon) return { waiting: true, text: `${soon.task} in ${Math.max(1, Math.round((soon.due - now) / 60000))} minutes${addressee()}.`, open: () => openLife() };
  if (due) return { waiting: true, text: `I'm still waiting to hear how ${firstLower(due.task)} went.`, open: () => startCallback(due) };
  if (watch) return { waiting: true, text: `News on ${watch.what}: ${plain(watch.last).slice(0, 120)}`, open: () => openWatch(watch) };
  if (mission) return { waiting: true, text: `Your mission is done: ${mission.goal.slice(0, 80)}.`, open: () => openMission(mission) };
  if (prep) return { waiting: true, text: `I've prepared some notes for ${firstLower(prep.title)}.`, open: () => openPrepared(prep) };
  const text =
    late ? `${late.task} was due at ${when(late.due)}${addressee()}.` :
    soon ? `${soon.task} in ${Math.max(1, Math.round((soon.due - now) / 60000))} minutes${addressee()}.` :
    due ? `I'm still waiting to hear how ${firstLower(due.task)} went.` :
    watch ? `News on ${watch.what}: ${watch.last.replace(/\[([^\]]+)\]\([^)]+\)/g, "$1").replace(/https?:\/\/\S+/g, "").slice(0, 120)}` :
    mission ? `Your mission is done: ${mission.goal.slice(0, 80)}.` :
    prep ? `I've prepared some notes for ${firstLower(prep.title)}.` :
    next ? `Next up, ${firstLower(next.title)} at ${when(next.at)}.` :
    left.length ? `${left.length === 1 ? "One habit" : `${left.length} habits`} still to do today: ${left.map((h) => h.name).join(", ")}.` :
    weather ? `All quiet${addressee()}. It's ${weather}.` : `All quiet${addressee()}. Nothing needs you right now.`;
  return { waiting: false, text };
}

// Flick: the orb is thrown aside and springs back, she stops talking, and what's waiting stops calling.
function waitingSig() {
  return [...watches.filter((w) => w.unseen).map((w) => w.id), ...missions.filter((m) => m.done && !m.seen).map((m) => m.id),
          ...prepared.filter((p) => !p.seen).map((p) => p.id), ...promises.filter((p) => !p.done && p.due && p.due < Date.now() + 3600000).map((p) => p.id)].join(",");
}
function hushOrb(ring, ux, uy) {
  if (!reduceMotion) ring.animate([{ transform: "none", opacity: 1 }, { transform: `translate(${ux * 46}px, ${uy * 46}px) scale(0.7)`, opacity: 0.2, offset: 0.35 },
                                   { transform: "none", opacity: 1 }], { duration: 650, easing: "cubic-bezier(0.3, 0.9, 0.3, 1)" });
  quiet();
  const box = $("speak-up");
  if (!box.hidden) { box.classList.add("out"); setTimeout(() => (box.hidden = true), 300); }
  store.set("hushedSig", waitingSig());
  $("greet-orb").classList.remove("calling");
}

// ---------- The orb's presence ----------
function visibleOrbs() {
  return [...document.querySelectorAll(".ring:not(.tiny)")].filter((r) => r.getClientRects().length && !r.closest("[hidden]"));
}

// She looks at you: a glint on the orb drifts towards wherever you touch, and wanders slowly when you leave her be.
const gaze = { x: 0, y: 0, at: -1e9 };
for (const ring of document.querySelectorAll(".ring:not(.tiny)")) ring.append(Object.assign(document.createElement("i"), { className: "glint" }));
const lookAt = (x, y) => Object.assign(gaze, { x, y, at: performance.now() });
addEventListener("pointerdown", (e) => lookAt(e.clientX, e.clientY), { passive: true });
addEventListener("pointermove", (e) => lookAt(e.clientX, e.clientY), { passive: true });
addEventListener("touchmove", (e) => lookAt(e.touches[0].clientX, e.touches[0].clientY), { passive: true });
function gazeLoop(now) {
  const idle = now - gaze.at > 3500;
  for (const ring of visibleOrbs()) {
    let tx, ty;
    if (idle) {
      tx = Math.sin(now / 2300) * 0.45 + Math.sin(now / 5200) * 0.2;
      ty = Math.cos(now / 3100) * 0.35;
    } else {
      const r = ring.getBoundingClientRect();
      const dx = gaze.x - r.left - r.width / 2, dy = gaze.y - r.top - r.height / 2, d = Math.hypot(dx, dy) || 1;
      const m = Math.min(1, d / 140);
      tx = (dx / d) * m;
      ty = (dy / d) * m;
    }
    const g = (ring.gaze ??= { x: 0, y: -0.5 });
    g.x += (tx - g.x) * (idle ? 0.03 : 0.12);
    g.y += (ty - g.y) * (idle ? 0.03 : 0.12);
    ring.style.setProperty("--gx", g.x.toFixed(3));
    ring.style.setProperty("--gy", g.y.toFixed(3));
  }
  requestAnimationFrame(gazeLoop);
}
if (!reduceMotion) requestAnimationFrame(gazeLoop);

// Start-up: every time the app opens, Opal runs a systems check on your real data, then ignites into her orb
// on home and your day comes out of her. Tap to skip.
async function startUp() {
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const layer = document.createElement("div");
  layer.id = "startup";
  layer.innerHTML = `<svg viewBox="0 0 200 200" aria-hidden="true">
      <circle class="c1" cx="100" cy="100" r="97" stroke-width="1" stroke-dasharray="1 5"/>
      <circle class="c2" cx="100" cy="100" r="88" stroke-width="2.5" stroke-dasharray="70 40 16 40"/>
      <circle class="c3" cx="100" cy="100" r="80" stroke-width=".8"/>
      <circle class="c4" cx="100" cy="100" r="72" stroke-width="5" stroke-dasharray="2 10"/>
      <circle class="scan" cx="100" cy="100" r="92" stroke-width="2" stroke-dasharray="40 538"/>
    </svg><div class="spark"></div><div class="ring orb"></div><p class="greet"></p>
    <div class="lines"></div><p class="status"></p><div class="flash"></div>`;
  document.body.append(layer);
  const q = (sel) => layer.querySelector(sel);
  let skipped = false;
  const done = () => {
    if (!layer.isConnected) return;
    layer.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 400, easing: "ease-out" }).onfinish = () => layer.remove();
  };
  layer.onclick = () => { skipped = true; done(); };
  const live = () => !skipped && layer.isConnected && document.body.dataset.screen === "home";
  // Everything is centred on the home orb, so she ends exactly where she lives.
  await new Promise(requestAnimationFrame);
  const o = $("home-orb").getBoundingClientRect(), hello = $("home-hello").getBoundingClientRect();
  layer.style.setProperty("--cx", `${o.left + o.width / 2}px`);
  layer.style.setProperty("--cy", `${o.top + o.height / 2}px`);
  layer.style.setProperty("--d", `${o.width}px`);
  layer.style.setProperty("--hy", `${hello.top}px`);
  const rings = ["c1", "c2", "c3", "c4"].map((c) => q(`.${c}`)), dim = [0.7, 0.6, 0.4, 0.3];
  // A beat of darkness after the splash. If launch went to a chat or the brief instead, step aside.
  await wait(400);
  if (!live()) return done();
  const voice = (store.get("voiceName", "") || "Daniel").replace(/^\w+:/, "").split(/[ _(]/)[0];
  const today = nextUp().filter((e) => e.at < startOfDay(Date.now()) + 86400000).length;
  const weather = store.get("greetWeather", null)?.text?.replace(/ in .*$/, "");
  const lines = [["CORE · BUILD " + BUILD, "ONLINE"], [`MEMORY · ${memories.length} NOTES`, "LOADED"], [`VOICE · ${voice}`, "READY"],
    [serverBrain() ? "MAINFRAME" : "ON-DEVICE BRAIN", serverBrain() ? "LINKED" : "READY"], [`CALENDAR · ${today} TODAY`, "SYNCED"],
    habits.length && [`HABITS · ${habits.filter(doneToday).length} OF ${habits.length}`, "TRACKED"],
    watches.some((w) => w.unseen) && [`WATCHES · ${watches.filter((w) => w.unseen).length} NEW`, "FLAGGED"],
    weather && ["WEATHER", weather]].filter(Boolean);
  // 1. Systems check: the rings draw in while each system reports.
  q(".status").textContent = "Initialising";
  rings.forEach((r, i) => r.animate([{ transform: "scale(.6) rotate(-90deg)", opacity: 0 }, { transform: "none", opacity: dim[i] }],
    { duration: 700, delay: 100 + (3 - i) * 140, easing: "cubic-bezier(.2,.8,.2,1)", fill: "both" }));
  for (const [k, v] of lines) {
    const row = document.createElement("div");
    row.append(Object.assign(document.createElement("span"), { textContent: k.toUpperCase() }), Object.assign(document.createElement("b"), { textContent: v.toUpperCase() }));
    q(".lines").append(row);
    row.animate([{ opacity: 0, transform: "translateX(-6px)" }, { opacity: 1, transform: "none" }], { duration: 180, fill: "both" });
    await wait(170);
    if (!live()) return done();
  }
  q(".status").textContent = "All systems online";
  await wait(400);
  if (!live()) return done();
  // 2. Ignition: the check clears, a spark appears and the scan spins it up.
  q(".lines").animate([{ opacity: 1 }, { opacity: 0 }], { duration: 400, fill: "both" });
  q(".status").textContent = "Ignition";
  [0, 1, 3].forEach((i) => rings[i].animate([{ opacity: dim[i] }, { opacity: 0.15 }], { duration: 400, fill: "both" }));
  q(".spark").animate([{ opacity: 0, transform: "scale(.2)" }, { opacity: 1, transform: "scale(1)" }, { opacity: 1, transform: "scale(1.6)" }], { duration: 700, delay: 200, easing: "ease-in", fill: "both" });
  q(".scan").animate([{ opacity: 0, transform: "rotate(0)" }, { opacity: 1, transform: "rotate(540deg)", offset: 0.85 }, { opacity: 0, transform: "rotate(720deg)" }],
    { duration: 1000, delay: 700, easing: "cubic-bezier(.5,0,.2,1)", fill: "both" });
  await wait(1250);
  if (!live()) return done();
  navigator.vibrate?.(20);
  q(".spark").animate([{ opacity: 1 }, { opacity: 0 }], { duration: 100, fill: "both" });
  q(".flash").animate([{ opacity: 0 }, { opacity: 1, offset: 0.25 }, { opacity: 0 }], { duration: 700, easing: "ease-out" });
  q(".orb").animate([{ opacity: 0, transform: "scale(.1)", filter: "brightness(4)" }, { opacity: 1, transform: "scale(1.15)", filter: "brightness(1.6)", offset: 0.6 },
    { opacity: 1, transform: "scale(1)", filter: "brightness(1)" }], { duration: 800, easing: "cubic-bezier(.2,.9,.3,1)", fill: "both" });
  rings[0].animate([{ opacity: 0.9, transform: "scale(.5)", strokeWidth: 4 }, { opacity: 0, transform: "scale(1.6)", strokeWidth: 1 }], { duration: 800, easing: "ease-out", fill: "both" });
  rings[2].animate([{ opacity: 0.7, transform: "scale(.5)" }, { opacity: 0, transform: "scale(1.9)" }], { duration: 900, delay: 80, easing: "ease-out", fill: "both" });
  [1, 3].forEach((i) => rings[i].animate([{ opacity: 0.15 }, { opacity: 0 }], { duration: 300, fill: "both" }));
  q(".status").animate([{ opacity: 1 }, { opacity: 0 }], { duration: 300, fill: "both" });
  // 3. She greets you, then your day comes out of her into orbit.
  await wait(450);
  const text = $("home-hello").textContent;
  for (let i = 1; i <= text.length && live(); i++) { q(".greet").textContent = text.slice(0, i); await wait(28); }
  await wait(350);
  if (!live()) return done();
  done();
  document.querySelectorAll("#home .sat").forEach((s, i) => {
    const r = s.getBoundingClientRect();
    const dx = o.left + o.width / 2 - (r.left + r.width / 2), dy = o.top + o.height / 2 - (r.top + r.height / 2);
    s.animate([{ translate: `${dx}px ${dy}px`, scale: 0.3, opacity: 0 }, { translate: "0 0", scale: 1, opacity: 1 }],
      { duration: 650, delay: 120 + i * 60, easing: "cubic-bezier(.2,1.3,.4,1)", fill: "backwards" });
  });
  for (const id of ["home-date", "home-line", "home-waiting", "home-today", "home-ask", "home-chats"])
    $(id)?.animate([{ opacity: 0, transform: "translateY(8px)" }, { opacity: 1, transform: "none" }], { duration: 500, delay: 300, easing: "ease-out", fill: "backwards" });
}

// Waking up: on launch, and coming back after a while, the orb lights from a dim ember to full glow.
function wakeOrb() {
  if (reduceMotion) return;
  for (const ring of visibleOrbs())
    ring.animate([{ filter: "brightness(0.2) saturate(0.4)", transform: "scale(0.88)" },
                  { filter: "brightness(1.5) saturate(1.2)", transform: "scale(1.04)", offset: 0.6 },
                  { filter: "brightness(1)", transform: "scale(1)" }], { duration: 1400, easing: "ease-out" });
}

// While Listen later plays, a small bar follows you round the app.
function renderMiniPlayer() {
  const bar = $("mini-player");
  if (!bar) return;
  const screen = document.body.dataset.screen;
  bar.hidden = !listening || ["life", "voice", "translate", "camera", "splash", "setup", "brief"].includes(screen);
  if (bar.hidden) return;
  bar.classList.toggle("preparing", !listening.item.script);
  bar.querySelector(".mp-title").textContent = listening.item.script ? listening.item.title : `Preparing ${listening.item.title}…`;
}

// Press and hold the new-chat button for shortcuts.
function quickActions(x, y) {
  const prefill = (text) => {
    newChat();
    $("input").value = text;
    autosize();
    $("input").focus();
  };
  const name = Object.values(lists)[0]?.name.toLowerCase() ?? "shopping";
  openRadial(x, y, [
    { icon: "i-voice", label: "Talk", run: () => { newChat(); openVoice(); } },
    { icon: "i-check", label: "Add to list", run: () => prefill(`Add to my ${name} list: `) },
    { icon: "i-coin", label: "Log spend", run: () => prefill(`I spent ${store.get("currency", "£")}`) },
    { icon: "i-camera", label: "Receipt", run: () => $("receipt-input").click() },
    { icon: "i-globe", label: "Translate", run: () => openTranslator() },
    { icon: "i-grid", label: "Life", run: () => openLife() },
  ]);
}

// Pinned replies sit in a strip under the chat's title; tap one to jump back to it.
// ---------- Opal's voice ----------
// Replies the user marks "That's Opal" are kept as examples of how she sounds. Whichever brain is answering is
// shown a few of them, so she sounds like herself on any model, and they go with the backup to train Opal-1.
let voiceBank = store.get("voiceBank", []);
const voiceText = (t) => String(t ?? "").replace(/\[\[[\s\S]*?\]\]/g, "").replace(BRAIN_NOTES, "").trim();
function keepVoice(msg) {
  const i = current?.messages.indexOf(msg) ?? -1;
  const asked = i > 0 && current.messages[i - 1].role === "user" ? current.messages[i - 1] : null;
  const a = voiceText(msg.content).slice(0, 1200);
  if (!a) return;
  voiceBank = voiceBank.filter((v) => v.a !== a);
  msg.voice = !msg.voice;
  if (msg.voice) voiceBank.push({ q: voiceText(asked?.content).slice(0, 400), a, at: Date.now() });
  voiceBank = voiceBank.slice(-60);
  store.set("voiceBank", voiceBank);
  store.set("chats", chats);
}
// The newest example, plus the ones closest to what's being asked: three in all.
function voiceContext(query) {
  if (!voiceBank.length) return "";
  const words = new Set(query.toLowerCase().match(/[a-z']{4,}/g) ?? []);
  const score = (v) => ((v.q + " " + v.a).toLowerCase().match(/[a-z']{4,}/g) ?? []).filter((w) => words.has(w)).length;
  const picked = [...new Set([voiceBank.at(-1), ...[...voiceBank].sort((x, y) => score(y) - score(x))])].slice(0, 3);
  return "\n\nReplies of yours the user marked as exactly how you should sound. Match their voice, manner and length for this kind of message; don't reuse their content:\n" +
    picked.map((v) => `${v.q ? `User: ${v.q}\n` : ""}You: ${v.a}`).join("\n---\n");
}

function togglePin(msg) {
  msg.pinned = !msg.pinned;
  store.set("chats", chats);
  renderPins();
}
function renderPins() {
  const strip = $("pins");
  strip.replaceChildren();
  const pinned = current?.messages.filter((m) => m.pinned && !m.hidden) ?? [];
  strip.hidden = !pinned.length;
  for (const m of pinned) {
    const b = document.createElement("button");
    b.className = "chip pin";
    b.innerHTML = `<svg class="inline-icon"><use href="#i-pin"/></svg><span></span>`;
    b.querySelector("span").textContent = m.content.replace(/```[\s\S]*?```/g, "").replace(/[*#`>_]/g, "").trim().slice(0, 48) || "Pinned reply";
    b.onclick = () => {
      const div = [...document.querySelectorAll("#messages .msg")].find((d) => d.msgRef === m);
      if (!div) return;
      stick = false;
      div.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
      div.classList.remove("flash");
      requestAnimationFrame(() => div.classList.add("flash"));
    };
    longPress(b, () => togglePin(m));
    strip.append(b);
  }
}

// Accent themes. "Time of day" moves from gold in the morning through ice and ruby to Opal's purple at night.
const THEMES = [["opal", "Opal", "#9d4edd"], ["sapphire", "Sapphire", "#3b6fe0"], ["ice", "Ice", "#2bb3c9"], ["emerald", "Emerald", "#20a36b"],
  ["gold", "Gold", "#c9971a"], ["ruby", "Ruby", "#d9365b"], ["auto", "Time of day", "conic-gradient(#c9971a, #2bb3c9, #d9365b, #9d4edd, #c9971a)"]];
function themeNow() {
  const picked = store.get("theme", "opal");
  if (picked !== "auto") return picked;
  const h = new Date().getHours();
  return h >= 5 && h < 11 ? "gold" : h >= 11 && h < 17 ? "ice" : h >= 17 && h < 21 ? "ruby" : "opal";
}
function applyTheme() {
  const t = themeNow();
  if (t === "opal") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = t;
  const light = store.get("lightMode", false);
  if (light) document.documentElement.dataset.mode = "light";
  else delete document.documentElement.dataset.mode;
  document.querySelector('meta[name="theme-color"]')?.setAttribute("content", light ? "#f6f4fa" : "#000000");
}
function renderThemes() {
  const box = $("themes");
  box.replaceChildren();
  for (const [id, name, colour] of THEMES) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = `swatch${store.get("theme", "opal") === id ? " on" : ""}`;
    b.innerHTML = `<i></i><small></small>`;
    b.querySelector("i").style.background = colour;
    b.querySelector("small").textContent = name;
    b.onclick = () => { store.set("theme", id); applyTheme(); renderThemes(); };
    box.append(b);
  }
}
applyTheme();

// ---------- Jarvis: live HUD, always listening, home control, speaking up, taking the liberty ----------

// Readouts round the orb in voice mode: weather, what's next, habits and money.
function nextUp() {
  const now = Date.now(), soon = now + 36 * 3600000;
  const items = [
    ...promises.filter((p) => !p.done && p.due > now && p.due < soon).map((p) => ({ title: p.task, at: p.due })),
    ...chats.flatMap((c) => c.messages.flatMap((m) => m.events ?? [])).map((e) => ({ title: e.title, at: Date.parse(e.start), place: e.place }))
      .filter((e) => e.at > now && e.at < soon),
  ];
  return items.sort((a, b) => a.at - b.at);
}
function renderPods() {
  const set = (id, value, label) => { $(id).querySelector("span").textContent = value; if (label) $(id).querySelector("small").textContent = label; };
  const weather = store.get("greetWeather", null)?.text;
  set("pod-weather", weather ? weather.replace(/ in .*$/, "") : "—");
  const next = nextUp()[0];
  set("pod-next", next ? `${new Date(next.at).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })} ${next.title}` : "Clear");
  set("pod-habits", habits.length ? `${habits.filter(doneToday).length} of ${habits.length}` : "—");
  const budget = store.get("budget", 0), spent = total(monthSpends());
  const hits = watches.filter((w) => w.unseen).length;
  if (hits) set("pod-money", `${hits} new`, "Watching");
  else set("pod-money", budget ? `${Math.round((spent / budget) * 100)}%` : spent ? money(spent) : "—", budget ? "Budget" : "Spent");
}

// ---------- Always listening ----------
// With Settings › Always listening on, saying "Hey Opal" anywhere in the app (while it's open) starts voice mode.
// The Hey Opal model (wake.js) listens on the phone without gaps. Until it's trained, or if it can't load,
// Apple's speech recognition listens in 12-second turns for "Opal" instead.
let ambientRec = null, ambientOff = false, ambientWoke = false;
let wakeModel = null, wakeFailed = false, wakeMic = null;
wakeInfo().then((i) => (wakeModel = i));
const useWake = () => !!wakeModel && !wakeFailed;
const ambientScreen = () => ["list", "chat", "life", "home", "desk"].includes(document.body.dataset.screen);
const canAmbient = () => store.get("alwaysListen", false) && Recognition && !document.hidden && !voiceOn && !cameraOn && !recognizer && !ambientOff;
function ambient() {
  if (!canAmbient()) return stopWake();
  if (!ambientScreen() || ambientRec || wakeMic) return;
  if (useWake()) return startWake();
  if (busy) return;
  let heard = "";
  const rec = (ambientRec = new Recognition());
  rec.interimResults = true;
  rec.lang = navigator.language || "en-GB";
  rec.onresult = (e) => { heard = Array.from(e.results).map((r) => r[0].transcript).join(""); stopAfterPauseOf(rec); };
  rec.onerror = (e) => {
    log(`Always listening: ${e.error}`);
    // Not allowed without a tap: wait for the next tap on the screen to try again.
    if (BLOCKED.includes(e.error)) ambientOff = true;
  };
  rec.onend = () => {
    if (ambientRec === rec) ambientRec = null;
    const m = heard.match(/\b(?:opal|opel|o pal)\b[\s,.!?]*(.*)$/i);
    if (m) woken(m[1].trim());
  };
  setTimeout(() => { try { rec.stop(); } catch {} }, 12000);
  try { rec.start(); } catch (err) { ambientRec = null; log(`Always listening: ${err.message}`); }
}
function woken(firstWords = "") {
  if (!store.get("alwaysListen", false) || voiceOn || !ambientScreen()) return;
  haptic();
  if (["home", "desk"].includes(document.body.dataset.screen)) { /* voice uses the main conversation */ }
  else if (document.body.dataset.screen !== "chat" || !current) newChat();
  else if (current.messages.length && busy) return;
  ambientWoke = true;
  openVoice(firstWords);
  ambientWoke = false;
}
// The microphone stays on between screens, since asking for it again and again is slow on iPhone.
// It's let go whenever something else needs it, and when IMPERIAL leaves the screen.
async function startWake() {
  const starting = (wakeMic = listenForWake({ onWake: () => woken(), log }));
  try {
    const mic = await starting;
    if (wakeMic === starting) wakeMic = mic; else mic.stop();
  } catch (err) {
    if (wakeMic === starting) wakeMic = null;
    log(`Hey Opal couldn't listen: ${err.message}`);
    // No microphone without a tap: try again after the next one. Anything else: use speech recognition.
    if (err.name === "NotAllowedError") ambientOff = true; else wakeFailed = true;
  }
}
function stopWake() {
  const mic = wakeMic;
  wakeMic = null;
  mic?.stop?.();
}
let ambientHush = 0;
function stopAfterPauseOf(rec) {
  clearTimeout(ambientHush);
  ambientHush = setTimeout(() => { try { rec.stop(); } catch {} }, 1200);
}
function stopAmbient() {
  stopWake();
  const rec = ambientRec;
  ambientRec = null;
  try { rec?.abort(); } catch {}
}
setInterval(ambient, 2500);
document.addEventListener("click", () => { if (ambientOff) { ambientOff = false; ambient(); } }, true);
document.addEventListener("visibilitychange", () => { if (document.hidden) stopAmbient(); });

// ---------- Home control ----------
// Each scene is a Shortcut the user makes once in the Shortcuts app; Opal runs it by name.
let scenes = store.get("scenes", []); // ["Lights off", "Movie time", "Heating 20"]
function scenesContext() {
  return scenes.length ? `\n\nThe user's home controls. Run one with [[home: name]], using the name exactly as written, when they ask for it (or for something that clearly matches): ${scenes.join(", ")}. ` +
    "Leaving IMPERIAL to run it is normal; confirm in a few words, like Jarvis would." : "";
}
function homeTool(arg, extras) {
  const want = arg.trim().toLowerCase();
  const scene = scenes.find((s) => s.toLowerCase() === want) ?? scenes.find((s) => sameThing(s, want));
  if (!scene) return `There's no home control called "${arg}". The user's are: ${scenes.join(", ") || "none yet (they add them in Settings › Home)"}.`;
  extras.push({ kind: "home", scene });
  return `Running "${scene}" now through the user's Shortcut. Confirm in a few words.`;
}
function runScene(scene) {
  location.href = `shortcuts://run-shortcut?name=${encodeURIComponent(scene)}`;
}
function renderScenes() {
  const ul = $("scenes");
  ul.replaceChildren();
  for (const s of scenes) {
    const li = document.createElement("li");
    li.innerHTML = `<span></span><button class="text" type="button">Run</button><button aria-label="Remove">✕</button>`;
    li.querySelector("span").textContent = s;
    li.querySelector(".text").onclick = () => runScene(s);
    li.querySelector("[aria-label=Remove]").onclick = () => { scenes = scenes.filter((x) => x !== s); store.set("scenes", scenes); renderScenes(); };
    ul.append(li);
  }
}

// ---------- Speaking up ----------
// While IMPERIAL is open, Opal mentions things as they come up: rain on the way, something starting soon,
// two things at once, and news on what she's watching. Each is said once.
const spoken = new Set(store.get("spokenUp", []));
function sayUp(key, text, aloud = false, action = null) {
  if (key) {
    if (spoken.has(key)) return;
    spoken.add(key);
    store.set("spokenUp", [...spoken].slice(-80));
  }
  const box = $("speak-up");
  box.action = action;
  box.querySelector("p").textContent = text;
  box.hidden = false;
  box.classList.remove("out");
  tone("listen");
  clearTimeout(box.timer);
  box.classList.remove("open");
  // Long enough to read, then out of the way.
  box.timer = setTimeout(() => { box.classList.add("out"); setTimeout(() => (box.hidden = true), 300); }, Math.min(9000, 4000 + text.length * 35));
  if (voiceOn ? $("voice").dataset.state === "standby" : (aloud || store.get("speakUpAloud", true)) && !busy) say(text);
}
const addressee = () => { const n = userName(); return n ? `, ${n}` : ""; };

let checkingUp = false;
async function speakUp() {
  if (checkingUp || document.hidden || busy || !store.get("speakUp", true) || !["list", "chat", "life", "voice"].includes(document.body.dataset.screen)) return;
  checkingUp = true;
  try {
    const now = Date.now();
    const next = nextUp();
    for (const n of next.filter((n) => n.at - now < 35 * 60000 && n.at - now > 5 * 60000)) {
      sayUp(`soon-${n.title}-${n.at}`, `${n.title} in ${Math.round((n.at - now) / 60000)} minutes${addressee()}.${n.place ? ` That's at ${n.place}.` : ""}`);
    }
    for (let i = 0; i < next.length - 1; i++) {
      const [a, b] = [next[i], next[i + 1]];
      if (b.at - a.at < 45 * 60000 && a.at - now < 24 * 3600000) sayUp(`clash-${a.at}-${b.at}`, `A small clash${addressee()}: ${a.title} and ${b.title} are within ${Math.max(5, Math.round((b.at - a.at) / 60000))} minutes of each other.`);
    }
    for (const w of watches.filter((w) => w.unseen)) sayUp(`watch-${w.id}-${w.hits?.at(-1)?.at}`, `On ${w.what}: ${w.last.replace(/\[([^\]]+)\]\([^)]+\)/g, "$1").replace(/https?:\/\/\S+/g, "").trim()}`);
    const spot = (store.get("useLocation", false) && (await locate())) || store.get("briefPlace", "");
    if (spot && now - store.get("rainChecked", 0) > 20 * 60000) {
      store.set("rainChecked", now);
      const mins = await rainAhead(spot);
      if (mins) sayUp(`rain-${dayKey()}-${new Date().getHours() >> 2}`, `Rain in about ${mins} minutes${addressee()}. You may want a coat.`);
    }
  } catch (err) {
    log(`Speaking up: ${err.message}`);
  }
  checkingUp = false;
}
setInterval(speakUp, 5 * 60000);

// ---------- I took the liberty ----------
// For something coming up in the next day and a half, Opal prepares what would help (research, a packing list,
// a plan) without being asked, and says so.
let prepared = store.get("prepared", []); // [{id, title, text, at, seen}]
let preparing = false;
async function takeLiberty() {
  if (preparing || busy || !serverBrain() || !store.get("liberty", true) || Date.now() - store.get("libertyAt", 0) < 3 * 3600000) return;
  const life = store.get("lifeData", null);
  const coming = nextUp().map((n) => `- ${n.title}, ${new Date(n.at).toLocaleString("en-GB", { weekday: "short", hour: "2-digit", minute: "2-digit" })}${n.place ? `, at ${n.place}` : ""}`);
  if (!coming.length && !(life && Date.now() - life.at < 36 * 3600000)) return;
  preparing = true;
  store.set("libertyAt", Date.now());
  try {
    const done = prepared.slice(-20).map((p) => p.title);
    const pick = await askQuietly([
      { role: "system", content: `You're Opal, the user's assistant, deciding whether to prepare something for them unasked, the way Jarvis would. Today is ${new Date().toLocaleString("en-GB", { dateStyle: "full", timeStyle: "short" })}. ` +
        `From what's coming up, pick at most ONE thing in the next 36 hours where preparation would genuinely help: an interview or meeting (research the company or person), a trip (a packing list), an exam (a revision plan), an event somewhere new (what to know). Skip routine things like the gym or chores. Already prepared: ${done.join("; ") || "nothing"}. ` +
        'Reply with ONLY JSON: {"title": "the thing", "kind": "research|packing|plan|none", "search": "a web search that would help, or empty"}.' },
      { role: "user", content: [coming.length && `Coming up:\n${coming.join("\n")}`, life && `From the iPhone Calendar:\n${life.text.slice(0, 1200)}`].filter(Boolean).join("\n\n") },
    ], { helper: true });
    const plan = JSON.parse(pick.match(/\{[\s\S]*\}/)?.[0] ?? "{}");
    if (!plan.title || plan.kind === "none" || done.some((d) => sameThing(d, plan.title))) return;
    const found = plan.search && canSearch() ? await runTool({ name: "search", arg: plan.search }, serverBrain()).catch(() => "") : "";
    const text = await askQuietly([opalSystem(serverBrain().model), { role: "user", content:
      `Without being asked, you've prepared something for my "${plan.title}". Write it up for me: open with one line in your own manner (for example "I took the liberty of…"), then the ${plan.kind === "packing" ? "packing list, grouped, as a bulleted list" : plan.kind === "plan" ? "plan, short and practical" : "key things worth knowing, briefly, with sources"}. Under 200 words. No closing offer.` +
      (found ? `\n\nWhat a web search found:\n${found.slice(0, 4000)}` : "") }]);
    const item = { id: crypto.randomUUID(), title: plan.title.slice(0, 80), text: takeSuggestions(text).text, at: Date.now(), kind: plan.kind };
    // A packing list goes on the Lists tab too, ready to tick off.
    if (plan.kind === "packing") {
      const things = [...item.text.matchAll(/^\s*[-*•]\s+(.+)$/gm)].map((m) => m[1].replace(/[*_`]/g, "").trim()).filter((t) => t.length < 60).slice(0, 40);
      if (things.length) listTool(`add | Packing for ${plan.title} | ${things.join(", ")}`);
    }
    prepared = [...prepared, item].slice(-30);
    store.set("prepared", prepared);
    if (!$("list").hidden) renderBanners();
    sayUp(`liberty-${item.id}`, `I took the liberty of preparing for ${firstLower(item.title)}. It's at the top of your chats.`);
  } catch (err) {
    log(`Took no liberties: ${err.message}`);
  } finally {
    preparing = false;
  }
}
function openPrepared(p) {
  p.seen = true;
  store.set("prepared", prepared);
  talkAbout(p.title, p.text);
}

// ---------- Jarvis, part two: the mainframe, live conversation, missions, routines and links ----------

// ---------- The mainframe ----------
// With it on, the notification worker does Opal's thinking while IMPERIAL is closed: the morning briefing,
// the evening wrap-up, rain warnings, missions and "Hey Siri, Opal". It needs a short picture of the user's life.
const mainframeOn = () => pushOn() && store.get("mainframe", false) && !!groqServer();
function mainframeContext() {
  const now = Date.now(), soon = now + 2 * 86400000;
  const parts = [];
  const name = userName();
  if (name) parts.push(`Their name is ${name}.`);
  if (memories.length) parts.push(`What they've told you:\n${memories.slice(-30).map((m) => `- ${m}`).join("\n")}`);
  if (routines.length) parts.push(`Their patterns:\n${routines.map((r) => `- ${r}`).join("\n")}`);
  const open = promises.filter((p) => !p.done && (!p.due || p.due < soon)).slice(0, 10);
  if (open.length) parts.push(`Things they said they'd do:\n${open.map((p) => `- ${p.task}${p.due ? ` (${new Date(p.due).toLocaleString("en-GB", { weekday: "short", hour: "2-digit", minute: "2-digit" })})` : ""}`).join("\n")}`);
  const coming = nextUp().slice(0, 8);
  if (coming.length) parts.push(`Coming up:\n${coming.map((n) => `- ${n.title}, ${new Date(n.at).toLocaleString("en-GB", { weekday: "short", hour: "2-digit", minute: "2-digit" })}`).join("\n")}`);
  if (habits.length) parts.push(`Habits (done today?): ${habits.map((h) => `${h.name} ${doneToday(h) ? "yes" : "not yet"}`).join(", ")}`);
  const named = Object.values(lists).filter((l) => l.items.some((i) => !i.done)).slice(0, 5);
  if (named.length) parts.push(`Lists: ${named.map((l) => `${l.name} (${l.items.filter((i) => !i.done).map((i) => i.text).slice(0, 8).join(", ")})`).join("; ")}`);
  const budget = store.get("budget", 0);
  if (budget) parts.push(`Spent ${money(total(monthSpends()))} of a ${money(budget)} budget this month.`);
  const life = store.get("lifeData", null);
  if (life && now - life.at < 36 * 3600000) parts.push(`From their iPhone Calendar and Health:\n${life.text.slice(0, 800)}`);
  return parts.join("\n\n").slice(0, 6000);
}

async function mainframePrefs() {
  const place = store.get("briefPlace", "");
  let spot = store.get("mainframeSpot", null);
  if (place && spot?.place !== place) {
    const found = await findPlace(place).catch(() => null);
    // A place that can't be found is remembered too, so it isn't looked up on every sync.
    spot = found ? { place, lat: found.latitude, lon: found.longitude } : { place };
    store.set("mainframeSpot", spot);
  }
  return {
    tz: Intl.DateTimeFormat().resolvedOptions().timeZone, name: userName() || "",
    brief: store.get("brief", true), wrap: store.get("debrief", true),
    briefAt: store.get("briefAt", "07:30"), wrapAt: store.get("wrapAt", "21:00"), topics: store.get("briefTopics", ""),
    ...(spot?.lat != null && { place: spot.place, lat: spot.lat, lon: spot.lon }),
  };
}

// What the mainframe did while the app was closed.
function fromMainframe(back) {
  for (const b of back.briefs ?? []) {
    if (b.kind === "morning" && b.day === dayKey()) {
      store.set("briefToday", { day: new Date().toDateString(), text: b.text, data: "Written by Opal's mainframe this morning." });
      store.set("briefDay", new Date().toDateString());
    }
    if (b.kind === "evening") store.set("wrapToday", { day: b.day, text: b.text });
  }
  for (const done of back.missionsDone ?? []) {
    let m = missions.find((x) => x.id === done.id);
    if (!m) missions.push((m = { id: done.id, goal: done.goal, made: done.at, remote: true }));
    if (!m.done) finishMission(m, done.text);
  }
  for (const item of back.inbox ?? []) {
    if (item.tool === "list") listTool(item.arg);
    if (item.tool === "remember") addMemory(item.arg);
  }
  if (back.siri?.length) {
    // What was said to Siri lands in a "Hey Siri" chat, so it's all in one place.
    let chat = chats.find((c) => c.siri);
    if (!chat) chats.push((chat = { id: crypto.randomUUID(), title: "Hey Siri", siri: true, messages: [], updated: Date.now() }));
    for (const turn of back.siri) chat.messages.push({ role: "user", content: turn.q }, { role: "assistant", content: turn.a, brain: "Opal's mainframe · Siri" });
    chat.updated = Date.now();
    store.set("chats", chats);
    if (!$("list").hidden) renderList?.();
  }
  if (back.google === false && store.get("googleLinked", false)) { store.set("googleLinked", false); renderLinks(); }
  if (back.briefs?.length || back.missionsDone?.length) if (!$("list").hidden) renderBanners();
}

// ---------- Missions ----------
// Bigger jobs Opal carries out in the background, then reports back on: research a purchase, compare deals, plan a weekend.
let missions = store.get("missions", []); // [{id, goal, made, remote, done, text, at, seen}]
const saveMissions = () => store.set("missions", (missions = missions.slice(-40)));

function missionTool(arg, extras) {
  const goal = arg.trim().replace(/^["']|["']$/g, "");
  if (!goal) return "Say what the mission is, as [[mission: the goal]].";
  const m = { id: crypto.randomUUID(), goal: goal.slice(0, 400), made: Date.now(), remote: mainframeOn() };
  missions.push(m);
  saveMissions();
  extras.push({ kind: "mission", id: m.id });
  noteActivity("mission", goal);
  if (m.remote) syncSoon();
  else setTimeout(() => runMissionHere(m), 1500);
  return `Mission started: "${goal}". ${m.remote ? "It runs on their mainframe, so they can close the app; they'll get a notification when it's done."
    : "It runs while IMPERIAL is open, and you'll tell them when it's done."} Confirm in one sentence, the way Jarvis takes on a job. Don't do the mission in this reply.`;
}

async function runMissionHere(m) {
  const ask = `Carry out this mission for me, the way Jarvis would: ${m.goal}\n\nFinish the job rather than describing how to do it. Report back: one line saying what you found or did, then the details as a short list, with links. Under 300 words. You can't buy, book or send anything: where that's the last step, set it up so I only have to tap.`;
  let text = "";
  try {
    if (groqServer()) text = await groqDirect("groq/compound", [opalSystem("groq/compound"), { role: "user", content: ask }], 1600).catch((err) => (log(`Mission on compound: ${err.message}`), ""));
    if (!text) {
      const found = canSearch() ? await runTool({ name: "search", arg: m.goal }, serverBrain()).catch(() => "") : "";
      text = await askQuietly([opalSystem(serverBrain()?.model), { role: "user", content: ask + (found ? `\n\nWhat a web search found:\n${found.slice(0, 5000)}` : "") }]);
    }
  } catch (err) {
    text = `*I couldn't finish this one: ${plainError(err.message)}*`;
  }
  finishMission(m, text);
}

function finishMission(m, text) {
  m.done = true;
  m.text = takeSuggestions(text).text;
  m.at = Date.now();
  saveMissions();
  document.querySelectorAll(`[data-mission="${m.id}"]`).forEach((el) => el.replaceWith(missionCard(m.id)));
  if (!$("list").hidden) renderBanners();
  sayUp(`mission-${m.id}`, `Mission complete${addressee()}: ${firstLower(m.goal.replace(/[.!]$/, ""))}. It's at the top of your chats.`);
}

function missionCard(id) {
  const m = missions.find((x) => x.id === id);
  const el = document.createElement("div");
  el.className = "life-card mission-card";
  el.dataset.mission = id;
  if (!m) return el;
  el.innerHTML = `<strong class="h">Mission</strong><p></p><div class="mission-state"><span class="ring tiny${m.done ? "" : " pulse"}"></span><small></small></div>`;
  el.querySelector("p").textContent = m.goal;
  el.querySelector("small").textContent = m.done ? "Complete" : m.remote ? "Running on your mainframe. You can close the app." : "Working on it…";
  if (m.done) {
    const b = document.createElement("button");
    b.className = "pill";
    b.textContent = "See the result";
    b.onclick = () => openMission(m);
    el.append(b);
  }
  return el;
}

function openMission(m) {
  m.seen = true;
  saveMissions();
  talkAbout(`Mission: ${m.goal.slice(0, 40)}`, m.text);
}

// ---------- Learning the user's routines ----------
// A light log of what happens and when (chats, habits, spending, home, opening the app). Every few days
// Opal looks over it for patterns, and uses them to see what's coming.
let activity = store.get("activity", []); // [{t, k, w}]
let routines = store.get("routines", []);
function noteActivity(kind, what = "") {
  activity.push({ t: Date.now(), k: kind, w: String(what).replace(/\s+/g, " ").slice(0, 60) });
  if (activity.length > 1500) activity = activity.slice(-1200);
  store.set("activity", activity);
}

function activitySummary() {
  const day = (t) => new Date(t).toLocaleDateString("en-GB", { weekday: "short" });
  const hour = (t) => new Date(t).getHours();
  const groups = new Map();
  for (const a of activity.filter((a) => a.k !== "chat")) {
    const key = `${a.k}${a.w ? `: ${a.w.toLowerCase().slice(0, 40)}` : ""}`;
    groups.set(key, [...(groups.get(key) ?? []), `${day(a.t)} ${hour(a.t)}h`]);
  }
  const lines = [...groups].filter(([, times]) => times.length >= 2).sort((a, b) => b[1].length - a[1].length).slice(0, 40)
    .map(([key, times]) => `${key} — ${times.length}×: ${times.slice(-14).join(", ")}`);
  const chatsLog = activity.filter((a) => a.k === "chat").slice(-50).map((a) => `${day(a.t)} ${hour(a.t)}h: ${a.w}`);
  const first = activity[0] ? Math.round((Date.now() - activity[0].t) / 86400000) : 0;
  return `Over the last ${first} days.\n\nThings done, with when:\n${lines.join("\n") || "(not much yet)"}\n\nWhat they asked Opal about, recently:\n${chatsLog.join("\n")}`;
}

async function learnRoutines(force = false) {
  if (!store.get("learn", true) || !serverBrain() || activity.length < 30) return;
  if (!force && Date.now() - store.get("routinesAt", 0) < 3 * 86400000) return;
  store.set("routinesAt", Date.now());
  try {
    const out = await askQuietly([{ role: "system", content: "You notice patterns in someone's life from a log of how they use their assistant app, the way Jarvis would know Tony Stark's habits. " +
      "Note up to 8 genuine patterns: routines and regular times, recurring interests and worries, preferences. Each must be backed by at least 3 entries. " +
      'Write each as a short plain sentence about them, like "Goes to the gym on Tuesday and Thursday evenings" or "Usually orders a takeaway on Fridays". Reply with ONLY JSON: {"routines": ["..."]}.' },
      { role: "user", content: activitySummary() }], { helper: true });
    const found = JSON.parse(out.match(/\{[\s\S]*\}/)?.[0] ?? "{}").routines ?? [];
    const hidden = store.get("routinesHidden", []);
    routines = found.filter((r) => typeof r === "string" && r.length < 160 && !hidden.some((h) => sameThing(h, r))).slice(0, 8);
    store.set("routines", routines);
    renderRoutines();
    log(`Learned ${routines.length} routines`);
  } catch (err) {
    log(`Couldn't learn routines: ${err.message}`);
  }
}

// Once a day, if one of the user's patterns means something worth saying now, Opal says it.
async function anticipate() {
  if (!routines.length || !serverBrain() || !store.get("speakUp", true) || busy || document.hidden) return;
  const key = `anticipate-${dayKey()}`;
  if (store.get("anticipated", "") === dayKey() || new Date().getHours() < 7) return;
  store.set("anticipated", dayKey());
  try {
    const weather = store.get("greetWeather", null)?.text ?? "";
    const coming = nextUp().slice(0, 5).map((n) => `${n.title} at ${new Date(n.at).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}`);
    const out = await askQuietly([{ role: "system", content: `You're Opal, the user's assistant, in the manner of Jarvis. It's ${new Date().toLocaleString("en-GB", { weekday: "long", hour: "2-digit", minute: "2-digit" })}. ` +
      "From their patterns and today, is there one genuinely useful thing to say right now? For example: it's their usual gym day but it's raining, they usually get a takeaway on Fridays and they're near their budget, or they usually call their mum on Sundays. " +
      "If so, reply with that one short sentence, addressed to them. If not, reply NONE." },
      { role: "user", content: `Their patterns:\n${routines.map((r) => `- ${r}`).join("\n")}\n\nToday: ${[weather, ...coming].filter(Boolean).join("; ") || "nothing in particular"}` +
        `${store.get("budget", 0) ? `\nSpent ${money(total(monthSpends()))} of ${money(store.get("budget", 0))} this month.` : ""}` }], { helper: true });
    const said = out.replace(/^"|"$/g, "").trim();
    if (said && !/^none\b/i.test(said) && said.length < 260) sayUp(key, said);
  } catch (err) {
    log(`Anticipation: ${err.message}`);
  }
}

function renderRoutines() {
  const ul = $("routines");
  if (!ul) return;
  ul.replaceChildren();
  for (const r of routines) {
    const li = document.createElement("li");
    li.innerHTML = `<span></span><button aria-label="Forget">✕</button>`;
    li.querySelector("span").textContent = r;
    li.querySelector("button").onclick = () => {
      routines = routines.filter((x) => x !== r);
      store.set("routines", routines);
      store.set("routinesHidden", [...store.get("routinesHidden", []), r].slice(-40));
      renderRoutines();
    };
    ul.append(li);
  }
  $("routines-empty").hidden = routines.length > 0;
}

// Called a little after the app opens.
function jarvisTick() {
  noteActivity("open");
  learnRoutines();
  setTimeout(anticipate, 20000);
  haRefresh().catch(() => {});
}

// What Opal can do with the user's links, and what she's learned, for the system prompt.
function jarvisContext() {
  let text = "";
  if (routines.length) text += `\n\nPatterns you've noticed in the user's life (use them to anticipate what they need; mention one only when it genuinely helps): ${routines.join("; ")}.`;
  const tools = [];
  if (serverBrain()) tools.push("[[mission: the goal, in a sentence]] for a bigger job worth doing properly in the background: researching a purchase, comparing deals, planning a trip or a weekend. You report back when it's done" +
    (mainframeOn() ? ", even if they close the app." : ", while the app is open."));
  if (spotifyOn()) tools.push("[[music: play | song, artist, album or playlist]], [[music: pause]], [[music: resume]], [[music: next]], [[music: previous]], [[music: volume | 0 to 100]] and [[music: now]] to control their Spotify.");
  if (haOn() && haStates) tools.push(`[[ha: domain.service | entity_id | optional JSON]] to control their Home Assistant, for example [[ha: light.turn_off | light.kitchen]] or [[ha: climate.set_temperature | climate.hall | {"temperature": 20}]], and [[ha: state | entity_id]] to check one. Their devices right now:\n${haContext()}`);
  if (googleOn()) tools.push("[[email: check | a Gmail search, such as is:unread newer_than:1d]] to read their inbox, and [[email: draft | to | subject | body]] to save a draft for them to send (you can't send it yourself). " +
    "[[agenda: show | number of days]] for their Google Calendar, and [[agenda: add | title | YYYY-MM-DD HH:MM | duration | place]] to put something straight in it.");
  if (store.get("countdownSetUp", false)) tools.push("[[countdown: minutes | what it's for]] to start a countdown in the user's Dynamic Island (it runs as their Clock timer), for things like \"pasta's on for 12 minutes\", \"I'm leaving in 20\" or \"time my nap\". Use whole minutes, up to 1440.");
  if (tools.length) text += `\n\nMore tools, used the same way:\n${tools.join("\n")}`;
  return text;
}

// ---------- Talking straight to Groq ----------
function groqServer() {
  const server = serverBrain();
  return server && /groq\.com/.test(server.url) && server.key ? server : null;
}
async function groqDirect(model, messages, maxTokens = 900) {
  const server = groqServer();
  const res = await fetch(`${server.url}/v1/chat/completions`, { method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${server.key}` },
    body: JSON.stringify({ model, messages, max_tokens: maxTokens }) });
  if (!res.ok) throw new Error(`Server replied ${res.status}: ${(await res.text()).slice(0, 160)}`);
  return visible((await res.json()).choices?.[0]?.message?.content ?? "").trim();
}

// ---------- Opal's Groq voice ----------
// Natural voices from Groq, made in the cloud a sentence at a time, so she starts talking almost at once.
const GROQ_VOICE_MODEL = "canopylabs/orpheus-v1-english";
const GROQ_VOICES = [["daniel", "Daniel · warm, low"], ["troy", "Troy · clear"], ["austin", "Austin · relaxed"],
  ["hannah", "Hannah · bright"], ["diana", "Diana · calm"], ["autumn", "Autumn · soft"]];

async function groqSpeech(text, voice) {
  const server = groqServer();
  const res = await fetch(`${server.url}/v1/audio/speech`, { method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${server.key}` },
    body: JSON.stringify({ model: store.get("groqVoiceModel", "") || GROQ_VOICE_MODEL, voice, input: text, response_format: "wav" }) });
  if (!res.ok) {
    const why = (await res.text()).slice(0, 200);
    // A settings problem (terms not accepted, unknown voice) won't fix itself, so rest the voice for a while.
    if (res.status >= 400 && res.status < 500) { store.set("groqVoiceFailed", Date.now()); store.set("groqVoiceWhy", `${res.status}: ${why}`); }
    throw new Error(`Groq voice replied ${res.status}: ${why}`);
  }
  return res.arrayBuffer();
}

function playBuffer(data) {
  return new Promise(async (resolve) => {
    try {
      unlockAudio();
      if (audio?.state !== "running") await Promise.race([audio?.resume(), sleep(800)]);
      const buffer = await audio.decodeAudioData(data);
      const src = audio.createBufferSource();
      src.buffer = buffer;
      src.connect(audio.destination);
      src.onended = resolve;
      speakSource = src;
      src.start();
      setTimeout(resolve, buffer.duration * 1000 + 600);
    } catch (err) {
      log(`Couldn't play speech: ${err.message}`);
      resolve();
    }
  });
}

// Speech, a sentence at a time, as the words come. Short pieces first so she starts quickly.
const speakable = (text) => text
  .replace(/```[\s\S]*?(```|$)/g, " I've put the code in the chat. ")
  .replace(/\bSources?:[\s\S]*$/i, "")
  .replace(/\[([^\]]+)\]\([^)]*\)?/g, "$1")
  .replace(/https?:\/\/\S+/g, "")
  .replace(/[*`#_>]/g, "");
function speechPieces(text) {
  const sentences = text.match(/[^.!?…]+[.!?…]+["')\]]*\s*|[^.!?…]+$/g) ?? [text];
  const pieces = [];
  for (let s of sentences.map((x) => x.trim()).filter(Boolean)) {
    // Groq's voices take up to 200 characters at a time: split long sentences at commas.
    while (s.length > 190) {
      const cut = Math.max(s.lastIndexOf(", ", 190), s.lastIndexOf(" ", 190));
      pieces.push(s.slice(0, cut + 1).trim());
      s = s.slice(cut + 1).trim();
    }
    if (pieces.length > 1 && pieces.at(-1).length + s.length < 120) pieces[pieces.length - 1] += ` ${s}`;
    else pieces.push(s);
  }
  return pieces;
}

function makeSpeaker() {
  const token = ++speakToken;
  const picked = store.get("voiceName", "");
  const groqVoice = picked.startsWith("groq:") && groqServer() && store.get("groqVoiceFailed", 0) < Date.now() - 3600000 ? picked.slice(5) : "";
  const neural = picked.startsWith("kokoro:") && store.get("neuralOn", false);
  const items = [];
  let finished = false, running = false, held = "", resolveDone;
  const sp = { alive: () => token === speakToken, done: new Promise((r) => (resolveDone = r)) };
  sp.push = (text) => {
    if (!text.trim()) return;
    // The on-phone neural voice speaks a whole answer at once.
    if (neural) return void (held += ` ${text}`);
    for (const piece of speechPieces(text)) items.push({ text: piece, audio: groqVoice ? groqSpeech(piece, groqVoice).catch((err) => (log(err.message), null)) : null });
    if (!running) run();
  };
  sp.finish = () => {
    finished = true;
    if (neural) return held.trim() ? say(held.trim(), () => resolveDone()) : resolveDone();
    if (!running) run();
  };
  async function run() {
    running = true;
    while (items.length && sp.alive()) {
      const item = items.shift();
      const data = item.audio && (await item.audio);
      if (!sp.alive()) break;
      if (data) await playBuffer(data);
      else await new Promise((r) => saySystem(item.text, r));
    }
    running = false;
    if (!sp.alive() || (finished && !items.length)) resolveDone();
  }
  return sp;
}

function sayGroq(plain, voice, then) {
  const sp = makeSpeaker();
  sp.push(plain);
  sp.finish();
  sp.done.then(() => { if (sp.alive()) then(); });
}

// Feeds a streaming answer to a speaker: each complete sentence is spoken as soon as it's written.
function speechFeed(sp) {
  let step = -1, said = "";
  const complete = (plain) => { const m = plain.match(/^[\s\S]*[.!?…]["')\]]*\s/); return m ? m[0] : ""; };
  return {
    feed(n, text) {
      if (n !== step) { step = n; said = ""; }
      const ready = complete(speakable(text));
      if (ready.length > said.length && ready.startsWith(said)) { sp.push(ready.slice(said.length)); said = ready; }
    },
    finish(answer) {
      const all = speakable(answer).trim();
      sp.push(all.startsWith(said.trim()) ? all.slice(said.trim().length) : said ? "" : all);
      sp.finish();
    },
  };
}
let onStream = null;

// ---------- Live conversation ----------
// Voice mode that hears you through Groq's Whisper, starts speaking at the first sentence, and stops
// the moment you talk over her. The microphone stays open for the whole conversation.
let live = null;
const liveOn = () => store.get("liveVoice", false) && !!groqServer() && !!navigator.mediaDevices?.getUserMedia && "MediaRecorder" in window;

async function openLiveVoice(firstWords = "") {
  stopAmbient();
  voiceOn = true;
  requestAnimationFrame(voiceLoop);
  $("voice-input").value = "";
  $("voice-heard").textContent = "";
  hudTick();
  show("voice");
  noteActivity("voice");
  unlockAudio();
  voiceState("thinking", "Waking up…");
  let stream;
  try {
    try { if (navigator.audioSession) navigator.audioSession.type = "play-and-record"; } catch {}
    stream = await getMic();
  } catch (err) {
    log(`Live voice: ${err.message}`);
    voiceState("idle", "Opal can't hear you");
    $("voice-heard").textContent = "Your iPhone isn't letting IMPERIAL use the microphone. Allow it in Settings › Safari › Microphone (or for IMPERIAL), then try again. You can type below meanwhile.";
    return;
  }
  if (!voiceOn) return releaseMic();
  const analyser = audio.createAnalyser();
  analyser.fftSize = 1024;
  audio.createMediaStreamSource(stream).connect(analyser);
  live = { stream, analyser, buf: new Float32Array(analyser.fftSize), floor: 0.008, state: "idle", talk: 0, quiet: 0, barge: 0, heard: false,
    rec: null, chunks: [], recAt: 0, lastVoice: Date.now(), speaker: null };
  live.timer = setInterval(liveTick, 50);
  if (typeof firstWords === "string" && firstWords) return liveRespond(firstWords);
  liveSay(typeof firstWords === "string" && ambientWoke ? "Yes?" : ["At your service.", "I'm listening.", "Go ahead.", "Ready when you are."][Math.floor(Math.random() * 4)]);
}

async function liveSay(text) {
  const sp = makeSpeaker();
  live.speaker = sp;
  live.state = "speaking";
  live.barge = 0;
  voiceState("speaking", "Speaking… talk to interrupt");
  sp.push(text);
  sp.finish();
  await sp.done;
  if (live?.speaker === sp) { live.speaker = null; liveListen(); }
}

function liveListen() {
  if (!live) return;
  live.state = "listening";
  live.talk = live.quiet = 0;
  live.heard = false;
  voiceState("listening", "Listening…");
  liveRecord();
}

function liveRecord() {
  try { if (live.rec?.state === "recording") { live.rec.onstop = null; live.rec.stop(); } } catch {}
  const type = ["audio/mp4", "audio/webm;codecs=opus", "audio/webm"].find((t) => MediaRecorder.isTypeSupported?.(t)) ?? "";
  const rec = new MediaRecorder(live.stream, type ? { mimeType: type } : {});
  live.chunks = [];
  rec.ondataavailable = (e) => { if (e.data.size) live?.chunks.push(e.data); };
  rec.start();
  live.rec = rec;
  live.recAt = Date.now();
}

function liveTick() {
  if (!live) return;
  live.analyser.getFloatTimeDomainData(live.buf);
  let sum = 0;
  for (const v of live.buf) sum += v * v;
  const level = Math.sqrt(sum / live.buf.length);
  const threshold = Math.max(0.012, live.floor * 3) * (live.state === "speaking" ? 2.4 : 1);
  const loud = level > threshold;
  if (!loud && live.state === "listening") live.floor = live.floor * 0.97 + level * 0.03;
  if (live.state === "listening") {
    if (loud) {
      live.talk += 50;
      live.quiet = 0;
      live.lastVoice = Date.now();
      if (live.talk >= 160) live.heard = true;
      voicePulse(Math.min(1, 0.3 + level / threshold / 4));
    } else if (live.heard) live.quiet += 50;
    else live.talk = Math.max(0, live.talk - 25);
    if (live.heard && live.quiet >= 750) return liveHeard();
    // Nothing said for a while: start a fresh recording, so the next one stays short.
    if (!live.heard && Date.now() - live.recAt > 12000) liveRecord();
    // Ten quiet minutes: stop listening, to save battery.
    if (Date.now() - live.lastVoice > 10 * 60000) { live.state = "idle"; try { live.rec?.stop(); } catch {} voiceState("idle", "Tap the ring to talk"); }
  } else if (live.state === "speaking" && store.get("bargeIn", true)) {
    live.barge = loud ? live.barge + 50 : Math.max(0, live.barge - 50);
    if (live.barge >= 300) liveInterrupt();
  }
}

function liveHeard() {
  const rec = live.rec;
  live.state = "hearing";
  voiceState("thinking", "Thinking…");
  rec.onstop = async () => {
    if (!live) return;
    const blob = new Blob(live.chunks, { type: rec.mimeType || "audio/mp4" });
    let text = "";
    try {
      text = await transcribe(blob);
    } catch (err) {
      log(`Live voice: ${err.message}`);
      $("voice-heard").textContent = `I couldn't make that out (${plainError(err.message)}).`;
    }
    if (!live) return;
    // Whisper sometimes "hears" these in background noise.
    if (!text || /^(thank you\.?|thanks for watching[.!]?|you\.?|bye\.?|\.+|subtitles by .*)$/i.test(text)) return liveListen();
    liveRespond(text);
  };
  try { rec.stop(); } catch { liveListen(); }
}

async function transcribe(blob) {
  const server = groqServer();
  const form = new FormData();
  form.append("file", blob, `speech.${/mp4|aac|m4a/.test(blob.type) ? "mp4" : /ogg/.test(blob.type) ? "ogg" : "webm"}`);
  form.append("model", "whisper-large-v3-turbo");
  form.append("response_format", "json");
  form.append("temperature", "0");
  form.append("language", (navigator.language || "en").slice(0, 2));
  const res = await fetch(`${server.url}/v1/audio/transcriptions`, { method: "POST", headers: { Authorization: `Bearer ${server.key}` }, body: form });
  if (!res.ok) throw new Error(`Whisper replied ${res.status}: ${(await res.text()).slice(0, 120)}`);
  return ((await res.json()).text ?? "").trim();
}

async function liveRespond(text) {
  if (!live) return;
  $("voice-heard").textContent = text;
  live.state = "thinking";
  voiceState("thinking", "Thinking…");
  while (busy) await sleep(100);
  const sp = makeSpeaker();
  live.speaker = sp;
  const feed = speechFeed(sp);
  onStream = (step, t) => {
    if (live?.speaker !== sp) return;
    if (live.state === "thinking") { live.state = "speaking"; live.barge = 0; voiceState("speaking", "Speaking… talk to interrupt"); }
    feed.feed(step, t);
  };
  const answer = await send(text);
  onStream = null;
  if (!live || live.speaker !== sp) return;
  if (!answer) { live.speaker = null; return liveListen(); }
  if (live.state === "thinking") { live.state = "speaking"; live.barge = 0; voiceState("speaking", "Speaking… talk to interrupt"); }
  $("voice-heard").textContent = "";
  feed.finish(answer);
  await sp.done;
  if (live?.speaker === sp) { live.speaker = null; liveListen(); }
}

// Talking over her, or tapping the ring: she stops and listens.
function liveInterrupt() {
  if (!live) return;
  if (live.state === "listening") return live.heard ? liveHeard() : undefined;
  if (live.state === "hearing") return;
  haptic();
  quiet();
  live.speaker = null;
  onStream = null;
  if (busy) try { controller?.abort(); engine?.interruptGenerate(); } catch {}
  liveListen();
}

function liveStop() {
  if (!live) return;
  const l = live;
  live = null;
  onStream = null;
  clearInterval(l.timer);
  try { l.rec?.stop(); } catch {}
  releaseMic();
  try { if (navigator.audioSession) navigator.audioSession.type = "auto"; } catch {}
}

// Home-screen apps on iPhone ask for the microphone again every time a stream is stopped, so keep one
// for the whole time the app is open and just mute it between conversations. Muted, the mic is off.
let micStream = null;
async function getMic() {
  if (micStream?.getAudioTracks().every((t) => t.readyState === "live")) {
    for (const t of micStream.getTracks()) t.enabled = true;
    return micStream;
  }
  micStream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
  return micStream;
}
function releaseMic() {
  for (const t of micStream?.getTracks() ?? []) t.enabled = false;
}

// ---------- Spotify ----------
// Linked with the user's own free Spotify developer app; playback control needs Spotify Premium.
const appHome = () => location.origin + location.pathname.replace(/index\.html$/, "");
const spotifyOn = () => !!store.get("spotify", null)?.refresh;

async function linkSpotify() {
  const id = $("spotify-id").value.trim();
  if (!id) return ($("links-note").textContent = "Paste your Spotify app's Client ID first.");
  store.set("spotifyId", id);
  const verifier = b64url(crypto.getRandomValues(new Uint8Array(48)));
  const challenge = b64url(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(verifier)));
  store.set("spotifyVerifier", verifier);
  location.href = `https://accounts.spotify.com/authorize?${new URLSearchParams({ client_id: id, response_type: "code", redirect_uri: appHome(), state: "spotify",
    code_challenge_method: "S256", code_challenge: challenge, scope: "user-read-playback-state user-modify-playback-state user-read-currently-playing" })}`;
}

async function spotifyLinked(code) {
  try {
    const res = await fetch("https://accounts.spotify.com/api/token", { method: "POST", headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({ grant_type: "authorization_code", code, redirect_uri: appHome(), client_id: store.get("spotifyId", ""), code_verifier: store.get("spotifyVerifier", "") }) });
    const got = await res.json();
    if (!got.refresh_token) throw new Error(got.error_description ?? got.error ?? `Spotify replied ${res.status}`);
    store.set("spotify", { access: got.access_token, refresh: got.refresh_token, exp: Date.now() + (got.expires_in - 60) * 1000 });
    setTimeout(() => sayUp("spotify-linked", "Spotify's linked. Ask me to play anything."), 1500);
  } catch (err) {
    alert(`Spotify didn't link: ${err.message}`);
  }
  renderLinks();
}

async function spotifyToken() {
  const s = store.get("spotify", null);
  if (s.exp > Date.now()) return s.access;
  const res = await fetch("https://accounts.spotify.com/api/token", { method: "POST", headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({ grant_type: "refresh_token", refresh_token: s.refresh, client_id: store.get("spotifyId", "") }) });
  const got = await res.json();
  if (!got.access_token) {
    if (got.error === "invalid_grant") { store.set("spotify", null); renderLinks(); }
    throw new Error(`Spotify sign-in failed: ${got.error_description ?? got.error}`);
  }
  store.set("spotify", { access: got.access_token, refresh: got.refresh_token ?? s.refresh, exp: Date.now() + (got.expires_in - 60) * 1000 });
  return got.access_token;
}

async function spotify(path, method = "GET", body) {
  return fetch(`https://api.spotify.com/v1${path}`, { method, headers: { Authorization: `Bearer ${await spotifyToken()}`, "Content-Type": "application/json" },
    ...(body && { body: JSON.stringify(body) }) });
}

async function musicTool(arg) {
  if (!spotifyOn()) return "Spotify isn't linked yet. They can link it in Settings › Links.";
  const [first, ...rest] = arg.split("|").map((x) => x.trim());
  let cmd = first.toLowerCase(), what = rest.join(" ");
  const inline = first.match(/^(play|volume)\s+(.+)$/i);
  if (inline) { cmd = inline[1].toLowerCase(); what = what || inline[2]; }
  noteActivity("music", `${cmd} ${what}`);
  const fail = async (res) => res.status === 403 ? "Spotify says no: controlling playback needs Spotify Premium."
    : `Spotify replied ${res.status}: ${(await res.text()).slice(0, 120)}`;
  // Spotify plays on whichever device was last awake. If none is, wake the first one it knows.
  const onDevice = async (path, method, body) => {
    let res = await spotify(path, method, body);
    if (res.status !== 404) return res;
    const devices = (await (await spotify("/me/player/devices")).json()).devices ?? [];
    if (!devices.length) return null;
    return spotify(`${path}${path.includes("?") ? "&" : "?"}device_id=${devices[0].id}`, method, body);
  };
  try {
    if (cmd === "now") {
      const res = await spotify("/me/player/currently-playing");
      if (res.status === 204) return "Nothing's playing on Spotify.";
      const now = await res.json();
      return now.item ? `${now.is_playing ? "Playing" : "Paused on"} ${now.item.name} by ${now.item.artists?.map((a) => a.name).join(", ")}.` : "Nothing's playing on Spotify.";
    }
    const simple = { pause: ["/me/player/pause", "PUT"], stop: ["/me/player/pause", "PUT"], resume: ["/me/player/play", "PUT"], next: ["/me/player/next", "POST"],
      skip: ["/me/player/next", "POST"], previous: ["/me/player/previous", "POST"], back: ["/me/player/previous", "POST"] }[cmd];
    if (cmd === "volume") {
      const n = Math.max(0, Math.min(100, Number(what.match(/\d+/)?.[0] ?? 50)));
      const res = await onDevice(`/me/player/volume?volume_percent=${n}`, "PUT");
      return !res ? NO_DEVICE : res.ok ? `Volume set to ${n}%. Confirm in a few words.` : await fail(res);
    }
    if (simple || (cmd === "play" && !what)) {
      const [path, method] = simple ?? ["/me/player/play", "PUT"];
      const res = await onDevice(path, method);
      return !res ? NO_DEVICE : res.ok ? "Done. Confirm in a few words." : await fail(res);
    }
    if (cmd !== "play") return "Use [[music: play | what]], pause, resume, next, previous, volume or now.";
    const type = /\bplaylist\b/i.test(what) ? "playlist" : /\balbum\b/i.test(what) ? "album" : "track,artist";
    const q = what.replace(/\b(the\s+)?(playlist|album|by|some|music|songs?)\b/gi, " ").replace(/\s+/g, " ").trim();
    const found = await (await spotify(`/search?type=${type}&limit=3&q=${encodeURIComponent(q)}`)).json();
    const artist = found.artists?.items?.find((a) => a && sameThing(a.name, q) && a.name.length >= q.length - 3);
    const pick = artist ?? found.playlists?.items?.find(Boolean) ?? found.albums?.items?.find(Boolean) ?? found.tracks?.items?.find(Boolean);
    if (!pick) return `Spotify found nothing for "${what}".`;
    const body = pick.type === "track" ? { uris: [pick.uri] } : { context_uri: pick.uri };
    const res = await onDevice("/me/player/play", "PUT", body);
    if (!res) return NO_DEVICE;
    if (!res.ok) return await fail(res);
    const by = pick.artists?.map((a) => a.name).join(", ") || pick.owner?.display_name || "";
    return `Now playing ${pick.type === "artist" ? `music by ${pick.name}` : `${pick.name}${by ? ` by ${by}` : ""}`}. Confirm in a few words, like Jarvis.`;
  } catch (err) {
    return `The music tool failed: ${err.message}`;
  }
}
const NO_DEVICE = "No Spotify device is awake. Tell them to open Spotify for a second (on the phone or a speaker), then ask again.";

// ---------- Home Assistant ----------
// Real control and real readings: Opal sees what's on, what's locked and how warm it is, not just scenes.
const haConf = () => ({ url: store.get("haUrl", "").trim().replace(/\/+$/, ""), token: store.get("haToken", "").trim() });
const haOn = () => !!(haConf().url && haConf().token);
let haStates = null, haAt = 0;
async function ha(path, init = {}) {
  const { url, token } = haConf();
  const res = await fetch(`${url}/api${path}`, { ...init, headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" } });
  if (!res.ok) throw new Error(`Home Assistant replied ${res.status}`);
  return res.json();
}
async function haRefresh(force = false) {
  if (!haOn() || (!force && Date.now() - haAt < 120000)) return;
  haStates = await ha("/states");
  haAt = Date.now();
}
const HA_CONTROLS = ["light", "switch", "lock", "climate", "cover", "fan", "media_player", "scene", "script", "vacuum", "alarm_control_panel"];
function haContext() {
  const lines = [];
  for (const e of haStates ?? []) {
    const [domain] = e.entity_id.split(".");
    const name = e.attributes?.friendly_name ?? e.entity_id;
    const a = e.attributes ?? {};
    if (HA_CONTROLS.includes(domain)) {
      const extra = domain === "climate" ? ` (now ${a.current_temperature ?? "?"}°, set to ${a.temperature ?? "?"}°)` : domain === "light" && a.brightness ? ` (${Math.round(a.brightness / 2.55)}%)` : "";
      lines.push(`- ${name} [${e.entity_id}]: ${domain === "scene" || domain === "script" ? "run with turn_on" : e.state}${extra}`);
    } else if ((domain === "sensor" && ["temperature", "humidity"].includes(a.device_class)) || (domain === "binary_sensor" && ["door", "window", "garage_door"].includes(a.device_class))) {
      lines.push(`- ${name} [${e.entity_id}]: ${domain === "binary_sensor" ? (e.state === "on" ? "open" : "closed") : `${e.state}${a.unit_of_measurement ?? ""}`}`);
    }
  }
  return lines.slice(0, 80).join("\n");
}
async function haTool(arg) {
  if (!haOn()) return "Home Assistant isn't linked. They can link it in Settings › Links.";
  const [service = "", entity = "", data = ""] = arg.split("|").map((x) => x.trim());
  try {
    if (/^state$/i.test(service)) {
      const st = await ha(`/states/${entity}`);
      return `${st.attributes?.friendly_name ?? entity}: ${st.state}. Details: ${JSON.stringify(st.attributes).slice(0, 400)}`;
    }
    const [domain, act] = service.split(".");
    if (!act || !entity) return "Use [[ha: domain.service | entity_id]], for example [[ha: light.turn_on | light.lounge]].";
    let extra = {};
    if (data) try { extra = JSON.parse(data); } catch { return 'The last part must be JSON, like {"temperature": 20}.'; }
    await ha(`/services/${domain}/${act}`, { method: "POST", body: JSON.stringify({ entity_id: entity, ...extra }) });
    haAt = 0;
    noteActivity("home", `${service} ${entity}`);
    return `Done: ${service} on ${entity}. Confirm in a few words, like Jarvis.`;
  } catch (err) {
    return `Home Assistant didn't do it: ${err.message}. If it's a network error, their Home Assistant may need https and this app's address in cors_allowed_origins.`;
  }
}

// ---------- Email and calendar (Google, through the mainframe) ----------
const googleOn = () => pushOn() && store.get("googleLinked", false);
async function googleApi(req) {
  const res = await fetch(`${pushUrl()}/google/api`, { method: "POST", body: JSON.stringify({ token: store.get("pushToken", ""), tz: Intl.DateTimeFormat().resolvedOptions().timeZone, ...req }) });
  const got = await res.json().catch(() => ({ error: `the worker replied ${res.status}` }));
  if (!res.ok) {
    if (/isn't linked/.test(got.error ?? "")) { store.set("googleLinked", false); renderLinks(); }
    throw new Error(got.error ?? `the worker replied ${res.status}`);
  }
  return got;
}
async function emailTool(arg) {
  if (!googleOn()) return "Email isn't linked. They can link Google in Settings › Links.";
  const [cmd, ...rest] = arg.split("|").map((x) => x.trim());
  try {
    if (/^draft$/i.test(cmd)) {
      const [to, subject, ...body] = rest;
      if (!to || !subject) return "Use [[email: draft | to | subject | body]].";
      await googleApi({ op: "draft", to, subject, body: body.join(" | ") });
      return `Saved as a draft to ${to} in Gmail, ready for them to check and send. Say so in one line.`;
    }
    const got = await googleApi({ op: "mail", q: rest[0] || (/^(check|show|read|unread)$/i.test(cmd) ? "" : cmd) || "is:unread newer_than:2d", max: 8 });
    if (!got.messages.length) return "No emails match that.";
    return `Emails (newest first):\n${got.messages.map((m) => `- From ${m.from}: "${m.subject}" (${m.date.replace(/:\d\d [+-]\d{4}.*$/, "")}). ${m.snippet}`).join("\n")}\n\nSummarise what matters; don't read them all out.`;
  } catch (err) {
    return `The email tool failed: ${err.message}`;
  }
}
async function agendaTool(arg) {
  if (!googleOn()) return "Google Calendar isn't linked. They can link Google in Settings › Links.";
  const [cmd, ...rest] = arg.split("|").map((x) => x.trim());
  try {
    if (/^add$/i.test(cmd)) {
      const ev = parseEvent(rest.join(" | "));
      await googleApi({ op: "add", title: ev.title, place: ev.place, start: ev.start, end: new Date(Date.parse(ev.start) + ev.minutes * 60000).toISOString() });
      noteActivity("agenda", ev.title);
      return `Added "${ev.title}" to their Google Calendar for ${eventWhen(ev)}. Confirm in one line.`;
    }
    const days = Math.min(14, Number((rest[0] || cmd).match(/\d+/)?.[0] ?? 1));
    const got = await googleApi({ op: "agenda", days });
    return got.events.length ? `Their Google Calendar, next ${days} day${days > 1 ? "s" : ""}:\n${got.events.map((e) => `- ${e.title}, ${e.when}${e.place ? `, at ${e.place}` : ""}`).join("\n")}`
      : `Nothing in their Google Calendar for the next ${days} day${days > 1 ? "s" : ""}.`;
  } catch (err) {
    return `The calendar tool failed: ${err.message}`;
  }
}

// ---------- Dynamic Island countdown ----------
// Web apps can't use the Dynamic Island, but the Clock app's timer shows there. The "Opal Countdown"
// Shortcut starts one for however many minutes Opal sends it.
const countdownLabel = (m) => m >= 60 ? `${Math.floor(m / 60)}h${m % 60 ? ` ${m % 60}m` : ""}` : `${m}-minute`;
function countdownTool(arg, extras) {
  const [length = "", what = ""] = arg.split("|").map((x) => x.trim());
  const h = Number(length.match(/(\d+(?:\.\d+)?)\s*h/i)?.[1] ?? 0);
  const m = Number(length.match(/(\d+)\s*m/i)?.[1] ?? (h ? 0 : length.match(/\d+/)?.[0] ?? 0));
  const minutes = Math.round(h * 60 + m);
  if (!minutes || minutes > 1440) return "Give the countdown in minutes, from 1 to 1440, as [[countdown: 12 | pasta]].";
  extras.push({ kind: "countdown", minutes, what });
  noteActivity("countdown", `${minutes}m ${what}`);
  return `Starting a ${countdownLabel(minutes)} countdown${what ? ` for ${what}` : ""} in their Dynamic Island. The app opens Shortcuts for a moment to start it. Confirm in a few words.`;
}
function startCountdown(minutes) {
  location.href = `shortcuts://run-shortcut?name=${encodeURIComponent("Opal Countdown")}&input=text&text=${minutes}`;
}

// ---------- Settings: the mainframe, Hey Siri and links ----------
function renderLinks() {
  if (!$("links-card")) return;
  $("mainframe-on").checked = store.get("mainframe", false);
  $("brief-at").value = store.get("briefAt", "07:30");
  $("wrap-at").value = store.get("wrapAt", "21:00");
  $("mainframe-note").textContent = !pushOn() ? "Turn notifications on above first." : !groqServer() ? "This needs your Groq key in Settings › Server brain."
    : mainframeOn() ? "Running. Your briefing and wrap-up come as notifications." : "";
  $("siri-url").textContent = pushOn() ? `${pushUrl()}/ask?token=${store.get("pushToken", "")}` : "Turn notifications on first, and the address appears here.";
  $("spotify-id").value = store.get("spotifyId", "");
  $("spotify-redirect").textContent = appHome();
  $("spotify-state").textContent = spotifyOn() ? "Linked" : "";
  $("spotify-link").textContent = spotifyOn() ? "Link again" : "Link Spotify";
  $("ha-url").value = store.get("haUrl", "");
  $("ha-token").value = store.get("haToken", "");
  $("ha-origin").textContent = location.origin;
  $("google-state").textContent = googleOn() ? "Linked" : "";
  $("google-link").textContent = googleOn() ? "Link again" : "Link Google";
  $("google-redirect").textContent = pushOn() ? `${pushUrl()}/google/callback` : "your worker's address followed by /google/callback";
  $("live-voice").checked = store.get("liveVoice", false);
  $("barge-in").checked = store.get("bargeIn", true);
  $("learn-on").checked = store.get("learn", true);
  const why = store.get("groqVoiceFailed", 0) > Date.now() - 3600000 && store.get("groqVoiceWhy", "");
  $("groq-voice-note").textContent = why ? `The Groq voice isn't working: ${why}. If it mentions terms, accept them for the voice model in the Groq console.` : "";
  renderRoutines();
}

// ---------- Helpers ----------
function longPress(el, fn) {
  let t, x0 = 0, y0 = 0;
  el.addEventListener("touchstart", (e) => {
    x0 = e.touches[0].clientX; y0 = e.touches[0].clientY;
    t = setTimeout(() => fn(x0, y0), 500);
  }, { passive: true });
  el.addEventListener("touchmove", (e) => {
    if (Math.hypot(e.touches[0].clientX - x0, e.touches[0].clientY - y0) > 10) clearTimeout(t);
  }, { passive: true });
  ["touchend", "touchcancel"].forEach((ev) => el.addEventListener(ev, () => clearTimeout(t)));
  el.addEventListener("contextmenu", (e) => { e.preventDefault(); fn(e.clientX, e.clientY); });
}

function autosize() {
  const t = $("input");
  t.style.height = "auto";
  t.style.height = Math.min(t.scrollHeight, 140) + "px";
}

// ---------- Wiring ----------
$("custom-4b").hidden = CUSTOM_MODELS.length === 0;
document.querySelectorAll("#setup-choices [data-model]").forEach((b) => b.onclick = () => loadModel(b.dataset.model));
$("use-server").onchange = () => store.set("useServer", $("use-server").checked);
$("server-url").onchange = () => store.set("serverUrl", $("server-url").value);
$("server-key").onchange = () => store.set("serverKey", $("server-key").value);
$("long-key").onchange = () => { store.set("longKey", $("long-key").value.trim()); longModels = null; };
$("hf-key").onchange = () => store.set("hfKey", $("hf-key").value.trim());
$("nvidia-key").onchange = () => { store.set("nvidiaKey", $("nvidia-key").value.trim()); store.set("nvidiaSkip", {}); };
$("router-key").onchange = () => { store.set("routerKey", $("router-key").value.trim()); store.set("routerSpent", 0); routerModels = null; everydayRouter(); };
$("server-model").onchange = () => store.set("serverModel", $("server-model").value);
$("list-models").onclick = async () => {
  const ul = $("models");
  ul.replaceChildren();
  const url = $("server-url").value.trim().replace(/\/+$/, "");
  const key = $("server-key").value.trim();
  try {
    const res = await fetch(`${url}/v1/models`, { headers: key ? { Authorization: `Bearer ${key}` } : {} });
    if (!res.ok) throw new Error(`Server replied ${res.status}`);
    const ids = (await res.json()).data.map((m) => m.id).sort();
    for (const id of ids) {
      const li = document.createElement("li");
      li.textContent = id;
      if (id === $("server-model").value) li.className = "current";
      li.onclick = () => {
        $("server-model").value = id;
        store.set("serverModel", id);
        ul.replaceChildren();
      };
      ul.append(li);
    }
  } catch (err) {
    const li = document.createElement("li");
    li.textContent = `Couldn't list models: ${err.message}`;
    ul.append(li);
  }
};
// Straight to the brain choices. Reloading went back through the lock, and then a server brain skipped the choices.
// The current brain stays chosen until another is picked, so leaving the choices changes nothing.
$("switch-brain").onclick = () => {
  $("setup-choices").hidden = false;
  $("setup-progress").hidden = true;
  $("setup-cancel").hidden = !store.get("readyModel", null);
  setupMessage("Pick Opal's on-phone brain", "One-time download. Use Wi-Fi and keep this screen open.");
};
$("setup-cancel").onclick = () => { $("setup-cancel").hidden = true; home(); };
$("sheet-diag-copy").onclick = (e) => { navigator.clipboard?.writeText($("sheet-diag-text").textContent); e.target.textContent = "Copied"; };
$("sheet-diag").ontoggle = renderDiag;
$("diag-copy").onclick = () => navigator.clipboard?.writeText($("diag-text").textContent);
$("new-btn").onclick = () => { if (Date.now() - ($("new-btn").pressedAt ?? 0) > 1200) newChat(); };
longPress($("new-btn"), (x, y) => { $("new-btn").pressedAt = Date.now(); quickActions(x, y); });
$("menu-btn").onclick = openSheet;
$("unlock").onclick = async () => {
  $("lock-note").textContent = "";
  if (!(await unlock())) return ($("lock-note").textContent = unlockError);
  openUp();
};
// The owner's backup code opens the lock too, so Face ID trouble never shuts them out.
$("lock-code").onclick = async () => {
  const code = prompt("Backup code");
  if (!code) return;
  if (await window.backupCodeOk?.(code)) openUp();
  else $("lock-note").textContent = "That code isn't right.";
};
function openUp() {
  $("lock-note").textContent = "";
  lockNeeded = false;
  $("lock").hidden = true;
  const intro = introAfterUnlock && document.body.dataset.screen === "home" ? startUp() : Promise.resolve();
  introAfterUnlock = false;
  if (briefDue()) intro.then(() => { if (briefDue()) runBrief(); });
}
$("lock-app").onchange = (e) => setLock(e.target.checked);
$("copy-owner").onclick = (e) => { navigator.clipboard?.writeText(store.get("lockId", "")); e.target.textContent = "Copied. Send it to Claude"; };
$("brief-close").onclick = () => (briefFrom === "home" ? openHome() : openList());
$("brief-refresh").onclick = runBrief;
$("brief-ask").onsubmit = (e) => { e.preventDefault(); askBrief($("brief-input").value); };
$("brief-on").onchange = (e) => store.set("brief", e.target.checked);
$("brief-place").onchange = (e) => store.set("briefPlace", e.target.value.trim());
$("brief-topics").onchange = (e) => store.set("briefTopics", e.target.value.trim());
$("copy-shortcut").onclick = (e) => { navigator.clipboard?.writeText(shortcutRequest()); e.target.textContent = "Copied"; };
$("copy-key").onclick = (e) => { navigator.clipboard?.writeText(store.get("serverKey", "")); e.target.textContent = "Copied"; };
setInterval(processQueue, 5 * 60000);
$("close-sheet").onclick = () => (sheetFrom === "home" ? openHome() : openList());
$("back-btn").onclick = () => { quiet(); if (current?.main) { store.set("lastChat", null); openHome(); } else leaveChat(); };
$("delete-chat").onclick = () => {
  if (current.messages.length === 0) return leaveChat();
  if (busy) { controller?.abort(); engine?.interruptGenerate(); }
  if (deleteChat(current)) openList();
};
$("first-chat").onclick = newChat;
// Anywhere on a chat, except code blocks that scroll sideways.
edgeSwipe($("chat"), false, 1, () => $("back-btn").click(), (e) => e.target.closest?.("pre, .chips"));
edgeSwipe($("sheet"), false, -1, () => $("close-sheet").click());
edgeSwipe($("project"), true, 1, () => $("project-back").click());
edgeSwipe($("canvas"), true, 1, () => $("canvas-back").click());
edgeSwipe($("brief"), true, 1, () => $("brief-close").click());
// On the chats list, swipe right for settings and left for a new chat.
// A left swipe that starts on a chat shows its Delete button instead, unless it starts at the screen's right edge.
const RIGHT_EDGE = 28;
const onRow = (e) => e.target.closest?.("#chats .row") && e.touches[0].clientX < innerWidth - RIGHT_EDGE;
const onChips = (e) => e.target.closest?.(".chips, #banners.stack");
edgeSwipe($("list"), false, 1, openSheet, (e) => openRow !== null || onChips(e));
edgeSwipe($("list"), false, -1, newChat, (e) => openRow !== null || onRow(e) || onChips(e));
document.querySelectorAll(".starters button").forEach((b) => b.onclick = () => send(b.textContent));
$("search").oninput = renderList;
$("input").oninput = autosize;
$("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !("ontouchstart" in window)) { e.preventDefault(); send($("input").value); }
});
$("composer").onsubmit = (e) => {
  e.preventDefault();
  if (busy) { controller?.abort(); engine?.interruptGenerate(); } else send($("input").value);
};
$("memory-form").onsubmit = (e) => { e.preventDefault(); addMemory($("memory-input").value, "user"); $("memory-input").value = ""; };
$("custom").onchange = () => store.set("custom", $("custom").value);
$("speak").onchange = () => store.set("speak", $("speak").checked);
$("sounds").onchange = () => store.set("sounds", $("sounds").checked);
$("haptics").onchange = () => store.set("haptics", $("haptics").checked);
$("light-mode").onchange = () => { store.set("lightMode", $("light-mode").checked); applyTheme(); };
$("radial").onclick = closeRadial;

// Jump to the latest message, with a turning ring while Opal is still writing.
$("messages").addEventListener("scroll", () => {
  const box = $("messages");
  stick = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
  $("jump").hidden = stick;
  $("jump").classList.toggle("busy", busy);
}, { passive: true });
$("jump").onclick = () => {
  stick = true;
  $("messages").scrollTo({ top: $("messages").scrollHeight, behavior: reduceMotion ? "auto" : "smooth" });
};

// Pull down on the chats list to talk to Opal.
{
  const list = $("chats"), pull = $("pull");
  let y0 = null, dy = 0;
  list.addEventListener("touchstart", (e) => { y0 = list.scrollTop <= 0 && !openRow ? e.touches[0].clientY : null; dy = 0; }, { passive: true });
  list.addEventListener("touchmove", (e) => {
    if (y0 === null) return;
    dy = e.touches[0].clientY - y0;
    const p = Math.max(0, Math.min(1, dy / 110));
    pull.style.setProperty("--p", p);
    pull.classList.toggle("ready", p >= 1);
    pull.querySelector("span").textContent = p >= 1 ? "Release to talk" : "Pull to talk";
  }, { passive: true });
  list.addEventListener("touchend", () => {
    if (y0 === null) return;
    y0 = null;
    pull.style.setProperty("--p", 0);
    pull.classList.remove("ready");
    if (dy > 110 && Recognition) { haptic(); openVoice(); }
  });
}

// The background aurora is brightest in the day and dims late at night.
function setAurora() {
  applyTheme();
  const h = new Date().getHours();
  document.documentElement.style.setProperty("--aurora", h >= 23 || h < 6 ? 0.12 : h >= 19 ? 0.2 : 0.28);
}
setAurora();
showFeeling();
setTimeout(() => catchUpDecisions(), 8000);
$("learn-chats").checked = store.get("learnChats", false);
$("learn-chats").onchange = (e) => { store.set("learnChats", e.target.checked); if (e.target.checked) weeklyLearning(); };
$("opal-cloud").checked = store.get("opalCloud", false);
$("opal-cloud").onchange = (e) => {
  store.set("opalCloud", e.target.checked);
  serverModels = null;
  if (e.target.checked && !store.get("hfKey", "").trim()) alert("Add your Hugging Face key above first, then Opal Cloud can answer.");
  log(`Opal Cloud ${e.target.checked ? "on" : "off"}`);
};
$("why-memory").checked = store.get("whyMemory", true);
$("why-memory").onchange = (e) => store.set("whyMemory", e.target.checked);
setInterval(setAurora, 15 * 60000);
$("reminders-shortcut").onchange = () => store.set("remindersShortcut", $("reminders-shortcut").checked);
$("test-reminder").onclick = () => alertOnPhone("Test from Opal", Date.now() + 2 * 60000);
$("auto-memory").onchange = () => store.set("autoMemory", $("auto-memory").checked);
$("protocol-form").onsubmit = (e) => {
  e.preventDefault();
  const name = $("protocol-name").value.replace(/\s*protocol\s*$/i, "").trim();
  const steps = $("protocol-steps").value.trim();
  if (!name || !steps) return;
  protocols = [...protocols.filter((p) => protocolKey(p.name) !== protocolKey(name)), { name, steps }];
  store.set("protocols", protocols);
  $("protocol-name").value = $("protocol-steps").value = "";
  renderProtocols();
};

// Voice settings: every voice for the user's language, best quality first. iOS loads its voices late, so fill the list again when they arrive.
function fillVoices() {
  const lang = (navigator.language || "en-GB").slice(0, 2).toLowerCase();
  const quality = (v) => (/premium/i.test(v.name) ? 2 : /enhanced/i.test(v.name) ? 1 : 0);
  const voices = (window.speechSynthesis?.getVoices() ?? []).filter((v) => v.lang.toLowerCase().startsWith(lang))
    .sort((a, b) => quality(b) - quality(a) || a.name.localeCompare(b.name));
  const picked = store.get("voiceName", "");
  const neural = document.createElement("optgroup");
  neural.label = "Neural voices (most human)";
  neural.append(...KOKORO_VOICES.map(([id, name]) => new Option(name, `kokoro:${id}`, false, `kokoro:${id}` === picked)));
  const system = document.createElement("optgroup");
  system.label = "iPhone voices";
  system.append(...voices.map((v) => new Option(`${v.name} · ${v.lang}`, v.name, false, v.name === picked)));
  const cloud = document.createElement("optgroup");
  cloud.label = "Groq voices (natural, fast, need your Groq key)";
  cloud.append(...GROQ_VOICES.map(([id, name]) => new Option(name, `groq:${id}`, false, `groq:${id}` === picked)));
  $("voice-pick").replaceChildren(new Option("Automatic (best iPhone voice)", ""), ...(groqServer() ? [cloud] : []), ...(store.get("neuralOn", false) ? [neural] : []), system);
}
fillVoices();
if (window.speechSynthesis) speechSynthesis.onvoiceschanged = fillVoices;
$("voice-pick").onfocus = fillVoices;
$("neural-on").checked = store.get("neuralOn", false);
$("neural-on").onchange = (e) => { store.set("neuralOn", e.target.checked); store.set("neuralFailed", 0); fillVoices(); };
$("voice-pick").onchange = () => {
  store.set("voiceName", $("voice-pick").value);
  if ($("voice-pick").value.startsWith("kokoro:")) $("voice-try").click();
};
$("voice-speed").value = store.get("voiceSpeed", 1);
$("voice-pitch").value = store.get("voicePitch", 1);
$("voice-speed").onchange = () => store.set("voiceSpeed", Number($("voice-speed").value));
$("voice-pitch").onchange = () => store.set("voicePitch", Number($("voice-pitch").value));
$("voice-try").onclick = () => {
  const button = $("voice-try");
  if (store.get("voiceName", "").startsWith("kokoro:") && store.get("neuralOn", false) && !kokoro) {
    button.textContent = "Loading voice…";
    // Loading from storage can be slow on a phone; if it takes too long, say so rather than doing nothing.
    setTimeout(() => { if (!kokoro && button.textContent === "Loading voice…") button.textContent = "Still loading. Check Code details if this stays"; }, 25000);
  }
  say("Good evening. All systems are running, and I'm at your service.", () => (button.textContent = "Hear it"),
    (f) => {
      button.textContent = f < 0 ? "Couldn't load the voice. Tap to retry" : f < 1 ? `Downloading voice ${Math.round(f * 100)}%` : "Hear it";
      if (f === 1 && store.get("voiceName", "").startsWith("kokoro:")) setTimeout(() => say("Good evening. All systems are running, and I'm at your service.", () => {}), 100);
    });
};
$("backup-now").onclick = backup;
$("sync-btn").onclick = syncLife;
$("deep-memory").onchange = (e) => { store.set("deepMemory", e.target.checked); if (e.target.checked) indexMemories(); };
$("backup-keys").checked = store.get("backupKeys", false);
$("backup-keys").onchange = (e) => store.set("backupKeys", e.target.checked);
$("restore-btn").onclick = () => $("restore-input").click();
$("safe-pass").value = store.get("safePass", "") ? "••••••••" : "";
$("safe-pass").onchange = (e) => {
  const pass = e.target.value;
  if (pass === "••••••••") return;
  if (pass && pass.length < 10) { alert("Use at least 10 characters: a short phrase you'll remember is best."); e.target.value = ""; return; }
  if (pass && prompt("Type the passphrase again to be sure:") !== pass) { alert("Those didn't match, so nothing was changed."); e.target.value = store.get("safePass", "") ? "••••••••" : ""; return; }
  store.set("safePass", pass);
  store.set("safeAt", 0);
  e.target.value = pass ? "••••••••" : "";
  renderSafeNote();
};
$("safe-now").onclick = async () => {
  $("safe-now").disabled = true;
  try { await saveSafeCopy(); } catch (err) { alert(`Couldn't save the safe copy: ${err.message}`); }
  $("safe-now").disabled = false;
};
$("safe-restore").onclick = restoreSafeCopy;
renderSafeNote();
$("restore-input").onchange = (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) restore(f); };
$("debrief-on").onchange = (e) => store.set("debrief", e.target.checked);
$("recap-on").onchange = (e) => store.set("recap", e.target.checked);
// Mainframe, Hey Siri, links, routines and live voice.
$("mainframe-on").onchange = (e) => { store.set("mainframe", e.target.checked); renderLinks(); syncSoon(); };
$("brief-at").onchange = (e) => { store.set("briefAt", e.target.value || "07:30"); syncSoon(); };
$("wrap-at").onchange = (e) => { store.set("wrapAt", e.target.value || "21:00"); syncSoon(); };
$("copy-leave").onclick = (e) => { const link = leaveLink(); if (link) { navigator.clipboard?.writeText(link); e.target.textContent = "Copied"; } };
$("share-leave").onclick = () => { const link = leaveLink(); if (link) navigator.share?.({ title: `Leave ${userName() || "me"} a message`, url: link }).catch(() => {}); };
$("new-leave").onclick = (e) => {
  if (!pushOn() || !confirm("Make a new link? The old one will stop working.")) return;
  store.set("rotateLeave", true);
  e.target.textContent = "Changing…";
  syncSoon();
};
$("copy-siri").onclick = (e) => { navigator.clipboard?.writeText($("siri-url").textContent); e.target.textContent = "Copied"; };
$("spotify-link").onclick = linkSpotify;
$("ha-url").onchange = (e) => { store.set("haUrl", e.target.value.trim()); haAt = 0; };
$("ha-token").onchange = (e) => { store.set("haToken", e.target.value.trim()); haAt = 0; };
$("ha-test").onclick = async () => {
  store.set("haUrl", $("ha-url").value.trim());
  store.set("haToken", $("ha-token").value.trim());
  $("links-note").textContent = "Checking Home Assistant…";
  try {
    await haRefresh(true);
    const controls = haStates.filter((e) => HA_CONTROLS.includes(e.entity_id.split(".")[0])).length;
    $("links-note").textContent = `Home Assistant is linked: Opal can see ${controls} things she can control.`;
  } catch (err) {
    $("links-note").textContent = `Couldn't reach Home Assistant (${err.message}). Check the address, the token, and the cors_allowed_origins step.`;
  }
};
$("google-link").onclick = () => {
  if (!pushOn()) return ($("links-note").textContent = "Turn notifications on first: your worker keeps Google's keys.");
  location.href = `${pushUrl()}/google/start?token=${store.get("pushToken", "")}&return=${encodeURIComponent(appHome())}`;
};
$("live-voice").onchange = (e) => {
  store.set("liveVoice", e.target.checked);
  if (e.target.checked && !groqServer()) $("groq-voice-note").textContent = "Live conversation needs a Groq server brain with your key, in Settings › Server brain.";
};
$("barge-in").onchange = (e) => store.set("bargeIn", e.target.checked);
$("learn-on").onchange = (e) => store.set("learn", e.target.checked);
$("countdown-on").checked = store.get("countdownSetUp", false);
$("countdown-on").onchange = (e) => store.set("countdownSetUp", e.target.checked);
$("countdown-test").onclick = () => startCountdown(1);
$("routines-now").onclick = async (e) => {
  e.target.textContent = "Looking…";
  await learnRoutines(true);
  e.target.textContent = routines.length ? "Look again" : activity.length < 30 ? "Not enough to go on yet" : "Look for patterns now";
};
renderLinks();
$("recap-now").onclick = () => { if (busy) return; startRecap(); };
$("deep").onchange = () => store.set("deepThinking", $("deep").checked);
$("agent").onchange = () => store.set("agent", $("agent").checked);
$("tools").onchange = () => store.set("tools", $("tools").checked);
$("project-back").onclick = closeProject;
$("project-delete").onclick = deleteProject;
$("project-add-file").onclick = () => $("project-file-input").click();
$("project-file-input").onchange = () => addProjectFiles([...$("project-file-input").files]).finally(() => ($("project-file-input").value = ""));
$("canvas-back").onclick = closeCanvas;
$("canvas-mode").onclick = () => showPreview(!$("canvas").classList.contains("previewing"));
$("canvas-text").oninput = () => canvas && setBlock(canvas.msg, canvas.k, $("canvas-text").value);
$("canvas-undo").onclick = () => {
  if (!canvas?.history.length) return;
  $("canvas-text").value = canvas.history.pop();
  setBlock(canvas.msg, canvas.k, $("canvas-text").value);
  $("canvas-undo").disabled = canvas.history.length === 0;
};
$("canvas-copy").onclick = () => navigator.clipboard?.writeText($("canvas-text").value);
$("canvas-share").onclick = () => navigator.share?.({ title: $("canvas-title").textContent, text: $("canvas-text").value }).catch(() => {});
if (!navigator.share) $("canvas-share").style.visibility = "hidden";
$("canvas-ask").onsubmit = (e) => { e.preventDefault(); editCanvas($("canvas-input").value); };
$("attach-btn").onclick = () => $("photo-input").click();
$("photo-input").onchange = () => pickAttachments([...$("photo-input").files]);
$("mic-btn").hidden = !Recognition;
$("mic-btn").onclick = openVoice;
$("camera-btn").onclick = openCamera;
$("cam-close").onclick = closeCamera;
$("cam-ask").onsubmit = (e) => { e.preventDefault(); askCamera($("cam-input").value); };
$("cam-mic").hidden = !Recognition;
$("cam-mic").onclick = cameraListen;
$("voice-end").onclick = closeVoice;
// Tapping the ring always starts a fresh turn: it interrupts Opal, or wakes her from standby.
$("voice-ring").onclick = () => {
  if (live) return liveInterrupt();
  if (busy) return;
  quietTurns = 0;
  standbySince = 0;
  voiceBlocked = "";
  clearTimeout(hush);
  const old = recognizer;
  recognizer = null;
  try { old?.abort(); } catch {}
  listen();
};
// Typing works even when the phone won't share the microphone, and the keyboard's own dictation works too.
$("voice-type").onsubmit = (e) => {
  e.preventDefault();
  const text = $("voice-input").value.trim();
  if (!text || busy) return;
  $("voice-input").value = "";
  $("voice-input").blur();
  clearTimeout(hush);
  const old = recognizer;
  recognizer = null;
  try { old?.abort(); } catch {}
  $("voice-heard").textContent = text;
  if (live) { quiet(); live.speaker = null; return liveRespond(text); }
  respond(text);
};

// Jarvis.
$("always-listen").checked = store.get("alwaysListen", false);
$("always-listen").onchange = (e) => { store.set("alwaysListen", e.target.checked); if (!e.target.checked) stopAmbient(); else { ambientOff = false; ambient(); } };
$("speak-up-on").checked = store.get("speakUp", true);
$("speak-up-on").onchange = (e) => store.set("speakUp", e.target.checked);
$("speak-up-aloud").checked = store.get("speakUpAloud", true);
$("speak-up-aloud").onchange = (e) => store.set("speakUpAloud", e.target.checked);
$("liberty-on").checked = store.get("liberty", true);
$("liberty-on").onchange = (e) => store.set("liberty", e.target.checked);
$("scene-form").onsubmit = (e) => {
  e.preventDefault();
  const name = $("scene-name").value.trim();
  if (!name || scenes.some((s) => s.toLowerCase() === name.toLowerCase())) return;
  scenes = [...scenes, name];
  store.set("scenes", scenes);
  $("scene-name").value = "";
  renderScenes();
};
renderScenes();
// Tap a cut-off note to read all of it; tap again (or swipe it up) to put it away.
$("speak-up").onclick = () => {
  const box = $("speak-up"), p = box.querySelector("p");
  if (box.action) { box.hidden = true; return box.action(); }
  if (!box.classList.contains("open") && p.scrollHeight > p.clientHeight + 2) {
    box.classList.add("open");
    clearTimeout(box.timer);
    box.timer = setTimeout(() => (box.hidden = true), 8000);
  } else box.hidden = true;
};
$("speak-up").addEventListener("touchstart", (e) => ($("speak-up").y0 = e.touches[0].clientY), { passive: true });
$("speak-up").addEventListener("touchmove", (e) => { if ($("speak-up").y0 - e.touches[0].clientY > 15) $("speak-up").hidden = true; }, { passive: true });

// Look and feel.
// A keyboard press on the orb still talks; fingers get the gestures below.
$("greet-orb").onclick = (e) => { if (e.detail === 0) openVoice(); };
orbGestures($("greet-orb"), $("greet-orb").querySelector(".ring"));
orbGestures($("home-orb"), $("home-orb"), () => openVoice());
$("home-ask").onsubmit = (e) => {
  e.preventDefault();
  const text = $("home-input").value.trim();
  $("home-input").value = "";
  $("home-input").blur();
  openMain();
  if (text) send(text);
};
$("home-mic").onclick = () => openVoice();
$("desk-orb").onclick = (e) => { e.stopPropagation(); openVoice(); };
$("desk").onclick = () => { deskLock?.release?.().catch(() => {}); deskLock = null; openHome(); };
// Ticking a box in one of Opal's to-do lists ticks it in the saved answer too.
$("messages").addEventListener("change", (e) => {
  const box = e.target.closest("input[data-tick]");
  const msg = box?.closest(".msg")?.msgRef;
  if (!msg) return;
  let n = -1;
  msg.content = msg.content.replace(/^([ \t]*[-*] \[)([ xX])(\] +)/gm, (m, a, mark, b) => (++n === +box.dataset.tick ? a + (box.checked ? "x" : " ") + b : m));
  store.set("chats", chats);
});
$("home-chats").onclick = openList;
$("home-btn").onclick = openHome;
$("home-settings").onclick = openSheet;
$("home-life").onclick = () => openLife("overview");
$("sat-next").onclick = () => { const next = nextUp()[0]; next ? openPrep(next) : openMain(); };
$("sat-weather").onclick = () => { openMain(); send("What's the weather today?"); };
$("sat-habits").onclick = () => openLife("habits");
$("sat-money").onclick = () => openLife("money");
// Swipe up anywhere on home for the chats.
$("home").addEventListener("touchstart", (e) => ($("home").y0 = e.touches[0].clientY), { passive: true });
$("home").addEventListener("touchend", (e) => { if ($("home").y0 - e.changedTouches[0].clientY > 70 && !e.target.closest("form")) openList(); }, { passive: true });
orbGestures(document.querySelector("#empty .ring"), document.querySelector("#empty .ring"));
$("mp-open").onclick = () => openLife("listen");
$("mp-stop").onclick = stopListen;
$("mp-skip").onclick = () => { if (!listening) return; listening.item.done = true; saveListen(); quiet(); playListen(); };

// Life, the translator and notifications.
$("life-btn").onclick = () => openLife("overview");
$("life-back").onclick = () => (lifeFrom === "home" ? openHome() : openList());
edgeSwipe($("life"), true, 1, () => $("life-back").click());
document.querySelectorAll("#life-tabs button").forEach((b) => (b.onclick = () => openLife(b.dataset.tab)));
$("life-translate").onclick = () => openTranslator();
$("receipt-input").onchange = (e) => { const f = e.target.files[0]; e.target.value = ""; snapReceipt(f); };
$("tr-back").onclick = () => {
  try { recognizer?.abort(); } catch {}
  recognizer = null;
  quiet();
  if (trFrom === "chat" && current) show("chat"); else if (trFrom === "list") openList(); else if (trFrom === "home") openHome(); else openLife();
};
edgeSwipe($("translate"), true, 1, () => $("tr-back").click());
// ---------- Vault: IMPERIAL's own code, for you to read ----------
// The files are fetched only to show on this screen. Nothing here is ever added to Opal's instructions,
// so she can't see it, and there's no way to change the code from here.
const VAULT_FILES = [
  ["app.js", "The app: screens, chats, brains and everything Opal does"],
  ["persona.js", "Who Opal is: her personality and rules"],
  ["tools.js", "Her tools: search, weather, calculator and more"],
  ["files.js", "Reading the files and photos you give her"],
  ["index.html", "The layout of every screen"],
  ["style.css", "Colours, fonts and animations"],
  ["sw.js", "Keeps IMPERIAL working offline"],
  ["server/push-worker.js", "The mainframe: finishes answers and sends reminders"],
];
let vaultText = "";
let vaultHits = [];
let vaultAt = 0;

async function openVault() {
  if (!lockOn()) return alert("Turn on Lock with Face ID in Privacy first, so the vault can ask for it.");
  if (!(await unlock())) return;
  vaultList();
  show("vault");
}

function vaultList() {
  $("vault-title").textContent = "Vault";
  $("vault-view").hidden = true;
  const box = $("vault-files");
  box.hidden = false;
  box.replaceChildren();
  for (const [name, about] of VAULT_FILES) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "vault-file";
    b.innerHTML = `<svg><use href="#i-file"/></svg><span><strong></strong><small></small></span>`;
    b.querySelector("strong").textContent = name;
    b.querySelector("small").textContent = about;
    b.onclick = () => vaultOpenFile(name);
    box.append(b);
  }
}

async function vaultOpenFile(name) {
  $("vault-title").textContent = name;
  $("vault-files").hidden = true;
  $("vault-view").hidden = false;
  $("vault-find").value = "";
  $("vault-count").textContent = "";
  $("vault-code").textContent = "Opening…";
  try {
    const res = await fetch(`./${name}`, { cache: "no-store" });
    if (!res.ok) throw new Error(`it replied ${res.status}`);
    vaultText = await res.text();
    $("vault-count").textContent = `${vaultText.split("\n").length.toLocaleString()} lines`;
    $("vault-code").textContent = vaultText;
  } catch (err) {
    vaultText = "";
    $("vault-code").textContent = `Couldn't open ${name}: ${err.message}. It needs a connection the first time.`;
  }
  $("vault-code").scrollTop = 0;
}

// Highlights every match, and Enter jumps to the next one.
function vaultFind() {
  const q = $("vault-find").value.trim();
  const code = $("vault-code");
  if (!q) {
    code.textContent = vaultText;
    $("vault-count").textContent = `${vaultText.split("\n").length.toLocaleString()} lines`;
    vaultHits = [];
    return;
  }
  const esc = (t) => t.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const parts = vaultText.split(new RegExp(q.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi"));
  const found = vaultText.match(new RegExp(q.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi")) ?? [];
  code.innerHTML = parts.map((p, i) => esc(p) + (i < found.length ? `<mark>${esc(found[i])}</mark>` : "")).join("");
  vaultHits = [...code.querySelectorAll("mark")];
  vaultAt = 0;
  $("vault-count").textContent = vaultHits.length ? `1 of ${vaultHits.length}` : "No matches";
  vaultJump();
}
function vaultJump() {
  if (!vaultHits.length) return;
  vaultHits.forEach((m, i) => m.classList.toggle("here", i === vaultAt));
  vaultHits[vaultAt].scrollIntoView({ block: "center", inline: "nearest" });
  $("vault-count").textContent = `${vaultAt + 1} of ${vaultHits.length}`;
}

$("vault-open").onclick = () => openVault();
let vaultTimer = 0;
$("vault-find").oninput = () => { clearTimeout(vaultTimer); vaultTimer = setTimeout(vaultFind, 250); };
$("vault-find").onkeydown = (e) => {
  if (e.key !== "Enter" || !vaultHits.length) return;
  e.preventDefault();
  vaultAt = (vaultAt + 1) % vaultHits.length;
  vaultJump();
};
$("vault-back").onclick = () => {
  if (!$("vault-view").hidden) return vaultList();
  vaultText = "";
  show("sheet");
};
edgeSwipe($("vault"), true, 1, () => $("vault-back").click());

$("tr-lang").append(...LANGS.map(([name]) => new Option(name, name)));
$("tr-lang").onchange = (e) => openTranslator(e.target.value);
$("tr-me").onclick = () => trListen("me");
$("tr-them").onclick = () => trListen("them");
$("tr-type").onsubmit = (e) => {
  e.preventDefault();
  const text = $("tr-input").value.trim();
  if (!text || trBusy) return;
  $("tr-input").value = "";
  translateTurn("me", text);
};
$("tr-large").onclick = () => ($("tr-large").hidden = true);
$("use-location").checked = store.get("useLocation", false);
$("use-location").onchange = async (e) => {
  store.set("useLocation", e.target.checked);
  if (e.target.checked && !(await locate())) $("location-note").textContent = "Couldn't get your location. Allow it for IMPERIAL in Settings › Privacy & Security › Location Services › Safari Websites.";
  else $("location-note").textContent = here?.name ? `You're near ${here.name}.` : "";
};
$("push-on").onclick = enablePush;
$("push-test").onclick = testPush;
$("copy-worker").onclick = async (e) => {
  try { await navigator.clipboard.writeText(await (await fetch("server/push-worker.js")).text()); e.target.textContent = "Copied"; }
  catch (err) { e.target.textContent = `Couldn't copy: ${err.message}`; }
};
$("copy-arrive").onclick = (e) => { if (pushOn()) { navigator.clipboard?.writeText($("push-arrive-url").textContent); e.target.textContent = "Copied"; } };
$("watch-bg").onchange = (e) => { store.set("watchBackground", e.target.checked); syncSoon(); };
renderPushCard();
navigator.serviceWorker?.addEventListener("message", (e) => { if (e.data?.go) route(new URL(e.data.go, location.href).searchParams); });
setInterval(() => { if (!document.hidden) checkWatches(); }, 30 * 60000);

if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js");
if (navigator.storage?.persist) navigator.storage.persist();
// Qwen3 4B (4-bit) can't run in Safari. Free the 2.3 GB it took, once.
if (!store.get("removed4B", false)) {
  setTimeout(() => loadWebLLM().then(({ deleteModelAllInfoInCache, appConfig }) => deleteModelAllInfoInCache("Qwen3-4B-q4f16_1-MLC", appConfig))
    .then(() => store.set("removed4B", true), () => {}), 30000);
}
startup();
setTimeout(dailySafeCopy, 20000);
setTimeout(weeklyLearning, 40000);
