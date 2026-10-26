import { CreateMLCEngine, prebuiltAppConfig, deleteModelAllInfoInCache } from "https://cdn.jsdelivr.net/npm/@mlc-ai/web-llm@0.2.79/+esm";
import { instructions } from "./persona.js";

// Safari gives a web page far less memory than a native app, so Opal starts with Qwen3 1.7B.
// If loading crashes the page, the next launch steps down to 0.6B automatically.
const MODELS = ["Qwen3-1.7B-q4f16_1-MLC", "Qwen3-0.6B-q4f16_1-MLC"];
// A shorter context window keeps memory use down (about 3,000 words of conversation).
const CHAT_OPTS = { context_window_size: 4096 };

const $ = (id) => document.getElementById(id);
const store = {
  get: (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } },
  set: (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} },
};

let engine = null;
let modelName = "";
let chats = store.get("chats", []); // [{id, title, updated, messages: [{role, content}]}]
let memories = store.get("memories", []);
let current = null;
let busy = false;

// ---------- Screens ----------
function show(id) {
  for (const s of document.querySelectorAll(".screen")) s.hidden = s.id !== id;
}

// ---------- Model ----------
async function loadModel() {
  $("setup-retry").hidden = true;
  if (!navigator.gpu) {
    $("setup-title").textContent = "This browser can't run Opal";
    $("setup-detail").textContent = "Opal needs WebGPU. Update your iPhone to the latest iOS and open IMPERIAL in Safari.";
    return;
  }
  const available = new Set(prebuiltAppConfig.model_list.map((m) => m.model_id));
  const models = MODELS.filter((m) => available.has(m));

  // If the last launch died while loading a model, iOS ran out of memory: skip that one.
  const crashed = store.get("loading", null);
  if (crashed) {
    const skip = new Set([...store.get("tooBig", []), crashed]);
    store.set("tooBig", [...skip]);
    store.set("loading", null);
    deleteModelAllInfoInCache(crashed).catch(() => {});
  }
  // The first version tried Qwen3 4B, which is too big for Safari. Free that storage once.
  if (!store.get("cleaned4B", false)) {
    deleteModelAllInfoInCache("Qwen3-4B-q4f16_1-MLC").catch(() => {});
    store.set("cleaned4B", true);
  }
  const tooBig = new Set(store.get("tooBig", []));

  for (const id of models.filter((m) => !tooBig.has(m))) {
    try {
      $("setup-title").textContent = "Waking Opal up";
      store.set("loading", id);
      engine = await CreateMLCEngine(id, {
        initProgressCallback: (r) => {
          $("setup-progress").value = r.progress ?? 0;
          $("setup-detail").textContent = r.text;
        },
      }, CHAT_OPTS);
      store.set("loading", null);
      modelName = id.split("-q4")[0].replace("-", " ");
      openList();
      return;
    } catch (err) {
      console.error(err);
      store.set("loading", null);
      $("setup-detail").textContent = `Couldn't load ${id}: ${err.message}`;
    }
  }
  $("setup-title").textContent = "Opal couldn't start";
  $("setup-retry").hidden = false;
}

// ---------- Chat list ----------
function openList() {
  renderList();
  show("list");
}

function renderList() {
  const q = $("search").value.toLowerCase();
  const list = $("chats");
  list.replaceChildren();
  chats
    .filter((c) => !q || c.title.toLowerCase().includes(q) || c.messages.some((m) => m.content.toLowerCase().includes(q)))
    .sort((a, b) => b.updated - a.updated)
    .forEach((c) => {
      const li = document.createElement("li");
      li.innerHTML = `<span class="title"></span><span class="when"></span>`;
      li.querySelector(".title").textContent = c.title;
      li.querySelector(".when").textContent = new Date(c.updated).toLocaleDateString();
      li.onclick = () => openChat(c);
      longPress(li, () => {
        if (confirm(`Delete "${c.title}"?`)) {
          chats = chats.filter((x) => x !== c);
          store.set("chats", chats);
          renderList();
        }
      });
      list.append(li);
    });
}

function newChat() {
  const chat = { id: crypto.randomUUID(), title: "New chat", updated: Date.now(), messages: [] };
  chats.push(chat);
  openChat(chat);
}

// ---------- Chat ----------
function openChat(chat) {
  current = chat;
  $("chat-title").textContent = chat.title;
  const box = $("messages");
  box.querySelectorAll(".msg").forEach((n) => n.remove());
  chat.messages.forEach((m) => addBubble(m.role, m.content));
  updateEmpty();
  show("chat");
  scrollDown();
}

function updateEmpty() {
  $("empty").hidden = current.messages.length > 0 || busy;
}

function addBubble(role, text) {
  const div = document.createElement("div");
  div.className = `msg ${role === "user" ? "user" : "opal"}`;
  if (role === "user") {
    div.textContent = text;
    longPress(div, () => {
      if (confirm("Remember this?\n\n" + text)) addMemory(text);
    });
  } else {
    div.innerHTML = `<div class="ring tiny"></div><div class="body"></div>`;
    div.querySelector(".body").innerHTML = render(text);
  }
  $("messages").append(div);
  return div;
}

function scrollDown() {
  const box = $("messages");
  box.scrollTop = box.scrollHeight;
}

async function send(text) {
  text = text.trim();
  if (!text || busy) return;
  busy = true;
  $("input").value = "";
  autosize();
  current.messages.push({ role: "user", content: text });
  if (current.messages.length === 1) {
    current.title = text.slice(0, 40);
    $("chat-title").textContent = current.title;
  }
  addBubble("user", text);
  updateEmpty();

  const bubble = addBubble("assistant", "");
  const ring = bubble.querySelector(".ring");
  const body = bubble.querySelector(".body");
  ring.classList.add("pulse");
  setSendMode(true);
  scrollDown();

  const deep = store.get("deepThinking", false);
  const messages = [
    { role: "system", content: instructions(memories, store.get("custom", "")) },
    // Keep the last 20 turns so long chats fit in the model's memory.
    ...current.messages.slice(-20).map((m, i, arr) =>
      i === arr.length - 1 && !deep ? { ...m, content: m.content + " /no_think" } : m),
  ];

  let raw = "";
  try {
    const stream = await engine.chat.completions.create({ messages, stream: true, temperature: 0.7 });
    for await (const chunk of stream) {
      raw += chunk.choices[0]?.delta?.content ?? "";
      body.innerHTML = render(visible(raw));
      scrollDown();
    }
  } catch (err) {
    raw += `\n\n(Something went wrong: ${err.message})`;
  }
  const reply = visible(raw).trim();
  body.innerHTML = render(reply);
  ring.classList.remove("pulse");
  current.messages.push({ role: "assistant", content: reply });
  current.updated = Date.now();
  store.set("chats", chats);
  busy = false;
  setSendMode(false);
  speak(reply);
}

function setSendMode(generating) {
  $("send-btn").textContent = generating ? "■" : "↑";
  $("send-btn").setAttribute("aria-label", generating ? "Stop" : "Send");
}

// Qwen3 reasons inside <think>…</think> before answering. Hide that from the chat.
function visible(raw) {
  const open = raw.indexOf("<think>");
  if (open === -1) return raw;
  const close = raw.indexOf("</think>");
  if (close === -1) return raw.slice(0, open);
  return (raw.slice(0, open) + raw.slice(close + 8)).trim();
}

// Small, safe markdown: code blocks, inline code, bold, italics, links stay as text.
function render(text) {
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  return text.split(/```/).map((part, i) => {
    if (i % 2) return `<pre><code>${esc(part.replace(/^\w*\n/, ""))}</code></pre>`;
    return esc(part)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|\s)\*([^*\n]+)\*/g, "$1<em>$2</em>");
  }).join("");
}

// ---------- Memory & settings ----------
function addMemory(text) {
  text = text.trim();
  if (!text) return;
  memories.push(text);
  store.set("memories", memories);
  renderMemories();
}

function renderMemories() {
  const ul = $("memories");
  ul.replaceChildren();
  memories.forEach((m, i) => {
    const li = document.createElement("li");
    li.innerHTML = `<span></span><button aria-label="Delete">✕</button>`;
    li.querySelector("span").textContent = m;
    li.querySelector("button").onclick = () => {
      memories.splice(i, 1);
      store.set("memories", memories);
      renderMemories();
    };
    ul.append(li);
  });
}

function openSheet() {
  renderMemories();
  $("custom").value = store.get("custom", "");
  $("speak").checked = store.get("speak", false);
  $("deep").checked = store.get("deepThinking", false);
  $("model-info").textContent = `Brain: ${modelName}, running on this iPhone. Nothing leaves your phone.`;
  show("sheet");
}

// ---------- Voice ----------
const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognizer = null;

function startListening() {
  if (!Recognition || recognizer || busy) return;
  recognizer = new Recognition();
  recognizer.interimResults = true;
  recognizer.lang = navigator.language || "en-GB";
  recognizer.onresult = (e) => {
    $("input").value = Array.from(e.results).map((r) => r[0].transcript).join("");
    autosize();
  };
  recognizer.onend = () => {
    $("mic-btn").classList.remove("listening");
    recognizer = null;
    send($("input").value);
  };
  $("mic-btn").classList.add("listening");
  recognizer.start();
}

function stopListening() {
  recognizer?.stop();
}

function speak(text) {
  if (!store.get("speak", false) || !window.speechSynthesis) return;
  speechSynthesis.cancel();
  speechSynthesis.speak(new SpeechSynthesisUtterance(text.replace(/[*`#]/g, "")));
}

// ---------- Helpers ----------
function longPress(el, fn) {
  let t;
  el.addEventListener("touchstart", () => { t = setTimeout(fn, 550); }, { passive: true });
  ["touchend", "touchmove", "touchcancel"].forEach((ev) => el.addEventListener(ev, () => clearTimeout(t)));
  el.addEventListener("contextmenu", (e) => { e.preventDefault(); fn(); });
}

function autosize() {
  const t = $("input");
  t.style.height = "auto";
  t.style.height = Math.min(t.scrollHeight, 140) + "px";
}

// ---------- Wiring ----------
$("setup-retry").onclick = () => { store.set("tooBig", []); loadModel(); };
$("new-btn").onclick = newChat;
$("menu-btn").onclick = openSheet;
$("close-sheet").onclick = openList;
$("back-btn").onclick = () => { speechSynthesis?.cancel(); openList(); };
$("search").oninput = renderList;
$("input").oninput = autosize;
$("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !("ontouchstart" in window)) { e.preventDefault(); send($("input").value); }
});
$("composer").onsubmit = (e) => {
  e.preventDefault();
  if (busy) engine.interruptGenerate(); else send($("input").value);
};
$("memory-form").onsubmit = (e) => { e.preventDefault(); addMemory($("memory-input").value); $("memory-input").value = ""; };
$("custom").onchange = () => store.set("custom", $("custom").value);
$("speak").onchange = () => store.set("speak", $("speak").checked);
$("deep").onchange = () => store.set("deepThinking", $("deep").checked);
if (Recognition) {
  $("mic-btn").addEventListener("touchstart", (e) => { e.preventDefault(); startListening(); });
  $("mic-btn").addEventListener("touchend", stopListening);
  $("mic-btn").addEventListener("mousedown", startListening);
  $("mic-btn").addEventListener("mouseup", stopListening);
} else {
  $("mic-btn").hidden = true;
}

if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js");
if (navigator.storage?.persist) navigator.storage.persist();
loadModel();
