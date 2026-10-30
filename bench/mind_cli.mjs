// The bench's bridge to the app's own code: reads one JSON request on stdin and prints the prompt parts the app
// would build. "baseline" is how the app worked before mind.js (copied below, so before and after can be compared);
// "smart" is mind.js.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";

const source = readFileSync(new URL("../mind.js", import.meta.url), "utf8");
const mind = await import(`data:text/javascript,${encodeURIComponent(source)}`);
const load = (file) => import(`data:text/javascript,${encodeURIComponent(readFileSync(new URL(file, import.meta.url), "utf8"))}`);

// ---- Before: app.js's excerpts() and chatFilesContext(), and the flat memory list ----
function oldExcerpts(full, room, query) {
  const size = 1500;
  const chunks = [];
  for (let i = 0; i < full.length; i += size) chunks.push({ at: i, text: full.slice(i, i + size) });
  const words = [...new Set(query.toLowerCase().match(/[a-z0-9']{4,}/g) ?? [])];
  const score = (c) => { const t = c.text.toLowerCase(); return words.reduce((n, w) => n + (t.split(w).length - 1), 0); };
  const picked = new Set([0]);
  const ranked = chunks.map((c, i) => ({ i, s: score(c) })).filter((c) => c.s > 0).sort((a, b) => b.s - a.s);
  for (const { i } of ranked) {
    if ((picked.size + 1) * size > room) break;
    picked.add(i);
  }
  return [...picked].sort((a, b) => a - b).map((i) => {
    const c = chunks[i];
    return `[From about ${Math.round((c.at / full.length) * 100)}% of the way through]\n${c.text}`;
  }).join("\n[…]\n").slice(0, room + 400);
}

// With BENCH_MEANING=1 (and npm install in bench/), passages are also ranked by meaning with the same small model the
// app falls back to (MiniLM, as transformers.js runs it in Safari), as the app does once a file is indexed.
async function meaning(full, query) {
  if (!process.env.BENCH_MEANING) return null;
  const { pipeline } = await import("@huggingface/transformers");
  const run = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2", { dtype: "q8" });
  const embed = async (texts) => (await run(texts, { pooling: "mean", normalize: true })).tolist();
  const cache = new URL(`.cache/${createHash("sha1").update(full).digest("hex")}.json`, import.meta.url);
  let vecs;
  if (existsSync(cache)) vecs = JSON.parse(readFileSync(cache, "utf8"));
  else {
    vecs = [];
    for (let i = 0; i < full.length; i += mind.PASSAGE * 16) {
      const batch = [];
      for (let j = i; j < Math.min(full.length, i + mind.PASSAGE * 16); j += mind.PASSAGE) batch.push(full.slice(j, j + mind.PASSAGE));
      vecs.push(...(await embed(batch)).map((v) => v.map((x) => +x.toFixed(5))));
    }
    mkdirSync(new URL(".cache/", import.meta.url), { recursive: true });
    writeFileSync(cache, JSON.stringify(vecs));
  }
  const [q] = await embed([query]);
  return vecs.map((v) => v.reduce((n, x, d) => n + x * q[d], 0));
}

// BENCH_MEANING_WEIGHT tries another weight for meaning without changing the app's.
const weight = () => (process.env.BENCH_MEANING_WEIGHT ? { meaningWeight: Number(process.env.BENCH_MEANING_WEIGHT) } : {});

async function filesContext(arch, name, full, room, query) {
  let text = "\n\nFiles the user has shared in this chat (oldest first). Their text is right here, so answer from it directly; never use a tool to open them:";
  if (full.length <= room) return `${text}\n\nFile "${name}" (complete):\n${full}`;
  const seen = Math.round((room / full.length) * 100) || "under 1";
  text += `\n\nFile "${name}" is long (about ${Math.round(full.length / 5.5).toLocaleString()} words), so you're only shown about ${seen}% of it: ` +
    `its opening and the passages that best match the question. If asked about the whole thing, say honestly that you can only see parts of it.`;
  if (arch === "smart") return `${text} ${mind.READ_AGAIN(name)}\n${mind.pickPassages(full, room, query, await meaning(full, query), weight())}`;
  return `${text}\n${oldExcerpts(full, room, query)}`;
}

function memories(arch, req) {
  const log = req.memory_log ?? (req.memories ?? []).map((m) => [null, m]);
  if (arch !== "smart") {
    const list = log.map(([, m]) => m);
    const shown = req.compact ? list.slice(-8) : list;
    return mind.memoryText({ lines: shown }, { compact: req.compact });
  }
  let store = { facts: [], past: [] };
  log.forEach(([day, m], i) => { store = mind.noteFact(store, m, day ? Date.parse(day) : i).store; });
  const picked = mind.pickMemories(store.facts, req.query, { max: req.compact ? 8 : 30, dated: !req.compact, past: store.past });
  return mind.memoryText(picked, { compact: req.compact });
}

const req = JSON.parse(readFileSync(0, "utf8"));
const out = { route: mind.strategyFor(req.query ?? "", { files: !!req.file }) };
if (req.op === "calc") {
  const { calculate } = await load("../tools.js");
  try { out.text = `${req.query} = ${calculate(req.query)}`; } catch (err) { out.text = `The calculator couldn't work that out: ${err.message}`; }
} else if (req.op === "read") out.text = req.arch === "smart" ? mind.pickPassages(req.text, req.room, req.query, await meaning(req.text, req.query), weight()) : oldExcerpts(req.text, req.room, req.query);
else {
  out.memories = memories(req.arch, req);
  out.files = req.file ? await filesContext(req.arch, req.file[0], req.file[1], req.room, req.query) : "";
  out.compute_note = mind.COMPUTE_NOTE;
}
process.stdout.write(JSON.stringify(out));
