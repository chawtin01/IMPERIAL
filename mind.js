// Opal's thinking around the brain: which strategy a message needs, which memories to bring, and which parts of a long
// file to read. No screens or storage here, so the test bench (bench/mind_cli.mjs) runs exactly this code.

// ---------- Words ----------
const STOP = new Set(("about above after again against also and any are because been before being below between both but can could " +
  "did does doing done down during each few for from further had has have having her here hers him his how into its just like more " +
  "most much not now off once only other our out over own same she should some still such than that the their them then there " +
  "these they this those through too under until very was were what when where which while who whom why will with would you your " +
  "yours really thing things think make made want get got one two").split(" "));

// Lower-case word stems, so "chapters", "chapter's" and "chapter" match.
export function terms(text) {
  return (String(text).toLowerCase().match(/[a-z0-9]+(?:'[a-z]+)?/g) ?? [])
    .map((w) => w.replace(/'s$|'$/, "").replace(/(?<=\w{3})(ies)$/, "y").replace(/(?<=\w{3})(ing|ed|es|s)$/, "").replace(/(?<=\w{3})e$/, "").replace(/([b-df-hj-np-tv-z])\1$/, "$1"))
    .filter((w) => w.length > 2 && !STOP.has(w));
}

// BM25 over a list of texts: rare words that a passage repeats count most, common ones barely at all.
export function bm25(texts, query, { k1 = 1.2, b = 0.75 } = {}) {
  const want = [...new Set(terms(query))];
  const docs = texts.map((t) => terms(t));
  const avg = docs.reduce((n, d) => n + d.length, 0) / Math.max(1, docs.length);
  const df = new Map(want.map((w) => [w, docs.filter((d) => d.includes(w)).length]));
  return docs.map((d) => {
    let score = 0;
    for (const w of want) {
      const tf = d.filter((x) => x === w).length;
      if (!tf) continue;
      const idf = Math.log(1 + (docs.length - df.get(w) + 0.5) / (df.get(w) + 0.5));
      score += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * d.length / Math.max(1, avg)));
    }
    return score;
  });
}

// Joins rankings by place rather than score (reciprocal rank fusion), each list weighted by how far it's trusted.
function fuse(...lists) {
  const out = new Map();
  for (const [scores, weight] of lists) {
    if (!scores || !weight) continue;
    scores.map((s, i) => ({ s, i })).filter((x) => x.s > 0).sort((a, b) => b.s - a.s)
      .forEach(({ i }, rank) => out.set(i, (out.get(i) ?? 0) + weight / (60 + rank)));
  }
  return out;
}
// How much meaning counts against keywords when ranking a file's passages. Measured with bench/retrieval.py on the
// bench's novel with MiniLM: at 0 or 0.25 the evidence was found 15 times in 16 on Groq's room, at 0.5 13, at 1 11.
// It stays in at a quarter so a better meaning model (Opal Recall) can still lift a passage keywords miss.
export const MEANING_WEIGHT = 0.25;

// ---------- Router ----------
// Which strategy a message needs. The brain still decides what to say; this decides how much work goes round it:
// looking things up, planning, working sums out with a tool, and a second look at the answer before it's shown.
const NOD = /^(yeah|yep|yes|yup|no|nah|ok(ay)?|cool|nice|thanks|thank you|cheers|ha(ha)+|lol|fair|true|right|mm+|ah|oh|sure|great|good|night|morning)\b[\s\S]{0,20}$/i;
const ACTION = /^(remind|set|add|put|book|schedule|text|email|call|play|turn|start|cancel|delete|log|note|save)\b/i;
const MULTI_STEP = /\b(compare|comparison|research|find out|look into|plan (a|my|the|out)|itinerary|step[- ]by[- ]step|pros and cons|figure out|investigate|which (one|is better|should)|versus|vs\.?|best \w+ (for|to)|and (then|also)|as well as|break (it|this) down)\b/i;
// Sums with several numbers, percentages, rates, odds or times: things a model gets wrong in its head.
const NUMBERS = /\d[\d,.]*\s*(%|percent|£|\$|€|k\b|km|miles?|kg|g\b|ml|l\b|hours?|hrs?|h\b|mins?|minutes?|m\b|years?|months?|weeks?|days?|a (month|week|year|day))|[£$€]\s*\d/i;
const SUMS = /\b(how (much|many|long)|what('s| is) (\d|the (total|cost|difference|average))|work out|calculate|split|each|per|average|total|interest|compound\w*|percent|what time (do|will|would|does|should)|how many \w+ (is|are|in)|chance|odds|probability|pace|convert|scale|double|halve|latest|earliest|left over|remaining)\b|\d\s*[-+*/x×÷^]\s*\d|\d\s*%\s*of\s*[£$€]?\d/i;
// Factual questions about a file get checked; asking for ideas or writing from it doesn't.
const FILE_QUESTION = /^(who|what|when|where|which|why|how (many|much|long|old|does|did|do)|is|are|was|were|did|does|do|list|name|find|quote)\b|\b(consistent|continuity|contradict\w*|add up|mistakes?|errors?|plot holes?)\b/i;
const CREATIVE = /\b(ideas?|suggest\w*|write|rewrite|draft|continue|titles?|brainstorm|improve|edit|sum (it )?up|summar\w+)\b/i;

export function strategyFor(text, { files = false, deep = false } = {}) {
  const t = String(text).trim();
  const numbers = (t.match(/\d+(?:[.,:]\d+)?/g) ?? []).length;
  const r = { kind: "talk", plan: false, compute: false, verify: false, files: false };
  if (NOD.test(t) && t.split(/\s+/).length <= 5) return { ...r, kind: "nod" };
  if (ACTION.test(t) && !/\?\s*$/.test(t)) return { ...r, kind: "action" };
  r.compute = (numbers >= 2 && SUMS.test(t)) || (numbers >= 1 && NUMBERS.test(t) && SUMS.test(t)) || (/\b(chance|odds|probability)\b/i.test(t) && /\d|\b(dice|die|coins?|cards?|rolls?|draws?|lottery|two|three|four|five|six|ten)\b/i.test(t));
  r.files = files && FILE_QUESTION.test(t) && !CREATIVE.test(t);
  r.plan = deep || MULTI_STEP.test(t) || (t.length > 220 && (t.match(/\?/g) ?? []).length >= 2);
  // Plans and sums get checked; so do factual questions about the user's files, where a wrong detail is easy to miss.
  r.verify = r.plan || r.compute || r.files;
  r.kind = r.compute ? "compute" : r.files ? "files" : r.plan ? "plan" : "talk";
  return r;
}

export const COMPUTE_NOTE = "\n\nThis message needs working out. Use [[python: ...]] (or [[calc: ...]] for a single sum) rather than doing it in your head, then give the result plainly with a line of how you got it.";

// ---------- Memory ----------
// Each fact keeps when it was noted, and facts about the same thing replace each other: "Moved to York" retires
// "Lives in Leeds", so Opal never holds both. Retired facts are kept as the user's past, not deleted.
// A slot is what a fact is about; two facts in the same slot can't both be true now.
const SLOTS = [
  ["home", /\b(lives? in|living in|moved (to|into)|live (in|near)|based in|home is|new (flat|house|place) in|relocated to)\b/i],
  ["work", /\b(works? (as|at|for)|working (as|at|for)|job (is|as|at)|new job|started (a job|work|working)|employed (at|by)|is a[n]? \w+ (at|for)\b|unemployed|retired|quit (his|her|their|my)? ?job|lost (his|her|their|my)? ?job)/i],
  ["partner", /\b(girlfriend|boyfriend|partner|wife|husband|fianc[ée]e?|married to|dating|seeing someone|split up|broke up|single now|divorced|engaged to)\b/i],
  ["study", /\b(studies|studying|student at|at uni(versity)?|doing a (degree|course|masters|phd))\b/i],
  ["diet", /\b(vegetarian|vegan|pescatarian|eats meat|eats fish|plant[- ]based|keto|gluten[- ]free diet)\b/i],
  ["age", /\b(\d{1,2} years old|aged \d{1,2}|turned \d{1,2})\b/i],
  ["car", /\b(drives an?|car is|new car|got an? (new |used )?car|sold (his|her|their|my)? ?car)\b/i],
  ["phone", /\b(uses an?|has an?|new) (iphone|android|pixel|galaxy)\b/i],
  ["name", /\b(name is|goes by|prefers to be called|call (him|her|them|me))\b/i],
  ["birthday", /\bbirthday\b/i],
];
const LIKES = /^(?:(?:really |still |now |no longer |doesn't |does not |don't |hates |loves |likes |enjoys |dislikes |can't stand |isn't into |is into |into |fan of |not a fan of )+)(.+)$/i;
const NEGATIVE = /\b(doesn't|does not|don't|no longer|hates|dislikes|can't stand|isn't into|not a fan|stopped|quit|gave up|split up|broke up|single now|sold|lost)\b/i;

// Only facts about the user themselves have a slot: "Lives in Leeds" does, "Mum lives in Stafford" doesn't.
const OWN_WORDS = new Set("the user he she they i now just recently currently has have is also still finally his her their my started got a an landed began found back again".split(" "));
const aboutUser = (before) => before.toLowerCase().split(/\s+/).filter(Boolean).every((w) => OWN_WORDS.has(w));
function slotOf(fact) {
  const fav = fact.match(/\bfavou?rite ([a-z ]{3,20}?)\s+(is|are|=)\b/i);
  if (fav) return aboutUser(fact.slice(0, fav.index)) ? `favourite ${fav[1].toLowerCase().trim()}` : null;
  for (const [slot, rx] of SLOTS) {
    const m = fact.match(rx);
    if (m) return aboutUser(fact.slice(0, m.index)) ? slot : null;
  }
  return null;
}
// "Likes mushrooms" and "Doesn't like mushrooms anymore" are about the same thing with opposite answers.
function liking(fact) {
  const m = fact.replace(/\b(any ?more|these days|now)\b/gi, "").trim().match(LIKES);
  if (!m) return null;
  const object = terms(m[1].replace(/^(like|liking|eat(ing)?|having)\s+/i, "")).join(" ");
  return object ? { object, negative: NEGATIVE.test(fact) } : null;
}

// Whether a new fact replaces an older one, and why.
export function replaces(fresh, old) {
  if (fresh.trim().toLowerCase() === old.trim().toLowerCase()) return "same";
  const a = slotOf(fresh), b = slotOf(old);
  if (a && a === b) return a;
  const la = liking(fresh), lb = liking(old);
  if (la && lb && la.object === lb.object && la.negative !== lb.negative) return "taste";
  // "Stopped going to the gym" retires "Goes to the gym most mornings".
  if (NEGATIVE.test(fresh) && !NEGATIVE.test(old)) {
    const shared = terms(old).filter((w) => terms(fresh).includes(w));
    if (shared.length >= 2 || (shared.length === 1 && terms(old).length <= 2)) return "stopped";
  }
  return null;
}

// Adds a fact to the store ({facts: [{text, at, source}], past: [{text, at, until, by}]}), retiring what it replaces.
// Returns the store and the facts it retired.
export function noteFact(store, text, at = Date.now(), source = "chat") {
  text = String(text).trim();
  if (!text) return { store, retired: [] };
  const retired = [];
  const facts = [];
  for (const f of store.facts) {
    const why = replaces(text, f.text);
    if (why === "same") return { store, retired };
    if (why) retired.push({ ...f, until: at, by: text, why });
    else facts.push(f);
  }
  facts.push({ text, at, source });
  return { store: { facts, past: [...retired, ...(store.past ?? [])].slice(0, 200) }, retired };
}

// Facts that were never dated (from before this existed) count as old, in the order they were added.
export function factsFrom(list, meta = {}) {
  return list.map((text, i) => ({ text, at: meta[text]?.at ?? i, source: meta[text]?.source ?? "chat" }));
}

// Facts that could hurt to forget, whatever the message seems to be about.
const MUST_KNOW = /\b(allerg\w*|intoleran\w*|coeliac|celiac|anaphyla\w*|epilep\w*|diabet\w*|asthma\w*|pregnan\w*|medication|takes \w+ (tablets|pills)|heart condition)\b/i;
const CORE = new Set(["name", "home", "work", "partner", "study", "diet", "age", "birthday"]);
const monthYear = (at) => at > 1e11 ? new Date(at).toLocaleDateString("en-GB", { month: "short", year: "numeric" }) : "";

// The memories worth sending with this message: everything if there's room, otherwise who the user is (name, home,
// work, partner and the like), the newest few, and the rest that best match what's being talked about.
export function pickMemories(facts, query = "", { max = 30, dated = true, past = [] } = {}) {
  let chosen = facts;
  if (facts.length > max) {
    const scores = bm25(facts.map((f) => f.text), query);
    const keep = new Set();
    facts.forEach((f, i) => { if (CORE.has(slotOf(f.text)) || MUST_KNOW.test(f.text)) keep.add(i); });
    const newest = facts.map((f, i) => ({ i, at: f.at })).sort((a, b) => b.at - a.at);
    for (const { i } of newest.slice(0, Math.min(6, Math.floor(max / 4)))) keep.add(i);
    for (const { i } of scores.map((s, i) => ({ s, i })).filter((x) => x.s > 0).sort((a, b) => b.s - a.s)) {
      if (keep.size >= max) break;
      keep.add(i);
    }
    for (const { i } of newest) { if (keep.size >= max) break; keep.add(i); }
    chosen = facts.filter((_, i) => keep.has(i));
  }
  const lines = chosen.map((f) => dated && monthYear(f.at) ? `${f.text} (noted ${monthYear(f.at)})` : f.text);
  // The past only comes along when it bears on the message, so "where did I live before?" has an answer.
  const pastScores = bm25(past.map((p) => `${p.text} ${p.by}`), `${query} before used previously ex old`);
  const then = past.map((p, i) => ({ p, s: pastScores[i] })).filter((x) => x.s > 0.5).sort((a, b) => b.s - a.s).slice(0, 3)
    .map(({ p }) => `${p.text}${monthYear(p.until) ? ` (until ${monthYear(p.until)})` : ""}, no longer true: ${p.by}`);
  return { lines, past: then, hidden: facts.length - chosen.length };
}

// ---------- Long files ----------
// Passages are fixed 1,500-character slices, the same ones the meaning index (Opal Recall) scores, so the two line up.
export const PASSAGE = 1500;
const HEADING = /^[ \t]*(?:#{1,3}[ \t]+.{1,80}|(?:chapter|part|book|act|scene|prologue|epilogue|interlude|section)\b[^\n]{0,70}|[IVXLC]{1,7}\.?|\d{1,3}\.?)[ \t]*$/gim;
const NOT_NAMES = new Set("The A An And But Then When Where What Who Why How She He They It I We You Her His Their Its There This That These Those Inside Outside Someone Something Nothing Everything By In On At For From With Without After Before Above Below Over Under Chapter Part Book Act Scene Mr Mrs Ms Dr Yes No Not Only Even Still Just Once Now Here Each Every All Some Most Many Few One Two Three If Or So As Of To Up Down Out Off Behind Beyond Across Along Around Between Through Toward Towards Against Among Until Since While Though Although Because Perhaps Maybe Somewhere Later Soon Today Tonight Tomorrow Yesterday Old Captain Doctor Sir Miss Saint Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March April May June July August September October November December Oh Well OK Okay".split(" "));

// The shape of a long file: its chapters (or other headings), where each starts, and the names that recur in each.
// Passages answer "what happened here"; the map answers "where", "who's in which part" and "how does it end".
export function bookMap(full) {
  const marks = [...full.matchAll(HEADING)].map((m) => ({ title: m[0].trim().replace(/^#+\s*/, ""), at: m.index }))
    .filter((m, i, all) => i === 0 || m.at - all[i - 1].at > 400);
  if (marks.length < 3) return null;
  // A name is a capitalised word the file also capitalises mid-sentence, more often than not.
  const caps = new Map(), lower = new Map();
  for (const [, w] of full.matchAll(/[a-z,;] ([A-Z][a-z]{2,})\b/g)) caps.set(w, (caps.get(w) ?? 0) + 1);
  for (const [w] of full.matchAll(/\b[a-z]{3,}\b/g)) if (caps.has(w[0].toUpperCase() + w.slice(1))) lower.set(w, (lower.get(w) ?? 0) + 1);
  const isName = (w) => !NOT_NAMES.has(w) && (caps.get(w) ?? 0) >= 2 && (lower.get(w.toLowerCase()) ?? 0) < caps.get(w);
  return marks.map((m, i) => {
    const end = marks[i + 1]?.at ?? full.length;
    const text = full.slice(m.at + m.title.length, end);
    const counts = new Map();
    for (const [w] of text.matchAll(/\b[A-Z][a-z]{2,}\b/g)) if (isName(w)) counts.set(w, (counts.get(w) ?? 0) + 1);
    const names = [...counts].sort((a, b) => b[1] - a[1]).slice(0, 10).map(([n]) => n);
    const opening = text.trim().split(/(?<=[.!?])\s/)[0]?.slice(0, 140) ?? "";
    return { title: m.title.slice(0, 60), at: m.at, end, names, opening };
  });
}

// Names in nearly every chapter are listed once, so each chapter's line shows who's special to it.
function mapText(map, full, openings = true) {
  const seen = new Map();
  for (const c of map) for (const n of c.names) seen.set(n, (seen.get(n) ?? 0) + 1);
  const everywhere = [...seen].filter(([, k]) => k >= map.length * 0.8).map(([n]) => n);
  return (everywhere.length ? `In most parts: ${everywhere.join(", ")}.\n` : "") + map.map((c) => {
    const names = c.names.filter((n) => !everywhere.includes(n)).slice(0, 6);
    return `${c.title} (${Math.round((c.at / full.length) * 100)}%)${names.length ? `: ${names.join(", ")}` : ""}` +
      (openings ? `. Opens: "${c.opening.slice(0, 70)}"` : "");
  }).join("\n");
}

// Ranks a long file's passages for a question: keyword (BM25) and, when the meaning index has scored them, meaning,
// fused by rank. A chapter the question names, or the end or start it asks about, is lifted to the top.
export function rankPassages(full, query, meaning = null, map = bookMap(full), meaningWeight = MEANING_WEIGHT) {
  const chunks = [];
  for (let i = 0; i < full.length; i += PASSAGE) chunks.push(full.slice(i, i + PASSAGE));
  const fused = fuse([bm25(chunks, query), 1], [meaning, meaningWeight]);
  const lift = (from, to, by) => { for (let i = Math.floor(from / PASSAGE); i * PASSAGE < to && i < chunks.length; i++) fused.set(i, (fused.get(i) ?? 0) + by); };
  const named = [...String(query).matchAll(/\b(?:chapter|part|act|scene)\s+(\d+|[ivxlc]+|[a-z]+)\b/gi)].map((m) => m[0].toLowerCase());
  for (const c of map ?? []) {
    if (named.some((n) => c.title.toLowerCase().startsWith(n) || c.title.toLowerCase().includes(`${n} `) || c.title.toLowerCase() === n)) lift(c.at, c.end, 0.05);
  }
  if (/\b(end|ending|ends|ended|finale|last (chapter|page|scene)|final (chapter|scene))\b/i.test(query)) lift(Math.max(0, full.length - 3 * PASSAGE), full.length, 0.03);
  if (/\b(start|beginning|begins|opening|first (chapter|page|scene))\b/i.test(query)) lift(0, 2 * PASSAGE, 0.03);
  return { chunks, order: [...fused].sort((a, b) => b[1] - a[1]).map(([i]) => i) };
}

// What Opal reads of a long file for one question, in at most room characters: the file's map (when it has
// chapters), then the best passages, in file order, each labelled with the chapter it's from. With room to spare,
// the opening comes too, and the passage after each of the top few (a slice often cuts a scene in half).
export function pickPassages(full, room, query, meaning = null, { meaningWeight = MEANING_WEIGHT } = {}) {
  const map = bookMap(full);
  let head = "";
  if (map) {
    head = mapText(map, full);
    if (head.length > room / 6) head = mapText(map, full, false);
    head = head.length <= room / 4 ? `Map of the file (headings, where they start, the names special to each):\n${head}\n\n` : "";
  }
  const budget = room - head.length;
  const { chunks, order } = rankPassages(full, query, meaning, map, meaningWeight);
  const roomy = budget / (PASSAGE + 60) >= 16;
  const picked = new Set(roomy || !head ? [0] : []);
  const fits = () => (picked.size + 1) * (PASSAGE + 60) <= budget;
  for (const [n, i] of order.entries()) {
    if (!fits()) break;
    picked.add(i);
    if (roomy && n < 3 && i + 1 < chunks.length && fits()) picked.add(i + 1);
  }
  const where = (at) => {
    const c = map?.findLast((x) => x.at <= at);
    return c ? `${c.title}, about ${Math.round((at / full.length) * 100)}% of the way through` : `about ${Math.round((at / full.length) * 100)}% of the way through`;
  };
  const body = [...picked].sort((a, b) => a - b).map((i, k, all) =>
    k && all[k - 1] === i - 1 ? chunks[i] : `${k ? "\n[…]\n" : ""}[From ${where(i * PASSAGE)}]\n${chunks[i]}`).join("");
  return head + body.slice(0, budget + 400);
}

// Told to Opal with a long file's passages, so a question that needs another part of it can look again.
export const READ_AGAIN = (name) => `If what you need isn't in these passages (a second name, an earlier event, another chapter), reply with only [[read: ${name} | what to look for]] and you'll be given the best-matching passages for that.`;

// The memories as they go into a prompt. The phone's short prompt keeps the plain list Opal-1 and Opal-2 were trained on.
export function memoryText({ lines, past = [], hidden = 0 }, { compact = false } = {}) {
  if (!lines.length && !past.length) return "";
  if (compact) return `\nWhat you know about the user:\n${lines.map((l) => `- ${l}`).join("\n")}` +
    (past.length ? `\nNo longer true:\n${past.map((l) => `- ${l}`).join("\n")}` : "");
  let text = "\n\nWhat you know about the user (they can see and edit this list). Each fact says when it was noted; if two seem to disagree, the newer one is true:\n" +
    lines.map((l) => `- ${l}`).join("\n");
  if (hidden) text += `\n(${hidden} more facts that don't bear on this message are left out.)`;
  if (past.length) text += `\n\nNo longer true, kept so you know the user's history (never treat these as current):\n${past.map((l) => `- ${l}`).join("\n")}`;
  return text;
}
