// Opal's notification service: a free Cloudflare Worker that sends IMPERIAL's notifications on time,
// even when the app is closed. Set it up from IMPERIAL › Settings › Notifications.
// It needs a KV namespace bound as OPAL, and a cron trigger every 5 minutes.
//
// IMPERIAL sends it what's coming up (just the short notification texts). Each push carries no words,
// so nothing needs encrypting: the phone wakes, asks /pending for what to show, and shows it.

const HOUR = 3600000;
const CORS = { "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": "GET, POST, OPTIONS", "Access-Control-Allow-Headers": "Content-Type" };
const reply = (body, status = 200) => new Response(typeof body === "string" ? body : JSON.stringify(body),
  { status, headers: { ...CORS, "Content-Type": typeof body === "string" ? "text/plain" : "application/json" } });

export default {
  async fetch(request, env) {
    if (request.method === "OPTIONS") return new Response(null, { headers: CORS });
    if (!env.OPAL) return reply("The KV namespace isn't bound. Add it as OPAL in the worker's Settings › Bindings.", 500);
    const url = new URL(request.url);
    const body = request.method === "POST" ? await request.json().catch(() => ({})) : {};
    const state = await load(env);
    const token = body.token ?? url.searchParams.get("token") ?? "";
    const allowed = state.token && token === state.token;

    if (url.pathname === "/key") return reply({ key: (await vapid(env)).pub });

    if (url.pathname === "/register") {
      if (!body.subscription?.endpoint) return reply("No subscription sent.", 400);
      if (state.token && state.subscription && !allowed) return reply("This worker is already linked to a phone. To start again, delete the 'state' key in the opal KV namespace.", 403);
      state.token ||= crypto.randomUUID().replace(/-/g, "");
      state.subscription = body.subscription;
      await save(env, state);
      return reply({ token: state.token });
    }

    if (!allowed) return reply("Wrong or missing token.", 403);

    if (url.pathname === "/schedule") {
      const sent = new Set(state.sent.map((s) => s.id));
      state.items = (body.items ?? []).filter((i) => i.id && i.at && !sent.has(i.id)).slice(0, 80);
      state.places = body.places ?? [];
      state.watches = body.watches ?? [];
      state.groqKey = body.groqKey ?? "";
      const back = { hits: state.hits, arrived: state.arrived };
      state.hits = [];
      state.arrived = [];
      await save(env, state);
      return reply(back);
    }

    if (url.pathname === "/pending") {
      const notes = state.pending;
      state.pending = [];
      await save(env, state);
      return reply(notes);
    }

    if (url.pathname === "/test") {
      queue(state, "Notifications are working. I'll be in touch.");
      const result = await push(env, state);
      await save(env, state);
      return result.ok ? reply({ ok: true }) : reply(`Apple's push service said ${result.status}: ${result.text}`, 502);
    }

    // Called by a Shortcuts "Arrive" automation: …/arrive?token=…&place=home
    if (url.pathname === "/arrive") {
      const place = (url.searchParams.get("place") || "home").toLowerCase();
      const due = state.places.filter((p) => p.place.includes(place) || place.includes(p.place));
      if (!due.length) return reply("Nothing to remind you about there.");
      const things = due.map((p) => p.what.charAt(0).toLowerCase() + p.what.slice(1));
      const list = things.length > 1 ? `${things.slice(0, -1).join(", ")} and ${things.at(-1)}` : things[0];
      queue(state, `${place === "home" ? "Welcome home." : `You're at ${place}.`} You asked me to remind you: ${list}.`);
      state.places = state.places.filter((p) => !due.includes(p));
      state.arrived.push(...due.map((p) => p.id));
      await push(env, state);
      await save(env, state);
      return reply(`Reminded you about ${due.length} thing${due.length > 1 ? "s" : ""}.`);
    }

    return reply("Opal's notification service is running.");
  },

  async scheduled(event, env, ctx) {
    ctx.waitUntil(tick(env));
  },
};

// Every 5 minutes: send whatever has come due, and check one watch if it's time.
export async function tick(env, now = Date.now()) {
  const state = await load(env);
  if (!state.subscription) return;
  let changed = false, fresh = false;
  const due = state.items.filter((i) => i.at <= now + 60000);
  if (due.length) {
    // Anything more than six hours late (the worker was paused, say) is no longer worth sending.
    for (const i of due.filter((i) => i.at > now - 6 * HOUR)) { queue(state, i.body, i.url, i.title, i.id); fresh = true; }
    state.items = state.items.filter((i) => !due.includes(i));
    state.sent = [...state.sent, ...due.map((i) => ({ id: i.id, at: now }))].filter((s) => s.at > now - 8 * 24 * HOUR);
    changed = true;
  }
  const watch = state.groqKey && state.watches.find((w) => (state.checked[w.id] ?? 0) < now - 4 * HOUR);
  if (watch) {
    state.checked[watch.id] = now;
    changed = true;
    try {
      const found = await checkWatch(watch, state.groqKey);
      if (found) {
        watch.last = found;
        state.hits.push({ id: watch.id, at: now, text: found });
        fresh = true;
        queue(state, `${watch.what}: ${found.replace(/\[([^\]]+)\]\([^)]+\)/g, "$1").replace(/https?:\/\/\S+/g, "").trim()}`, `./?go=watch-${watch.id}`);
      }
    } catch (err) {
      console.log(`Watch check failed: ${err.message}`);
    }
  }
  if (fresh) await push(env, state);
  if (changed) await save(env, state);
}

function queue(state, body, url = "./", title = "Opal", id = crypto.randomUUID()) {
  state.pending = [...state.pending, { id, title, body: body.slice(0, 240), url }].slice(-10);
}

async function checkWatch(watch, key) {
  const res = await fetch("https://api.groq.com/openai/v1/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${key}` },
    body: JSON.stringify({
      model: "openai/gpt-oss-20b",
      tools: [{ type: "browser_search" }],
      max_tokens: 600,
      messages: [{ role: "user", content: `Today is ${new Date().toUTCString().slice(0, 16)}. The user asked to be told about this: "${watch.what}". ` +
        `Search the web and decide whether there's something they'd want to hear now: the condition is met, or there's genuinely new news on it.` +
        (watch.last ? ` Already reported to them: "${watch.last}". Don't report that again.` : "") +
        ` Reply with ONLY JSON: {"hit": true or false, "summary": "one or two plain sentences with the key fact and one link"}.` }],
    }),
  });
  if (!res.ok) throw new Error(`Groq replied ${res.status}`);
  const text = (await res.json()).choices?.[0]?.message?.content ?? "";
  const verdict = JSON.parse(text.match(/\{[\s\S]*\}/)?.[0] ?? "{}");
  return verdict.hit && verdict.summary && verdict.summary !== watch.last ? String(verdict.summary).slice(0, 400) : "";
}

// ---------- Storage ----------
async function load(env) {
  const state = (await env.OPAL.get("state", "json")) ?? {};
  return { token: "", subscription: null, items: [], places: [], watches: [], groqKey: "", pending: [], hits: [], arrived: [], sent: [], checked: {}, ...state };
}
const save = (env, state) => env.OPAL.put("state", JSON.stringify(state));

// ---------- Web Push (VAPID) ----------
// The worker makes its own key pair the first time, and keeps it.
const b64url = (bytes) => btoa(String.fromCharCode(...new Uint8Array(bytes))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");

async function vapid(env) {
  const saved = await env.OPAL.get("vapid", "json");
  if (saved) return saved;
  const pair = await crypto.subtle.generateKey({ name: "ECDSA", namedCurve: "P-256" }, true, ["sign", "verify"]);
  const keys = { jwk: await crypto.subtle.exportKey("jwk", pair.privateKey), pub: b64url(await crypto.subtle.exportKey("raw", pair.publicKey)) };
  await env.OPAL.put("vapid", JSON.stringify(keys));
  return keys;
}

export async function vapidHeader(env, endpoint) {
  const keys = await vapid(env);
  const key = await crypto.subtle.importKey("jwk", keys.jwk, { name: "ECDSA", namedCurve: "P-256" }, false, ["sign"]);
  const text = (o) => b64url(new TextEncoder().encode(JSON.stringify(o)));
  const unsigned = `${text({ typ: "JWT", alg: "ES256" })}.${text({ aud: new URL(endpoint).origin, exp: Math.floor(Date.now() / 1000) + 12 * 3600, sub: "https://chawtin01.github.io/IMPERIAL/" })}`;
  const signature = await crypto.subtle.sign({ name: "ECDSA", hash: "SHA-256" }, key, new TextEncoder().encode(unsigned));
  return `vapid t=${unsigned}.${b64url(signature)}, k=${keys.pub}`;
}

async function push(env, state) {
  if (!state.subscription) return { ok: false, status: 0, text: "no phone linked" };
  const endpoint = state.subscription.endpoint;
  const res = await fetch(endpoint, { method: "POST", headers: { TTL: "86400", Urgency: "high", Authorization: await vapidHeader(env, endpoint), "Content-Length": "0" } });
  // 404 or 410: the phone has unsubscribed, so stop sending until it registers again.
  if (res.status === 404 || res.status === 410) state.subscription = null;
  return { ok: res.ok, status: res.status, text: (await res.text()).slice(0, 200) };
}
