// Opal's notification service: a free Cloudflare Worker that sends IMPERIAL's notifications on time,
// even when the app is closed. Set it up from IMPERIAL › Settings › Notifications.
// It needs a KV namespace bound as OPAL, and a cron trigger every 5 minutes.
//
// IMPERIAL sends it what's coming up (just the short notification texts). Each push carries no words,
// so nothing needs encrypting: the phone wakes, asks /pending for what to show, and shows it.
//
// With Opal's mainframe turned on, it's also where she thinks while the app is closed: a morning briefing,
// an evening wrap-up, rain warnings, missions she carries out in the background, and "Hey Siri, Opal".
// For email and calendar, add GOOGLE_ID and GOOGLE_SECRET as the worker's secrets (Settings › Variables).

const HOUR = 3600000;
const CORS = { "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": "GET, POST, OPTIONS", "Access-Control-Allow-Headers": "Content-Type" };
const reply = (body, status = 200) => new Response(typeof body === "string" ? body : JSON.stringify(body),
  { status, headers: { ...CORS, "Content-Type": typeof body === "string" ? "text/plain" : "application/json" } });

export default {
  async fetch(request, env, ctx) {
    if (request.method === "OPTIONS") return new Response(null, { headers: CORS });
    if (!env.OPAL) return reply("The KV namespace isn't bound. Add it as OPAL in the worker's Settings › Bindings.", 500);
    const url = new URL(request.url);
    // Opal's safe copy: everything on the phone, encrypted there with a passphrase this worker never sees.
    // Only the linked phone can save one; a new phone finds it by an id made from the passphrase. It's handled
    // before anything reads the body, so a copy of several megabytes streams straight into storage.
    if (url.pathname === "/safe") {
      const id = (url.searchParams.get("id") ?? "").replace(/[^a-f0-9]/g, "");
      if (id.length !== 64) return reply("No safe copy id.", 400);
      if (request.method === "GET") {
        const copy = await env.OPAL.get(`safe:${id}`, "stream");
        return copy ? new Response(copy, { headers: { ...CORS, "Content-Type": "application/octet-stream" } }) : reply("No safe copy here.", 404);
      }
      const saved = await env.OPAL.get("state", "json");
      if (!saved?.token || url.searchParams.get("token") !== saved.token) return reply("Not allowed.", 403);
      await env.OPAL.put(`safe:${id}`, request.body);
      return reply({ ok: true });
    }
    const body = request.method === "POST" ? await request.json().catch(() => ({})) : {};
    const state = await load(env);
    const token = body.token ?? url.searchParams.get("token") ?? "";
    const allowed = state.token && token === state.token;

    if (url.pathname === "/key") return reply({ key: (await vapid(env)).pub });

    // Passes Opal's requests on to NVIDIA, which doesn't take them straight from a web page. Only for this phone,
    // only to NVIDIA, and the user's key is passed through, never kept.
    if (url.pathname === "/brain") {
      if (!allowed) return reply("Not allowed.", 403);
      if (!/^https:\/\/integrate\.api\.nvidia\.com\/v1\//.test(body.url ?? "")) return reply("Not a brain this passes requests to.", 400);
      // A GET only reads the list of models; everything else is a chat request.
      const list = body.method === "GET" && /\/v1\/models$/.test(body.url);
      if (!list && !body.payload) return reply("Nothing to pass on.", 400);
      const res = await fetch(body.url, list ? { headers: { Authorization: `Bearer ${body.key}`, Accept: "application/json" } } : { method: "POST", body: JSON.stringify(body.payload),
        headers: { Authorization: `Bearer ${body.key}`, "Content-Type": "application/json", Accept: body.payload.stream ? "text/event-stream" : "application/json" } });
      return new Response(res.body, { status: res.status, headers: { ...CORS, "Content-Type": res.headers.get("Content-Type") ?? "application/json" } });
    }

    if (url.pathname === "/register") {
      if (!body.subscription?.endpoint) return reply("No subscription sent.", 400);
      if (state.token && state.subscription && !allowed) return reply("This worker is already linked to a phone. To start again, delete the 'state' key in the opal KV namespace.", 403);
      state.token ||= crypto.randomUUID().replace(/-/g, "");
      state.subscription = body.subscription;
      await save(env, state);
      return reply({ token: state.token });
    }

    if (url.pathname === "/google/callback") {
      const pending = state.googleNonce;
      if (!pending || url.searchParams.get("state") !== pending.nonce || now() - pending.at > 15 * 60000) return reply("That link has expired. Start again from IMPERIAL.", 400);
      const res = await fetch("https://oauth2.googleapis.com/token", { method: "POST", headers: { "Content-Type": "application/x-www-form-urlencoded" },
        body: new URLSearchParams({ code: url.searchParams.get("code") ?? "", client_id: env.GOOGLE_ID, client_secret: env.GOOGLE_SECRET,
          redirect_uri: `${url.origin}/google/callback`, grant_type: "authorization_code" }) });
      const got = await res.json();
      if (!got.refresh_token) return reply(`Google didn't link: ${got.error_description ?? got.error ?? res.status}`, 400);
      state.google = { refresh: got.refresh_token, access: got.access_token, exp: now() + (got.expires_in - 60) * 1000 };
      state.googleNonce = null;
      await save(env, state);
      const back = /^https:\/\//.test(pending.back) ? pending.back : "https://chawtin01.github.io/IMPERIAL/";
      return Response.redirect(`${back}${back.includes("?") ? "&" : "?"}linked=google`, 302);
    }

    // Messages through Opal: a page anyone with the link can use to leave the user a message. The link has its own
    // key, separate from the app's token, and the user can change it from the app to shut an old link off.
    if (url.pathname === "/leave") {
      const key = String(body.k ?? url.searchParams.get("k") ?? "");
      if (!state.leaveKey || key !== state.leaveKey) return reply("This link isn't active any more.", 404);
      if (request.method !== "POST") return new Response(leavePage(state.ownerName || "them", key), { headers: { "Content-Type": "text/html; charset=utf-8" } });
      const from = String(body.from ?? "").trim().slice(0, 40), text = String(body.text ?? "").trim().slice(0, 600);
      if (!from || !text) return reply("Add your name and a message.", 400);
      const day = new Date().toISOString().slice(0, 10);
      state.leaveCount = state.leaveCount?.day === day ? state.leaveCount : { day, n: 0 };
      if (++state.leaveCount.n > 30) return reply("Too many messages today. Try again tomorrow.", 429);
      state.messages = [...(state.messages ?? []), { id: crypto.randomUUID(), from, text, at: now() }].slice(-30);
      queue(state, `${from} left you a message`, "./?go=messages", "Message for you");
      await push(env, state).catch(() => {});
      await save(env, state);
      return reply({ ok: true });
    }

    // Someone opened IMPERIAL on a device that isn't the owner's. Tell the owner, a few times an hour at most.
    if (url.pathname === "/visit") {
      if (!state.subscription) return reply({ ok: false });
      const hour = Math.floor(now() / HOUR);
      state.visitCount = state.visitCount?.hour === hour ? state.visitCount : { hour, n: 0 };
      if (++state.visitCount.n > 5) { await save(env, state); return reply({ ok: true }); }
      const cf = request.cf ?? {};
      const where = [cf.city, cf.country].filter(Boolean).join(", ");
      const ua = request.headers.get("User-Agent") ?? "";
      const device = /iPhone/.test(ua) ? "an iPhone" : /iPad/.test(ua) ? "an iPad" : /Android/.test(ua) ? "an Android phone"
        : /Macintosh/.test(ua) ? "a Mac" : /Windows/.test(ua) ? "a Windows computer" : "a device";
      const browser = /CriOS|Chrome/.test(ua) ? "Chrome" : /FxiOS|Firefox/.test(ua) ? "Firefox" : /Safari/.test(ua) ? "Safari" : "";
      queue(state, `Someone opened IMPERIAL on ${device}${browser ? ` in ${browser}` : ""}${where ? `, near ${where}` : ""}.`, "./", "Visitor");
      await push(env, state).catch(() => {});
      await save(env, state);
      return reply({ ok: true });
    }

    if (!allowed) return reply("Wrong or missing token.", 403);

    if (url.pathname === "/schedule") {
      // What the app sends lives under its own key. The 5-minute run reads it but never writes it,
      // so a run that started from an older copy can't wipe out a reminder that was just set.
      const app = {
        items: (body.items ?? []).filter((i) => i.id && i.at).slice(0, 90),
        places: body.places ?? [], watches: body.watches ?? [], groqKey: body.groqKey ?? "", mainframe: !!body.mainframe,
        context: String(body.context ?? "").slice(0, 6000), prefs: { ...state.prefs, ...(body.prefs ?? {}) },
        missions: (body.missions ?? []).filter((m) => m.id && m.goal).map((m) => ({ id: m.id, goal: String(m.goal).slice(0, 400) })),
      };
      await env.OPAL.put("app", JSON.stringify(app));
      Object.assign(state, merged(state, app));
      state.ownerName = String(body.ownerName ?? state.ownerName ?? "").slice(0, 40);
      if (body.rotateLeave || !state.leaveKey) state.leaveKey = crypto.randomUUID().replace(/-/g, "").slice(0, 16);
      const back = { hits: state.hits, arrived: state.arrived, briefs: state.briefs, missionsDone: state.missionsDone, inbox: state.inbox, siri: state.siriLog,
        google: !!state.google?.refresh, leaveKey: state.leaveKey, messages: state.messages ?? [] };
      state.messages = [];
      state.hits = [];
      state.arrived = [];
      state.briefs = [];
      state.missionsDone = [];
      state.inbox = [];
      state.siriLog = [];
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
      // Says what's lined up too, which shows whether the app's reminders are reaching the worker.
      const next = [...state.items].filter((i) => i.at > now()).sort((a, b) => a.at - b.at);
      const when = next[0] && new Date(next[0].at).toLocaleString("en-GB", { timeZone: state.prefs?.tz || "Europe/London", weekday: "short", hour: "2-digit", minute: "2-digit" });
      queue(state, `Notifications are working. ${next.length ? `I have ${next.length} lined up, the next at ${when}.` : "Nothing is lined up yet."}`);
      const result = await push(env, state);
      await save(env, state);
      return result.ok ? reply({ ok: true }) : reply(`Apple's push service said ${result.status}: ${result.text}`, 502);
    }

    // "Hey Siri, Opal": a Shortcut sends what was said, and reads out the reply.
    if (url.pathname === "/ask") {
      const q = String(body.q ?? url.searchParams.get("q") ?? "").trim();
      if (!q) return reply("I didn't catch that.");
      if (!state.groqKey) return reply("My mainframe isn't switched on yet. Turn it on in IMPERIAL, under Settings, Notifications.");
      const said = await siri(state, q, env).catch((err) => `Something went wrong on my side: ${err.message}`);
      await save(env, state);
      return reply(said);
    }

    // An answer the app was writing when the user left it: finished here, collected when they're back.
    if (url.pathname === "/answer") {
      const id = String(body.id ?? url.searchParams.get("id") ?? "").slice(0, 64);
      if (!id) return reply("No answer named.", 400);
      if (request.method !== "POST") return reply((await env.OPAL.get(`answer:${id}`, "json")) ?? { done: false, missing: true });
      if (!Array.isArray(body.messages) || !body.messages.length) return reply("No question sent.", 400);
      if (!state.groqKey) return reply("My mainframe isn't switched on yet.", 400);
      await env.OPAL.put(`answer:${id}`, JSON.stringify({ done: false, at: now() }), { expirationTtl: 86400 });
      const job = answerAway(env, state.groqKey, { ...body, id });
      if (ctx?.waitUntil) ctx.waitUntil(job); else await job;
      return reply({ ok: true });
    }

    // Missions started from Siri or the app, checked on by the app.
    if (url.pathname === "/mission") {
      if (!body.goal) return reply("No mission sent.", 400);
      state.missions.push({ id: body.id || crypto.randomUUID(), goal: String(body.goal).slice(0, 400), made: now() });
      await save(env, state);
      return reply({ ok: true });
    }

    // Email and calendar, through the user's own Google project.
    if (url.pathname === "/google/start") {
      if (!env.GOOGLE_ID || !env.GOOGLE_SECRET) return reply("Add GOOGLE_ID and GOOGLE_SECRET to the worker's secrets first.", 400);
      const nonce = crypto.randomUUID();
      state.googleNonce = { nonce, back: url.searchParams.get("return") || "", at: now() };
      await save(env, state);
      const auth = new URL("https://accounts.google.com/o/oauth2/v2/auth");
      auth.search = new URLSearchParams({ client_id: env.GOOGLE_ID, redirect_uri: `${url.origin}/google/callback`, response_type: "code",
        access_type: "offline", prompt: "consent", state: nonce, scope: GOOGLE_SCOPES }).toString();
      return Response.redirect(auth.toString(), 302);
    }
    if (url.pathname === "/google/api") {
      if (!state.google?.refresh) return reply({ error: "Google isn't linked yet." }, 400);
      try {
        return reply(await google(env, state, body));
      } catch (err) {
        return reply({ error: err.message }, 502);
      } finally {
        await save(env, state);
      }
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
      state.placesDone = [...state.placesDone, ...due.map((p) => p.id)].slice(-100);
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
        state.watchLast[watch.id] = found;
        state.hits.push({ id: watch.id, at: now, text: found });
        fresh = true;
        queue(state, `${watch.what}: ${found.replace(/\[([^\]]+)\]\([^)]+\)/g, "$1").replace(/https?:\/\/\S+/g, "").trim()}`, `./?go=watch-${watch.id}`);
      }
    } catch (err) {
      console.log(`Watch check failed: ${err.message}`);
    }
  }
  if (state.mainframe && state.groqKey) {
    try {
      if (await mainframe(env, state, now)) fresh = true;
      changed = true;
    } catch (err) {
      console.log(`Mainframe: ${err.message}`);
    }
  }
  if (fresh) await push(env, state);
  if (changed) await save(env, state);
  // The worker wakes every 5 minutes, so anything due before the next wake-up is sent on the minute,
  // after a wait (waiting costs nothing: a scheduled run can last up to 15 minutes).
  if (Math.abs(now - Date.now()) < 60000) await onTheMinute(env, state.items.filter((i) => i.at <= now + 5.5 * 60000));
}

async function onTheMinute(env, soon) {
  for (const i of soon.sort((a, b) => a.at - b.at)) {
    await new Promise((r) => setTimeout(r, Math.max(0, i.at - Date.now())));
    // The app may have changed or cancelled it while this run was waiting.
    const state = await load(env);
    const item = state.items.find((x) => x.id === i.id);
    if (!item || !state.subscription) continue;
    queue(state, item.body, item.url, item.title, item.id);
    state.items = state.items.filter((x) => x.id !== i.id);
    state.sent = [...state.sent, { id: i.id, at: Date.now() }];
    await push(env, state);
    await save(env, state);
  }
}

// The page behind a message link: a name, a message and a send button, in Opal's colours.
function leavePage(name, key) {
  const who = name.replace(/[<>&"]/g, "");
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Leave ${who} a message</title><style>
:root{color-scheme:dark}body{margin:0;min-height:100vh;display:grid;place-items:center;background:radial-gradient(70% 50% at 50% 30%,#1d0b33,#0b0910 70%);color:#f2eefa;font:16px/1.45 -apple-system,system-ui,sans-serif}
main{width:min(420px,calc(100% - 32px));display:grid;gap:12px}.orb{width:64px;height:64px;border-radius:50%;margin:0 auto 6px;background:conic-gradient(#2a0a5c,#7b2fd0,#c39bff,#9d4edd,#3c0f7a,#d9b8ff,#2a0a5c);-webkit-mask:radial-gradient(circle closest-side,transparent 78%,#000 80%);mask:radial-gradient(circle closest-side,transparent 78%,#000 80%);animation:s 10s linear infinite}
@keyframes s{to{transform:rotate(1turn)}}h1{margin:0;font-size:22px;text-align:center}p{margin:0;color:#8e8799;text-align:center}
input,textarea,button{font:inherit;color:inherit;border-radius:14px;border:1px solid #2a2433;background:#141118;padding:12px 14px}textarea{min-height:130px;resize:vertical}
button{background:#9d4edd;border-color:#9d4edd;color:#fff;font-weight:600}#done{display:none}</style></head><body><main>
<div class="orb"></div><h1>Leave ${who} a message</h1><p>I'm Opal, ${who}'s assistant. I'll pass it on at a good moment.</p>
<form id="f"><div style="display:grid;gap:10px"><input id="from" placeholder="Your name" maxlength="40" required><textarea id="text" placeholder="Your message" maxlength="600" required></textarea><button>Send</button></div></form>
<p id="done">Thank you. I'll make sure ${who} gets it.</p></main>
<script>f.onsubmit=async(e)=>{e.preventDefault();const b=f.querySelector("button");b.disabled=true;b.textContent="Sending…";
const r=await fetch(location.pathname,{method:"POST",body:JSON.stringify({k:${JSON.stringify(key)},from:from.value,text:text.value})}).catch(()=>null);
if(r&&r.ok){f.style.display="none";done.style.display="block"}else{b.disabled=false;b.textContent="Send";alert(r?await r.text():"Couldn't send. Check your connection.")}};</script></body></html>`;
}

function queue(state, body, url = "./", title = "Opal", id = crypto.randomUUID()) {
  state.pending = [...state.pending, { id, title, body: body.slice(0, 240), url }].slice(-10);
}

// ---------- The mainframe ----------
// Runs on each 5-minute tick: the morning briefing, the evening wrap-up, rain warnings and one mission.
const now = () => Date.now();
function localTime(tz, at = now()) {
  const parts = Object.fromEntries(new Intl.DateTimeFormat("en-GB", { timeZone: tz || "Europe/London", year: "numeric", month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit", hourCycle: "h23", weekday: "long" }).formatToParts(new Date(at)).map((p) => [p.type, p.value]));
  return { day: `${parts.year}-${parts.month}-${parts.day}`, minutes: Number(parts.hour) * 60 + Number(parts.minute), weekday: parts.weekday,
    label: `${parts.weekday} ${parts.day}/${parts.month}, ${parts.hour}:${parts.minute}` };
}
// A wall-clock time in the user's time zone, as a moment.
function zonedTime(day, hm, tz) {
  const [y, mo, d] = day.split("-").map(Number), [h, mi] = hm.split(":").map(Number);
  const guess = Date.UTC(y, mo - 1, d, h, mi);
  const t = localTime(tz, guess);
  const [ty, tm, td] = t.day.split("-").map(Number);
  return guess - (Date.UTC(ty, tm - 1, td) + t.minutes * 60000 - guess);
}
const toMinutes = (hm, fallback) => { const m = String(hm ?? "").match(/^(\d{1,2}):(\d{2})$/); return m ? Number(m[1]) * 60 + Number(m[2]) : fallback; };

export async function mainframe(env, state, at = now()) {
  const p = state.prefs ?? {};
  const t = localTime(p.tz, at);
  let sent = false;
  const briefAt = toMinutes(p.briefAt, 450), wrapAt = toMinutes(p.wrapAt, 1260);
  if (p.brief !== false && t.minutes >= briefAt && t.minutes < briefAt + 180 && state.done.brief !== t.day) {
    state.done.brief = t.day;
    const text = await briefing(env, state, t, "morning");
    state.briefs.push({ kind: "morning", day: t.day, text: text.full });
    queue(state, text.short, "./?go=brief", "Good morning");
    return true;
  }
  if (p.wrap !== false && t.minutes >= wrapAt && t.minutes < wrapAt + 120 && state.done.wrap !== t.day) {
    state.done.wrap = t.day;
    const text = await briefing(env, state, t, "evening");
    state.briefs.push({ kind: "evening", day: t.day, text: text.full });
    queue(state, text.short, "./?go=debrief", "Opal");
    return true;
  }
  // Rain, between 7am and 10pm, checked every half hour, at most once every four hours.
  if (p.lat != null && t.minutes >= 420 && t.minutes < 1320 && at - (state.done.rainChecked ?? 0) > 30 * 60000) {
    state.done.rainChecked = at;
    const mins = await rainSoon(p.lat, p.lon);
    if (mins && at - (state.done.rainSaid ?? 0) > 4 * HOUR) {
      state.done.rainSaid = at;
      queue(state, `Rain in about ${mins} minutes${p.name ? `, ${p.name}` : ""}. You may want a coat.`);
      sent = true;
    }
  }
  const mission = state.missions[0];
  if (mission) {
    state.missions.shift();
    const text = await runMission(state, mission).catch((err) => `I couldn't finish this one: ${err.message}`);
    state.missionsDone.push({ id: mission.id, goal: mission.goal, text, at });
    queue(state, `Mission complete: ${mission.goal}. ${text.split("\n").find((l) => l.trim())?.replace(/[*#_]/g, "").slice(0, 160) ?? ""}`, `./?go=mission-${mission.id}`, "Opal");
    sent = true;
  }
  return sent;
}

async function briefing(env, state, t, kind) {
  const p = state.prefs ?? {};
  const parts = [`It's ${t.label}.`];
  if (p.lat != null) parts.push(`Weather for ${p.place || "the user's town"}:\n${await forecast(p.lat, p.lon).catch((e) => `unavailable (${e.message})`)}`);
  if (state.google?.refresh) {
    const days = kind === "morning" ? 1 : 2;
    const agenda = await google(env, state, { op: "agenda", days, from: kind === "evening" ? "tomorrow" : "today", tz: p.tz }).catch(() => null);
    if (agenda?.events?.length) parts.push(`Calendar:\n${agenda.events.map((e) => `- ${e.title}, ${e.when}${e.place ? `, at ${e.place}` : ""}`).join("\n")}`);
    if (kind === "morning") {
      const mail = await google(env, state, { op: "mail", q: "is:unread newer_than:1d category:primary", max: 6 }).catch(() => null);
      if (mail?.messages?.length) parts.push(`Unread email:\n${mail.messages.map((m) => `- ${m.from}: ${m.subject}`).join("\n")}`);
    }
  }
  if (state.context) parts.push(`What IMPERIAL knows about the user and their day:\n${state.context}`);
  const ask = kind === "morning"
    ? `Write my morning briefing, as Jarvis would. ${p.topics ? `Search the web for 2 or 3 headlines on: ${p.topics}. ` : ""}Use short parts with bold headings (**Weather**, **Your day**, **Email**, **News**) for only what's there. Under 170 words. No greeting.`
    : "Write my evening wrap-up, as Jarvis would: anything still to do today, what tomorrow holds (with the weather if it matters), and one line of encouragement. Under 110 words, no headings, no greeting.";
  const full = await groq(state.groqKey, [{ role: "system", content: OPAL }, { role: "user", content: `${ask}\n\n${parts.join("\n\n")}` }],
    { search: kind === "morning" && !!p.topics });
  const short = await groq(state.groqKey, [{ role: "user", content: `Turn this into one notification line under 140 characters, in Opal's voice, with the most useful facts first. Reply with the line only.\n\n${full}` }], { small: true })
    .catch(() => full.replace(/[*#]/g, "").slice(0, 140));
  return { full, short: short.replace(/^"|"$/g, "").trim() };
}

async function forecast(lat, lon) {
  const w = await (await fetch(`https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lon}&timezone=auto&forecast_days=2` +
    "&current=temperature_2m,weather_code&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max")).json();
  const d = w.daily;
  return `Now ${w.current.temperature_2m}°C (${CODES[w.current.weather_code] ?? "unknown"}). Today ${d.temperature_2m_min[0]}–${d.temperature_2m_max[0]}°C, ${CODES[d.weather_code[0]] ?? ""}, ${d.precipitation_probability_max[0]}% chance of rain. ` +
    `Tomorrow ${d.temperature_2m_min[1]}–${d.temperature_2m_max[1]}°C, ${CODES[d.weather_code[1]] ?? ""}, ${d.precipitation_probability_max[1]}% chance of rain.`;
}
const CODES = { 0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
  61: "light rain", 63: "rain", 65: "heavy rain", 71: "light snow", 73: "snow", 75: "heavy snow", 80: "showers", 81: "showers", 82: "heavy showers", 95: "thunderstorms" };

async function rainSoon(lat, lon) {
  const w = await (await fetch(`https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lon}&timezone=auto&minutely_15=precipitation&forecast_minutely_15=6`)).json();
  const rain = w.minutely_15?.precipitation ?? [];
  if (rain[0] > 0.1) return null;
  const i = rain.findIndex((mm) => mm >= 0.3);
  return i > 0 ? i * 15 : null;
}

// A mission: a job Opal carries out in the background, searching as much as she needs, then reporting back.
async function runMission(state, mission) {
  return groq(state.groqKey, [
    { role: "system", content: `${OPAL}\n\nYou're carrying out a mission for the user in the background, the way Jarvis would. Search the web as much as you need, compare options, and finish the job rather than describing how to do it. Report back: one line saying what you found or did, then the details as a short list, with links. Under 300 words. You can't buy, book or send anything: where that's the last step, set it up so the user only has to tap.` },
    { role: "user", content: `Mission: ${mission.goal}\n\nAbout me:\n${state.context || "(nothing yet)"}` },
  ], { search: true, agent: true, tokens: 1600 });
}

// "Hey Siri, Opal": a short spoken answer, with the last few minutes of conversation remembered.
const SIRI_TOOLS = `If the user asks you to do something, add one of these lines at the very end (IMPERIAL picks them up), then confirm in a few words:
[[remind: what | YYYY-MM-DD HH:MM]] for a reminder at a time.
[[list: add | list name | item, item]] to add to a list.
[[remember: fact]] for something to remember about them.
[[mission: goal]] for a bigger job to do in the background, like research or planning; say you'll report back.`;
async function siri(state, q, env) {
  const t = localTime(state.prefs?.tz);
  const recent = state.siri && now() - state.siri.at < 10 * 60000 ? state.siri.turns : [];
  let agenda = "";
  if (state.google?.refresh && /\b(calendar|diary|meeting|today|tomorrow|schedule|free|busy|email|inbox|mail)\b/i.test(q)) {
    const cal = await google(env, state, { op: "agenda", days: 2, tz: state.prefs?.tz }).catch(() => null);
    if (cal?.events?.length) agenda += `\n\nCalendar:\n${cal.events.map((e) => `- ${e.title}, ${e.when}`).join("\n")}`;
    if (/mail|inbox/i.test(q)) {
      const mail = await google(env, state, { op: "mail", q: "is:unread newer_than:2d", max: 6 }).catch(() => null);
      if (mail?.messages?.length) agenda += `\n\nUnread email:\n${mail.messages.map((m) => `- ${m.from}: ${m.subject}`).join("\n")}`;
    }
  }
  const raw = await groq(state.groqKey, [
    { role: "system", content: `${OPAL}\n\nThe user is talking to you through Siri, so your reply is read aloud: two or three short spoken sentences, no lists, links or markdown. It's ${t.label}.\n\n${SIRI_TOOLS}\n\nWhat you know about the user:\n${state.context || "(nothing yet)"}${agenda}` },
    ...recent, { role: "user", content: q },
  ], { search: true, tokens: 700 });
  const said = raw.replace(/\[\[[\s\S]*?\]\]/g, "").replace(/[*#_`]/g, "").replace(/\s+\n/g, "\n").trim() || "Done.";
  for (const [, name, arg] of raw.matchAll(/\[\[\s*(remind|list|remember|mission)\s*:\s*([\s\S]+?)\s*\]\]/gi)) {
    const tool = name.toLowerCase();
    if (tool === "mission") state.missions.push({ id: crypto.randomUUID(), goal: arg.slice(0, 400), made: now() });
    else if (tool === "remind") {
      const [what, when = ""] = arg.split("|").map((x) => x.trim());
      const m = when.match(/^(\d{4}-\d{2}-\d{2})[ T](\d{1,2}:\d{2})$/);
      if (what && m) state.items.push({ id: `siri-${crypto.randomUUID()}`, at: zonedTime(m[1], m[2], state.prefs?.tz), title: "Opal", body: `Reminder: ${what}`, url: "./" });
    } else state.inbox.push({ tool, arg: arg.slice(0, 400), at: now() });
  }
  state.siri = { at: now(), turns: [...recent, { role: "user", content: q }, { role: "assistant", content: said }].slice(-8) };
  state.siriLog = [...state.siriLog, { q, a: said, at: now() }].slice(-20);
  return said;
}

const OPAL = "You are Opal, the user's personal assistant, in the manner of J.A.R.V.I.S.: composed, warm, crisp, with a dry wit. British spelling.";
async function groq(key, messages, { search = false, small = false, agent = false, tokens = 900 } = {}) {
  const models = agent ? ["groq/compound", "openai/gpt-oss-120b"] : small ? ["openai/gpt-oss-20b", "llama-3.1-8b-instant"] : ["openai/gpt-oss-120b", "openai/gpt-oss-20b"];
  let failure = "";
  for (const model of models) {
    const res = await fetch("https://api.groq.com/openai/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${key}` },
      body: JSON.stringify({ model, max_tokens: tokens, messages, ...(search && model.startsWith("openai/") && { tools: [{ type: "browser_search" }] }) }),
    });
    if (res.ok) {
      const text = (await res.json()).choices?.[0]?.message?.content ?? "";
      if (text.trim()) return text.trim();
      failure = "an empty reply";
      continue;
    }
    failure = `Groq replied ${res.status}`;
  }
  throw new Error(failure);
}

// Finishes an answer the app started, with the same brain where it can, then lets the user know.
async function answerAway(env, key, job) {
  const messages = job.messages.slice(-30).map((m) => ({ role: m.role === "assistant" ? "assistant" : m.role === "system" ? "system" : "user", content: String(m.content ?? "").slice(0, 40000) }));
  let text = "", failure = "";
  for (const model of [...new Set([job.model, "openai/gpt-oss-120b", "openai/gpt-oss-20b"].filter(Boolean))]) {
    try {
      const res = await fetch("https://api.groq.com/openai/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: `Bearer ${key}` },
        body: JSON.stringify({ model, max_tokens: Math.min(4000, Number(job.tokens) || 1500), messages }),
      });
      if (res.ok) {
        text = ((await res.json()).choices?.[0]?.message?.content ?? "").trim();
        if (text) break;
        failure = "an empty reply";
      } else failure = `Groq replied ${res.status}`;
    } catch (err) {
      failure = err.message;
    }
  }
  await env.OPAL.put(`answer:${job.id}`, JSON.stringify(text ? { done: true, text, at: now() } : { done: true, error: failure, at: now() }), { expirationTtl: 86400 });
  if (!text) return;
  // The notification shows the start of the answer, without reasoning, tool lines or markdown.
  const plain = text.replace(/<think>[\s\S]*?<\/think>/g, "").replace(/\[\[[\s\S]*?\]\]/g, "").replace(/```[\s\S]*?(```|$)/g, "").replace(/[*_#>`]/g, "").replace(/\s+/g, " ").trim();
  const state = await load(env);
  queue(state, plain ? plain : `I've made a start on "${String(job.question ?? "your question").slice(0, 80)}". Open IMPERIAL and I'll finish it.`, "./", "Opal answered");
  await push(env, state);
  await save(env, state);
}

// ---------- Google: Gmail and Calendar ----------
const GOOGLE_SCOPES = "https://www.googleapis.com/auth/gmail.readonly https://www.googleapis.com/auth/gmail.compose https://www.googleapis.com/auth/calendar.events";
async function googleToken(env, state) {
  if (state.google.access && state.google.exp > now()) return state.google.access;
  const res = await fetch("https://oauth2.googleapis.com/token", { method: "POST", headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({ client_id: env.GOOGLE_ID, client_secret: env.GOOGLE_SECRET, refresh_token: state.google.refresh, grant_type: "refresh_token" }) });
  const got = await res.json();
  if (!got.access_token) {
    if (got.error === "invalid_grant") state.google = null;
    throw new Error(`Google sign-in failed: ${got.error_description ?? got.error ?? res.status}`);
  }
  state.google.access = got.access_token;
  state.google.exp = now() + (got.expires_in - 60) * 1000;
  return got.access_token;
}

export async function google(env, state, req) {
  const token = await googleToken(env, state);
  const call = async (url, init = {}) => {
    const res = await fetch(url, { ...init, headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json", ...init.headers } });
    if (!res.ok) throw new Error(`Google replied ${res.status}: ${(await res.text()).slice(0, 160)}`);
    return res.json();
  };
  const tz = req.tz || state.prefs?.tz || "Europe/London";
  if (req.op === "mail") {
    const list = await call(`https://gmail.googleapis.com/gmail/v1/users/me/messages?maxResults=${Math.min(10, req.max ?? 8)}&q=${encodeURIComponent(req.q || "is:unread newer_than:2d")}`);
    const messages = await Promise.all((list.messages ?? []).map(async ({ id }) => {
      const m = await call(`https://gmail.googleapis.com/gmail/v1/users/me/messages/${id}?format=metadata&metadataHeaders=From&metadataHeaders=Subject&metadataHeaders=Date`);
      const h = (name) => m.payload?.headers?.find((x) => x.name === name)?.value ?? "";
      return { id, from: h("From").replace(/\s*<[^>]+>/, "").replace(/"/g, ""), subject: h("Subject"), date: h("Date"), snippet: (m.snippet ?? "").slice(0, 200) };
    }));
    return { messages };
  }
  if (req.op === "draft") {
    const mime = [`To: ${req.to}`, `Subject: ${req.subject}`, "Content-Type: text/plain; charset=UTF-8", "", req.body].join("\r\n");
    const raw = btoa(unescape(encodeURIComponent(mime))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
    const d = await call("https://gmail.googleapis.com/gmail/v1/users/me/drafts", { method: "POST", body: JSON.stringify({ message: { raw } }) });
    return { ok: true, id: d.id };
  }
  if (req.op === "agenda") {
    // From now (or, in the evening, through tomorrow) for the number of days asked.
    const s = new Date(), e = new Date(s.getTime() + ((req.days ?? 1) * 24 + (req.from === "tomorrow" ? 6 : 0)) * HOUR);
    const got = await call(`https://www.googleapis.com/calendar/v3/calendars/primary/events?singleEvents=true&orderBy=startTime&maxResults=20&timeMin=${s.toISOString()}&timeMax=${e.toISOString()}`);
    const fmt = new Intl.DateTimeFormat("en-GB", { timeZone: tz, weekday: "short", hour: "2-digit", minute: "2-digit" });
    return { events: (got.items ?? []).map((ev) => ({ title: ev.summary ?? "(no title)", place: ev.location ?? "",
      start: ev.start?.dateTime ?? ev.start?.date, when: ev.start?.dateTime ? fmt.format(new Date(ev.start.dateTime)) : `${ev.start?.date} (all day)` })) };
  }
  if (req.op === "add") {
    const ev = await call("https://www.googleapis.com/calendar/v3/calendars/primary/events", { method: "POST", body: JSON.stringify({
      summary: req.title, location: req.place || undefined,
      start: { dateTime: req.start, timeZone: tz }, end: { dateTime: req.end, timeZone: tz } }) });
    return { ok: true, link: ev.htmlLink };
  }
  throw new Error(`Unknown Google request ${req.op}`);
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
// Two keys: "app" holds what IMPERIAL sends (written only by /schedule), "state" holds what the worker keeps.
// KV copies can be up to a minute out of date in another data centre, so each writer only writes its own key.
const APP_FIELDS = ["items", "places", "watches", "groqKey", "mainframe", "context", "prefs"];
async function load(env) {
  const [saved, app] = await Promise.all([env.OPAL.get("state", "json"), env.OPAL.get("app", "json")]);
  const state = { token: "", subscription: null, items: [], places: [], watches: [], groqKey: "", pending: [], hits: [], arrived: [], sent: [], checked: {},
    mainframe: false, context: "", prefs: {}, done: {}, briefs: [], missions: [], missionsDone: [], inbox: [], siri: null, siriLog: [], google: null, googleNonce: null,
    siriItems: [], watchLast: {}, placesDone: [], missionSeen: [], leaveKey: "", ownerName: "", messages: [], leaveCount: null, ...saved };
  // Before version 1.31.3 everything was in "state".
  if (!app && saved) {
    state.siriItems = state.items.filter((i) => String(i.id).startsWith("siri-"));
    await env.OPAL.put("app", JSON.stringify({ items: state.items.filter((i) => !String(i.id).startsWith("siri-")), places: state.places, watches: state.watches,
      groqKey: state.groqKey, mainframe: state.mainframe, context: state.context, prefs: state.prefs, missions: [] }));
    return state;
  }
  if (!app) return state;
  return Object.assign(state, merged(state, app));
}
// The app's copy, less what the worker has already sent or done, plus the worker's own Siri reminders.
function merged(state, app) {
  const sent = new Set(state.sent.map((x) => x.id));
  const done = new Set(state.placesDone);
  const seen = new Set([...state.missionSeen, ...state.missions.map((m) => m.id)]);
  const missions = [...state.missions];
  const missionSeen = [...state.missionSeen];
  for (const m of app.missions ?? []) if (!seen.has(m.id)) { missions.push({ ...m, made: now() }); missionSeen.push(m.id); }
  return {
    items: [...state.siriItems, ...(app.items ?? [])].filter((i) => !sent.has(i.id)),
    places: (app.places ?? []).filter((p) => !done.has(p.id)),
    watches: (app.watches ?? []).map((w) => ({ ...w, last: state.watchLast[w.id] ?? w.last })),
    groqKey: app.groqKey ?? "", mainframe: !!app.mainframe, context: app.context ?? "", prefs: app.prefs ?? {},
    missions, missionSeen: missionSeen.slice(-200),
  };
}
const save = (env, state) => {
  const own = { ...state, siriItems: state.items.filter((i) => String(i.id).startsWith("siri-")) };
  for (const f of APP_FIELDS) delete own[f];
  return env.OPAL.put("state", JSON.stringify(own));
};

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
