// Opal Cloud: Opal's own brain on Cloudflare's free Workers AI, as an OpenAI-compatible chat server.
// It runs Mistral 7B Instruct v0.2 with Opal's LoRA adapter (env.LORA), and only answers the owner's
// Hugging Face key, the same one IMPERIAL keeps in Settings › Bigger brains. Deployed by the "Opal Cloud" workflow.
const BASE = "@cf/mistral/mistral-7b-instruct-v0.2-lora";
const MODEL = "Opal-Cloud";
const CORS = { "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "Authorization, Content-Type", "Access-Control-Allow-Methods": "GET, POST, OPTIONS" };
const owners = new Map(); // key -> when it was last confirmed as the owner's

const reply = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { ...CORS, "Content-Type": "application/json" } });

async function isOwner(key, env) {
  if (!key) return false;
  if (Date.now() - (owners.get(key) ?? 0) < 3600_000) return true;
  const res = await fetch("https://huggingface.co/api/whoami-v2", { headers: { Authorization: `Bearer ${key}` } }).catch(() => null);
  const ok = !!res?.ok && (await res.json()).name?.toLowerCase() === (env.OWNER ?? "Chawtin01").toLowerCase();
  if (ok) owners.set(key, Date.now());
  return ok;
}

// The format Opal learned: the system prompt opens the first [INST], user turns are [INST] blocks, replies end with </s>.
function mistralPrompt(messages) {
  let system = messages.filter((m) => m.role === "system").map((m) => text(m.content)).join("\n\n");
  let out = "<s>", pending = [];
  for (const m of messages) {
    if (m.role === "system") continue;
    if (m.role !== "assistant") { pending.push(text(m.content)); continue; }
    out += `[INST] ${open()} [/INST]${text(m.content)}</s>`;
  }
  return out + `[INST] ${open()} [/INST]`;
  function open() {
    let asked = pending.join("\n\n");
    if (system) [asked, system] = [`${system}\n\n${asked}`, ""];
    pending = [];
    return asked;
  }
}
const text = (c) => (Array.isArray(c) ? c.filter((p) => p.type === "text").map((p) => p.text).join("\n") : String(c ?? ""));

export default {
  async fetch(request, env) {
    if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: CORS });
    const url = new URL(request.url);
    if (url.pathname === "/" || url.pathname === "/health") return reply({ brain: MODEL, lora: env.LORA ?? null });
    if (!(await isOwner((request.headers.get("Authorization") ?? "").replace(/^Bearer\s+/i, "").trim(), env)))
      return reply({ error: { message: "This server only answers its owner's Hugging Face key." } }, 401);
    if (url.pathname.replace(/\/$/, "") === "/v1/models")
      return reply({ object: "list", data: [{ id: MODEL, object: "model", owned_by: env.OWNER ?? "Chawtin01" }] });
    if (url.pathname !== "/v1/chat/completions" || request.method !== "POST") return reply({ error: { message: "Not here." } }, 404);

    const ask = await request.json().catch(() => null);
    if (!ask?.messages?.length) return reply({ error: { message: "Send some messages." } }, 400);
    const input = { prompt: mistralPrompt(ask.messages), raw: true, lora: env.LORA, stream: !!ask.stream,
      max_tokens: Math.min(ask.max_tokens ?? ask.max_completion_tokens ?? 800, 1500), temperature: ask.temperature ?? 0.7 };
    const id = `opal-${Date.now()}`, created = Math.floor(Date.now() / 1000);
    let result;
    try {
      result = await env.AI.run(BASE, input);
    } catch (err) {
      const limited = /limit|quota|429|neurons/i.test(err.message);
      return reply({ error: { message: limited ? "Opal Cloud's free daily allowance is used up." : `Opal Cloud couldn't answer: ${err.message}` } }, limited ? 429 : 502);
    }
    if (!ask.stream) {
      return reply({ id, object: "chat.completion", created, model: MODEL,
        choices: [{ index: 0, message: { role: "assistant", content: (result.response ?? "").trim() }, finish_reason: "stop" }] });
    }
    // Workers AI streams {"response": "..."} events; turn them into OpenAI's chunks.
    const enc = new TextEncoder(), dec = new TextDecoder();
    let buffer = "", first = true;
    const chunk = (delta, finish = null) => enc.encode(`data: ${JSON.stringify({ id, object: "chat.completion.chunk", created, model: MODEL,
      choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`);
    const stream = result.pipeThrough(new TransformStream({
      transform(bytes, out) {
        buffer += dec.decode(bytes, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop();
        for (const line of lines) {
          const data = line.replace(/^data:\s*/, "").trim();
          if (!data || data === "[DONE]" || !line.startsWith("data:")) continue;
          let piece = "";
          try { piece = JSON.parse(data).response ?? ""; } catch { continue; }
          if (first) { piece = piece.replace(/^\s+/, ""); if (!piece) continue; out.enqueue(chunk({ role: "assistant", content: piece })); first = false; }
          else if (piece) out.enqueue(chunk({ content: piece }));
        }
      },
      flush(out) { out.enqueue(chunk({}, "stop")); out.enqueue(enc.encode("data: [DONE]\n\n")); },
    }));
    return new Response(stream, { headers: { ...CORS, "Content-Type": "text/event-stream", "Cache-Control": "no-cache" } });
  },
};
