// Opal's tools. The brain asks for one by replying with a line like [[lookup: Eiffel Tower]],
// the app runs it, and the result goes back to the brain so it can answer properly.

export const TOOL_GUIDE = `You have tools. To use one, reply with ONLY the tool line and nothing else:
[[calc: 17.5% of 2340]] or [[calc: (3.2^2 + 4) / 7]] for any arithmetic. Always use it rather than doing maths in your head.
[[python: code]] to run real Python on the user's phone, for anything harder than simple arithmetic: statistics, dates, money over time, unit conversions, data, puzzles, simulations, or checking your own working. print() what you need; you get the output back. numpy, pandas, sympy and matplotlib work; for a chart, plot it with matplotlib and call plt.show(), and the user sees it. Never guess a result you could compute.
[[research: the question]] when the user asks you to research something, write a report, do a deep dive or compare options properly. It searches the web, reads several pages, and writes a report with sources, which the user gets as your answer.
[[lookup: topic]] to read Wikipedia's summary of a person, place, thing or event.
[[weather: place]] for the current weather and the next 3 days.
[[search: query]] to search the live web, for news, prices, opening times, sports results or anything recent or uncertain.
[[read: https://example.com/page]] to read a web page, such as a link the user sends.
[[event: title | YYYY-MM-DD HH:MM | duration like 1h or 30m | place]] when the user asks for a calendar event. Place is optional. The app gives them an Add to Calendar button, with an alert at the start time.
[[remind: what to remember | YYYY-MM-DD HH:MM]] when the user asks to be reminded of something. Their phone alerts them at that time. For "when I get home" or "when I get to work", use [[remind: what to remember | arrive home]] (or arrive work) instead.
[[recall: what to look for]] to search the user's earlier chats with you by meaning, when they mention a past conversation or something they told you before.
[[deep: the whole problem, with every detail and number needed]] for genuinely hard problems: multi-step maths or logic, a big decision with many factors, debugging or writing substantial code, or anything you'd likely get wrong on your own. A much bigger brain works it through and you get its answer. Don't use it for everyday questions or chat.
[[image: a detailed description of the picture]] when the user asks you to draw, make or generate an image. Describe the subject, style, colours and setting in English. Always use this for pictures, illustrations and concept art: never try to draw one yourself with SVG, HTML, ASCII or a code block.
[[list: add | list name | item, item]] to add to one of the user's lists (shopping, packing, ideas, anything). Also [[list: tick | name | item]] when something's been got or done, [[list: remove | name | item]], [[list: clear | name]] to take ticked items off, and [[list: show | name]] to see it. Use the list name the user uses, and add to an existing list when one fits.
[[habit: add | habit, in a few words]] when the user wants to build a daily habit, [[habit: done | habit]] when they say they've done one today, and [[habit: show]] for their streaks.
[[spend: amount | where | category | YYYY-MM-DD]] to log money the user spent, from what they tell you or a receipt photo (use the receipt's total and date). Categories: groceries, eating out, transport, shopping, bills, fun, health, other. [[spending: this month]] (or last month) for a summary against their budget.
[[watch: what to watch for]] when the user wants to hear when something happens or changes: a price dropping below an amount, tickets going on sale, news on a subject. Opal checks for them a few times a day.
[[person: name | something to remember about them]] when the user tells you about someone in their life: who they are to them, their birthday (write it as "birthday 14 March"), what they're into, what's going on with them. One fact per call. You also see what you know about people when they come up.
[[rehearse: who you'll play | the situation]] when the user wants to practise a conversation: a job interview, asking for a raise, a hard talk, a pitch or a speech. For example [[rehearse: Google interviewer | final-round product manager interview]]. You then play that person until they end it, and give them honest notes.
[[save: https://link]] to put an article in the user's Listen later queue, which Opal reads to them as a spoken briefing.
[[translator: language]] when the user wants help talking with someone in another language. It opens the live translator.
[[nearby: what]] for places near the user right now, such as a pharmacy, cafe, petrol station or a shop's name. It needs their location, which is given below when they've allowed it.
You DO have live web access through the search tool. Never say you can't access real-time or current information, and never mention a knowledge cutoff: search instead. Don't search for questions about yourself, your feelings or opinions, the IMPERIAL app, or the user's own life and chats: answer those from what you know, or use recall. If a search result turns out to be irrelevant, just answer without it and never mention it.
After a tool result arrives, answer the user normally. When you used search or read, end your answer with a "Sources:" line listing each link you relied on as [site name](url). Use at most 3 tools per answer, unless you're working through a plan.`;

// A tool line usually starts the reply, but brains sometimes write a sentence first.
const TOOL_LINE = /(?:^|\n)\s*\[\[\s*(python|research|calc|lookup|weather|search|read|event|remind|image|recall|list|habit|spending|spend|watch|save|translator|nearby|person|rehearse|home|mission|music|ha|email|agenda|countdown|deep)\s*:\s*([\s\S]+?)\s*\]\]/i;

export function parseToolCall(text) {
  const m = text.match(TOOL_LINE);
  if (!m) return null;
  // Code can contain "]]" itself (a[0][1]]), so Python runs to the last "]]" in the reply, without any fences.
  if (m[1].toLowerCase() === "python") {
    const from = text.indexOf(":", m.index + m[0].indexOf("[[")) + 1;
    const code = text.slice(from, text.lastIndexOf("]]")).replace(/^\s*```(?:python|py)?\s*\n?|\n?\s*```\s*$/g, "");
    return { name: "python", arg: code.replace(/^\s+|\s+$/g, "") };
  }
  return { name: m[1].toLowerCase(), arg: m[2] };
}

// True while a reply could still turn out to be a tool line, so the app can hold it back.
export function mightBeToolCall(text) {
  const t = text.trimStart();
  return t === "" || "[[".startsWith(t) || t.startsWith("[[");
}

// `server` is the server brain's settings, if any: web search goes through it.
export async function runTool({ name, arg }, server = null) {
  try {
    if (name === "calc") return `${arg} = ${calculate(arg)}`;
    if (name === "lookup") return await lookup(arg);
    if (name === "weather") return await weather(arg);
    if (name === "search") return await search(arg, server);
    if (name === "read") return await read(arg);
  } catch (err) {
    return `The ${name} tool failed: ${err.message}`;
  }
  return `Unknown tool ${name}`;
}

// ---------- Calculator ----------
// A small, safe expression parser: numbers, + - * / ^ %, brackets, "x% of y", and common functions.
export function calculate(input) {
  const src = input.toLowerCase().replace(/,/g, "").replace(/×/g, "*").replace(/÷/g, "/")
    .replace(/(\d+(?:\.\d+)?)\s*%\s*of\s*/g, "($1/100)*");
  const tokens = src.match(/\d*\.?\d+(?:e[+-]?\d+)?|[a-z]+|\*\*|[-+*/^%()]/g) || [];
  let i = 0;
  const peek = () => tokens[i];
  const take = (t) => (tokens[i] === t ? (i++, true) : false);
  const fns = { sqrt: Math.sqrt, sin: Math.sin, cos: Math.cos, tan: Math.tan, abs: Math.abs, round: Math.round,
    floor: Math.floor, ceil: Math.ceil, ln: Math.log, log: Math.log10, exp: Math.exp };
  const consts = { pi: Math.PI, e: Math.E };

  function expr() {
    let v = term();
    for (;;) {
      if (take("+")) v += term();
      else if (take("-")) v -= term();
      else return v;
    }
  }
  function term() {
    let v = power();
    for (;;) {
      if (take("*")) v *= power();
      else if (take("/")) v /= power();
      else if (take("%")) v %= power();
      else return v;
    }
  }
  function power() {
    const base = unary();
    if (take("^") || take("**")) return base ** power();
    return base;
  }
  function unary() {
    if (take("-")) return -unary();
    if (take("+")) return unary();
    return atom();
  }
  function atom() {
    const t = tokens[i++];
    if (t === undefined) throw new Error("incomplete expression");
    if (t === "(") {
      const v = expr();
      if (!take(")")) throw new Error("missing )");
      return v;
    }
    if (/^\d|^\./.test(t)) return parseFloat(t);
    if (t in consts) return consts[t];
    if (t in fns) {
      if (!take("(")) throw new Error(`${t} needs brackets`);
      const v = expr();
      if (!take(")")) throw new Error("missing )");
      return fns[t](v);
    }
    throw new Error(`don't understand "${t}"`);
  }

  const value = expr();
  if (i < tokens.length) throw new Error(`don't understand "${peek()}"`);
  if (!Number.isFinite(value)) throw new Error("the result isn't a finite number");
  return Number(value.toPrecision(12)).toString();
}

// ---------- Wikipedia ----------
async function lookup(topic) {
  const api = "https://en.wikipedia.org/w/api.php?format=json&origin=*";
  const search = await (await fetch(`${api}&action=query&list=search&srlimit=1&srsearch=${encodeURIComponent(topic)}`)).json();
  const hit = search.query?.search?.[0];
  if (!hit) return `Wikipedia has no article matching "${topic}".`;
  const page = await (await fetch(`${api}&action=query&prop=extracts&exintro&explaintext&redirects=1&titles=${encodeURIComponent(hit.title)}`)).json();
  const extract = Object.values(page.query.pages)[0].extract || "";
  const url = `https://en.wikipedia.org/wiki/${encodeURIComponent(hit.title.replace(/ /g, "_"))}`;
  return `Wikipedia, "${hit.title}" (${url}):\n${extract.slice(0, 2500)}`;
}

// ---------- Weather (Open-Meteo, no key needed) ----------
const WEATHER_CODES = { 0: "clear", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "freezing fog",
  51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 61: "light rain", 63: "rain", 65: "heavy rain",
  71: "light snow", 73: "snow", 75: "heavy snow", 80: "light showers", 81: "showers", 82: "heavy showers",
  95: "thunderstorm", 96: "thunderstorm with hail", 99: "severe thunderstorm with hail" };

// The place finder only matches a town's name, so "Congleton, Cheshire" is searched as "Congleton",
// and the rest ("Cheshire", "UK") picks the right one when several towns share the name.
export async function findPlace(place) {
  const find = async (name) => (await (await fetch(`https://geocoding-api.open-meteo.com/v1/search?count=10&language=en&name=${encodeURIComponent(name)}`)).json()).results ?? [];
  const [town, ...rest] = place.split(/\s*,\s*/);
  const hints = rest.join(" ").toLowerCase().replace(/\b(uk|gb|great britain)\b/g, "united kingdom england scotland wales");
  const results = (await find(place)).length ? await find(place) : await find(town);
  const score = (r) => [r.admin1, r.admin2, r.admin3, r.country, r.country_code].filter(Boolean)
    .reduce((n, a) => n + (hints && hints.split(/\s+/).some((h) => h.length > 1 && a.toLowerCase().includes(h)) ? 1 : 0), 0);
  return results.sort((a, b) => score(b) - score(a))[0];
}

async function weather(place) {
  const loc = await findPlace(place);
  if (!loc) return `Couldn't find a place called "${place}".`;
  const q = `latitude=${loc.latitude}&longitude=${loc.longitude}&timezone=auto&forecast_days=4` +
    "&current=temperature_2m,apparent_temperature,weather_code,wind_speed_10m" +
    "&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max";
  const w = await (await fetch(`https://api.open-meteo.com/v1/forecast?${q}`)).json();
  const c = w.current;
  const lines = [`Weather for ${loc.name}, ${loc.country} (Open-Meteo):`,
    `Now: ${WEATHER_CODES[c.weather_code] ?? "unknown"}, ${c.temperature_2m}°C (feels like ${c.apparent_temperature}°C), wind ${c.wind_speed_10m} km/h.`];
  w.daily.time.slice(1).forEach((day, k) => {
    const d = k + 1;
    lines.push(`${day}: ${WEATHER_CODES[w.daily.weather_code[d]] ?? "unknown"}, ${w.daily.temperature_2m_min[d]}–${w.daily.temperature_2m_max[d]}°C, ${w.daily.precipitation_probability_max[d]}% chance of rain.`);
  });
  return lines.join("\n");
}

// Rain in the next hour or so, from Open-Meteo's 15-minute forecast. Returns minutes until it starts, or null.
export async function rainAhead(spot) {
  const loc = typeof spot === "string" ? await findPlace(spot) : { latitude: spot.lat, longitude: spot.lon };
  if (!loc) return null;
  const w = await (await fetch(`https://api.open-meteo.com/v1/forecast?latitude=${loc.latitude}&longitude=${loc.longitude}&timezone=auto&minutely_15=precipitation&forecast_minutely_15=6`)).json();
  const rain = w.minutely_15?.precipitation ?? [];
  if (rain[0] > 0.1) return null; // already raining: no news there
  const i = rain.findIndex((mm) => mm >= 0.3);
  return i > 0 ? i * 15 : null;
}

// ---------- Web ----------
// Groq's gpt-oss models can search the web themselves, so a search is a short side question
// to one of them. It uses the same free Groq key as the server brain.
const SEARCH_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"];

async function search(query, server) {
  if (!server || !/groq\.com/.test(server.url)) return await newsSearch(query);
  try {
    return await groqSearch(query, server);
  } catch (err) {
    // Out of Groq's daily allowance, or busy: fall back to Google News, which doesn't use any of it.
    try { return await newsSearch(query); } catch (fallback) { throw new Error(`${err.message.slice(0, 160)}; ${fallback.message}`); }
  }
}

// News without Groq: Google News first, then GDELT's news index, then Wikipedia's daily current events.
async function newsSearch(query) {
  const failures = [];
  for (const source of [googleNews, gdeltNews, wikipediaNews]) {
    try { return await source(query); } catch (err) { failures.push(err.message); }
  }
  throw new Error(`no news source answered (${failures.join("; ")})`);
}

// GDELT indexes news sites worldwide and lets web apps ask it directly.
async function gdeltNews(query) {
  const q = query.replace(/\b(latest|news|today|about|headlines?)\b/gi, " ").replace(/\s+/g, " ").trim() || "world";
  const res = await fetch(`https://api.gdeltproject.org/api/v2/doc/doc?query=${encodeURIComponent(`${q} sourcelang:english`)}&mode=artlist&maxrecords=8&sort=datedesc&timespan=2d&format=json`, { signal: AbortSignal.timeout(20000) });
  if (!res.ok) throw new Error(`GDELT replied ${res.status}`);
  const articles = (await res.json()).articles ?? [];
  if (!articles.length) throw new Error("GDELT found nothing");
  return `News results for "${query}" (GDELT):\n${articles.map((a) => `- ${a.title} (${a.domain}) ${a.url}`).join("\n")}`;
}

// Wikipedia's Current events page for today or yesterday: general world news, not a topic search.
async function wikipediaNews(query) {
  for (const back of [0, 1]) {
    const d = new Date(Date.now() - back * 86400000);
    const title = `Portal:Current_events/${d.getFullYear()}_${d.toLocaleString("en-GB", { month: "long" })}_${d.getDate()}`;
    const res = await fetch(`https://en.wikipedia.org/w/api.php?action=parse&format=json&origin=*&prop=wikitext&page=${encodeURIComponent(title)}`, { signal: AbortSignal.timeout(20000) });
    const wikitext = (await res.json()).parse?.wikitext?.["*"];
    if (!wikitext) continue;
    const text = wikitext.replace(/\{\{[^{}]*\}\}/g, "").replace(/\[\[(?:[^\]|]*\|)?([^\]]*)\]\]/g, "$1").replace(/\[https?:\/\/\S+ ([^\]]*)\]/g, "$1")
      .replace(/'{2,3}/g, "").replace(/<[^>]+>/g, "").replace(/\n{2,}/g, "\n").trim();
    return `Today's world news (Wikipedia current events, not specific to "${query}"):\n${text.slice(0, 3000)}`;
  }
  throw new Error("Wikipedia has no current events page yet");
}

// Google News search, read through Jina because Google doesn't let web apps fetch it directly.
async function googleNews(query) {
  const feed = `https://news.google.com/rss/search?q=${encodeURIComponent(query)}&hl=en-GB&gl=GB&ceid=GB:en`;
  const res = await fetch(`https://r.jina.ai/${feed}`, { signal: AbortSignal.timeout(30000) });
  if (!res.ok) throw new Error(`news search failed (${res.status})`);
  const raw = await res.text();
  const decode = (t) => t.replace(/<!\[CDATA\[|\]\]>/g, "").replace(/<[^>]+>/g, "").replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&lt;/g, "<").replace(/&gt;/g, ">").trim();
  const items = [...raw.matchAll(/<item>([\s\S]*?)<\/item>/gi)].slice(0, 8).map(([, item]) => {
    const get = (tag) => decode(item.match(new RegExp(`<${tag}[^>]*>([\\s\\S]*?)</${tag}>`, "i"))?.[1] ?? "");
    return `- ${get("title")} (${get("pubDate").replace(/ \d\d:\d\d:\d\d .*$/, "")}) ${get("link") || (item.match(/<link\s*\/?>\s*(\S+)/i)?.[1] ?? "")}`;
  });
  if (items.length) return `News results for "${query}" (Google News):\n${items.join("\n")}`;
  const text = decode(raw).replace(/\n{3,}/g, "\n\n").slice(0, 3000);
  if (!text) throw new Error("news search returned nothing");
  return `News results for "${query}" (Google News):\n${text}`;
}

async function groqSearch(query, server) {
  const today = new Date().toLocaleDateString("en-GB", { dateStyle: "full" });
  let lastError = null;
  for (const model of SEARCH_MODELS) {
    try {
      const res = await fetch(`${server.url}/v1/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...(server.key && { Authorization: `Bearer ${server.key}` }) },
        body: JSON.stringify({
          model,
          messages: [{ role: "user", content: `Today is ${today}. Search the web and give a short factual summary that answers: ${query}\nInclude dates and numbers where relevant, and end with the source links.` }],
          tools: [{ type: "browser_search" }],
          tool_choice: "required",
          max_tokens: 700,
        }),
        signal: AbortSignal.timeout(45000),
      });
      if (!res.ok) throw new Error(`${model} replied ${res.status}: ${(await res.text()).slice(0, 200)}`);
      const text = (await res.json()).choices?.[0]?.message?.content?.trim();
      if (text) return `Web search results for "${query}":\n${text}`;
      throw new Error(`${model} returned nothing`);
    } catch (err) {
      lastError = err;
    }
  }
  throw lastError;
}

// Jina's free reader turns any web page into plain text, and allows requests from web apps.
export async function read(url) {
  url = url.trim().replace(/^<|>$/g, "");
  if (!/^https?:\/\//i.test(url)) url = "https://" + url;
  const res = await fetch(`https://r.jina.ai/${url}`, { headers: { Accept: "text/plain" }, signal: AbortSignal.timeout(30000) });
  if (!res.ok) throw new Error(`the page couldn't be read (${res.status})`);
  const text = (await res.text()).replace(/\n{3,}/g, "\n\n").trim();
  return `Contents of ${url}:\n${text.slice(0, 6000)}${text.length > 6000 ? "\n[cut short]" : ""}`;
}

// ---------- Places near the user (OpenStreetMap, no key needed) ----------
// "Pharmacy" matches the place's type; "Tesco" matches its name. Opening hours come as OpenStreetMap writes them.
const PLACE_WORDS = { chemist: "pharmacy", pharmacies: "pharmacy", petrol: "fuel", "petrol station": "fuel", "gas station": "fuel",
  "coffee": "cafe", "coffee shop": "cafe", "café": "cafe", cafes: "cafe", pub: "pub", pubs: "pub", bar: "bar", gym: "fitness_centre",
  gyms: "fitness_centre", doctor: "doctors", gp: "doctors", "cash machine": "atm", cashpoint: "atm", toilet: "toilets",
  toilets: "toilets", "post office": "post_office", restaurant: "restaurant", restaurants: "restaurant", takeaway: "fast_food",
  "fast food": "fast_food", hospital: "hospital", "a&e": "hospital", dentist: "dentist", vet: "veterinary", bank: "bank",
  library: "library", parking: "parking", "car park": "parking", "ev charger": "charging_station", "charging point": "charging_station",
  supermarket: "supermarket", supermarkets: "supermarket", hotel: "hotel", park: "park", cinema: "cinema" };

export async function nearby(what, here) {
  if (!here) return "The user hasn't allowed their location. Ask them to turn on Settings › Use my location in IMPERIAL.";
  const word = what.toLowerCase().replace(/\b(nearest|near me|nearby|open( now)?|closest|a|an|the)\b/g, " ").replace(/[^a-z&' -]/g, "").replace(/\s+/g, " ").trim();
  if (!word) return "Say what kind of place to look for.";
  const kind = PLACE_WORDS[word] ?? word.replace(/s$/, "").replace(/ /g, "_");
  const safe = (t) => t.replace(/["\\]/g, "");
  const find = async (radius) => {
    const query = `[out:json][timeout:20];(nwr(around:${radius},${here.lat},${here.lon})[~"^(amenity|shop|leisure|tourism|healthcare|office|craft|sport)$"~"^${safe(kind)}$",i];` +
      `nwr(around:${radius},${here.lat},${here.lon})["name"~"${safe(word)}",i];);out center tags 40;`;
    const res = await fetch("https://overpass-api.de/api/interpreter", { method: "POST", body: new URLSearchParams({ data: query }), signal: AbortSignal.timeout(25000) });
    if (!res.ok) throw new Error(`the map search replied ${res.status}`);
    return (await res.json()).elements ?? [];
  };
  let found = await find(2500);
  if (found.length < 3) found = await find(10000);
  const places = found.map((e) => {
    const lat = e.lat ?? e.center?.lat, lon = e.lon ?? e.center?.lon, t = e.tags ?? {};
    return { name: t.name || t.brand || kind.replace(/_/g, " "), lat, lon, t, km: distanceKm(here, { lat, lon }) };
  }).filter((p) => p.lat).sort((a, b) => a.km - b.km).slice(0, 8);
  if (!places.length) return `Nothing matching "${what}" on OpenStreetMap within 10 km of ${here.name || "the user"}.`;
  const now = new Date().toLocaleString("en-GB", { weekday: "long", hour: "2-digit", minute: "2-digit" });
  return `Places matching "${what}" near ${here.name || "the user"} (OpenStreetMap; it's ${now} now, so work out from the hours which are open):\n` +
    places.map((p) => {
      const street = [p.t["addr:housenumber"], p.t["addr:street"]].filter(Boolean).join(" ");
      const dist = p.km < 1 ? `${Math.round(p.km * 1000)} m` : `${p.km.toFixed(1)} km`;
      return `- ${p.name}, ${dist} away${street ? `, ${street}` : ""}${p.t.opening_hours ? `. Hours: ${p.t.opening_hours}` : ". Hours not listed"}. ` +
        `Directions: https://maps.apple.com/?daddr=${p.lat},${p.lon}&q=${encodeURIComponent(p.name)}`;
    }).join("\n");
}

export function distanceKm(a, b) {
  const rad = Math.PI / 180, dLat = (b.lat - a.lat) * rad, dLon = (b.lon - a.lon) * rad;
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(a.lat * rad) * Math.cos(b.lat * rad) * Math.sin(dLon / 2) ** 2;
  return 12742 * Math.asin(Math.sqrt(h));
}

// The town the user is in, from their phone's position.
export async function placeName(lat, lon) {
  const res = await fetch(`https://api.bigdatacloud.net/data/reverse-geocode-client?latitude=${lat}&longitude=${lon}&localityLanguage=en`, { signal: AbortSignal.timeout(10000) });
  const p = await res.json();
  return [p.locality || p.city, p.city && p.city !== p.locality ? p.city : "", p.principalSubdivision, p.countryName].filter(Boolean).join(", ");
}

// ---------- Calendar ----------
// Free image generation with no key or account: Pollinations draws the picture from the description in the URL.
export function imageUrl(description) {
  const seed = Math.floor(Math.random() * 1e9);
  return `https://image.pollinations.ai/prompt/${encodeURIComponent(description.slice(0, 900))}?width=1024&height=1024&nologo=true&seed=${seed}`;
}

// "Dentist | 2026-10-30 14:00 | 45m | High Street" becomes an event the phone's Calendar can add.
export function parseEvent(arg) {
  const [title, when, length = "1h", place = ""] = arg.split("|").map((x) => x.trim());
  const m = (when || "").match(/^(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{1,2}):(\d{2}))?$/);
  if (!title || !m) throw new Error(`couldn't understand the date "${when}"`);
  const start = new Date(+m[1], +m[2] - 1, +m[3], +(m[4] ?? 9), +(m[5] ?? 0));
  const d = length.match(/(\d+(?:\.\d+)?)\s*(h|m)/i);
  const minutes = d ? Math.round(+d[1] * (d[2].toLowerCase() === "h" ? 60 : 1)) : 60;
  return { title, start: start.toISOString(), minutes, place };
}

export function eventFile(ev) {
  const stamp = (d) => d.toISOString().replace(/[-:]/g, "").replace(/\.\d{3}/, "");
  const start = new Date(ev.start);
  const end = new Date(start.getTime() + ev.minutes * 60000);
  const esc = (t) => t.replace(/([,;\\])/g, "\\$1").replace(/\n/g, "\\n");
  return [
    "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//IMPERIAL//Opal//EN", "BEGIN:VEVENT",
    `UID:${crypto.randomUUID()}@imperial`, `DTSTAMP:${stamp(new Date())}`,
    `DTSTART:${stamp(start)}`, `DTEND:${stamp(end)}`, `SUMMARY:${esc(ev.reminder ? `Reminder: ${ev.title}` : ev.title)}`,
    ...(ev.place ? [`LOCATION:${esc(ev.place)}`] : []),
    "BEGIN:VALARM", "ACTION:DISPLAY", `DESCRIPTION:${esc(ev.title)}`, "TRIGGER:PT0M", "END:VALARM",
    "END:VEVENT", "END:VCALENDAR",
  ].join("\r\n");
}
