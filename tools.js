// Opal's tools. The brain asks for one by replying with a line like [[lookup: Eiffel Tower]],
// the app runs it, and the result goes back to the brain so it can answer properly.

export const TOOL_GUIDE = `You have tools. To use one, reply with ONLY the tool line and nothing else:
[[calc: 17.5% of 2340]] or [[calc: (3.2^2 + 4) / 7]] for any arithmetic. Always use it rather than doing maths in your head.
[[lookup: topic]] to read Wikipedia's summary of a person, place, thing or event.
[[weather: place]] for the current weather and the next 3 days.
After a tool result arrives, answer the user normally and mention where the information came from. Use at most 3 tools per answer.`;

const TOOL_LINE = /^\s*\[\[\s*(calc|lookup|weather)\s*:\s*([\s\S]+?)\s*\]\]/i;

export function parseToolCall(text) {
  const m = text.match(TOOL_LINE);
  return m ? { name: m[1].toLowerCase(), arg: m[2] } : null;
}

// True while a reply could still turn out to be a tool line, so the app can hold it back.
export function mightBeToolCall(text) {
  const t = text.trimStart();
  return t === "" || "[[".startsWith(t) || t.startsWith("[[");
}

export async function runTool({ name, arg }) {
  try {
    if (name === "calc") return `${arg} = ${calculate(arg)}`;
    if (name === "lookup") return await lookup(arg);
    if (name === "weather") return await weather(arg);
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

async function weather(place) {
  const geo = await (await fetch(`https://geocoding-api.open-meteo.com/v1/search?count=1&name=${encodeURIComponent(place)}`)).json();
  const loc = geo.results?.[0];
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
