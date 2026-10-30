// Checks mind.js's judgement on the cases that matter most: which facts replace which, and which messages get which
// strategy. Run with: node bench/mind_test.mjs
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";

const mind = await import(`data:text/javascript,${encodeURIComponent(readFileSync(new URL("../mind.js", import.meta.url), "utf8"))}`);

const replaced = [
  ["Moved to York in September", "Lives in Leeds"],
  ["Doesn't like mushrooms any more", "Likes mushrooms on everything"],
  ["Split up with Amy", "Girlfriend is called Amy"],
  ["Seeing someone called Jess", "Split up with Amy"],
  ["Started a new job as a junior developer at Kestrel", "Works as a barista at Grindhouse"],
  ["Stopped going to the gym", "Goes to the gym"],
  ["Is vegan now", "Vegetarian"],
  ["Favourite band is Wet Leg", "Favourite band is Blur"],
  ["Quit smoking", "Smokes"],
];
const kept = [
  ["Mum lives in Stafford", "Lives in Congleton, Cheshire"],
  ["Lives in York", "Mum lives in Stafford"],
  ["Sister's boyfriend is called Tom", "Girlfriend is called Jess"],
  ["Works from home on Fridays", "Works as a developer at Kestrel"],
  ["Allergic to peanuts", "Likes Thai food"],
  ["Has a cat called Mochi", "Has a dog called Pip"],
  ["Hates horror films", "Likes Thai food"],
  ["Mum's favourite colour is blue", "Favourite colour is green"],
  ["Doesn't drink coffee after 2pm", "Drinks oat milk"],
  ["Is 29", "Has a dog who is 3"],
];
for (const [fresh, old] of replaced) assert.ok(mind.replaces(fresh, old), `"${fresh}" should replace "${old}"`);
for (const [fresh, old] of kept) assert.equal(mind.replaces(fresh, old), null, `"${fresh}" shouldn't replace "${old}"`);

let store = { facts: [], past: [] };
for (const f of ["Lives in Leeds", "Allergic to peanuts", "Moved to York"]) store = mind.noteFact(store, f, Date.parse("2026-10-01")).store;
assert.deepEqual(store.facts.map((f) => f.text), ["Allergic to peanuts", "Moved to York"]);
assert.equal(store.past[0].text, "Lives in Leeds");

const many = Array.from({ length: 40 }, (_, k) => ({ text: `Likes hobby number ${k}`, at: k }));
many.splice(20, 0, { text: "Allergic to peanuts", at: 20.5 });
const picked = mind.pickMemories(many, "fancy a satay tonight", { max: 8 });
assert.ok(picked.lines.some((l) => l.startsWith("Allergic to peanuts")), "an allergy always comes along");
assert.equal(picked.lines.length, 8);

const s = (t, o) => mind.strategyFor(t, o);
assert.equal(s("yeah fair").kind, "nod");
assert.equal(s("remind me to ring mum at 6").kind, "action");
assert.ok(s("bill's £86.40, add a 10% tip and split it 3 ways").compute);
assert.ok(s("whats the chance of getting at least one six in four rolls of a dice").compute);
assert.ok(!s("I ran 5k this morning, felt great").compute);
assert.ok(s("compare the iPhone 17 and Pixel 10 for battery life").plan);
assert.ok(s("who signed the death certificate?", { files: true }).verify);
assert.ok(!s("how are you doing today?").verify);

console.log("mind.js: all checks pass");
