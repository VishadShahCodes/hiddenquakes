"use strict";

const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const COLOR = { hidden: css("--lava"), listed: css("--ice"), missed: css("--miss") };
const HAWAII = { timeZone: "Pacific/Honolulu" };
const clock = new Intl.DateTimeFormat("en-US", { ...HAWAII, hour: "numeric", minute: "2-digit" });
const day = new Intl.DateTimeFormat("en-US", { ...HAWAII, month: "short", day: "numeric" });
const NS = "http://www.w3.org/2000/svg";

const map = L.map("map", { zoomControl: false, minZoom: 8, maxZoom: 13 }).setView([19.5, -155.45], 9);
L.control.zoom({ position: "topright" }).addTo(map);
const RELIEF = [[17.978733, -157.148438], [20.961440, -153.632812]]; // printed by tools/make_relief.py
L.imageOverlay("relief.webp", RELIEF, {
  attribution: 'Relief: <a href="https://registry.opendata.aws/terrain-tiles/">Terrain Tiles</a> (USGS, NOAA)',
}).addTo(map);
map.setMaxBounds(RELIEF);
const layer = L.layerGroup().addTo(map);

let data = null;
let hours = 24;
let selected = null;
const marks = new Map();

const kind = (q) => (q.missed ? "missed" : q.official ? "listed" : "hidden");
const magnitude = (q) => (q.mag == null ? "small" : `M ${q.mag.toFixed(1)}`);
const radius = (q) => 4 + 3.2 * Math.max(0, Math.min(5, q.mag ?? 0.4));

function el(tag, attrs = {}, ...children) {
  const svg = ["svg", "path", "line", "circle", "text", "g", "rect"].includes(tag);
  const node = svg ? document.createElementNS(NS, tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...children);
  return node;
}

/** A rough "near X" from the closest named place. Good enough to orient a reader. */
const PLACES = [
  ["Pāhala", 19.203, -155.479], ["Kīlauea summit", 19.407, -155.283], ["Mauna Loa summit", 19.475, -155.608],
  ["Hilo", 19.707, -155.085], ["Kailua-Kona", 19.64, -155.996], ["Pāhoa", 19.494, -154.945],
  ["Waimea", 20.023, -155.672], ["Ocean View", 19.069, -155.765], ["Nāʻālehu", 19.061, -155.586],
  ["Mauna Kea", 19.821, -155.468], ["Kalapana", 19.361, -154.967], ["Kapaʻau", 20.234, -155.802],
  ["Captain Cook", 19.497, -155.922], ["Volcano village", 19.43, -155.234],
];
const LABELLED = new Set(["Hilo", "Kailua-Kona", "Pāhala", "Waimea", "Mauna Loa summit", "Mauna Kea", "Kīlauea summit"]);
function place(q) {
  let best = null;
  for (const [name, lat, lon] of PLACES) {
    const km = Math.hypot((q.lat - lat) * 111.2, (q.lon - lon) * 104.8);
    if (!best || km < best.km) best = { name, km };
  }
  return best.km < 4 ? best.name : `${Math.round(best.km)} km from ${best.name}`;
}

function visible() {
  const from = Date.parse(data.updated) - hours * 3600e3;
  const ours = data.quakes.filter((q) => Date.parse(q.time) >= from);
  const missed = data.missed.filter((q) => Date.parse(q.time) >= from).map((q) => ({ ...q, missed: true }));
  return [...ours, ...missed].sort((a, b) => (a.time < b.time ? 1 : -1));
}

function draw() {
  const shown = visible();
  layer.clearLayers();
  marks.clear();
  for (const s of data.stations) {
    L.marker([s.lat, s.lon], {
      interactive: false, keyboard: false,
      icon: L.divIcon({ className: "", html: '<i class="tri" style="display:block;opacity:.55"></i>', iconSize: [12, 9] }),
    }).addTo(layer);
  }
  for (const [name, lat, lon] of PLACES.filter(([n]) => LABELLED.has(n))) {
    L.marker([lat, lon], {
      interactive: false, keyboard: false,
      icon: L.divIcon({ className: "town", html: name, iconSize: null }),
    }).addTo(layer);
  }
  for (const q of [...shown].sort((a, b) => (b.mag ?? 0) - (a.mag ?? 0))) {
    const c = COLOR[kind(q)];
    const m = L.circleMarker([q.lat, q.lon], {
      radius: radius(q), color: c, weight: 1.75, fillColor: c,
      fillOpacity: q.missed ? 0 : 0.3, dashArray: q.missed ? "3 4" : null,
    }).addTo(layer);
    m.on("click", () => select(q.id));
    marks.set(q.id, m);
  }

  const hidden = shown.filter((q) => kind(q) === "hidden").length;
  const listed = shown.length - hidden;
  const span = hours === 24 ? "the last 24 hours" : `the last ${hours / 24} days`;
  $("summary").replaceChildren(
    el("b", {}, `${hidden} quakes`), ` in ${span} that are not on the USGS list, and ${listed} that are. `,
    `Updated ${day.format(Date.parse(data.updated))}, ${clock.format(Date.parse(data.updated))} Hawaii time.`,
  );

  $("quakes").replaceChildren(...shown.map((q) => {
    const t = Date.parse(q.time);
    const b = el("button", { class: kind(q), "data-id": q.id, "aria-current": q.id === selected },
      el("span", { class: "mag" }, magnitude(q)), el("span", {}, place(q)),
      el("small", {}, `${hours > 24 ? `${day.format(t)}, ` : ""}${clock.format(t)}`));
    b.addEventListener("click", () => select(q.id, true));
    return el("li", {}, b);
  }));
  strip(shown);
  if (selected && !shown.some((q) => q.id === selected)) clearDetail();
  else if (selected) highlight();
}

/** Every quake as a line: when it happened and how big it was. */
function strip(shown) {
  const svg = $("strip"), W = svg.clientWidth || 900, H = 72, base = 50;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const end = Date.parse(data.updated), start = end - hours * 3600e3;
  const x = (t) => ((t - start) / (end - start)) * W;
  const nodes = [el("line", { x1: 0, x2: W, y1: base, y2: base, stroke: css("--line") })];
  const step = (hours === 24 ? 4 : hours === 72 ? 12 : 48) * 3600e3;
  for (let t = Math.ceil(start / step) * step; t < end; t += step) {
    if (x(t) < 24 || x(t) > W - 40) continue;
    nodes.push(el("text", { x: x(t), y: H - 6, "text-anchor": "middle" }, hours === 24 ? clock.format(t) : day.format(t)));
  }
  for (const q of shown) {
    const h = 8 + 9 * Math.max(0, Math.min(4.4, q.mag ?? 0.4)), px = x(Date.parse(q.time));
    const line = el("line", { x1: px, x2: px, y1: base, y2: base - h, stroke: COLOR[kind(q)], "stroke-width": q.id === selected ? 4 : 2 });
    line.addEventListener("click", () => select(q.id, true));
    line.style.cursor = "pointer";
    nodes.push(line);
  }
  svg.setAttribute("aria-label", `${shown.length} quakes over the selected period`);
  svg.replaceChildren(...nodes);
}

function highlight() {
  for (const [id, m] of marks) {
    m.setStyle({ weight: id === selected ? 4 : 1.75 });
    if (id === selected) m.bringToFront();
  }
  for (const b of $("quakes").querySelectorAll("button")) {
    const on = b.dataset.id === selected;
    b.setAttribute("aria-current", on);
    if (on) {
      const box = $("quakes"), top = b.offsetTop - box.offsetTop;
      if (top < box.scrollTop || top > box.scrollTop + box.clientHeight - 44) box.scrollTop = top - box.clientHeight / 3;
    }
  }
}

function clearDetail() {
  selected = null;
  $("detail").replaceChildren(el("p", { class: "hint" }, "Pick a quake to see the ground move at the sensors that felt it."));
}

function traces(rec) {
  const W = 260, H = 38, N = rec.rate * 30; // first 30 of the 40 recorded seconds
  const rows = rec.traces.map((t) => {
    const pts = t.wave.slice(0, N).map((v, i) => `${((i / N) * W).toFixed(1)},${(H / 2 - (v / 100) * (H / 2 - 1)).toFixed(1)}`);
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", role: "img", "aria-label": `Ground motion at ${t.station}` });
    svg.append(el("path", { d: `M${pts.join("L")}`, fill: "none", stroke: css("--ink"), "stroke-width": 0.9 }));
    for (const [key, color] of [["p", COLOR.hidden], ["s", COLOR.listed]]) {
      if (t[key] == null || t[key] > 30) continue;
      const px = (t[key] / 30) * W;
      svg.append(el("line", { x1: px, x2: px, y1: 0, y2: H, stroke: color, "stroke-width": 1.6 }));
    }
    return el("div", { class: "trace" }, el("span", {}, el("b", {}, t.station), `${Math.round(t.km)} km`), svg);
  });
  const key = el("p", { class: "wavekey" });
  key.append(el("i", { style: `background:${COLOR.hidden}` }), "first wave (P) ", el("i", { style: `background:${COLOR.listed};margin-left:12px` }), "second wave (S), 30 seconds shown");
  return [...rows, key];
}

async function select(id, pan = false) {
  selected = id;
  const q = visible().find((v) => v.id === id);
  if (!q) return;
  if (pan) map.panTo([q.lat, q.lon]);
  highlight();
  strip(visible());
  const t = Date.parse(q.time);
  const status = q.missed ? "On the USGS list, but we missed it."
    : q.official ? `Also on the USGS list, as magnitude ${q.official.mag.toFixed(1)}.` : "Not on the USGS list.";
  const facts = `${day.format(t)}, ${clock.format(t)} · ${Math.round(q.depth)} km deep` + (q.missed ? "" : ` · felt by ${q.stations} sensors`);
  const head = [
    el("h3", {}, `${q.mag == null ? "Too small to measure" : `Magnitude ${q.mag.toFixed(1)}`}, ${place(q)}`),
    el("p", { class: "facts" }, facts, el("br"), status),
  ];
  $("detail").replaceChildren(...head);
  if (q.missed) return;
  try {
    const r = await fetch(`data/waves/${id}.json`);
    if (!r.ok) throw new Error(r.status);
    const rec = await r.json();
    if (selected === id) $("detail").replaceChildren(...head, ...traces(rec));
  } catch {
    if (selected === id) $("detail").append(el("p", { class: "hint" }, "The recordings for this quake could not be loaded."));
  }
}

function proof(ev, cc) {
  const pct = (v) => `${(v * 100).toFixed(v < 0.1 ? 1 : 0)}%`;
  const rows = [
    [`${ev.official_found} of ${ev.official_quakes}`, `quakes on the USGS list were also found, across ${ev.hours} random hours`],
    [String(ev.not_on_official_list), "more quakes in the same hours are not on that list"],
    [pct(ev.false_alarm_rate), "of detections are expected to be coincidences, measured by scrambling the sensor times"],
  ];
  if (cc?.not_on_list) {
    const n = cc.not_on_list;
    rows.push([`${n.confirmed_by_2_or_more} of ${n.quakes_checked}`, "unlisted quakes we could cross-check were also felt by two or more sensors the system never uses"]);
  }
  $("proof").replaceChildren(...rows.map(([a, b]) => el("div", {}, el("dt", {}, a), el("dd", {}, b))));
}

const json = (url) => fetch(url, { cache: "no-cache" }).then((r) => (r.ok ? r.json() : Promise.reject(r.status)));

async function refresh() {
  data = await json("data/live.json");
  draw();
}

for (const b of document.querySelectorAll(".filters button")) {
  b.setAttribute("aria-pressed", Number(b.dataset.hours) === hours);
  b.addEventListener("click", () => {
    hours = Number(b.dataset.hours);
    for (const o of document.querySelectorAll(".filters button")) o.setAttribute("aria-pressed", o === b);
    draw();
  });
}
addEventListener("resize", () => data && strip(visible()));

refresh().then(() => {
  const first = visible().find((q) => !q.missed && (q.stations ?? 0) >= 8);
  if (first) select(first.id);
}).catch(() => { $("summary").textContent = "The quake data could not be loaded. Try again in a few minutes."; });
setInterval(() => refresh().catch(() => {}), 10 * 60e3);
Promise.all([json("data/evaluation.json"), json("data/crosscheck.json").catch(() => null)])
  .then(([e, c]) => proof(e, c))
  .catch(() => { document.querySelector(".proof").hidden = true; });
