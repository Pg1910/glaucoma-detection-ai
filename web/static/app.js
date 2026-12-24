import { h, s, hideTip, tooltip } from "./charts.js";
import { evidencePage } from "./evidence.js";
import { methodPage } from "./method.js";

const main = document.getElementById("main");
const pct = (v) => `${Math.round(v * 100)}`;
const BRANCH = { global: "Whole retina", local: "Optic nerve", biomarker: "Measurements" };
const NEXT = {
  refer: "Refer to an ophthalmologist for a full glaucoma examination, with eye pressure and a visual field test.",
  clear: "This photograph alone gives no reason to refer. Continue routine eye checks.",
  uncertain: "The model will not decide this one. An ophthalmologist should read the photograph.",
  ungradable: "No risk score was calculated, because the photograph cannot be read reliably.",
};
const ICON = {
  refer: ["M16 3 30 28H2Z", "M16 12v8M16 23.6v.8"], clear: ["M16 2a14 14 0 1 0 0 28 14 14 0 0 0 0-28Z", "m9.5 16.5 4.5 4.5 8.5-9.5"],
  uncertain: ["M16 2 30 16 16 30 2 16Z", "M12.6 12.6a3.4 3.4 0 1 1 4.9 3.1c-1 .5-1.5 1.1-1.5 2.4M16 21.8v.7"],
  ungradable: ["M16 2a14 14 0 1 0 0 28 14 14 0 0 0 0-28Z", "m11 11 10 10M21 11 11 21"],
};
export const icon = (code) => s("svg", { viewBox: "0 0 32 32", "aria-hidden": "true" },
  s("path", { d: ICON[code][0], fill: `var(--${code})`, stroke: `var(--${code})`, "stroke-width": 2, "stroke-linejoin": "round" }),
  s("path", { d: ICON[code][1], fill: "none", stroke: "#fff", "stroke-width": 3, "stroke-linecap": "round", "stroke-linejoin": "round" }));

export async function api(path, options) {
  let r;
  try { r = await fetch(path, options); } catch { throw new Error("The analysis server is not answering. Start it again with start.bat."); }
  if (r.status === 204) return null;
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof body.detail === "string" ? body.detail : "The server did not accept this request.");
  return body;
}

/* ---------- Examine ---------- */

let prevalence = 0.2;
let eye = "";

function startStage(error) {
  const input = h("input", { type: "file", accept: "image/*", hidden: true, onchange: () => input.files[0] && analyseFile(input.files[0]) });
  const drop = h("div", { class: "drop" },
    h("h1", {}, "Add a retinal photograph to check it for glaucoma"),
    h("p", { class: "soft" }, "Drop the file here, or choose one. The optic nerve has to be visible."),
    h("fieldset", { class: "eyes" }, h("legend", {}, "Which eye?"), [["OD", "Right"], ["OS", "Left"], ["", "Not sure"]].map(([v, t]) =>
      h("label", {}, h("input", { type: "radio", name: "eye", value: v, checked: v === eye, onchange: () => (eye = v) }), t))),
    h("button", { class: "btn main", onclick: () => input.click() }, "Choose photograph"), input,
    error && h("p", { class: "err", role: "alert" }, error));
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); if (e.dataTransfer.files[0]) analyseFile(e.dataTransfer.files[0]); });
  const strip = h("div", { class: "samples" });
  const section = h("section", { "aria-labelledby": "held" , hidden: true},
    h("h2", { id: "held" }, "Or test it on patients it has never seen"),
    h("p", { class: "soft small", style: "margin:4px 0 14px" }, "They come from four collections left out of training. The confirmed diagnosis stays hidden until you ask for it."), strip);
  api("/api/samples").then((list) => {
    section.hidden = !list.length;
    strip.append(...list.map((x, i) => h("button", { onclick: () => analyseSample(x) }, h("img", { src: x.thumb, alt: "", decoding: "sync" }), `Patient ${i + 1}`)));
  }).catch(() => {});
  return h("section", { class: "stage", "aria-label": "Photograph" }, drop, section);
}

function examinePage(error) {
  main.replaceChildren(h("div", { class: "exam" }, startStage(error),
    h("section", { class: "read" },
      h("h2", {}, "What you will get"),
      h("dl", { class: "facts" },
        [["A clear answer, or none", "The model says when it is not certain, and asks for a human reading."],
          ["The optic nerve, measured", "Cup-to-disc ratio and rim thickness around the clock, drawn on the photograph."],
          ["The reasons", "What each part of the model saw, and where it looked."],
          ["A report", "One page, ready to print or attach to a referral."]].map(([a, b]) => h("div", {}, h("dt", {}, h("strong", {}, a)), h("dd", { class: "note" }, b)))))));
}

async function run(preview, request) {
  hideTip();
  const stage = main.querySelector(".stage");
  stage.replaceChildren(h("div", { class: "busy", role: "status" }, h("img", { src: preview, alt: "" }), h("p", {}, "Reading the photograph")));
  try {
    const result = await request();
    history.pushState({}, "", `/case/${result.id}`);
    showCase(result);
  } catch (e) { examinePage(e.message); }
}

function analyseFile(file) {
  const url = URL.createObjectURL(file);
  const body = new FormData();
  body.append("file", file); body.append("eye", eye); body.append("prevalence", prevalence);
  run(url, () => api("/api/analyses", { method: "POST", body })).finally(() => URL.revokeObjectURL(url));
}

function analyseSample(x) {
  const body = new FormData();
  body.append("prevalence", prevalence);
  run(x.thumb, () => api(`/api/samples/${x.id}/analyses`, { method: "POST", body }));
}

const closed = (pts, k) => (pts.length ? "M" + pts.map((p) => `${(p[0] * k).toFixed(2)},${(p[1] * k).toFixed(2)}`).join("L") + "Z" : "");
const outlines = (disc, cup, w) => s("svg", { viewBox: "0 0 100 100", class: "lines", "aria-hidden": "true" },
  s("path", { d: closed(disc, 100), fill: "none", stroke: "var(--disc)", "stroke-width": w }), s("path", { d: closed(cup, 100), fill: "none", stroke: "var(--cup)", "stroke-width": w }));

function retinaView(c) {
  const n = c.nerve;
  return h("figure", { class: "view" }, h("div", { class: "disk retina" },
    h("img", { src: c.fundus, alt: "Retinal photograph" }), c.heatmaps.global && h("img", { class: "heat", src: c.heatmaps.global, alt: "" }),
    n && outlines(n.disc_full, n.cup_full, 0.45)),
  h("figcaption", { class: "soft" }, c.risk ? "Whole retina" : "The photograph, cropped to its bright area"));
}

/** The optic nerve with its rim thickness drawn around it, read like a clock face. */
function nerveDial(c) {
  const n = c.nerve, m = n.metrics, R = 35, span = 9, full = 0.3;
  const ring = s("svg", { viewBox: "0 0 100 100", role: "img", "aria-label": `Rim thickness around the optic disc. Thinnest at ${Math.round(m.min_rim * 100)}% of the disc diameter.` });
  const at = (deg, r) => [50 + r * Math.cos((deg * Math.PI) / 180), 50 - r * Math.sin((deg * Math.PI) / 180)];
  ring.append(s("circle", { cx: 50, cy: 50, r: R, fill: "none", stroke: "#2c5963", "stroke-width": 0.4 }));
  const thin = [...n.rim].sort((a, b) => a.rim - b.rim).slice(0, 5).map((r) => r.angle);
  for (const r of n.rim) {
    const [x1, y1] = at(r.angle, R + 0.6), [x2, y2] = at(r.angle, R + 0.6 + Math.max(0.5, Math.min(1, r.rim / full) * span));
    const [x3, y3] = at(r.angle, R + 0.6 + span);
    ring.append(s("line", { x1, y1, x2: x3, y2: y3, stroke: "#1a434d", "stroke-width": 2.1 }));
    const hour = Math.round(((450 - r.angle) % 360) / 30) || 12;
    ring.append(tooltip(s("line", { x1, y1, x2, y2, stroke: thin.includes(r.angle) ? "#ff8f6b" : "var(--disc)", "stroke-width": 2.1 }),
      `Rim at ${hour} o'clock\n${Math.round(r.rim * 100)}% of the disc diameter`));
  }
  const names = c.eye === "OD" ? ["Nasal", "Temporal"] : c.eye === "OS" ? ["Temporal", "Nasal"] : null;
  ring.append(s("text", { x: 50, y: 3.6, "text-anchor": "middle" }, "Superior"), s("text", { x: 50, y: 98.6, "text-anchor": "middle" }, "Inferior"));
  if (names) ring.append(s("text", { transform: "translate(96.2 50) rotate(90)", "text-anchor": "middle" }, names[0]), s("text", { transform: "translate(3.8 50) rotate(-90)", "text-anchor": "middle" }, names[1]));
  const inner = outlines(n.disc, n.cup, 0.9);
  inner.setAttribute("style", "inset:17.5%;width:65%;height:65%");
  return h("figure", { class: "view" }, h("div", { class: "disk dial" }, h("img", { src: n.image, alt: "Optic nerve, magnified" }),
    c.heatmaps.local && h("img", { class: "heat", src: c.heatmaps.local, alt: "" }), inner, ring),
  h("figcaption", { class: "soft" }, "Optic nerve. Longer bars mean a thicker, healthier rim."));
}

function layerControls(stage, c) {
  const opts = [["lines", "Outlines"], ["photo", "Photograph"]];
  if (c.heatmaps.global) opts.push(["attention", "Model attention"]);
  stage.dataset.layer = c.nerve ? "lines" : "photo";
  const keys = {
    lines: [["Disc", "var(--disc)"], ["Cup", "var(--cup)"], ["Thinnest rim", "#ff8f6b"]], photo: [],
    attention: [["Raised the score a little", "#ffd65c", 1], ["Raised it most", "#d62846", 1]],
  };
  const key = h("div", { class: "key soft" });
  const draw = () => key.replaceChildren(...keys[stage.dataset.layer].map(([t, col, dot]) => h("span", {}, h("i", { style: `background:${col}`, class: dot ? "dot" : null }), t)));
  draw();
  return h("div", { class: "layers" }, h("div", { class: "seg", role: "radiogroup", "aria-label": "Show" }, opts.map(([v, t]) =>
    h("label", {}, h("input", { type: "radio", name: "layer", value: v, checked: v === stage.dataset.layer, onchange: () => { stage.dataset.layer = v; draw(); } }), t))), key);
}

/** Score scale with the three decision zones; the branches share the same axis below it. */
function riskScale(risk) {
  const W = 460, l = 112, r = 14, x = (v) => l + v * (W - l - r), [lo, hi] = risk.limits;
  const used = risk.branches;
  const g = s("g"), top = 26, bh = 20;
  for (const [a, b, col] of [[0, lo, "clear"], [lo, hi, "uncertain"], [hi, 1, "refer"]]) g.append(s("rect", { x: x(a), y: top, width: Math.max(0, x(b) - x(a) - 2), height: bh, fill: `var(--${col}-bg)`, rx: 3 }));
  g.append(s("text", { x: 0, y: top + 15, class: "strong" }, "All together"));
  const px = x(risk.score);
  g.append(s("path", { d: `M${px} ${top - 3}l-7 -9h14z`, fill: "var(--ink)" }), s("line", { x1: px, x2: px, y1: top - 4, y2: top + bh + 3, stroke: "var(--ink)", "stroke-width": 3 }));
  g.append(s("text", { x: Math.max(l + 12, Math.min(px, W - 16)), y: 10, "text-anchor": "middle", class: "strong" }, pct(risk.score)));
  const zones = [["Healthy", 0, lo], ["Uncertain", lo, hi], ["Glaucoma", hi, 1]];
  for (const [t, a, b] of zones) if (x(b) - x(a) > 58) g.append(s("text", { x: (x(a) + x(b)) / 2, y: top + bh + 17, "text-anchor": "middle" }, t));
  let y = top + bh + 44;
  for (const b of used) {
    g.append(s("text", { x: 0, y: y + 4.5 }, BRANCH[b.name]), s("line", { x1: x(0), x2: x(1), y1: y, y2: y, stroke: "var(--line)", "stroke-width": 1.5 }));
    if (b.used) g.append(tooltip(s("circle", { cx: x(b.probability), cy: y, r: 4 + 7 * Math.sqrt(b.weight), fill: "var(--s1)", stroke: "var(--page)", "stroke-width": 2 }), `${BRANCH[b.name]}: ${pct(b.probability)} of 100\nCounts for ${pct(b.weight)}% of the final score`));
    else g.append(s("text", { x: x(0.5), y: y + 4.5, "text-anchor": "middle", style: "paint-order:stroke;stroke:var(--page);stroke-width:8px" }, "not used"));
    y += 30;
  }
  for (const v of [0, 0.5, 1]) g.append(s("text", { x: x(v), y: y + 4, "text-anchor": v ? (v === 1 ? "end" : "middle") : "start" }, v * 100));
  return h("div", { class: "scale" }, s("svg", { viewBox: `0 0 ${W} ${y + 8}`, role: "img", "aria-label": `Glaucoma score ${pct(risk.score)} of 100. ${used.map((b) => `${BRANCH[b.name]} ${b.used ? pct(b.probability) : "not used"}`).join(", ")}.` }, g));
}

function prevalenceBlock(risk) {
  const out = h("output", {}), logit = (p) => Math.log(p / (1 - p)), z = logit(Math.min(0.999, Math.max(0.001, risk.score)));
  const presets = [["Screening camp, 3%", 0.03], ["Eye clinic, 20%", 0.2], ["Glaucoma clinic, 50%", 0.5]];
  const range = h("input", { type: "range", min: 1, max: 70, value: Math.round(prevalence * 100), "aria-label": "Share of your patients who have glaucoma, in percent" });
  const buttons = presets.map(([t, v]) => h("button", { type: "button", onclick: () => { range.value = v * 100; draw(); } }, t));
  const draw = () => {
    prevalence = range.value / 100;
    const n = Math.round(100 / (1 + Math.exp(-(z + logit(prevalence)))));
    out.replaceChildren("Of 100 such patients with this score, about ", h("b", {}, `${n}`), n === 1 ? " has glaucoma." : " have glaucoma.");
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", Math.abs(presets[i][1] - prevalence) < 0.005));
  };
  range.addEventListener("input", draw);
  draw();
  return h("section", { class: "block prev" }, h("h3", {}, "Where was this photograph taken?"), h("div", { class: "presets" }, buttons), range, out);
}

function measurements(n) {
  const m = n.metrics, f = (v) => (v === null ? "not measured" : v.toFixed(2)), r = n.reference || {};
  const rows = [["Vertical cup-to-disc ratio", f(m.vcdr), r.vcdr !== undefined ? `Larger than in ${pct(r.vcdr)}% of healthy eyes` : null],
    ["Cup area share of the disc", `${pct(m.acdr)}%`, null],
    ["Thinnest rim", `${pct(m.min_rim)}% of disc`, r.min_rim !== undefined ? `Thinner than in ${pct(1 - r.min_rim)}% of healthy eyes` : null],
    ["Inferior and superior rim", `${pct(m.rim_inferior)}% and ${pct(m.rim_superior)}%`, m.rim_inferior < m.rim_superior ? "The inferior rim is usually the thicker one. Here it is not." : null]];
  return h("section", { class: "block" }, h("h3", {}, "Optic nerve measurements"), h("dl", { class: "facts" }, rows.map(([a, b, c]) => h("div", {}, h("dt", {}, a), h("dd", {}, b), c && h("dd", { class: "note" }, c)))));
}

function truthBlock(c) {
  const box = h("div", { class: "truth" });
  const reveal = () => {
    const pos = c.truth.label === 1, code = c.decision.code;
    const right = code === "refer" ? pos : code === "clear" ? !pos : null;
    box.replaceChildren(h("p", {}, h("strong", {}, `Confirmed diagnosis: ${pos ? "glaucoma" : "healthy"}.`), ` ${right === null ? "The model asked for a human reading." : right ? "The model was right." : "The model was wrong."}`),
      h("p", { class: "small soft" }, c.truth.note));
  };
  box.append(h("p", {}, "This patient was never used in training."), h("button", { class: "btn", onclick: reveal }, "Reveal the diagnosis"));
  return box;
}

function showCase(c) {
  document.title = `${c.decision.title} | GlaucFusion`;
  setNav("/");
  const stage = h("section", { class: "stage", "aria-label": "Photograph" });
  stage.append(h("div", { class: "hold" }, h("div", { class: `views${c.nerve ? "" : " single"}` }, retinaView(c), c.nerve && nerveDial(c)), c.nerve && layerControls(stage, c)));
  const q = c.quality, code = c.decision.code;
  const read = h("section", { class: "read" },
    h("div", { class: "verdict", role: "status" }, icon(code), h("h1", { class: `t-${code}` }, c.decision.title), h("p", {}, NEXT[code]),
      c.decision.reasons.map((r) => h("p", { class: "soft" }, `${r}.`))),
    c.truth && truthBlock(c),
    c.risk && h("section", { class: "block" }, h("h3", {}, "Glaucoma score, and what each part of the model says"), riskScale(c.risk)),
    c.risk && prevalenceBlock(c.risk),
    c.nerve && measurements(c.nerve),
    h("p", { class: "small soft" }, `Image quality ${Math.round(q.score)} of 100${q.issues.length && code !== "ungradable" ? `. ${q.issues.map((i) => i.message).join(". ")}` : ""}. Read in ${(c.timing_ms.total / 1000).toFixed(1)} seconds.`),
    h("div", { class: "actions" }, h("a", { class: "btn main", href: `/api/analyses/${c.id}/report.pdf`, target: "_blank", rel: "noopener" }, "Open report"), h("a", { class: "btn", href: "/", "data-link": true }, "Check another photograph")));
  main.replaceChildren(h("div", { class: "exam" }, stage, read));
  main.focus({ preventScroll: true });
  scrollTo(0, 0);
}

/* ---------- Cases ---------- */

const NAMES = { refer: "Glaucoma suspected", clear: "No sign of glaucoma", uncertain: "Not certain", ungradable: "Retake" };

async function casesPage() {
  const list = await api("/api/analyses");
  const page = h("div", { class: "page" }, h("div", { class: "head" }, h("h1", {}, "Cases read on this computer")));
  if (!list.length) page.append(h("div", { class: "empty" }, h("p", {}, "No photographs have been checked yet."), h("a", { class: "btn main", href: "/", "data-link": true }, "Check a photograph")));
  else {
    const body = h("tbody", {}, list.map((c) => {
      const row = h("tr", {}, h("th", { scope: "row" }, h("a", { href: `/case/${c.id}`, "data-link": true }, c.label)),
        h("td", {}, h("span", { class: `tag t-${c.decision}` }, icon(c.decision), NAMES[c.decision])),
        h("td", { class: "r" }, c.score === null ? "none" : pct(c.score)), h("td", { class: "r" }, c.vcdr === null ? "none" : c.vcdr.toFixed(2)),
        h("td", {}, new Date(c.created).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })),
        h("td", { class: "r" }, h("button", { class: "btn quiet", "aria-label": `Delete ${c.label}`, onclick: async (e) => {
          const b = e.currentTarget;
          if (b.dataset.sure) { await api(`/api/analyses/${c.id}`, { method: "DELETE" }); row.remove(); if (!body.children.length) casesPage(); }
          else { b.dataset.sure = 1; b.textContent = "Delete for good"; setTimeout(() => { delete b.dataset.sure; b.textContent = "Delete"; }, 4000); }
        } }, "Delete")));
      return row;
    }));
    page.append(h("div", { class: "scroll" }, h("table", { class: "cases" }, h("thead", {}, h("tr", {}, h("th", {}, "Photograph"), h("th", {}, "Result"), h("th", { class: "r" }, "Score"), h("th", { class: "r" }, "Cup-to-disc"), h("th", {}, "Read"), h("th", {}, ""))), body)));
  }
  main.replaceChildren(page);
}

/* ---------- Routing ---------- */

function setNav(path) {
  for (const a of document.querySelectorAll(".top nav a")) a.getAttribute("href") === path ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
}

async function route() {
  hideTip();
  const path = location.pathname;
  setNav(path.startsWith("/case/") ? "/cases" : path);
  document.title = "GlaucFusion";
  try {
    if (path === "/") examinePage();
    else if (path === "/cases") await casesPage();
    else if (path.startsWith("/case/")) showCase(await api(`/api/analyses/${encodeURIComponent(path.slice(6))}`));
    else if (path === "/evidence") main.replaceChildren(evidencePage(await api("/api/evidence")));
    else if (path === "/method") main.replaceChildren(methodPage(await api("/api/evidence")));
    else main.replaceChildren(h("div", { class: "page" }, h("h1", {}, "This page does not exist"), h("p", {}, h("a", { href: "/", "data-link": true }, "Check a photograph"))));
  } catch (e) {
    main.replaceChildren(h("div", { class: "page" }, h("h1", {}, "This page could not be opened"), h("p", { role: "alert" }, e.message)));
  }
}

document.addEventListener("click", (e) => {
  const a = e.target.closest("a[data-link]");
  if (!a || e.ctrlKey || e.metaKey || e.shiftKey || e.button) return;
  e.preventDefault();
  if (a.pathname !== location.pathname) history.pushState({}, "", a.href);
  route();
  scrollTo(0, 0);
});
addEventListener("popstate", route);
// A photograph dropped outside the target must not replace the page.
for (const t of ["dragover", "drop"]) addEventListener(t, (e) => e.preventDefault());

const engine = document.getElementById("engine");
api("/api/health").then((x) => (engine.textContent = `Ready on ${x.device.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")}`))
  .catch(() => { engine.textContent = "Server not answering"; engine.classList.add("bad"); });
route();
