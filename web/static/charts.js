// Small SVG helpers. Every chart is plain SVG with a tooltip and a table twin.

const NS = "http://www.w3.org/2000/svg";

export function s(tag, attrs = {}, ...kids) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== null && v !== undefined) el.setAttribute(k, v);
  el.append(...kids.flat().filter((k) => k !== null && k !== undefined));
  return el;
}

export function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v === true) el.setAttribute(k, "");
    else if (v !== false && v !== null && v !== undefined) el.setAttribute(k, v);
  }
  el.append(...kids.flat().filter((k) => k !== null && k !== undefined && k !== false));
  return el;
}

const tip = document.getElementById("tip");
export function tooltip(el, text) {
  const show = (x, y) => {
    tip.textContent = text;
    tip.hidden = false;
    const r = tip.getBoundingClientRect();
    tip.style.left = `${Math.max(8, Math.min(x + 14, innerWidth - r.width - 8))}px`;
    tip.style.top = `${y + r.height + 22 > innerHeight ? y - r.height - 12 : y + 16}px`;
  };
  el.addEventListener("pointermove", (e) => show(e.clientX, e.clientY));
  el.addEventListener("pointerleave", () => (tip.hidden = true));
  el.setAttribute("aria-label", text.replace("\n", ". "));
  return el;
}
export const hideTip = () => (tip.hidden = true);

export const COLORS = { fusion: "var(--s1)", original: "var(--s2)", vcdr: "var(--s3)" };

export function legend(items) {
  return h("div", { class: "legend" }, items.map(([label, color]) => h("span", {}, h("i", { style: `background:${color}` }), label)));
}

/** Dots with intervals, one row per hospital and series. rows: [{name, note, points: [{v, lo, hi, color, label}]}] */
export function dotPlot(rows, { min = 0.4, max = 1, ref = null, refLabel = "", fmt = (v) => v.toFixed(2), label }) {
  const phone = innerWidth < 720, W = phone ? 360 : 1000, left = phone ? 14 : 250, right = phone ? 16 : 30, lane = 21, pad = phone ? 14 : 20;
  const head = phone ? 42 : 0; // On a phone, the names go above the dots.
  let y = 14;
  const x = (v) => left + ((Math.max(min, Math.min(max, v)) - min) / (max - min)) * (W - left - right);
  const g = s("g");
  const heights = rows.map((r) => r.points.length * lane + pad + head);
  const H = heights.reduce((a, b) => a + b, y) + 28;
  const ticks = [];
  for (let t = min; t <= max + 1e-9; t += 0.1) ticks.push(+t.toFixed(2));
  for (const t of ticks) g.append(s("line", { x1: x(t), x2: x(t), y1: 6, y2: H - 26, stroke: "var(--line)" }), s("text", { x: x(t), y: H - 6, "text-anchor": "middle" }, fmt(t)));
  if (ref !== null) g.append(s("line", { x1: x(ref), x2: x(ref), y1: 6, y2: H - 26, stroke: "var(--soft)", "stroke-width": 1.5, "stroke-dasharray": "5 4" }), s("text", { x: x(ref) + 7, y: 12 }, refLabel));
  rows.forEach((r, i) => {
    const names = y + pad / 2, top = names + head;
    g.append(s("text", { x: 0, y: names + lane * 0.72, class: "strong" }, r.name));
    if (r.note) g.append(s("text", { x: 0, y: names + lane * 0.72 + 18 }, r.note));
    r.points.forEach((p, k) => {
      const cy = top + lane * (k + 0.5);
      const row = s("g", {}, s("rect", { x: left, y: cy - lane / 2, width: W - left - right, height: lane, fill: "transparent" }));
      if (p.lo !== undefined) row.append(s("line", { x1: x(p.lo), x2: x(p.hi), y1: cy, y2: cy, stroke: p.color, "stroke-width": 2.5, "stroke-linecap": "round" }));
      row.append(s("circle", { cx: x(p.v), cy, r: 6.5, fill: p.color, stroke: "var(--page)", "stroke-width": 2 }));
      if (p.show) row.append(s("text", { x: x(p.hi ?? p.v) + 12, y: cy + 5, class: "strong", ...(x(p.hi ?? p.v) > W - right - 50 ? { x: x(p.lo ?? p.v) - 12, "text-anchor": "end" } : {}) }, fmt(p.v)));
      g.append(tooltip(row, `${r.name}\n${p.label}: ${fmt(p.v)}${p.lo !== undefined ? ` (95% interval ${fmt(p.lo)} to ${fmt(p.hi)})` : ""}`));
    });
    y += heights[i];
  });
  return h("div", { class: "chart" }, s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label }, g));
}

/** Square unit chart used for ROC curves and calibration. */
export function unitPlot({ lines = [], dots = [], xLabel, yLabel, label, diagonal = true }) {
  const S = 300, l = 38, b = 42, t = 8, r = 8;
  const x = (v) => l + v * (S - l - r), y = (v) => S - b - v * (S - b - t);
  const g = s("g");
  for (const v of [0, 0.5, 1]) {
    g.append(s("line", { x1: x(0), x2: x(1), y1: y(v), y2: y(v), stroke: "var(--line)" }), s("line", { x1: x(v), x2: x(v), y1: y(0), y2: y(1), stroke: "var(--line)" }));
    g.append(s("text", { x: x(v), y: S - b + 17, "text-anchor": "middle" }, `${v * 100}%`), s("text", { x: l - 7, y: y(v) + 4.5, "text-anchor": "end" }, v * 100));
  }
  if (diagonal) g.append(s("line", { x1: x(0), y1: y(0), x2: x(1), y2: y(1), stroke: "var(--mute)", "stroke-dasharray": "4 4" }));
  g.append(s("text", { x: x(0.5), y: S - 6, "text-anchor": "middle" }, xLabel), s("text", { x: x(0) + 4, y: t + 12, style: "display:none" }, yLabel));
  for (const q of lines) g.append(s("path", { d: "M" + q.points.map((p) => `${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join("L"), fill: "none", stroke: q.color, "stroke-width": 2.5, "stroke-linejoin": "round" }));
  for (const d of dots) g.append(tooltip(s("circle", { cx: x(d.x), cy: y(d.y), r: 6, fill: d.color, stroke: "var(--page)", "stroke-width": 2 }), d.label));
  const svg = s("svg", { viewBox: `0 0 ${S} ${S}`, role: "img", "aria-label": label }, g);
  const roc = lines.find((q) => q.hover);
  if (roc) {
    const mark = s("circle", { r: 5, fill: roc.color, stroke: "var(--page)", "stroke-width": 2, visibility: "hidden" });
    svg.append(mark);
    svg.addEventListener("pointermove", (e) => {
      const box = svg.getBoundingClientRect();
      const v = Math.max(0, Math.min(1, (((e.clientX - box.left) / box.width) * S - l) / (S - l - r)));
      const p = roc.points.reduce((a, c) => (Math.abs(c[0] - v) < Math.abs(a[0] - v) ? c : a));
      mark.setAttribute("cx", x(p[0])); mark.setAttribute("cy", y(p[1])); mark.setAttribute("visibility", "visible");
      tip.textContent = `${roc.hover}\nFinds ${Math.round(p[1] * 100)}% of glaucoma\nwith ${Math.round(p[0] * 100)}% false alarms`;
      tip.hidden = false;
      tip.style.left = `${Math.min(e.clientX + 14, innerWidth - 240)}px`; tip.style.top = `${e.clientY + 16}px`;
    });
    svg.addEventListener("pointerleave", () => { mark.setAttribute("visibility", "hidden"); hideTip(); });
  }
  return h("div", { class: "chart" }, svg);
}

export function table(head, rows, { highlight = -1 } = {}) {
  return h("div", { class: "scroll" }, h("table", {},
    h("thead", {}, h("tr", {}, head.map((c, i) => h("th", { class: i ? "r" : null, scope: "col" }, c)))),
    h("tbody", {}, rows.map((r, k) => h("tr", { class: k === highlight ? "hi" : null }, r.map((c, i) => h(i ? "td" : "th", { class: i ? "r" : null, scope: i ? null : "row" }, c ?? "")))))));
}

export const asTable = (head, rows) => h("details", {}, h("summary", {}, "Show these numbers as a table"), table(head, rows));
