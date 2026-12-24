import { h, dotPlot, unitPlot, legend, table, asTable, COLORS } from "./charts.js";

const PLACE = { PAPILA: "Murcia, Spain", HYGD: "Hadera, Israel", "DRISHTI-GS": "Madurai, India", "REFUGE-val": "China" };
const NAME = { PAPILA: "PAPILA", HYGD: "HYGD", "DRISHTI-GS": "Drishti-GS", "REFUGE-val": "REFUGE validation" };
const f2 = (v) => (v === null || v === undefined || Number.isNaN(v) ? "none" : v.toFixed(2));
const f3 = (v) => (v === null || v === undefined || Number.isNaN(v) ? "none" : v.toFixed(3));
const pc = (v) => (v === null || v === undefined || Number.isNaN(v) ? "none" : `${Math.round(v * 100)}%`);
const range = (ci) => `${pc(ci[0])} to ${pc(ci[1])}`;
const PARTS = {
  branch_global: "Whole-retina branch alone", branch_local: "Optic-nerve branch alone", branch_biomarker: "Measurements alone",
  vcdr_only: "Vertical cup-to-disc ratio alone", original_eomt_as_written: "First version (EoMT), as written", original_eomt_repaired: "First version (EoMT), bugs fixed",
  original_dino_as_written: "First version (DINOv2), as written", original_dino_repaired: "First version (DINOv2), bugs fixed",
  global_only: "Trained on the whole retina only", local_only: "Trained on the optic nerve only", no_masks: "Without the disc and cup maps", fusion_b: "Full model, second training run",
};

const signed = (v) => `${v < 0 ? "\u2212" : "+"}${Math.abs(v).toFixed(3)}`;
const lead = (t) => (t ? `${signed(t.delta)} (${signed(t.ci[0])} to ${signed(t.ci[1])})` : "none");

// The wording follows the intervals, so it stays true if the models are trained again.
function partsAnswer(e) {
  const c = e.comparators, full = f3(e.external_macro_auc), out = [];
  const nerve = c.local_only, ratio = c.vcdr_only, first = c.original_eomt_repaired;
  const clear = [[ratio, "the cup-to-disc ratio alone"], [first, "the repaired first version"]].filter(([v]) => v?.average_vs_fusion?.significant && v.average_vs_fusion.delta > 0);
  if (nerve?.average_vs_fusion) {
    const t = nerve.average_vs_fusion, verdict = !t.significant ? "Not provably. On the held-out collections there is no clear difference between the full model and" : t.delta > 0 ? "Yes. On the held-out collections the full model is clearly ahead of" : "No. On the held-out collections the full model is clearly behind";
    out.push(h("p", {}, `${verdict} a network trained on the optic nerve alone: ${full} against ${f3(nerve.macro_auc)}. On the internal test it is ${f3(e.test.overall.auc)} against ${f3(nerve.test_auc)}.`));
  }
  if (clear.length) out.push(h("p", {}, `The full model is clearly ahead of ${clear.map(([v, l]) => `${l} (${f3(v.macro_auc)})`).join(" and ")}. It was the chosen design before the simpler networks were trained, and it was not swapped afterwards, because choosing by these scores would spoil the test.`));
  return out;
}

export function evidencePage(d) {
  const e = d.evaluation;
  if (!e) return h("div", { class: "page" }, h("h1", {}, "The evaluation has not been run yet"), h("p", {}, "Run python -m glaucfusion.evaluation.evaluate --report, then reload this page."));
  const ext = Object.entries(e.external), n = ext.reduce((a, [, v]) => a + v.n, 0);
  const cmp = e.comparators, worst = Math.min(...ext.map(([, v]) => v.auc)), best = Math.max(...ext.map(([, v]) => v.auc));
  const page = h("div", { class: "page" });
  page.append(h("div", { class: "head" },
    h("h1", {}, "Tested on four collections the model had never seen"),
    h("p", { class: "lede" }, `Unless marked as internal, the numbers here come from ${n.toLocaleString()} photographs that were never used to train the model or fit its threshold. Given one eye with glaucoma and one without, the model ranks them correctly ${pc(worst)} to ${pc(best)} of the time, depending on the collection.`)));

  const series = [["fusion", "GlaucFusion", COLORS.fusion], ["original_eomt_repaired", "First version, bugs fixed", COLORS.original], ["vcdr_only", "Cup-to-disc ratio alone", COLORS.vcdr]].filter(([k]) => k === "fusion" || cmp[k]);
  page.append(h("section", { class: "sect" }, h("h2", {}, "Ranking glaucoma above healthy, by collection"),
    legend(series.map(([, l, c]) => [l, c])),
    dotPlot(ext.map(([k, v]) => ({
      name: NAME[k], note: `${PLACE[k]}, ${v.n} photographs`,
      points: series.map(([key, l, color]) => key === "fusion" ? { v: v.auc, lo: v.auc_ci[0], hi: v.auc_ci[1], color, label: l, show: true } : { v: cmp[key].external[k]?.auc ?? 0.5, color, label: l }),
    })), { min: 0.4, max: 1, ref: 0.5, refLabel: "Coin toss", label: "Area under the ROC curve in each collection" }),
    h("p", { class: "small soft" }, "Area under the ROC curve. Lines are 95% intervals, resampled by patient. The first version is shown at its best: its EoMT model, with the errors in how it was fed images repaired. As written, it is near or below a coin toss in three of the four (see the table further down). It was trained on photographs from HYGD, Drishti-GS and REFUGE, so its dots there are flattered. PAPILA is new to both. REFUGE validation has new patients and a new camera, but other patients from that challenge are in our training data."),
    asTable(["Collection", ...series.map((q) => q[1])], ext.map(([k, v]) => [NAME[k], ...series.map(([key]) => key === "fusion" ? `${f3(v.auc)} (${f2(v.auc_ci[0])} to ${f2(v.auc_ci[1])})` : f3(cmp[key].external[k]?.auc))]))));

  page.append(h("section", { class: "sect" }, h("h2", {}, "What a referral decision would look like"),
    h("p", {}, `The referral threshold was fixed on validation data to find ${pc(e.calibration.target_sensitivity)} of glaucoma, then applied unchanged. On these new collections it finds ${pc(Math.min(...ext.map(([, v]) => v.operating_point.sensitivity)))} to ${pc(Math.max(...ext.map(([, v]) => v.operating_point.sensitivity)))}, so a new clinic should set the threshold on its own patients first. The right-hand columns show what happens when the model is allowed to say it is not certain.`),
    table(["Collection", "Glaucoma found", "Healthy cleared", "Cases it decides", "Correct when it decides"], ext.map(([k, v]) => [NAME[k],
      `${pc(v.operating_point.sensitivity)} (${range(v.operating_point.sensitivity_ci)})`, `${pc(v.operating_point.specificity)} (${range(v.operating_point.specificity_ci)})`, pc(v.selective.decided), pc(v.selective.accuracy)])),
    h("p", { class: "small soft" }, "How sources are weighted when setting the threshold was revised once, using internal data, after a first look at these collections. The percentages in this table are therefore not a fully blind test. The AUC values above are not affected.")));

  page.append(h("section", { class: "sect" }, h("h2", {}, "The trade-off at every threshold"),
    h("p", {}, "Glaucoma found (upwards) against false alarms (to the right). Move over a curve to read it."),
    h("div", { class: "roc" }, ext.map(([k, v]) => h("figure", {}, unitPlot({ lines: [{ points: v.roc, color: COLORS.fusion, hover: NAME[k] }], xLabel: "False alarms", yLabel: "Found", label: `ROC curve for ${NAME[k]}, area ${f2(v.auc)}` }), h("figcaption", { class: "small" }, h("strong", {}, NAME[k]), `, area ${f2(v.auc)}`))))));

  const order = Object.entries(cmp).filter(([, v]) => v.macro_auc !== null).sort((a, b) => b[1].macro_auc - a[1].macro_auc);
  const rows = [["GlaucFusion, all parts", f3(e.test.overall.auc), ...ext.map(([, v]) => f3(v.auc)), f3(e.external_macro_auc), ""],
    ...order.map(([k, v]) => [PARTS[k] || k, k.startsWith("original") ? "not run" : f3(v.test_auc), ...ext.map(([q]) => f3(v.external[q]?.auc)), f3(v.macro_auc), lead(v.average_vs_fusion)])];
  page.append(h("section", { class: "sect" }, h("h2", {}, "Is every part earning its place?"),
    h("p", {}, "The same photographs, scored by each part on its own, by simpler models, and by the first version of this project."),
    ...partsAnswer(e),
    table(["Model", "Internal test", ...ext.map(([k]) => NAME[k].replace(" validation", "")), "Average of four", "Lead of the full model"], rows, { highlight: 0 }),
    h("p", { class: "small soft" }, "The last column is the full model's lead on the four-collection average, with its 95% interval. If the interval includes zero, the difference may be chance. Each simpler model was trained once.")));

  if (d.segmentation) {
    const seg = d.segmentation, old = d.original_unet?.unet_efficientnetb4 || {};
    page.append(h("section", { class: "sect" }, h("h2", {}, "Measuring the optic nerve"),
      h("p", {}, `Overlap with the outlines drawn by ophthalmologists (1 is a perfect match), and the average error of the vertical cup-to-disc ratio. For scale, the two PAPILA graders differ from each other by ${f2(seg.graders.vcdr_difference)}.`),
      table(["Collection", "Disc overlap", "Cup overlap", "Ratio error", "Ratio error, first version"], Object.entries(seg.external).map(([k, v]) => [NAME[k], f3(v.dice_disc), f3(v.dice_cup), f3(v.vcdr_error), k === "DRISHTI-GS" ? "trained on it" : f3(old[k]?.vcdr_mae)]))));
  }

  page.append(h("section", { class: "sect" }, h("h2", {}, "Can the score be read as a probability?"),
    h("p", {}, "Each dot is one eighth of the photographs. On the dashed line, the predicted share with glaucoma equals the real share. Scores are adjusted to how common glaucoma is in each collection."),
    h("div", { class: "roc" }, ext.map(([k, v]) => h("figure", {}, unitPlot({ dots: v.reliability.map((b) => ({ x: b.p, y: b.observed, color: COLORS.fusion, label: `Predicted ${pc(b.p)}\nObserved ${pc(b.observed)}\n${b.n} photographs` })), xLabel: "Predicted", yLabel: "Observed", label: `Calibration for ${NAME[k]}` }), h("figcaption", { class: "small" }, h("strong", {}, NAME[k]), `, average gap ${pc(v.ece_prevalence_adjusted)}`))))));

  if (d.explanations) {
    const x = d.explanations, f = (v) => v.toFixed(2);
    page.append(h("section", { class: "sect" }, h("h2", {}, "Does the attention view tell the truth?"),
      h("p", {}, `If it does, hiding the patches it marks should lower the score more than hiding random ones. We greyed out ${pc(x.share_removed)} of the picture for ${x.n} glaucoma eyes and measured the fall in the score, in log-odds.`),
      table(["View", "Marked patches hidden", "Random patches hidden", "Difference"], [["Whole retina", "global"], ["Optic nerve", "local"]].map(([l, k]) => [l, f(x[k].drop_top), f(x[k].drop_random), `${f(x[k].difference)} (${f(x[k].difference_ci[0])} to ${f(x[k].difference_ci[1])})`]))));
  }

  if (d.dataset) {
    const by = d.dataset.by_split, used = (s) => Object.entries(by[s] || {}).filter(([k]) => k !== "G1020").map(([, v]) => v), sum = (s, k) => used(s).reduce((a, v) => a + v[k], 0);
    const leak = d.leakage;
    page.append(h("section", { class: "sect" }, h("h2", {}, "The data behind these numbers"),
      h("p", {}, `${d.dataset.images.toLocaleString()} photographs after cleaning. Copies of the same photograph were found by comparing every pair of images, and no patient appears on two sides of a split.`),
      table(["Use", "Healthy", "Glaucoma", "Sources"], [["Training", "train"], ["Validation, for model choice and thresholds", "val"], ["Internal test", "test"], ["Held-out collections", "external"]].map(([l, s]) => [l, sum(s, "negative").toLocaleString(), sum(s, "positive").toLocaleString(), used(s).length])),
      leak && h("ul", { class: "plain" },
        h("li", {}, "The diagnoses of one collection, G1020, are left out of this table and of training. Even the cup-to-disc ratios drawn by its own graders do not separate its glaucoma eyes from its healthy ones. Its outlines are used."),
        h("li", {}, `${leak.test.glaucoma_copies} of the 385 glaucoma photographs in the public AIROGS-light test set are copies of training photographs. They were moved out of training here.`),
        h("li", {}, `If HYGD is split by image, ${pc(leak.hygd_random_split_val_images_with_patient_in_train)} of the validation photographs show a patient who is also in training. Here HYGD is held out completely.`))));
  }
  return page;
}
