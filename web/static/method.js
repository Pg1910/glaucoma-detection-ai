import { h } from "./charts.js";

const pc = (v) => `${Math.round(v * 100)}%`;

export function methodPage(d) {
  const steps = [
    ["Check the photograph", "Focus, exposure, contrast, even lighting and visible area are measured inside the retina. A photograph that fails is sent back with the reason, and gets no score."],
    ["Find the optic nerve", "A small network finds the disc on the whole retina. The image is then cropped around it and magnified, so the cup is large enough to measure."],
    ["Outline disc and cup", "A second network draws both outlines. From them come the cup-to-disc ratios and the rim thickness in every direction."],
    ["Read it three ways", "One vision transformer reads the whole retina. Another reads the magnified nerve together with the outlines. A small network reads the measurements."],
    ["Weigh the three readings", "The final score is the weighted average of the three. A learned gate sets the weights for this eye, and no reading can take over. If the nerve was not found, only the whole retina is used."],
    ["Decide, or decline to", "The score is calibrated on separate patients. If both answers are still plausible, the model says so and asks for a human reading."],
  ];
  const s = d.evaluation?.external, n = d.dataset?.by_split.train;
  const train = n ? Object.entries(n).reduce((a, [k, v]) => a + (k === "G1020" ? 0 : v.negative + v.positive), 0) : null;
  return h("div", { class: "page" },
    h("div", { class: "head" }, h("h1", {}, "How a photograph becomes an answer"),
      h("p", { class: "lede" }, "Glaucoma thins the rim of the optic nerve, and the cup in its centre grows. Damage starts long before a patient notices, and lost sight does not come back. GlaucFusion looks for that damage in an ordinary retinal photograph.")),
    h("ol", { class: "steps" }, steps.map(([a, b]) => h("li", {}, h("h3", {}, a), h("p", {}, b)))),
    h("section", { class: "sect" }, h("h2", {}, "What it cannot do"),
      h("ul", { class: "plain" },
        h("li", {}, "It does not diagnose glaucoma. That needs eye pressure, a visual field test and an examination."),
        h("li", {}, "It can miss early disease, and eyes with unusual discs, such as in high myopia."),
        s && h("li", {}, `Results change between hospitals. In its weakest held-out collection it finds ${pc(Math.min(...Object.values(s).map((v) => v.operating_point.sensitivity)))} of glaucoma at the fixed threshold. Check it on local patients before relying on it.`),
        h("li", {}, "The attention view shows what moved the score. It does not show where the disease is."),
        train && h("li", {}, `It learned from ${train.toLocaleString()} public photographs. Their labels come from different experts using different definitions of glaucoma.`))));
}
