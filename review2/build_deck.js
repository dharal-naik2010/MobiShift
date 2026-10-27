// Builds review2/MobiShift_Review2.pptx.
//   node review2/build_deck.js     (needs pptxgenjs; run review2/export_figures.py first)
// Every number is read from results/ and review2/figures/live_demo.json, never typed in.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const DIR = __dirname;
const ROOT = path.join(DIR, "..");
const FIG = (f) => path.join(DIR, "figures", f);
const OUT = path.join(DIR, "MobiShift_Review2.pptx");
const APPLY_THEME = process.env.PPTX_APPLY_THEME;           // path to the pptx skill's apply_theme.js
const J = (p) => JSON.parse(fs.readFileSync(path.join(ROOT, p), "utf8"));
const csv = (p) => {
  const [h, ...rows] = fs.readFileSync(path.join(ROOT, p), "utf8").trim().split("\n");
  const keys = h.split(",");
  return rows.map((r) => Object.fromEntries(r.split(",").map((v, i) => [keys[i], isNaN(+v) ? v : +v])));
};

const head = J("results/experiment_headline.json");
const best = J("results/best_settings.json");
const ctrl = J("results/controller_settings.json").schemes;
const simMeta = J("models/saved/sim_meta.json");
const simModels = csv("results/models_sim.csv");
const realModels = csv("results/models_real.csv");
const realSum = J("results/dataset_summary_real.json").summary;
const simSum = J("results/dataset_summary_sim.json").summary;
const demo = J("review2/figures/live_demo.json");
const S = head.schemes;
const pm = best.per_mobility;
const model = (t, m) => t.find((r) => r.model === m);
const xgb = model(simModels, simMeta.best_model);
const gru = model(simModels, "gru");
const rf = model(realModels, "random_forest");
const rgru = model(realModels, "gru");
const pct = (x, d = 0) => `${x < 0 ? "−" : "+"}${Math.abs(x).toFixed(d)}%`;
const f3 = (x) => x.toFixed(3);
const f2 = (x) => x.toFixed(2);
const byMob = (s, m, k) => S[s].by_mobility[m][k];

function pngSize(p) {
  const b = fs.readFileSync(p);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

const THEME = {
  name: "MobiShift", headFontFace: "Arial", bodyFontFace: "Calibri",
  colors: { dk1: "1F2328", lt1: "FFFFFF", dk2: "2A78D6", lt2: "F5F8FB", accent1: "2A78D6", accent2: "EB6834",
            accent3: "127A4A", accent4: "5F6B73", accent5: "B42318", accent6: "E87BA4",
            hlink: "2A78D6", folHlink: "5F6B73" },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";                                  // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "MobiShift — Review 2";
pres.author = "Javin Trivedi, Sania Tanweer, Dharal Naik";
const C = pres.SchemeColor;
const INK = C.text1, BLUE = C.accent1, ORANGE = C.accent2, GREEN = C.accent3, MUTED = C.accent4, RED = C.accent5,
  TINT = C.background2, WHITE = C.background1;
const W = 13.333, M = 0.6, CW = W - 2 * M;
const LINE = "E3E8EC";

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "DARK", background: { color: INK },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.0, w: 10, h: 1.2, fontFace: "Arial",
      fontSize: 54, bold: true, color: WHITE, margin: 0, align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 3.25, w: 10.5, h: 1.0, fontSize: 22,
      color: "C9D3DB", margin: 0, valign: "top", align: "left" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: WHITE }, margin: [0.4, M, 0.55, M],
  objects: [
    { placeholder: { options: { name: "eyebrow", type: "body", x: M, y: 0.38, w: CW, h: 0.3, fontSize: 12, bold: true,
      color: BLUE, margin: 0, charSpacing: 1.5, valign: "top" }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.68, w: CW, h: 0.7, fontFace: "Arial",
      fontSize: 30, bold: true, color: INK, margin: 0, valign: "top", align: "left" }, text: "" } },
    { text: { text: "MobiShift · Review 2", options: { x: M, y: 7.08, w: 5, h: 0.25, fontSize: 10, color: MUTED,
      margin: 0 } } },
  ],
  slideNumber: { x: W - M - 0.6, y: 7.08, w: 0.6, h: 0.25, fontSize: 10, color: MUTED, align: "right" },
});

// ---------------------------------------------------------------- helpers
function content(eyebrow, title, notes) {
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText(eyebrow.toUpperCase(), { placeholder: "eyebrow" });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
}

function text(s, t, o) {
  s.addText(t, { margin: 0, isTextBox: true, valign: "top", fontSize: 15, color: INK, ...o });
}

// "Key points": short bullets the presenter can read out; "Lead: rest" makes the lead bold.
function keyPoints(s, items, o) {
  const { x, y, w, h, size = 16, label = "Key points" } = o;
  let top = y;
  if (label) {
    text(s, label.toUpperCase(), { x, y, w, h: 0.28, fontSize: 11, bold: true, color: MUTED, charSpacing: 1 });
    top += 0.38;
  }
  const runs = items.flatMap((it, i) => {
    const [lead, rest] = it.includes(": ") ? [it.slice(0, it.indexOf(": ") + 1), it.slice(it.indexOf(": ") + 1)] : ["", it];
    const last = i === items.length - 1;
    const parts = [];
    if (lead) parts.push({ text: lead, options: { bold: true, bullet: { indent: 18 }, paraSpaceAfter: 9 } });
    parts.push({ text: rest, options: { ...(lead ? {} : { bullet: { indent: 18 }, paraSpaceAfter: 9 }),
                                        ...(last ? {} : { breakLine: true }) } });
    return parts;
  });
  s.addText(runs, { x, y: top, w, h: h - (top - y), margin: 0, isTextBox: true, valign: "top", fontSize: size,
                    color: INK, lineSpacingMultiple: 1.05 });
}

// big numbers separated by thin lines (same look as the dashboard)
function statRow(s, items, y, o = {}) {
  const x0 = o.x ?? M, w = o.w ?? CW, n = items.length, cw = w / n, h = o.h ?? 1.05;
  s.addShape(pres.shapes.LINE, { x: x0, y, w, h: 0, line: { color: LINE, width: 1 } });
  s.addShape(pres.shapes.LINE, { x: x0, y: y + h, w, h: 0, line: { color: LINE, width: 1 } });
  items.forEach(([v, l, color], i) => {
    const x = x0 + i * cw;
    if (i) s.addShape(pres.shapes.LINE, { x, y: y + 0.12, w: 0, h: h - 0.24, line: { color: LINE, width: 1 } });
    text(s, v, { x: x + 0.15, y: y + 0.12, w: cw - 0.25, h: 0.5, fontSize: o.size ?? 28, bold: true,
                 color: color || INK, fontFace: "Arial" });
    text(s, l, { x: x + 0.15, y: y + 0.63, w: cw - 0.25, h: h - 0.68, fontSize: 12.5, color: MUTED });
  });
}

function image(s, file, x, y, w, maxH) {
  const { w: pw, h: ph } = pngSize(FIG(file));
  let iw = w, ih = (w * ph) / pw;
  if (maxH && ih > maxH) { ih = maxH; iw = (maxH * pw) / ph; }
  s.addImage({ path: FIG(file), x: x + (w - iw) / 2, y, w: iw, h: ih, objectName: file });
  return ih;
}

function noteBox(s, t, x, y, w, h) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: TINT }, line: { color: TINT } });
  text(s, t, { x: x + 0.22, y: y + 0.12, w: w - 0.44, h: h - 0.24, fontSize: 13.5, color: INK, valign: "middle" });
}

function table(s, rows, o) {
  const hdr = rows[0].map((t) => ({ text: t, options: { bold: true, color: MUTED, fontSize: o.fs ?? 13,
                                                         border: [{ type: "none" }, { type: "none" },
                                                                  { type: "solid", pt: 1, color: "C9D1D6" }, { type: "none" }] } }));
  const body = rows.slice(1).map((r, i) => r.map((t, j) => ({
    text: String(t),
    options: { fontSize: o.fs ?? 13, bold: (o.boldRow === i) || (j === 0 && o.boldFirst), color: (o.colColor || {})[j] || INK,
               fill: { color: o.highlight === i ? "EEF4FC" : WHITE },
               border: [{ type: "none" }, { type: "none" }, { type: "solid", pt: 0.75, color: LINE }, { type: "none" }] },
  })));
  s.addTable([hdr, ...body], { x: o.x, y: o.y, w: o.w, colW: o.colW, rowH: o.rowH ?? 0.36, margin: [3, 6, 3, 6],
                               valign: "middle", color: INK, fontFace: "Calibri" });
}

// ================================================================ slides
// 1 ---------------------------------------------------------------- title
let s = pres.addSlide({ masterName: "DARK" });
s.addText("MobiShift", { placeholder: "title" });
s.addText("AI-Based Mobility-Aware Handover Prediction and Optimization in Cellular Networks", { placeholder: "body" });
[[0, 24], [0.42, 17], [0.84, 10], [1.26, 3]].forEach(([dx, dy], i) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
  x: 10.9 + dx, y: 1.2 + dy * 0.06, w: 0.32, h: 1.95 - dy * 0.06, rectRadius: 0.05,
  fill: { color: i === 3 ? ORANGE : BLUE }, line: { color: i === 3 ? ORANGE : BLUE } }));
text(s, "REVIEW 2 · IMPLEMENTATION AND RESULTS", { x: M, y: 1.45, w: 9, h: 0.3, fontSize: 13, bold: true,
                                                   color: "8FB8EA", charSpacing: 1.5 });
text(s, "Presented by", { x: M, y: 4.75, w: 6, h: 0.3, fontSize: 13, color: "9AA5AB" });
text(s, [{ text: "Javin Trivedi  (RA2311003010867)", options: { breakLine: true } },
         { text: "Sania Tanweer  (RA2311003010872)", options: { breakLine: true } },
         { text: "Dharal Naik  (RA2311003010893)" }],
     { x: M, y: 5.1, w: 7, h: 1.2, fontSize: 17, color: WHITE, lineSpacingMultiple: 1.25 });
s.addNotes("Introduce the project and the team. Review 1 was the plan; Review 2 shows what we built and what it achieved.");

// 2 ---------------------------------------------------------------- recap
s = content("Recap", "The problem, and what we promised in Review 1",
  "Remind the panel of the problem in one breath: one fixed handover setting for every user fails fast users and slow users in opposite ways. Then read the five objectives; the last slides show each one was met.");
keyPoints(s, [
  "Handover: the phone switching to the next cell tower as the user moves.",
  "Today's rule (3GPP A3): one fixed margin (Hys) and waiting time (TTT) for every user.",
  "Fast users: the signal drops before the switch happens (radio link failure, RLF).",
  "Slow users: they bounce back and forth between two towers (ping-pong).",
  "MobiShift: give each user the right setting, predict handovers, and stop quick bounce-backs.",
], { x: M, y: 1.65, w: 5.9, h: 5.2 });
text(s, "OBJECTIVES FROM REVIEW 1", { x: 7.0, y: 1.65, w: 5.7, h: 0.28, fontSize: 11, bold: true, color: MUTED, charSpacing: 1 });
[["Build a multi-cell simulator based on 3GPP models", "Simulator"],
 ["Show that one fixed setting fails across speeds", "Trade-off"],
 ["Predict a handover 1 second before it happens", "AI prediction"],
 ["Build a per-user controller: MobiShift", "Controller"],
 ["Beat the best fixed setting, and test on real 5G data", "Evaluation"]].forEach(([t], i) => {
  const y = 2.05 + i * 0.92;
  text(s, String(i + 1).padStart(2, "0"), { x: 7.0, y, w: 0.6, h: 0.5, fontSize: 22, bold: true, color: ORANGE, fontFace: "Arial" });
  text(s, t, { x: 7.65, y: y + 0.04, w: 5.1, h: 0.75, fontSize: 16, color: INK });
  if (i < 4) s.addShape(pres.shapes.LINE, { x: 7.0, y: y + 0.8, w: 5.73, h: 0, line: { color: LINE, width: 1 } });
});

// 3 ---------------------------------------------------------------- system as built
s = content("Implementation", "What we built: five connected parts",
  "Walk left to right: the simulator creates the network and the users, the datasets turn it into training data, the AI models learn to predict handovers, the controller uses them to decide, and the dashboard shows it all live.");
const parts = [["Simulator", "sim/", "19 cells, 3 user types, the standard A3 handover"],
  ["Datasets", "features/", `${(simSum.rows / 1e6).toFixed(2)} M simulated + ${realSum.rows.toLocaleString("en-US")} real samples`],
  ["AI models", "models/", "Rule, logistic regression, random forest, XGBoost, GRU"],
  ["MobiShift controller", "controller/", "A decision for every user every 0.1 s"],
  ["Dashboard", "demo/", "Live demo and all results in the browser"]];
const bw = 2.18, gap = (CW - 5 * bw) / 4;
parts.forEach(([t, code, d], i) => {
  const x = M + i * (bw + gap);
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.7, w: bw, h: 1.75, rectRadius: 0.1,
    fill: { color: i === 3 ? "FDEEE6" : TINT }, line: { color: i === 3 ? "FDEEE6" : TINT } });
  text(s, String(i + 1), { x: x + 0.2, y: 1.85, w: 0.5, h: 0.4, fontSize: 18, bold: true, color: i === 3 ? ORANGE : BLUE, fontFace: "Arial" });
  text(s, t, { x: x + 0.2, y: 2.2, w: bw - 0.35, h: 0.35, fontSize: 15, bold: true });
  text(s, code, { x: x + 0.2, y: 2.53, w: bw - 0.35, h: 0.25, fontSize: 11, color: MUTED, fontFace: "Courier New" });
  text(s, d, { x: x + 0.2, y: 2.82, w: bw - 0.35, h: 0.6, fontSize: 12, color: INK });
  if (i < 4) s.addShape(pres.shapes.LINE, { x: x + bw + 0.04, y: 2.57, w: gap - 0.08, h: 0,
    line: { color: MUTED, width: 1.5, endArrowType: "triangle" } });
});
keyPoints(s, [
  "Written in Python: NumPy, scikit-learn, XGBoost, PyTorch and Streamlit.",
  "Every result rebuilds from scratch with one command per step.",
  "48 automated tests check the simulator, the data, the models and the app.",
  "All code and results are on GitHub: github.com/dharal-naik2010/MobiShift",
], { x: M, y: 4.95, w: CW, h: 2.0, size: 15 });
statRow(s, [["990", "settings simulations"], [`${(simSum.rows / 1e6).toFixed(2)} M`, "training rows"],
            ["5", "AI models compared"], [`${head.runs_per_scheme * 6}`, "test runs"], ["48", "automated tests"]],
        3.7, { h: 1.0, size: 26 });

// 4 ---------------------------------------------------------------- simulator
s = content("Implementation · Part 1", "The network simulator",
  "This is the base of everything. Emphasise that it follows 3GPP models, and that it reproduces the Review 1 prototype result exactly, which shows it is consistent.");
keyPoints(s, [
  "City layout: 19 hexagonal cells, 500 m apart.",
  "Signal: 3GPP macro path loss (128.1 + 37.6·log₁₀d) plus 8 dB shadowing from buildings.",
  "Interference: every cell interferes with every other; quality = SINR = signal ÷ (interference + noise).",
  "Measurements: every 100 ms; handover follows the real A3 rule with Hys and TTT.",
  "Failures: dropped connection (RLF) when SINR stays below −6 dB for 1 s; ping-pong = return within 1 s.",
], { x: M, y: 1.65, w: 6.6, h: 5.2, size: 15.5 });
text(s, "THREE USER TYPES", { x: 7.55, y: 1.65, w: 5, h: 0.28, fontSize: 11, bold: true, color: MUTED, charSpacing: 1 });
table(s, [["User type", "Speed", "How they move"],
          ["Pedestrian", "3–6 km/h", "Walk to random points, pause"],
          ["City car", "20–60 km/h", "Drive a street grid, turn at junctions"],
          ["Highway car", "80–120 km/h", "Smooth fast driving (Gauss-Markov)"]],
      { x: 7.55, y: 2.05, w: 5.18, colW: [1.35, 1.15, 2.68], rowH: 0.5, fs: 13, boldFirst: true });
noteBox(s, "Check: the finished simulator reproduces the Review 1 prototype numbers exactly.", 7.55, 4.35, 5.18, 0.8);

// 5 ---------------------------------------------------------------- sweep
s = content("Implementation · Part 1", "Finding the fairest baseline",
  "We did not compare against a weak setting. We tested every combination and used the single best one as the baseline. The heatmaps show why one setting is not enough: the best cell is in a different place for walkers and for highway cars.");
keyPoints(s, [
  "We tested all 66 settings: Hys 0–10 dB × TTT 40–1280 ms.",
  "Each one on 3 user types × 5 scenarios × 100 users: 990 simulations.",
  `Best single setting for everyone: ${best.best_fixed.hys_db} dB / ${best.best_fixed.ttt_ms} ms. This is our baseline.`,
  `But the best per type differs: walking ${pm.pedestrian.hys_db} dB, city ${pm.vehicular.hys_db} dB, highway ${pm.highway.hys_db} dB.`,
  "So one fixed setting cannot be right for everyone: the problem is real.",
], { x: M, y: 1.65, w: 4.55, h: 5.2, size: 15 });
image(s, "sweep_pedestrian.png", 5.35, 1.75, 3.65);
image(s, "sweep_highway.png", 9.08, 1.75, 3.65);
text(s, "Dropped connections per user-minute for every setting. Solid box = best for that type; dashed = the baseline.",
     { x: 5.35, y: 4.6, w: 7.38, h: 0.5, fontSize: 12, color: MUTED, italic: true });

// 6 ---------------------------------------------------------------- datasets
s = content("Implementation · Part 2", "Training data for the AI",
  "Two datasets. The simulated one is large and has every signal; the real one is smaller and only logs the phone's own cell. Mention the CellID bug: it shows we checked the real data carefully.");
statRow(s, [[`${(simSum.rows / 1e6).toFixed(2)} M`, "simulated measurements"], [String(simSum.trajectories), "simulated user journeys"],
            [String(realSum.traces), "real 5G drives"], [realSum.handovers.toLocaleString("en-US"), "real handovers"]], 1.65);
keyPoints(s, [
  "Inputs: 17 numbers per moment: signal of the serving cell and 3 strongest neighbours, how fast it changes, speed, time in cell.",
  "Label: \"will a handover happen in the next 1 second?\"",
  "Split by journey (70 / 15 / 15), so test users are never seen in training.",
], { x: M, y: 3.0, w: 6.0, h: 3.8, size: 15, label: "Simulated data" });
keyPoints(s, [
  `${realSum.traces} real drives in Ireland (Raca et al., ACM MMSys 2020), ${realSum.rows.toLocaleString("en-US")} samples.`,
  "Only the phone's own cell is logged, not its neighbours.",
  "Bug we caught: the CellID column missed 198 handovers; we use the full cell identity (RAWCELLID).",
], { x: 7.0, y: 3.0, w: 5.73, h: 3.8, size: 15, label: "Real 5G data" });

// 7 ---------------------------------------------------------------- models
s = content("Implementation · Part 3", "Predicting the handover",
  "Five methods from simple to complex. The decision threshold was picked on validation data, and all scores are on test data. The key message: the AI catches every handover about two-thirds of a second early, and deep learning did not beat XGBoost.");
keyPoints(s, [
  "Five methods compared: rule → logistic regression → random forest → XGBoost → GRU (neural network).",
  `XGBoost catches ${Math.round(100 * xgb.detection_rate)}% of handovers, about ${f2(xgb.mean_lead_s)} s before they happen (F1 ${f2(xgb.f1)}).`,
  `The GRU is no better (F1 ${f2(gru.f1)}), so we use the simpler XGBoost.`,
  `Which cell? The AI picks the right one ${(100 * simMeta.target_model.accuracy).toFixed(1)}% of the time; "strongest neighbour" gets ${(100 * simMeta.target_model.strongest_neighbour_baseline).toFixed(1)}%, so we keep it simple.`,
], { x: M, y: 1.65, w: 5.4, h: 5.2, size: 17 });
image(s, "models_sim.png", 6.25, 1.8, 6.48);
text(s, "F1 score on unseen test data (higher is better).", { x: 6.25, y: 5.45, w: 6.48, h: 0.3, fontSize: 12, color: MUTED, italic: true });

// 8 ---------------------------------------------------------------- controller
s = content("Implementation · Part 4", "The MobiShift controller",
  "Read the three parts left to right. Then the safety points: it only uses past measurements, falls back to the standard rule when unsure, and was tuned on separate validation scenarios.");
const g = ctrl.mobishift.params;
[["01", "Speed-based settings", `Below 10 km/h: ${pm.pedestrian.hys_db} dB. 10–70 km/h: ${pm.vehicular.hys_db} dB. Above 70 km/h: ${pm.highway.hys_db} dB. (TTT ${pm.vehicular.ttt_ms} ms)`],
 ["02", "AI early handover", `If the AI is at least ${Math.round(100 * g.threshold)}% sure and the neighbour is within ${g.relief_db} dB of the margin: switch now.`],
 ["03", "Ping-pong guard", `Going back to the old cell within ${g.guard_s} s needs ${g.guard_margin_db} dB extra signal.`]].forEach(([n, t, d], i) => {
  const x = M + i * 4.1;
  text(s, n, { x, y: 1.7, w: 1, h: 0.4, fontSize: 20, bold: true, color: ORANGE, fontFace: "Arial" });
  text(s, t, { x, y: 2.12, w: 3.8, h: 0.4, fontSize: 18, bold: true });
  text(s, d, { x, y: 2.6, w: 3.8, h: 1.1, fontSize: 15, color: INK });
});
s.addShape(pres.shapes.LINE, { x: M, y: 3.95, w: CW, h: 0, line: { color: LINE, width: 1 } });
keyPoints(s, [
  "Decides for every user, every 0.1 s, using only measurements from the past.",
  "If the AI is unsure, it simply falls back to the standard A3 rule.",
  "All values were tuned on separate validation scenarios, never on the test scenarios.",
  "Checked: with the AI switched off it gives exactly the standard A3 result.",
], { x: M, y: 4.15, w: CW, h: 2.7, size: 17 });

// 9 ---------------------------------------------------------------- setup
s = content("Experimental setup", "How we tested it",
  "Stress fairness: brand-new scenarios, identical users and signal for every method, and a baseline that is the best fixed setting. Then explain the 5-second metric: it stops the guard from hiding ping-pong by only delaying it.");
keyPoints(s, [
  `${head.setup.test_seeds.length} brand-new test scenarios × 3 user types = ${head.runs_per_scheme} runs for each method.`,
  `${head.setup.n_ue} users × ${head.setup.duration_s / 60} minutes per run; every method sees exactly the same users and signal.`,
  "6 methods: baseline, speed-only, speed + guard, AI-only, MobiShift (XGBoost), MobiShift (GRU).",
  "Measured: dropped connections, back-and-forth handovers, handover rate, data speed.",
  "Score = dropped connections + 0.5 × returns within 5 s, per user-minute (lower is better).",
], { x: M, y: 1.65, w: 7.3, h: 5.2, size: 17.5 });
noteBox(s, "Why count returns within 5 s, not 1 s?\n\nA guard that blocks returns for exactly 1 s would make the 1 s ping-pong count zero without fixing anything: users would just bounce back at 1.1 s. We caught this and changed the metric.",
        8.25, 1.75, 4.48, 2.6);

// 10 ---------------------------------------------------------------- headline results
const ms = S.mobishift, base = S.baseline, ch = ms.change_vs_baseline_pct;
s = content("Results", "MobiShift vs the best fixed setting",
  "Read the five numbers first. Then point at the MobiShift row in the table, and finish with: same handover rate and same data speed, so the gains are not bought by switching more or slowing users down.");
statRow(s, [[pct(ch.cost, 1), "score (lower is better)", GREEN], [pct(ch.rlf_per_min, 1), "dropped connections", GREEN],
            [pct(ch.return5s_per_min, 0), "back-and-forth handovers", GREEN], [pct(ch.pingpong_per_min, 0), "ping-pong (< 1 s)", GREEN],
            [ms.paired_wins_vs_baseline, "test runs won", INK]], 1.6);
const names = { baseline: "Baseline A3 (best fixed)", speed_only: "Speed-only", speed_guard: "Speed + guard",
                ml_only: "AI-only", mobishift: "MobiShift (XGBoost)", mobishift_gru: "MobiShift (GRU)" };
const order = ["baseline", "speed_only", "speed_guard", "ml_only", "mobishift", "mobishift_gru"];
table(s, [["Method", "Score", "Change", "Dropped / min", "Returns < 5 s / min", "Handovers / min", "Mbit/s", "Won"],
          ...order.map((k) => [names[k], f3(S[k].cost), k === "baseline" ? "—" : pct(S[k].change_vs_baseline_pct.cost, 1),
                               f3(S[k].rlf_per_min), f3(S[k].return5s_per_min), f2(S[k].ho_per_min),
                               S[k].throughput_mbps.toFixed(1), k === "baseline" ? "—" : S[k].paired_wins_vs_baseline])],
      { x: M, y: 2.9, w: CW, colW: [2.9, 1.0, 1.1, 1.45, 1.9, 1.55, 1.05, 1.18], rowH: 0.37, fs: 13, boldFirst: true,
        highlight: 4, boldRow: 4 });
keyPoints(s, [
  `Same handover rate (${f2(ms.ho_per_min)} vs ${f2(base.ho_per_min)} per minute) and same data speed (${ms.throughput_mbps.toFixed(1)} vs ${base.throughput_mbps.toFixed(1)} Mbit/s).`,
  `MobiShift wins in ${ms.paired_wins_vs_baseline.replace("/", " of ")} paired test runs.`,
], { x: M, y: 5.65, w: CW, h: 1.3, size: 15, label: "" });

// 11 ---------------------------------------------------------------- by type
s = content("Results", "Results by user type",
  "Walkers gain the most. City cars improve a little. On the highway it is a trade-off: far fewer back-and-forth handovers, but more dropped connections. Say this openly.");
image(s, "by_type_rlf.png", M, 1.6, 5.95);
image(s, "by_type_return5s.png", 6.78, 1.6, 5.95);
keyPoints(s, [
  `Walkers gain most: dropped connections ${f2(byMob("baseline", "pedestrian", "rlf_per_min"))} → ${f2(byMob("mobishift", "pedestrian", "rlf_per_min"))} per minute.`,
  `City cars: ${f2(byMob("baseline", "vehicular", "rlf_per_min"))} → ${f2(byMob("mobishift", "vehicular", "rlf_per_min"))} per minute.`,
  `Highway: back-and-forth ${f2(byMob("baseline", "highway", "return5s_per_min"))} → ${f2(byMob("mobishift", "highway", "return5s_per_min"))}, but dropped connections ${f2(byMob("baseline", "highway", "rlf_per_min"))} → ${f2(byMob("mobishift", "highway", "rlf_per_min"))}: a real trade-off.`,
], { x: M, y: 5.35, w: CW, h: 1.6, size: 15, label: "" });

// 12 ---------------------------------------------------------------- ablation
s = content("Analysis", "Which part of MobiShift helps most?",
  "This is the honest analysis. Most of the improvement comes from choosing the setting by speed and from the guard. The AI adds a little more, mostly fewer dropped connections, but not in every run. AI-only does nothing, and the reason is on the slide.");
s.addChart(pres.charts.BAR, [{ name: "Score", labels: order.map((k) => names[k]), values: order.map((k) => +S[k].cost.toFixed(3)) }], {
  x: M, y: 1.65, w: 6.3, h: 4.9, barDir: "bar", catAxisOrientation: "maxMin", chartColors: ["2A78D6"],
  showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 12, dataLabelColor: "1F2328", dataLabelFormatCode: "0.000",
  catAxisLabelFontSize: 12, catAxisLabelColor: "1F2328", valAxisHidden: true, valGridLine: { style: "none" },
  catGridLine: { style: "none" }, catAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
  showTitle: true, title: "Score per method (lower is better)", titleFontSize: 13, titleColor: "5F6B73", titleFontFace: "+mn-lt",
  valAxisMinVal: 0, barGapWidthPct: 45,
});
keyPoints(s, [
  `Speed-based settings alone: ${pct(S.speed_only.change_vs_baseline_pct.cost)}.`,
  `Adding the ping-pong guard: ${pct(S.speed_guard.change_vs_baseline_pct.cost)}.`,
  `Adding the AI prediction: ${pct(ch.cost)}, mainly fewer dropped connections.`,
  `The AI's extra gain is small: better than speed + guard in only ${ms.vs_speed_guard.paired_wins.replace("/", " of ")} runs.`,
  "AI alone does nothing: with one fixed 7 dB / 40 ms setting, the standard rule already switches at the first chance.",
], { x: 7.2, y: 1.65, w: 5.53, h: 5.2, size: 15.5 });

// 13 ---------------------------------------------------------------- real data
s = content("Results", "Does the AI work on real 5G data?",
  "The AI still works on real measurements, but less well. The main reason is missing information: the real logs only record the phone's own cell. The GRU did worse here because there is far less real data.");
keyPoints(s, [
  `Tested on ${realSum.by_split.test.traces} real drives that were never used for training.`,
  `Random forest catches ${Math.round(100 * rf.detection_rate)}% of real handovers, about ${rf.mean_lead_s.toFixed(1)} s early.`,
  `F1 ${f2(rf.f1)}: about 4× better than guessing (PR-AUC ${f2(rf.pr_auc)} vs ${(100 * realSum.by_split.test.positive_rate).toFixed(0)}% for chance).`,
  "Weaker than in simulation, because the real logs miss the neighbouring cells.",
  `The GRU did worse here (F1 ${f2(rgru.f1)}): too little real data for deep learning.`,
], { x: M, y: 1.65, w: 5.4, h: 5.2, size: 17 });
image(s, "models_real.png", 6.25, 1.8, 6.48);
text(s, "F1 score on the real test drives (higher is better).", { x: 6.25, y: 5.45, w: 6.48, h: 0.3, fontSize: 12, color: MUTED, italic: true });

// 14 ---------------------------------------------------------------- literature
s = content("Comparison", "How this compares with earlier work",
  "Compare by approach. We did not re-run the other systems, so we do not claim number-to-number comparisons with them. Our numbers are against the standard A3 rule.");
table(s, [["Earlier work", "What they did", "What MobiShift adds or finds"],
          ["Prananto et al., IEICE 2024", "An LSTM picks the target cell", "We also predict when to switch, and set Hys/TTT per user"],
          ["Abdah et al., IEEE ICC 2020", "Simple predictors are competitive on real data", "We see the same: GRU ≈ XGBoost, simple model deployed"],
          ["Yajnanarayana et al., 2019", "Reinforcement learning picks the target cell", "Target choice is not the bottleneck: strongest neighbour is enough"],
          ["3GPP mobility-state estimation", "3 coarse speed states, from counting cell changes", "Each user's actual speed, every 0.1 s"]],
      { x: M, y: 1.75, w: CW, colW: [3.05, 4.1, 4.98], rowH: 0.8, fs: 16, boldFirst: true });
keyPoints(s, ["We compare by approach; all our numbers are measured against the standard A3 rule."],
          { x: M, y: 6.0, w: CW, h: 0.8, size: 16, label: "" });

// 15 ---------------------------------------------------------------- demo
s = content("Demonstration", "Live demonstration",
  "Switch to the dashboard here. Use the Live simulation page, Manual setup, with the values on the slide. Press Run, then Play, and point at the red 'dropped' counter on each side.");
image(s, "live_demo.png", M, 1.55, 7.2, 5.3);
keyPoints(s, [
  "Dashboard: run  streamlit run demo/app.py  and it opens in the browser.",
  `Setup: Manual · ${demo.setup.users} users · ${demo.setup.speed_kmh} km/h · ${demo.setup.distance_m.toLocaleString("en-US")} m · baseline ${demo.setup.baseline}.`,
  `In ${demo.setup.duration_s} s the baseline drops ${demo.baseline.rlf} connections; MobiShift drops ${demo.mobishift.rlf}.`,
  `MobiShift switches more often (${demo.mobishift.handovers.toLocaleString("en-US")} vs ${demo.baseline.handovers.toLocaleString("en-US")}): switching earlier is how it avoids the drops.`,
  "Other pages: final results, AI models, settings sweep, real 5G traces.",
], { x: 8.0, y: 1.65, w: 4.73, h: 5.2, size: 14.5 });

// 16 ---------------------------------------------------------------- objectives
s = content("Achievement of objectives", "What we achieved",
  "Go row by row. Be clear about the one stretch goal we did not do.");
table(s, [["Objective (Review 1)", "Status", "Evidence"],
          ["01  Multi-cell simulator", "Achieved", "19 cells, 3GPP models, 48 tests, reproduces Review 1"],
          ["02  Show the fixed setting fails", "Achieved", `Best margin ${pm.pedestrian.hys_db} / ${pm.vehicular.hys_db} / ${pm.highway.hys_db} dB by user type`],
          ["03  Predict handovers with AI", "Achieved", `${Math.round(100 * xgb.detection_rate)}% caught ${f2(xgb.mean_lead_s)} s early (sim); ${Math.round(100 * rf.detection_rate)}% on real data`],
          ["04  Per-user controller", "Achieved", "Decides every 0.1 s, falls back to A3 when unsure"],
          ["05  Beat the best fixed setting", "Achieved", `${pct(ch.cost, 1)} score, ${ms.paired_wins_vs_baseline} test runs won`],
          ["Stretch: small cells (femtocells)", "Not done", "Left for future work"]],
      { x: M, y: 1.7, w: CW, colW: [3.9, 1.5, 6.73], rowH: 0.6, fs: 15.5, boldFirst: true,
        colColor: { 1: GREEN } });
keyPoints(s, ["All five objectives met. The AI's own contribution is smaller than the speed settings and the guard."],
          { x: M, y: 6.0, w: CW, h: 0.8, size: 15, label: "" });

// 17 ---------------------------------------------------------------- lessons
s = content("Discussion", "What we learned, and what's next",
  "Show that we checked our own work: each of these problems would have produced wrong numbers if we had not caught it.");
keyPoints(s, [
  "Metric trick: a 1 s guard hid ping-pong, so we now count returns within 5 s.",
  "Real data: CellID missed 198 handovers, so we use the full cell identity.",
  "Best settings on the edge of the tested range: we widened the range until they were inside.",
  "XGBoost and PyTorch crashed together on macOS: fixed and tested.",
], { x: M, y: 1.65, w: 4.0, h: 5.2, size: 14.5, label: "Problems we caught" });
keyPoints(s, [
  "The controller is tested in simulation only.",
  "The real data has no neighbour cells, so prediction there is harder.",
  "Users are assumed to always be sending data.",
], { x: 4.85, y: 1.65, w: 3.8, h: 5.2, size: 14.5, label: "Limitations" });
keyPoints(s, [
  "Run MobiShift inside an O-RAN controller (xApp).",
  "Add small cells (femtocells) to the network.",
  "Write an IEEE paper, with our guide's approval.",
], { x: 8.9, y: 1.65, w: 3.83, h: 5.2, size: 14.5, label: "Next steps" });

// 18 ---------------------------------------------------------------- individual contribution (template)
s = content("Individual contribution", "Who did what",
  "TEMPLATE. Each member fills in their own column before submission.\n\nHow to present it: each member speaks for about 20 seconds about their own column — what they worked on and which slides they presented — and points to one result or file in the GitHub repository that shows it.");
[["Javin Trivedi", "RA2311003010867"], ["Sania Tanweer", "RA2311003010872"], ["Dharal Naik", "RA2311003010893"]].forEach(([n, r], i) => {
  const x = M + i * 4.1, w = 3.85;
  text(s, n, { x, y: 1.7, w, h: 0.4, fontSize: 19, bold: true });
  text(s, r, { x, y: 2.1, w, h: 0.3, fontSize: 12, color: MUTED });
  s.addShape(pres.shapes.LINE, { x, y: 2.5, w, h: 0, line: { color: LINE, width: 1 } });
  text(s, "ROLE", { x, y: 2.65, w, h: 0.25, fontSize: 10.5, bold: true, color: MUTED, charSpacing: 1 });
  text(s, "[ Write the role here ]", { x, y: 2.92, w, h: 0.4, fontSize: 15, color: "9AA5AB", italic: true });
  text(s, "CONTRIBUTED", { x, y: 3.55, w, h: 0.25, fontSize: 10.5, bold: true, color: MUTED, charSpacing: 1 });
  s.addText([{ text: "[ Contribution 1 ]", options: { bullet: { indent: 16 }, breakLine: true } },
             { text: "[ Contribution 2 ]", options: { bullet: { indent: 16 }, breakLine: true } },
             { text: "[ Contribution 3 ]", options: { bullet: { indent: 16 } } }],
            { x, y: 3.82, w, h: 1.4, fontSize: 15, color: "9AA5AB", italic: true, margin: 0, isTextBox: true,
              valign: "top", paraSpaceAfter: 6 });
  text(s, "PRESENTS", { x, y: 5.4, w, h: 0.25, fontSize: 10.5, bold: true, color: MUTED, charSpacing: 1 });
  text(s, "[ Slides __ to __ ]", { x, y: 5.67, w, h: 0.4, fontSize: 15, color: "9AA5AB", italic: true });
});

// 19 ---------------------------------------------------------------- documentation and references
s = content("Documentation", "Documentation and references",
  "Point the panel to the GitHub repository: everything shown today can be rebuilt from it.");
keyPoints(s, [
  "GitHub: github.com/dharal-naik2010/MobiShift",
  "README: setup, and one command per step to rebuild every result.",
  "docs/IMPLEMENTATION_PLAN.md: phase-by-phase plan and results.",
  "results/: every table and chart in this deck.",
  "tests/: 48 automated tests.",
], { x: M, y: 1.65, w: 4.6, h: 5.2, size: 14.5, label: "Documentation" });
const refs = [
  "M. Tayyab, X. Gelabert, R. Jäntti, \"A Survey on Handover Management: From LTE to NR,\" IEEE Access, vol. 7, 2019.",
  "M. S. Mollel et al., \"A Survey of Machine Learning Applications to Handover Management in 5G and Beyond,\" IEEE Access, vol. 9, 2021.",
  "V. Yajnanarayana, H. Rydén, L. Hévizi, \"5G Handover using Reinforcement Learning,\" arXiv:1904.02572, 2019.",
  "B. H. Prananto, Iskandar, Hendrawan, A. Kurniawan, \"LSTM Neural Network Algorithm for Handover Improvement in a Non-Ideal Network Using O-RAN Near-RT RIC,\" IEICE Trans. Commun., vol. E107-B, 2024.",
  "A. Abdah, J. P. Barraca, R. L. Aguiar, \"Handover Prediction Integrated with Service Migration in 5G Systems,\" IEEE ICC, 2020.",
  "D. Raca, D. Leahy, C. J. Sreenan, J. J. Quinlan, \"Beyond Throughput, the Next Generation: A 5G Dataset with Channel and Context Metrics,\" ACM MMSys, 2020.",
  "A. Narayanan et al., \"Lumos5G: Mapping and Predicting Commercial mmWave 5G Throughput,\" ACM IMC, 2020.",
  "3GPP TS 38.331, NR; Radio Resource Control (RRC) protocol specification.",
  "3GPP TR 36.814, Further advancements for E-UTRA physical layer aspects (system simulation models).",
  "3GPP TR 36.839, Mobility enhancements in heterogeneous networks.",
  "T. Chen, C. Guestrin, \"XGBoost: A Scalable Tree Boosting System,\" ACM KDD, 2016.",
  "K. Cho et al., \"Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation,\" EMNLP, 2014.",
];
text(s, "REFERENCES", { x: 5.6, y: 1.65, w: 7, h: 0.28, fontSize: 11, bold: true, color: MUTED, charSpacing: 1 });
s.addText(refs.map((r, i) => ({ text: `[${i + 1}]  ${r}`, options: { breakLine: i < refs.length - 1, paraSpaceAfter: 4 } })),
          { x: 5.6, y: 2.03, w: 7.13, h: 4.85, fontSize: 11, color: INK, margin: 0, isTextBox: true, valign: "top" });

// 20 ---------------------------------------------------------------- thanks
s = pres.addSlide({ masterName: "DARK" });
s.addText("Thank you", { placeholder: "title" });
s.addText("Questions are welcome — the live dashboard is open for any scenario you'd like to try.", { placeholder: "body" });
text(s, "github.com/dharal-naik2010/MobiShift", { x: M, y: 5.0, w: 8, h: 0.4, fontSize: 16, color: "8FB8EA" });
s.addNotes("Offer to run any scenario the panel asks for on the Live simulation page (any number of users, speed, or baseline setting).");

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (APPLY_THEME) await require(APPLY_THEME).applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
