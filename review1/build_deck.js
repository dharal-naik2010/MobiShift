// Builds MobiShift_Review1.pptx.  Run: node review1/build_deck.js
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require(
  "/Users/dharalnaik/.claude/skills/synced/2fab1628-40e9-4d56-9572-c4f9ab8a762a_58217c2e-64c8-4d6a-80f7-75c9ddb352c9/pptx/scripts/apply_theme.js"
);

const DIR = __dirname;
const FIG = (f) => path.join(DIR, "figures", f);
const OUT = path.join(DIR, "MobiShift_Review1.pptx");
const AR = {}; // figure height / width, filled from the PNGs at build time
const FIGS = ["problem.png", "a3_event.png", "architecture.png", "predictor.png", "feasibility.png"];

const THEME = {
  name: "MobiShift",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1D3438", lt1: "FFFFFF", dk2: "2A7F78", lt2: "EEF5F3",
    accent1: "2A7F78", accent2: "D9692B", accent3: "1D3438",
    accent4: "7A8A8C", accent5: "B33A3A", accent6: "DCEBE8",
    hlink: "2A7F78", folHlink: "7A8A8C",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "MobiShift - Review 1";
pres.author = "MobiShift team";
const C = pres.SchemeColor;
const INK = C.text1, TEAL = C.accent1, ORANGE = C.accent2, GREY = C.accent4,
  RED = C.accent5, TINT = C.accent6, PALE = C.background2, WHITE = C.background1;

const W = 13.333, M = 0.6;

// ------------------------------------------------------------------ layouts
pres.defineSlideMaster({
  title: "TITLE",
  background: { color: INK },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.2, w: 8.4, h: 1.3,
      fontFace: THEME.headFontFace, fontSize: 60, bold: true, color: WHITE, margin: 0, align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 3.55, w: 8.0, h: 1.2,
      fontSize: 22, color: TINT, margin: 0, valign: "top" }, text: "" } },
  ],
});

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: WHITE },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 1.45, y: 0.38, w: 11.2, h: 0.7,
      fontFace: THEME.headFontFace, fontSize: 32, bold: true, color: INK, margin: 0, valign: "middle", align: "left" },
      text: "" } },
    { placeholder: { options: { name: "kicker", type: "body", x: 1.45, y: 1.06, w: 11.2, h: 0.45,
      fontSize: 17, italic: true, color: TEAL, margin: 0, valign: "top" }, text: "" } },
    { text: { text: "MobiShift · WMC Review 1", options: { x: M, y: 7.0, w: 5, h: 0.3,
      fontSize: 10, color: GREY, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.55, h: 0.3, fontSize: 10, color: GREY, align: "right" },
});

pres.defineSlideMaster({
  title: "CLOSING",
  background: { color: INK },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.6, w: 9, h: 1.2,
      fontFace: THEME.headFontFace, fontSize: 54, bold: true, color: WHITE, margin: 0, align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 3.9, w: 9, h: 1.0,
      fontSize: 22, color: TINT, margin: 0, valign: "top" }, text: "" } },
  ],
});

// ------------------------------------------------------------------ helpers
async function icon(Comp, color = "#FFFFFF") {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color, size: 256 }));
  const buf = await sharp(Buffer.from(svg)).resize(256, 256).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

// section number badge, the deck's motif
function badge(slide, n) {
  slide.addShape(pres.shapes.OVAL, { x: M, y: 0.45, w: 0.62, h: 0.62, fill: { color: ORANGE },
    line: { color: ORANGE }, objectName: "Section badge" });
  slide.addText(String(n), { x: M, y: 0.45, w: 0.62, h: 0.62, fontSize: 20, bold: true,
    color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true,
    fontFace: THEME.headFontFace, objectName: "Section number" });
}

function content(section, n, title, kicker, presenter, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  s.addText(kicker, { placeholder: "kicker" });
  if (n) badge(s, n);
  s.addNotes(`[Presenter: ${presenter}]\n\n${notes}`);
  return s;
}

function card(slide, x, y, w, h, fill = PALE, name = "Card") {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12,
    fill: { color: fill }, line: { color: fill }, objectName: name });
}

function iconCircle(slide, img, x, y, d = 0.6, fill = TEAL) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill },
    objectName: "Icon circle" });
  const p = d * 0.24;
  slide.addImage({ data: img, x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p, objectName: "Icon" });
}

function text(slide, t, opts) {
  slide.addText(t, { margin: 0, isTextBox: true, valign: "top", fontSize: 15, color: INK, ...opts });
}

function bullets(items, opts = {}) {
  return items.map((it, i) => {
    const runs = typeof it === "string" ? [{ text: it }] : it;
    return runs.map((r, j) => ({
      text: r.text,
      options: { ...(j === 0 ? { bullet: { indent: 16 }, paraSpaceAfter: 7 } : {}),
        ...(r.b ? { bold: true } : {}), ...(r.color ? { color: r.color } : {}), ...opts,
        ...(j === runs.length - 1 && i < items.length - 1 ? { breakLine: true } : {}) },
    }));
  }).flat();
}

// ------------------------------------------------------------------ build
(async () => {
  for (const f of FIGS) {
    const m = await sharp(FIG(f)).metadata();
    AR[f] = m.height / m.width;
  }
  const ic = {
    tower: await icon(fa.FaBroadcastTower), car: await icon(fa.FaCarSide),
    bolt: await icon(fa.FaBolt), signal: await icon(fa.FaSignal), train: await icon(fa.FaTrain),
    clock: await icon(fa.FaStopwatch), layers: await icon(fa.FaLayerGroup),
    brain: await icon(fa.FaBrain), sliders: await icon(fa.FaSlidersH), chart: await icon(fa.FaChartLine),
    db: await icon(fa.FaDatabase), code: await icon(fa.FaCode), laptop: await icon(fa.FaLaptopCode),
    shield: await icon(fa.FaShieldAlt), route: await icon(fa.FaRoute), wave: await icon(fa.FaWaveSquare),
    tree: await icon(fa.FaSitemap), redo: await icon(fa.FaRedoAlt), check: await icon(fa.FaCheckCircle),
    search: await icon(fa.FaSearch), book: await icon(fa.FaBookOpen),
  };

  // 1 ---------------------------------------------------------------- title
  pres.addSection({ title: "Opening" });
  let s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Opening" });
  s.addText("MobiShift", { placeholder: "title" });
  s.addText("AI-Based Mobility-Aware Handover Prediction and Optimization in Cellular Networks",
    { placeholder: "body" });
  // hex-cell motif on the right
  const hx = [[10.1, 1.4], [11.4, 2.15], [10.1, 2.9], [11.4, 3.65], [10.1, 4.4], [8.8, 3.65]];
  hx.forEach(([x, y], i) => s.addShape(pres.shapes.HEXAGON, { x, y, w: 1.5, h: 1.3,
    fill: { color: i === 2 ? ORANGE : TEAL, transparency: i === 2 ? 10 : 55 },
    line: { color: TINT, width: 1, transparency: 40 }, objectName: `Hex cell ${i + 1}` }));
  text(s, "Wireless Mobile Communication  ·  Review 1  ·  18 October 2026",
    { x: M, y: 5.0, w: 8, h: 0.4, fontSize: 16, color: TINT });
  text(s, "Team: [Member 1] ([Reg. No.])  ·  [Member 2] ([Reg. No.])  ·  [Member 3] ([Reg. No.])",
    { x: M, y: 5.55, w: 10, h: 0.4, fontSize: 16, color: WHITE });
  text(s, "Guide: [Faculty name]", { x: M, y: 6.0, w: 8, h: 0.4, fontSize: 16, color: WHITE });
  s.addNotes("[Presenter: Member 1]\n\nGood morning. We are presenting MobiShift: an AI-based, mobility-aware approach to predicting and optimizing handovers in cellular networks. I'll cover the problem and literature, [Member 2] covers the research gap, objectives, technical background and architecture, and [Member 3] covers the design details, methodology and feasibility.");

  // 2 ---------------------------------------------------------------- outline
  s = content("Opening", null, "Outline", "Seven parts, following the Review 1 rubric", "Member 1",
    "Quick roadmap of the talk: seven parts, matching the review criteria.");
  const sections = ["Problem identification and relevance", "Literature survey",
    "Research gap and justification", "Objectives and scope", "Technical knowledge",
    "Proposed architecture and design", "Methodology and feasibility"];
  sections.forEach((t, i) => {
    const col = i < 4 ? 0 : 1, row = i < 4 ? i : i - 4;
    const x = 1.45 + col * 5.9, y = 1.95 + row * 1.15;
    s.addShape(pres.shapes.OVAL, { x, y, w: 0.62, h: 0.62, fill: { color: i % 2 ? TEAL : ORANGE },
      line: { color: i % 2 ? TEAL : ORANGE }, objectName: "Outline number" });
    text(s, String(i + 1), { x, y, w: 0.62, h: 0.62, align: "center", valign: "middle",
      fontSize: 20, bold: true, color: WHITE, fontFace: THEME.headFontFace });
    text(s, t, { x: x + 0.85, y, w: 4.8, h: 0.62, valign: "middle", fontSize: 20 });
  });

  // 3 ---------------------------------------------------------------- problem
  pres.addSection({ title: "1 Problem" });
  s = content("1 Problem", 1, "Problem Identification and Relevance",
    "Today's handover is reactive and treats every user the same", "Member 1",
    "A handover moves a connection from one cell to another. In GSM, as we studied in Unit 3, the phone reports measurements about every half second and the network hands over when a neighbour beats the serving cell by HO_MARGIN. LTE and 5G do the same with the A3 event: the neighbour must be better by a margin (hysteresis) for a fixed waiting time (Time-to-Trigger).\n\nThe issue: Hys and TTT are the same for a pedestrian and a car at 120 km/h. Left plot: a fast user's signal collapses while the network is still waiting out the TTT, causing a radio link failure. Right plot: a slow user at the cell edge sees the two signals cross repeatedly due to shadowing, causing ping-pong handovers. These two plots are illustrative.");
  s.addText(bullets([
    [{ text: "Handover (HO): ", b: true }, { text: "moving a live connection from one cell to the next as the user moves" }],
    [{ text: "Trigger today: ", b: true }, { text: "GSM uses a HO_MARGIN (Unit 3); LTE/5G use the A3 event with a fixed margin (Hys) and waiting time (TTT)" }],
    [{ text: "Same settings for everyone, ", b: true }, { text: "walking or at 120 km/h" }],
    [{ text: "Result: ", b: true }, { text: "late HOs drop fast users; ping-pong wastes resources for slow users", color: RED }],
  ], { fontSize: 16 }), { x: M, y: 1.95, w: 4.1, h: 3.5, margin: 0, isTextBox: true, valign: "top", color: INK });
  s.addImage({ path: FIG("problem.png"), x: 4.9, y: 1.9, w: 7.85, h: 7.85 * AR["problem.png"],
    objectName: "Late handover vs ping-pong plots" });
  text(s, "Illustrative RSRP traces: what fixed Hys/TTT does to a fast user (left) and a slow user (right)",
    { x: 4.9, y: 4.95, w: 7.85, h: 0.35, fontSize: 11, italic: true, color: GREY });
  card(s, M, 5.6, 12.15, 0.95, INK, "Trade-off");
  text(s, [{ text: "The trade-off:  ", options: { bold: true, color: ORANGE } },
    { text: "large Hys/TTT means late HOs for fast users; small Hys/TTT means ping-pong for slow users. One fixed setting can't serve both.", options: { color: WHITE } }],
    { x: M + 0.35, y: 5.6, w: 11.5, h: 0.95, valign: "middle", fontSize: 16 });

  // 4 ---------------------------------------------------------------- relevance
  s = content("1 Problem", 1, "Problem Identification and Relevance",
    "Why this matters now: 5G makes handovers more frequent and more costly", "Member 1",
    "Four reasons this matters. 5G uses smaller, denser cells, so users cross cell edges far more often. More users move fast: connected cars, trains, drones. 5G promises low-latency, reliable services (URLLC, AR/VR) that cannot tolerate interruptions. And every unnecessary handover costs signalling and battery. A failed handover also hurts above the radio layer: as we saw in Unit 4 on mobile TCP, TCP reads the lost packets as congestion and drops into slow-start, so throughput collapses even after the link recovers. The industry answer so far, 3GPP's Mobility Robustness Optimization, tunes parameters per cell and slowly. We want to move to predictive, per-user handover.");
  const rel = [
    [ic.tower, "Denser 5G networks", "Smaller cells mean more cell-edge crossings per minute of travel"],
    [ic.car, "More high-speed users", "Connected vehicles (V2X), high-speed rail and drones need seamless links"],
    [ic.bolt, "Interruption-sensitive services", "Low-latency, high-reliability services (URLLC), AR/VR and remote control cannot tolerate HO failures"],
    [ic.signal, "Signalling, energy and TCP cost", "Failed HOs waste signalling and battery; the packet loss also pushes TCP into slow-start (Unit 4)"],
  ];
  rel.forEach(([img, h, d], i) => {
    const x = M + (i % 2) * 6.1, y = 1.9 + Math.floor(i / 2) * 1.75;
    card(s, x, y, 5.95, 1.55);
    iconCircle(s, img, x + 0.3, y + 0.42, 0.7);
    text(s, h, { x: x + 1.25, y: y + 0.28, w: 4.5, h: 0.4, fontSize: 18, bold: true });
    text(s, d, { x: x + 1.25, y: y + 0.72, w: 4.5, h: 0.7, fontSize: 14 });
  });
  card(s, M, 5.55, 12.05, 1.0, INK, "Takeaway");
  text(s, [{ text: "The need:  ", options: { bold: true, color: ORANGE } },
    { text: "move from reactive, one-size-fits-all handover to predictive, mobility-aware handover", options: { color: WHITE } }],
    { x: M + 0.35, y: 5.55, w: 11.4, h: 1.0, valign: "middle", fontSize: 18 });

  // 5-6 ---------------------------------------------------------------- literature
  pres.addSection({ title: "2 Literature" });
  const hdr = ["Work", "Approach", "Takeaway for MobiShift"].map((t) => ({ text: t,
    options: { bold: true, color: WHITE, fill: { color: TEAL }, fontSize: 14 } }));
  const row = (a, b, c) => [{ text: a, options: { bold: true } }, { text: b }, { text: c }];
  const tblOpts = { x: M, y: 1.85, w: 12.1, colW: [3.3, 4.6, 4.2], fontSize: 13, color: INK,
    valign: "middle", border: { type: "solid", pt: 0.75, color: "C9D8D5" }, margin: [5, 8, 5, 8],
    fill: { color: WHITE } };

  s = content("2 Literature", 2, "Literature Survey",
    "Handover management and ML-based handover (1/2)", "Member 1",
    "[1] Tayyab et al. is the standard survey of handover from LTE to 5G NR: procedures, parameters and why dense NR raises failure rates. [2] Mollel et al. survey ML for handover and classify approaches by training data. [3] Ericsson researchers frame handover as a contextual bandit solved with Q-learning to choose the target. [4] Prananto et al. (2024) run an LSTM xApp on the O-RAN near-real-time RIC to choose the target cell and beat the classic measurement-based handover. Together these show ML is promising for handover, mostly for target selection.");
  s.addTable([hdr,
    row("[1] Tayyab, Gelabert, Jäntti\nIEEE Access, 2019", "Survey of HO procedures and parameters from LTE to 5G NR", "Dense NR raises HO rate and failures; fixed parameters are a known pain point"),
    row("[2] Mollel et al.\nIEEE Access, 2021", "Survey of ML for HO; taxonomy by training data (visual vs network)", "Lists open challenges for ML-based HO, which motivates our design"),
    row("[3] Yajnanarayana, Rydén, Hévizi\narXiv, 2019", "HO as a contextual bandit, solved with Q-learning (Ericsson)", "RL can choose targets; we focus on timing and parameters per user"),
    row("[4] Prananto et al.\nIEICE Trans. Commun., 2024", "LSTM xApp on the O-RAN Near-RT RIC selects the target cell", "Confirms LSTMs suit HO time series; we add HO timing and per-user adaptation"),
  ], { ...tblOpts, rowH: [0.45, 0.95, 0.95, 0.95, 0.95] });

  s = content("2 Literature", 2, "Literature Survey",
    "Prediction, real-world datasets and the 3GPP standards (2/2)", "Member 1",
    "[5] Abdah et al. predict handovers to pre-migrate edge services and find simple predictors can be competitive on real data, so we will compare our deep model against tree-based baselines honestly. [6] Raca et al. released a real 5G driving dataset from Ireland with RSRP and cell IDs; we will use it for validation. [7] Lumos5G shows that mobility context strongly affects 5G performance. The 3GPP documents define our baseline (A3 event), our channel model, and our failure metrics.");
  s.addTable([hdr,
    row("[5] Abdah, Barraca, Aguiar\nIEEE ICC, 2020", "Predicts HOs to pre-migrate edge services; simple predictors competitive", "We benchmark the GRU against RF / XGBoost, not just the A3 rule"),
    row("[6] Raca et al.\nACM MMSys, 2020", "Public 5G trace dataset (Ireland): RSRP, cell ID, speed; static + driving", "Real-world data to validate beyond simulation"),
    row("[7] Narayanan et al., Lumos5G\nACM IMC, 2020", "ML prediction of commercial mmWave 5G throughput", "Mobility and context are key features, which supports our feature set"),
    row("[8–11] 3GPP TS 38.331, TR 36.814,\nTR 36.839, TS 36.902", "A3 event and TTT; macro path-loss model; HO failure types; MRO (SON)", "Our baseline, simulator models and evaluation metrics"),
  ], { ...tblOpts, rowH: [0.45, 0.95, 0.95, 0.95, 0.95] });

  // 7 ---------------------------------------------------------------- gap
  pres.addSection({ title: "3 Research gap" });
  s = content("3 Research gap", 3, "Research Gap and Justification",
    "What is missing, and why it is worth solving", "Member 2",
    "Four gaps. One: most ML work predicts the target cell or tunes parameters, rarely both in one loop. Two: tuning happens per cell, not per user. Three: models say which cell but not when, so the network can't prepare. Four: results are often simulation-only and for one mobility type.\n\nJustification: the standard already admits speed matters, since LTE/NR mobility-state estimation scales TTT for medium/high mobility. But it only has three states and infers speed by counting recent cell changes, so it is coarse and lags behind. MRO tunes per cell over long periods. And our own prototype, which we show later, confirms that no single fixed setting is best at every speed. A per-user predictive approach fills that gap.");
  const gaps = [
    ["Prediction and optimisation are separate", "Works either predict the target cell or tune Hys/TTT, rarely both in one loop"],
    ["Parameters tuned per cell, not per user", "A pedestrian and a car in the same cell get the same Hys/TTT"],
    ["\"Which cell\" but not \"when\"", "Without knowing a HO is imminent, the network can't prepare the target early"],
    ["Narrow evaluation", "Often simulation-only and a single mobility type"],
  ];
  gaps.forEach(([h, d], i) => {
    const y = 1.85 + i * 1.18;
    card(s, M, y, 6.9, 1.05);
    text(s, `G${i + 1}`, { x: M + 0.2, y, w: 0.7, h: 1.05, valign: "middle", fontSize: 24, bold: true,
      color: ORANGE, fontFace: THEME.headFontFace });
    text(s, h, { x: M + 1.0, y: y + 0.14, w: 5.7, h: 0.38, fontSize: 16, bold: true });
    text(s, d, { x: M + 1.0, y: y + 0.52, w: 5.7, h: 0.45, fontSize: 13.5 });
  });
  card(s, 7.8, 1.85, 4.9, 4.6, INK, "Justification");
  text(s, "Justification", { x: 8.15, y: 2.05, w: 4.3, h: 0.45, fontSize: 19, bold: true, color: ORANGE,
    fontFace: THEME.headFontFace });
  s.addText(bullets([
    "3GPP mobility-state estimation scales TTT by speed, but with only 3 states, inferred by counting cell changes (coarse, lagging)",
    "MRO (SON) tunes per cell over long periods, so it can't react to one user",
    "Our prototype: no fixed Hys/TTT is best at every speed (see Preliminary Result)",
    [{ text: "MobiShift: ", b: true, color: ORANGE }, { text: "predict per user whether a HO is coming and to which cell, then adapt Hys/TTT" }],
  ], { fontSize: 14, color: WHITE }), { x: 8.15, y: 2.6, w: 4.3, h: 3.7, margin: 0, isTextBox: true, valign: "top" });

  // 8 ---------------------------------------------------------------- objectives & scope
  pres.addSection({ title: "4 Objectives" });
  s = content("4 Objectives", 4, "Objectives and Scope",
    "Five objectives, clearly bounded", "Member 2",
    "Our five objectives map onto the four modules plus evaluation. Objective two is already partly done: our prototype quantifies the trade-off, as we will show. Scope: system-level simulation of intra-frequency handover with a 3GPP channel model and three mobility types, plus validation on a real dataset. We are not simulating the bit-level physical layer, inter-RAT handover or core signalling, and we are not deploying on real base stations.");
  const objs = [
    "Build a multi-cell simulator grounded in WMC and 3GPP models, with A3 as the baseline",
    "Quantify how the fixed Hys/TTT trade-off changes with user speed (3–120 km/h)",
    "Predict \"HO in the next 1 s\" and the target cell: compare LR, RF/XGBoost and GRU",
    "Design a controller that sets Hys/TTT per user from speed and the prediction",
    "Beat the best fixed A3 setting on RLF, ping-pong, HO rate, throughput; validate on real traces",
  ];
  objs.forEach((t, i) => {
    const y = 1.85 + i * 0.93;
    s.addShape(pres.shapes.OVAL, { x: M, y: y + 0.08, w: 0.5, h: 0.5, fill: { color: TEAL },
      line: { color: TEAL }, objectName: "Objective number" });
    text(s, String(i + 1), { x: M, y: y + 0.08, w: 0.5, h: 0.5, align: "center", valign: "middle",
      fontSize: 16, bold: true, color: WHITE });
    text(s, t, { x: M + 0.7, y, w: 6.2, h: 0.75, valign: "middle", fontSize: 15 });
  });
  card(s, 7.8, 1.85, 4.9, 2.95, TINT, "In scope");
  text(s, "In scope", { x: 8.1, y: 2.0, w: 4.3, h: 0.4, fontSize: 17, bold: true, color: TEAL });
  s.addText(bullets(["System-level, intra-frequency HO", "19 hex cells, 3GPP macro channel",
    "3 mobility models, 3–120 km/h", "Validation on a public 5G dataset",
    "Stretch: macro + femtocell (Unit 5)"], { fontSize: 14 }),
    { x: 8.1, y: 2.45, w: 4.4, h: 2.25, margin: 0, isTextBox: true, valign: "top", color: INK });
  card(s, 7.8, 4.95, 4.9, 1.6, PALE, "Out of scope");
  text(s, "Out of scope", { x: 8.1, y: 5.05, w: 4.3, h: 0.4, fontSize: 17, bold: true, color: GREY });
  s.addText(bullets(["Bit-level PHY simulation", "Inter-RAT HO, core-network signalling",
    "Deployment on real base stations"], { fontSize: 14 }),
    { x: 8.1, y: 5.45, w: 4.4, h: 1.05, margin: 0, isTextBox: true, valign: "top", color: INK });

  // 9-11 ---------------------------------------------------------------- technical knowledge
  pres.addSection({ title: "5 Technical knowledge" });
  s = content("5 Technical knowledge", 5, "Technical Knowledge",
    "How a handover decision is made: from GSM (Unit 3) to LTE / 5G (TS 38.331)", "Member 2",
    "Start from GSM, Unit 3: the mobile station reports measurements about every half second, and the BSC hands over when a neighbour beats the serving cell by HO_MARGIN. LTE and 5G formalise the same idea. Key quantities: RSRP is the average power of a cell's reference signals; SINR measures quality. The A3 entering condition compares neighbour and serving measurements with offsets and a hysteresis. It must hold for the whole Time-to-Trigger before the phone sends a measurement report. Larger Hys/TTT means fewer ping-pongs but later handovers, which is exactly the trade-off MobiShift manages per user. Radio link failure is declared when quality stays below the out-of-sync threshold long enough; ping-pong is a return to the source cell within a short time.");
  card(s, M, 1.85, 5.6, 1.0, INK, "A3 formula");
  text(s, "A3 entering condition", { x: M + 0.3, y: 1.92, w: 5, h: 0.35, fontSize: 13, color: TINT });
  text(s, "Mn + Ofn + Ocn − Hys  >  Mp + Ofp + Ocp + Off", { x: M + 0.3, y: 2.25, w: 5.2, h: 0.5,
    fontSize: 18, bold: true, color: WHITE, fontFace: "Cambria Math" });
  const tk = [
    ["GSM", "reports every ~0.5 s; HO if neighbour > serving + HO_MARGIN"],
    ["RSRP / SINR", "signal power / quality of a cell, measured by the UE"],
    ["Hys, TTT", "margin to beat (dB), held for TTT (40–1024 ms)"],
    ["RLF", "link lost before HO completes (too late)"],
    ["Ping-pong", "HO back to the source cell within a short time"],
  ];
  tk.forEach(([k, v], i) => {
    const y = 3.05 + i * 0.68;
    text(s, k, { x: M, y, w: 1.55, h: 0.55, fontSize: 15, bold: true, color: TEAL, valign: "middle" });
    text(s, v, { x: M + 1.6, y, w: 4.0, h: 0.55, fontSize: 14, valign: "middle" });
  });
  s.addImage({ path: FIG("a3_event.png"), x: 6.6, y: 1.85, w: 6.1, h: 6.1 * AR["a3_event.png"],
    objectName: "A3 event diagram" });
  text(s, "Bigger Hys/TTT: fewer ping-pongs, but later HOs. MobiShift sets them per user.",
    { x: 6.6, y: 5.65, w: 6.1, h: 0.6, fontSize: 13, italic: true, color: GREY });

  s = content("5 Technical knowledge", 5, "Technical Knowledge",
    "Radio channel and mobility models used in the simulator (Units 1, 2, 5)", "Member 2",
    "Every block of the simulator comes from our syllabus or the 3GPP models. Path loss: Unit 5 gives the free-space formula; for a realistic macro cell we use the 3GPP formula at 2 GHz, plus 8 dB log-normal shadowing that is correlated over about 50 metres, which is what causes ping-pong. SINR combines Unit 2 and Unit 1: interference comes from cells reusing the same frequencies, and noise is thermal noise kTB plus the receiver noise figure. Throughput uses Shannon capacity from Unit 5. Doppler shows why speed matters: at 120 km/h and 2 GHz the channel changes about 220 times a second. Three mobility models cover pedestrians, city vehicles and highway users, which links to VANETs in Unit 5.");
  const ch = [
    [ic.wave, "Path loss + shadowing", "Free space (Unit 5):\n   20log₁₀d + 20log₁₀f − 27.55\nMacro (3GPP): 128.1 + 37.6·log₁₀(d km)\nShadowing: σ = 8 dB, correlated over 50 m"],
    [ic.layers, "SINR (Units 1 and 2)", "SINR = S / (Σ co-channel I + N)\nN = kTB + NF ≈ −95 dBm (10 MHz)\nInterference from reused frequencies"],
    [ic.clock, "Capacity, Doppler (Unit 5)", "C = B·log₂(1 + SINR)\nf_d = v·f꜀ / c\n120 km/h at 2 GHz ≈ 222 Hz"],
  ];
  ch.forEach(([img, h, d], i) => {
    const x = M + i * 4.08;
    card(s, x, 1.85, 3.9, 2.6);
    iconCircle(s, img, x + 0.25, 2.0, 0.6);
    text(s, h, { x: x + 1.0, y: 2.0, w: 2.75, h: 0.6, fontSize: 15.5, bold: true, valign: "middle" });
    text(s, d, { x: x + 0.25, y: 2.75, w: 3.5, h: 1.6, fontSize: 14, paraSpaceAfter: 4 });
  });
  text(s, "Mobility models", { x: M, y: 4.6, w: 5, h: 0.4, fontSize: 18, bold: true, color: TEAL,
    fontFace: THEME.headFontFace });
  const mob = [
    ["Random Waypoint", "Pedestrian, 3–6 km/h", "random destinations and pauses"],
    ["Manhattan grid", "Urban vehicle, 20–60 km/h", "streets with turns at junctions"],
    ["Gauss-Markov", "Highway, 80–120 km/h", "smooth motion, as in VANETs (Unit 5)"],
  ];
  mob.forEach(([h, sp, d], i) => {
    const x = M + i * 4.08;
    card(s, x, 5.05, 3.9, 1.45, TINT);
    text(s, h, { x: x + 0.25, y: 5.15, w: 3.4, h: 0.4, fontSize: 16, bold: true });
    text(s, sp, { x: x + 0.25, y: 5.53, w: 3.4, h: 0.35, fontSize: 14, color: ORANGE, bold: true });
    text(s, d, { x: x + 0.25, y: 5.9, w: 3.4, h: 0.5, fontSize: 13.5 });
  });

  s = content("5 Technical knowledge", 5, "Technical Knowledge",
    "AI / ML: a model ladder, from simple to deep", "Member 2",
    "We compare three models on the same data, from simple to deep. Logistic regression is the baseline. Random Forest and XGBoost are tree ensembles that are often very strong on tabular features; the literature we reviewed found simple predictors can be competitive on real data. The GRU is a gated recurrent network that reads the last two seconds of measurements and learns the trend. Whichever model wins on F1 and lead time feeds the controller. The label is: will a handover happen in the next one second. That makes it a real forecast rather than a copy of the A3 rule. Handovers are rare, so we use class weights and report F1, and we split train and test by trajectory so no user appears in both.");
  const ml = [
    [ic.chart, "1 · Logistic Regression", "Linear baseline: probability of a HO in the next 1 s from current features. Fast, explainable.", "scikit-learn"],
    [ic.tree, "2 · Random Forest / XGBoost", "Tree ensembles on engineered features (ΔRSRP, speed, time in cell). Often strong on tabular data.", "scikit-learn, XGBoost"],
    [ic.brain, "3 · GRU", "Gated recurrent network over the last ~2 s window: learns the signal trend, not just its level.", "PyTorch · Cho et al. 2014"],
    [ic.check, "Labels and training", "Label = HO within the next 1 s, so it's a real forecast. Rare events: class weights, report F1. Split by trajectory.", "Avoids leakage"],
  ];
  ml.forEach(([img, h, d, f], i) => {
    const x = M + (i % 2) * 6.1, y = 1.85 + Math.floor(i / 2) * 2.35;
    card(s, x, y, 5.95, 2.2);
    iconCircle(s, img, x + 0.3, y + 0.3, 0.65);
    text(s, h, { x: x + 1.15, y: y + 0.3, w: 4.6, h: 0.65, fontSize: 18, bold: true, valign: "middle" });
    text(s, d, { x: x + 0.3, y: y + 1.05, w: 5.4, h: 0.75, fontSize: 14 });
    text(s, f, { x: x + 0.3, y: y + 1.78, w: 5.4, h: 0.3, fontSize: 11, italic: true, color: GREY });
  });

  s = content("5 Technical knowledge", 5, "Technical Knowledge",
    "Where each WMC unit is used in MobiShift", "Member 2",
    "This map shows the project is built on our course. Unit 1 gives us noise for the SINR. Unit 2 gives the cellular concept, co-channel interference and frequency reuse. Unit 3 is the heart of it: GSM handover decision and procedure, and LTE. Unit 4 explains why failed handovers hurt TCP throughput. Unit 5 gives the path-loss and Shannon formulas, VANET mobility, and femtocells for our stretch scenario.");
  const uh = ["Unit", "Topics we use", "Role in MobiShift"].map((t) => ({ text: t,
    options: { bold: true, color: WHITE, fill: { color: TEAL }, fontSize: 14 } }));
  const ur = (a, b, c, hl) => [{ text: a, options: { bold: true, fill: { color: hl ? "F8E4D6" : PALE } } },
    { text: b, options: hl ? { fill: { color: "FDF3EC" } } : {} }, { text: c, options: hl ? { fill: { color: "FDF3EC" } } : {} }];
  s.addTable([uh,
    ur("Unit 1 · Fundamentals", "Signals, noise (thermal), modulation", "Noise floor N = kTB + NF in the SINR"),
    ur("Unit 2 · Principles of mobile", "Cells, signal strength, co-channel interference, frequency reuse", "Hex layout; SINR from reused-frequency interference"),
    ur("Unit 3 · GSM → LTE", "Handover decision (HO_MARGIN), measurement reports, HO types and procedure; LTE, SON", "The core: baseline HO rule, timing, LTE setting", true),
    ur("Unit 4 · Mobile IP / TCP", "Mobile IP, TCP slow-start, TCP freezing", "Why failed HOs collapse throughput"),
    ur("Unit 5 · Standards", "Path loss, RSSI, Shannon capacity, VANET, femtocells", "Path-loss and capacity formulas; vehicle users; femtocell stretch"),
  ], { x: M, y: 1.85, w: 12.1, colW: [3.0, 4.9, 4.2], rowH: [0.45, 0.8, 0.8, 0.95, 0.8, 0.8],
    fontSize: 14, color: INK, valign: "middle", border: { type: "solid", pt: 0.75, color: "C9D8D5" },
    margin: [5, 8, 5, 8], fill: { color: WHITE } });

  // 12-14 ---------------------------------------------------------------- architecture
  pres.addSection({ title: "6 Architecture" });
  s = content("6 Architecture", 6, "Proposed Architecture and Design",
    "MobiShift: a four-layer, closed-loop architecture", "Member 2",
    "Walk through the diagram left to right. Layer 1 is the network: cells, users and the radio channel. Phones send measurement reports to Layer 2, which turns them into features over a sliding window. Layer 3, the intelligence layer, runs the best model from our ladder: it predicts whether a handover will happen in the next second and to which cell, and classifies the user's speed. Layer 4 uses that to set Hys/TTT for that user, prepare the target early, or hold back a ping-pong. Commands go back to the network, and KPIs feed back so the controller can be tuned. The standard A3 runs underneath as the fallback and baseline.");
  const aw = 11.6;
  s.addImage({ path: FIG("architecture.png"), x: (W - aw) / 2, y: 1.75, w: aw, h: aw * AR["architecture.png"],
    objectName: "MobiShift architecture diagram" });
  text(s, "Closed loop: KPIs feed back to the controller  ·  Standard A3 stays as fallback and baseline  ·  Each layer is built and tested separately",
    { x: M, y: 6.55, w: 12.1, h: 0.35, fontSize: 13, italic: true, color: GREY, align: "center" });

  s = content("6 Architecture", 6, "Proposed Architecture and Design",
    "Layer-by-layer design: inputs, processing, outputs", "Member 3",
    "This table is the contract between layers, and it is also how we split the work. Measurements are sampled every 100 ms; features are built over a window of about 20 samples. The labels come straight from the simulator: whether a handover happens within the next second, and to which cell.");
  const lh = ["Layer", "Inputs", "Processing", "Outputs"].map((t) => ({ text: t,
    options: { bold: true, color: WHITE, fill: { color: INK }, fontSize: 14 } }));
  const lr = (a, b, c, d, f) => [{ text: a, options: { bold: true, fill: { color: f } } },
    { text: b }, { text: c }, { text: d }];
  s.addTable([lh,
    lr("1 · Network & Mobility", "Cell layout, UE speed, mobility model", "Path loss, shadowing, co-channel SINR every 100 ms; A3 baseline", "RSRP/SINR traces, HO and RLF events", PALE),
    lr("2 · Data", "Raw traces", "Normalise; ΔRSRP, speed, heading; ~2 s windows; labels", "Feature windows + labels (HO in next 1 s, target cell)", PALE),
    lr("3 · Intelligence", "Feature windows", "Model ladder (LR, RF/XGBoost, GRU); best one selected", "P(HO in next 1 s), target cell, confidence, speed class", TINT),
    lr("4 · Decision", "Predictions + KPIs", "Per-user Hys/TTT rule, early preparation, ping-pong guard", "HO command, updated Hys/TTT", "F8E4D6"),
  ], { x: M, y: 1.85, w: 12.1, colW: [2.6, 2.7, 3.9, 2.9], rowH: [0.45, 0.95, 0.95, 0.95, 0.95],
    fontSize: 14, color: INK, valign: "middle", border: { type: "solid", pt: 0.75, color: "C9D8D5" },
    margin: [5, 8, 5, 8], fill: { color: WHITE } });
  text(s, "Each layer exposes a fixed interface, so the three of us can build and test in parallel.",
    { x: M, y: 6.3, w: 12, h: 0.4, fontSize: 13, italic: true, color: GREY });

  s = content("6 Architecture", 6, "Proposed Architecture and Design",
    "Inside the predictor: one input window, three candidate models, two outputs", "Member 3",
    "The predictor takes the last two seconds of measurements: RSRP of the serving cell and the top three neighbours, SINR, speed, heading and how fast the signal is changing. We train three models on exactly the same windows: logistic regression, Random Forest or XGBoost, and a GRU. The one with the best F1 and lead time is used. It outputs two things: the probability of a handover in the next second, and which neighbour it will go to. Both feed the controller on the next slide.");
  const pw = 10.4;
  s.addImage({ path: FIG("predictor.png"), x: (W - pw) / 2, y: 1.8, w: pw, h: pw * AR["predictor.png"],
    objectName: "Predictor design diagram" });
  text(s, "Selection rule: the model with the best F1 at a useful lead time is deployed; the others are reported as baselines.",
    { x: M, y: 6.3, w: 12.1, h: 0.4, fontSize: 13, italic: true, color: GREY, align: "center" });

  s = content("6 Architecture", 6, "Proposed Architecture and Design",
    "Inside the adaptive controller: speed-aware settings plus prediction", "Member 3",
    "The controller starts as an interpretable rule: smaller Hys and TTT for fast users so they hand over in time, larger for slow users to suppress ping-pong. These are starting values in 3GPP's allowed ranges; the final values come from our simulation sweep. On top of that, if the model is confident a handover is coming within the next second, we prepare the predicted target cell early. A guard timer blocks an immediate return to the previous cell unless the signal gap is large. And if the model is unsure, standard A3 decides, so MobiShift can never be worse than the baseline by design.");
  const ch2 = [["Speed class", "Hys", "TTT"], ["Pedestrian  (< 10 km/h)", "3 dB", "320 ms"],
    ["Vehicular  (10–60 km/h)", "2 dB", "160 ms"], ["High-speed  (> 60 km/h)", "1 dB", "80 ms"]];
  s.addTable(ch2.map((r, i) => r.map((t, j) => ({ text: t, options: i === 0
    ? { bold: true, color: WHITE, fill: { color: ORANGE } }
    : { bold: j === 0, fill: { color: i % 2 ? WHITE : PALE } } }))),
  { x: M, y: 1.95, w: 6.0, colW: [3.2, 1.3, 1.5], rowH: 0.55, fontSize: 15, color: INK,
    valign: "middle", border: { type: "solid", pt: 0.75, color: "C9D8D5" }, margin: [4, 8, 4, 8] });
  text(s, "Starting values (3GPP ranges); final values from the simulation sweep", { x: M, y: 4.25, w: 6.0, h: 0.3,
    fontSize: 11, italic: true, color: GREY });
  card(s, 7.1, 1.95, 5.6, 4.55, PALE, "Controller logic");
  text(s, "Per-user decision, every 100 ms", { x: 7.4, y: 2.1, w: 5.0, h: 0.4, fontSize: 17, bold: true,
    color: TEAL, fontFace: THEME.headFontFace });
  s.addText(bullets([
    [{ text: "Early preparation: ", b: true }, { text: "if P(HO in next 1 s) > 0.8, prepare the predicted target cell" }],
    [{ text: "Ping-pong guard: ", b: true }, { text: "block return to the previous cell for T_guard unless the RSRP gap is large" }],
    [{ text: "Fallback: ", b: true }, { text: "low confidence means standard A3 decides" }],
    [{ text: "Never worse by design: ", b: true }, { text: "the baseline A3 path is always available" }],
  ], { fontSize: 15 }), { x: 7.4, y: 2.65, w: 5.05, h: 3.7, margin: 0, isTextBox: true, valign: "top", color: INK });
  card(s, M, 4.75, 6.0, 1.75, INK, "Intuition");
  text(s, [{ text: "Intuition:  ", options: { bold: true, color: ORANGE } },
    { text: "fast users need to hand over early (small Hys/TTT); slow users need patience (large Hys/TTT) to avoid ping-pong.", options: { color: WHITE } }],
    { x: M + 0.3, y: 4.75, w: 5.4, h: 1.75, valign: "middle", fontSize: 15 });

  // 15-18 ---------------------------------------------------------------- methodology
  pres.addSection({ title: "7 Methodology" });
  s = content("7 Methodology", 7, "Methodology and Feasibility",
    "Six-step workflow, from simulation to evaluation", "Member 3",
    "Step one, simulate the network and users. Step two, sweep a grid of fixed Hys and TTT values and find the best fixed setting; that is our baseline, so the comparison is fair. Step three, build two-second windows and the label, handover in the next second. Step four, train the model ladder. Step five, plug the best model into the adaptive controller. Step six, evaluate in simulation and on the real Irish 5G traces, where cell-ID changes give us real handover labels. Experiments: three mobility classes, several speeds, five random seeds each.");
  const steps = [["Simulate", "Hex cells, SINR, 3 mobility models"],
    ["Sweep", "Grid of fixed Hys/TTT; find the best fixed"], ["Dataset", "2 s windows; label: HO in next 1 s"],
    ["Train", "LR → RF / XGBoost → GRU"], ["Optimise", "Speed- and prediction-aware Hys/TTT"],
    ["Evaluate", "Simulation + real 5G traces"]];
  const sw = 1.85, gap = 0.2;
  steps.forEach(([h, d], i) => {
    const x = M + i * (sw + gap);
    card(s, x, 1.95, sw, 2.5, i >= 4 ? "F8E4D6" : PALE);
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 2.15, w: 0.55, h: 0.55,
      fill: { color: i >= 4 ? ORANGE : TEAL }, line: { color: i >= 4 ? ORANGE : TEAL }, objectName: "Step number" });
    text(s, String(i + 1), { x: x + 0.2, y: 2.15, w: 0.55, h: 0.55, align: "center", valign: "middle",
      fontSize: 17, bold: true, color: WHITE });
    text(s, h, { x: x + 0.2, y: 2.9, w: sw - 0.35, h: 0.4, fontSize: 17, bold: true });
    text(s, d, { x: x + 0.2, y: 3.35, w: sw - 0.35, h: 1.0, fontSize: 13 });
    if (i < steps.length - 1) s.addShape(pres.shapes.LINE, { x: x + sw + 0.02, y: 3.2, w: gap - 0.04, h: 0,
      line: { color: GREY, width: 1.75, endArrowType: "triangle" }, objectName: "Flow arrow" });
  });
  card(s, M, 4.75, 12.1, 1.75, INK, "Experiment design");
  text(s, "Experiment design", { x: M + 0.35, y: 4.9, w: 5, h: 0.4, fontSize: 17, bold: true, color: ORANGE,
    fontFace: THEME.headFontFace });
  s.addText(bullets([
    "Scenarios: 3 mobility classes × several speeds × 5 random seeds",
    "Compared: best fixed A3 setting vs ML-only vs MobiShift (prediction + adaptation)",
    "Real-world check: cell-ID changes in the Raca et al. 5G driving traces give real HO labels for the predictor",
  ], { fontSize: 14, color: WHITE }), { x: M + 0.35, y: 5.35, w: 11.4, h: 1.1, margin: 0, isTextBox: true, valign: "top" });

  s = content("7 Methodology", 7, "Methodology and Feasibility",
    "How we will measure success", "Member 3",
    "We measure two things. Prediction quality: precision, recall and F1 for handover-in-the-next-second, since handovers are rare; target-cell accuracy; and lead time, meaning how early the prediction is reliable. Network quality, using the 3GPP TR 36.839 definitions: radio link failures from too-late handovers, ping-pong within one second, handovers per user per minute, and throughput from the Shannon formula. Success means beating the best fixed A3 setting, not a weak one.");
  const mp = [["Precision, recall, F1", "is a HO coming within 1 s?"],
    ["Target-cell accuracy", "is the predicted next cell correct?"], ["Lead time", "how early can we predict reliably?"]];
  const mn = [["RLF rate", "too-late HOs (3GPP TR 36.839)"], ["Ping-pong rate", "returns within 1 s"],
    ["HOs / user / min", "signalling load"], ["Throughput", "Shannon: B·log₂(1 + SINR)"]];
  [[mp, "Prediction quality", ic.brain, M], [mn, "Network quality", ic.chart, 6.75]].forEach(([list, h, img, x]) => {
    iconCircle(s, img, x, 1.85, 0.6);
    text(s, h, { x: x + 0.8, y: 1.85, w: 4.5, h: 0.6, fontSize: 19, bold: true, valign: "middle",
      fontFace: THEME.headFontFace });
    list.forEach(([k, v], i) => {
      const y = 2.65 + i * 0.85;
      card(s, x, y, 5.95, 0.72);
      text(s, k, { x: x + 0.25, y, w: 3.0, h: 0.72, fontSize: 14.5, bold: true, valign: "middle" });
      text(s, v, { x: x + 3.25, y, w: 2.6, h: 0.72, fontSize: 13, valign: "middle", color: GREY });
    });
  });
  card(s, M, 6.15, 12.1, 0.62, TINT, "Success criterion");
  text(s, [{ text: "Success = ", options: { bold: true, color: TEAL } },
    { text: "beat the best fixed A3 setting: fewer RLFs for fast users and fewer ping-pongs for slow users", options: {} }],
    { x: M + 0.3, y: 6.15, w: 11.5, h: 0.62, valign: "middle", fontSize: 15 });

  s = content("7 Methodology", 7, "Methodology and Feasibility",
    "Preliminary result: no fixed Hys/TTT is best at every speed", "Member 3",
    "We already built a prototype to test our core claim. Nineteen cells, the 3GPP macro path loss, 8 dB shadowing, interference from every cell, and the standard A3 handover. Sixty users for two minutes at each of four speeds; it runs in about two seconds. Left: radio link failures. Right: ping-pong. The lightest line, the aggressive setting, has almost no failures but about 30 percent ping-pong at every speed. The darkest, conservative setting, has almost no ping-pong, but failures grow about ten times from walking speed to 120 km/h. The middle setting is near perfect for pedestrians but drops links and ping-pongs at high speed. So the best setting depends on speed, which is exactly what MobiShift adapts. This is a single prototype run; Review 2 will use multiple seeds.");
  s.addImage({ path: FIG("feasibility.png"), x: M, y: 1.8, w: 8.2, h: 8.2 * AR["feasibility.png"],
    objectName: "Prototype RLF and ping-pong vs speed" });
  text(s, "Prototype: 19 cells, 3GPP macro path loss, 8 dB shadowing, A3 handover; 60 users × 2 min per speed, single run (sim/prototype.py)",
    { x: M, y: 1.85 + 8.2 * AR["feasibility.png"], w: 8.2, h: 0.5, fontSize: 11, italic: true, color: GREY });
  const stats = [["~30%", "ping-pong with the aggressive setting (1 dB, 40 ms), at every speed"],
    ["10×", "more RLFs at 120 vs 3 km/h with the conservative setting (4 dB, 640 ms)"],
    ["0% → 6%", "ping-pong for the middle setting (3 dB, 320 ms) from 3 to 120 km/h"]];
  stats.forEach(([n, d], i) => {
    const y = 1.85 + i * 1.22;
    card(s, 9.1, y, 3.6, 1.08);
    text(s, n, { x: 9.3, y: y + 0.1, w: 3.2, h: 0.45, fontSize: 24, bold: true, color: ORANGE,
      fontFace: THEME.headFontFace });
    text(s, d, { x: 9.3, y: y + 0.55, w: 3.25, h: 0.5, fontSize: 12 });
  });
  card(s, M, 5.7, 12.1, 0.85, INK, "Takeaway");
  text(s, [{ text: "Takeaway:  ", options: { bold: true, color: ORANGE } },
    { text: "the best setting depends on speed, so per-user adaptation is justified, and the simulator already works", options: { color: WHITE } }],
    { x: M + 0.35, y: 5.7, w: 11.4, h: 0.85, valign: "middle", fontSize: 16 });

  s = content("7 Methodology", 7, "Methodology and Feasibility",
    "Feasible with free tools, open data and a laptop", "Member 3",
    "Feasibility on four fronts. Technical: everything is Python and already installed. Data: the simulator generates unlimited labelled data, and the Raca et al. dataset is public. Compute: the prototype you just saw runs in about two seconds, and our models train in minutes. Risks: the gap between simulation and reality, which we address with real traces; class imbalance, handled with class weights; and time, which we address by building the simple models first and the GRU last. We chose our own simulator over ns-3 or MATLAB because it is transparent and integrates directly with PyTorch, while still following 3GPP models.");
  const fz = [
    [ic.code, "Technical", "Python · NumPy · scikit-learn · XGBoost · PyTorch · matplotlib. All free; already set up."],
    [ic.db, "Data", "Unlimited labelled data from our simulator + public Raca et al. 5G traces."],
    [ic.laptop, "Compute", "Working prototype (19 cells, 240 users) runs in ~2 s on a laptop; models train in minutes."],
    [ic.shield, "Risks and mitigation", "Sim-to-real: real traces. Rare HOs: class weights. Time: simple models first, GRU last."],
  ];
  fz.forEach(([img, h, d], i) => {
    const x = M + (i % 2) * 6.1, y = 1.85 + Math.floor(i / 2) * 1.9;
    card(s, x, y, 5.95, 1.72);
    iconCircle(s, img, x + 0.3, y + 0.3, 0.65);
    text(s, h, { x: x + 1.15, y: y + 0.3, w: 4.6, h: 0.65, fontSize: 18, bold: true, valign: "middle" });
    text(s, d, { x: x + 1.15, y: y + 0.92, w: 4.6, h: 0.75, fontSize: 13.5 });
  });
  text(s, "Why not ns-3 / MATLAB? Our simulator uses the same 3GPP models, but stays transparent, fast to iterate, and plugs straight into Python ML.",
    { x: M, y: 5.75, w: 12.1, h: 0.6, fontSize: 13.5, italic: true, color: GREY });

  s = content("7 Methodology", 7, "Methodology and Feasibility",
    "Plan to Review 2 (30 October) and who owns what", "Member 3",
    "Timeline to Review 2 on 30 October. Member 1 owns the simulator, the parameter sweep and the dataset. Member 2 owns the model ladder and the real-trace validation. Member 3 owns the adaptive controller, evaluation and demo. The last three days are integration, results and the Review 2 deck. After that, with our guide's approval, we would like to turn the results into an IEEE-format paper.");
  const days = ["19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30"];
  const gx = 3.3, gw = 9.4, dw = gw / days.length;
  days.forEach((d, i) => text(s, d, { x: gx + i * dw, y: 1.85, w: dw, h: 0.3, fontSize: 12,
    color: GREY, align: "center" }));
  text(s, "October", { x: M, y: 1.85, w: 2.5, h: 0.3, fontSize: 12, color: GREY });
  const tasks = [["Simulator + sweep + dataset", "Member 1", 0, 4, TEAL],
    ["Model ladder + real traces", "Member 2", 4, 4, TEAL], ["Controller + evaluation", "Member 3", 4, 6, ORANGE],
    ["Integration + results", "All", 8, 3, INK], ["Review 2", "", 11, 1, RED]];
  tasks.forEach(([t, who, st, len, col], i) => {
    const y = 2.3 + i * 0.62;
    text(s, t, { x: M, y, w: 2.65, h: 0.48, fontSize: 13.5, bold: true, valign: "middle" });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: gx + st * dw + 0.03, y: y + 0.06, w: len * dw - 0.06,
      h: 0.38, rectRadius: 0.08, fill: { color: col }, line: { color: col }, objectName: "Gantt bar" });
    if (who) text(s, who, { x: gx + st * dw + 0.12, y: y + 0.06, w: len * dw - 0.2, h: 0.38,
      fontSize: 12, color: WHITE, bold: true, valign: "middle" });
  });
  const team = [["Member 1", "Simulator · parameter sweep · dataset"],
    ["Member 2", "LR / RF / GRU models · real-trace check"], ["Member 3", "Controller · evaluation · demo"]];
  team.forEach(([n, r], i) => {
    const x = M + i * 4.08;
    card(s, x, 5.55, 3.9, 1.05, i === 2 ? "F8E4D6" : TINT);
    text(s, `[${n}]`, { x: x + 0.25, y: 5.65, w: 3.4, h: 0.38, fontSize: 16, bold: true });
    text(s, r, { x: x + 0.25, y: 6.05, w: 3.5, h: 0.45, fontSize: 13 });
  });

  // 19 ---------------------------------------------------------------- references
  pres.addSection({ title: "Closing" });
  s = content("Closing", null, "References", "Papers and standards cited", "Member 3",
    "References for the review panel.");
  const refs = [
    "M. Tayyab, X. Gelabert, R. Jäntti, \"A Survey on Handover Management: From LTE to NR,\" IEEE Access, vol. 7, pp. 118907–118930, 2019.",
    "M. S. Mollel et al., \"A Survey of Machine Learning Applications to Handover Management in 5G and Beyond,\" IEEE Access, vol. 9, pp. 45770–45802, 2021.",
    "V. Yajnanarayana, H. Rydén, L. Hévizi, \"5G Handover using Reinforcement Learning,\" arXiv:1904.02572, 2019.",
    "B. H. Prananto, Iskandar, Hendrawan, A. Kurniawan, \"LSTM Neural Network Algorithm for Handover Improvement in a Non-Ideal Network Using O-RAN Near-RT RIC,\" IEICE Trans. Commun., vol. E107-B, no. 6, 2024.",
    "A. Abdah, J. P. Barraca, R. L. Aguiar, \"Handover Prediction Integrated with Service Migration in 5G Systems,\" in Proc. IEEE ICC, 2020.",
    "D. Raca, D. Leahy, C. J. Sreenan, J. J. Quinlan, \"Beyond Throughput, the Next Generation: A 5G Dataset with Channel and Context Metrics,\" in Proc. ACM MMSys, pp. 303–308, 2020.",
    "A. Narayanan et al., \"Lumos5G: Mapping and Predicting Commercial mmWave 5G Throughput,\" in Proc. ACM IMC, pp. 176–193, 2020.",
    "3GPP TS 38.331, NR; Radio Resource Control (RRC) protocol specification.",
    "3GPP TR 36.814, E-UTRA; Further advancements for E-UTRA physical layer aspects (Annex A: system simulation models).",
    "3GPP TR 36.839, Evolved Universal Terrestrial Radio Access (E-UTRA); Mobility enhancements in heterogeneous networks.",
    "3GPP TS 36.902, E-UTRAN; Self-configuring and self-optimizing network (SON) use cases and solutions.",
    "S. Hochreiter, J. Schmidhuber, \"Long Short-Term Memory,\" Neural Computation, 1997;  K. Cho et al., \"Learning Phrase Representations using RNN Encoder–Decoder,\" EMNLP, 2014.",
  ];
  s.addText(refs.map((r, i) => ({ text: `[${i + 1}]  ${r}`, options: { breakLine: i < refs.length - 1,
    paraSpaceAfter: 4 } })), { x: M, y: 1.7, w: 12.1, h: 5.15, fontSize: 11.5, color: INK, margin: 0,
    isTextBox: true, valign: "top" });

  // 20 ---------------------------------------------------------------- thanks
  s = pres.addSlide({ masterName: "CLOSING", sectionTitle: "Closing" });
  s.addText("Thank you", { placeholder: "title" });
  s.addText("Questions and feedback welcome", { placeholder: "body" });
  hx.forEach(([x, y], i) => s.addShape(pres.shapes.HEXAGON, { x, y: y + 0.4, w: 1.5, h: 1.3,
    fill: { color: i === 2 ? ORANGE : TEAL, transparency: i === 2 ? 10 : 55 },
    line: { color: TINT, width: 1, transparency: 40 }, objectName: `Hex cell ${i + 1}` }));
  text(s, "MobiShift  ·  github.com/dharal-naik2010/MobiShift", { x: M, y: 5.3, w: 8, h: 0.4,
    fontSize: 15, color: TINT });
  s.addNotes("[Presenter: Member 3]\n\nThank you. Happy to take questions.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
