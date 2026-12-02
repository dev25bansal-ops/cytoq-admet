// Build the CytoQ-ADMET submission deck as a designed PPTX.
// Source of truth: DECK_7_SLIDES.md (content) + SPEAKER_SCRIPT.md (notes).
// Run: NODE_PATH=/tmp/pptxgen/node_modules node build_pptx.js
const PptxGenJS = require("pptxgenjs");

// Palette: Midnight Executive, tuned for a quantum/chemistry subject.
const NAVY = "101B3B";      // dominant dark
const NAVY2 = "1B2A56";     // panel on dark
const ICE = "C9D6F5";       // secondary light blue
const WHITE = "FFFFFF";
const INK = "16203A";       // body text on light
const MUTE = "5B6780";      // captions
const MINT = "35D0A5";      // sharp accent (measured / positive)
const CORAL = "E4572E";     // accent for failed/negative
const PAPER = "F4F6FB";     // light slide background

const HEAD = "Cambria";
const BODY = "Calibri";

const prs = new PptxGenJS();
prs.layout = "LAYOUT_WIDE"; // 13.333 x 7.5

const W = 13.333, H = 7.5, M = 0.6;

function bg(slide, color) {
  slide.addShape(prs.ShapeType.rect, { x: 0, y: 0, w: W, h: H, fill: { color } });
}

// Recurring motif: a small filled diamond + label, top-left of every slide.
function kicker(slide, text, color = MINT) {
  slide.addShape(prs.ShapeType.diamond, {
    x: M, y: 0.42, w: 0.16, h: 0.16, fill: { color }, line: { color, width: 0 },
  });
  slide.addText(text.toUpperCase(), {
    x: M + 0.26, y: 0.33, w: 9.5, h: 0.34,
    fontFace: BODY, fontSize: 11, bold: true, color, charSpacing: 2, margin: 0,
  });
}

function title(slide, text, color = INK, y = 0.72) {
  slide.addText(text, {
    x: M, y, w: W - 2 * M, h: 0.9,
    fontFace: HEAD, fontSize: 30, bold: true, color, margin: 0, valign: "top",
  });
}

function pageNo(slide, n, color = MUTE) {
  slide.addText(String(n), {
    x: W - 0.8, y: H - 0.55, w: 0.4, h: 0.3,
    fontFace: BODY, fontSize: 10, color, align: "right", margin: 0,
  });
}

// A stat tile: big number over a small label.
function stat(slide, x, y, w, num, label, numColor = MINT, dark = false) {
  slide.addText(num, {
    x, y, w, h: 0.62, fontFace: HEAD, fontSize: 30, bold: true,
    color: numColor, margin: 0, valign: "bottom",
  });
  slide.addText(label, {
    x, y: y + 0.6, w, h: 0.5, fontFace: BODY, fontSize: 11,
    color: dark ? ICE : MUTE, margin: 0, valign: "top",
  });
}

function bulletList(slide, x, y, w, h, items, opts = {}) {
  // One paragraph per item: the first run carries the bullet, only the last
  // run of an item sets breakLine, so bold/plain segments stay inline.
  const runs = [];
  items.forEach((it) => {
    const parts = it.split("**").filter((p) => p.length);
    parts.forEach((seg, j) => {
      const isBold = j % 2 === 1;
      const isLast = j === parts.length - 1;
      const o = { bold: isBold, color: isBold ? (opts.boldColor || INK) : (opts.color || INK) };
      if (j === 0) o.bullet = { code: "2022", indent: 14 };
      if (isLast) o.breakLine = true;
      runs.push({ text: seg, options: o });
    });
  });
  if (runs.length) delete runs[runs.length - 1].options.breakLine;
  slide.addText(runs, {
    x, y, w, h, fontFace: BODY, fontSize: opts.size || 13,
    color: opts.color || INK, margin: 0, valign: "top",
    lineSpacingMultiple: 1.08, paraSpaceAfter: opts.gap || 8,
  });
}

function table(slide, x, y, w, rows, colW, opts = {}) {
  const body = rows.map((r, ri) => r.map((c) => ({
    text: String(c).replace(/\*\*/g, ""),
    options: {
      fontFace: BODY, fontSize: opts.size || 11,
      bold: ri === 0,
      color: ri === 0 ? WHITE : INK,
      fill: { color: ri === 0 ? (opts.headFill || NAVY) : (ri % 2 ? (opts.alt || "EDF1F9") : WHITE) },
      valign: "middle",
    },
  })));
  slide.addTable(body, {
    x, y, w, colW, rowH: opts.rowH || 0.32, border: { type: "solid", color: "D5DCEA", pt: 1 },
    margin: 0.06,
  });
}

// ---------------------------------------------------------------- Slide 1
{
  const s = prs.addSlide();
  bg(s, NAVY);
  s.addShape(prs.ShapeType.diamond, { x: W - 2.6, y: -0.9, w: 3.4, h: 3.4, fill: { color: NAVY2 }, line: { color: NAVY2 } });
  s.addShape(prs.ShapeType.diamond, { x: W - 1.35, y: 0.55, w: 0.34, h: 0.34, fill: { color: MINT }, line: { color: MINT } });

  kicker(s, "2026 Quantum Applications Hackathon - Challenge 1 - Excelsior Labs", MINT);
  s.addText("CytoQ-ADMET", {
    x: M, y: 1.55, w: 10.5, h: 1.0, fontFace: HEAD, fontSize: 54, bold: true, color: WHITE, margin: 0,
  });
  s.addText("A falsification-first protocol for quantum advantage in ADMET prediction", {
    x: M, y: 2.55, w: 9.6, h: 1.0, fontFace: HEAD, fontSize: 24, color: ICE, margin: 0,
  });
  s.addText("Proposed, gated, measured against ten alternatives - and reported honestly.", {
    x: M, y: 3.5, w: 9.6, h: 0.5, fontFace: BODY, fontSize: 15, color: ICE, margin: 0,
  });

  // Three headline stats
  stat(s, M, 4.35, 3.0, "1,370", "measured cells\nacross 46 artifact-backed rows", MINT, true);
  stat(s, M + 3.3, 4.35, 3.0, "315", "pre-registered cells\nzero ADMET survivors", WHITE, true);
  stat(s, M + 6.6, 4.35, 3.6, "+0.09", "falsification bar (AUROC) -\na threshold, not a forecast", CORAL, true);

  s.addText("Platform: qBraid Runtime - PySCF / Qiskit-Addon-SQD - CUDA-Q GPU - PyTorch Multi-Task Head", {
    x: M, y: H - 0.85, w: W - 2 * M, h: 0.4, fontFace: BODY, fontSize: 11, color: "8FA2CC", margin: 0,
  });
  pageNo(s, 1, "8FA2CC");
  s.addNotes(
    "Good morning. CytoQ-ADMET is a falsification protocol for quantum advantage in ADMET prediction, built for Excelsior Labs. " +
    "Promising hits fail on P450 metabolism, clearance, and half-life. The obvious hypothesis is that quantum chemistry predicts these better than 2D structure - " +
    "across 1370 cells in 46 artifact-backed rows, no quantum method beat the classical state of practice on tested ADMET endpoints. " +
    "We ship the gate any claim must pass, and show where our premise broke."
  );
}

// ---------------------------------------------------------------- Slide 2
{
  const s = prs.addSlide();
  bg(s, PAPER);
  kicker(s, "What we tested - and refused to claim", CORAL);
  title(s, "Every result that died in our own gate");

  const rows = [
    ["Claim", "Peak", "Outcome", "Killed by"],
    ["QC/SQD -> Half-Life", "+0.136", "+0.017 (null)", "transform mismatch -> dependent splits"],
    ["QRC -> Half-Life", "+0.117", "withdrawn", "random-width control"],
    ["QC/SQD -> CYP inhibition", "+0.0074", "-0.0027", "coverage asymmetry (zero-fill)"],
    ["Real-QM block -> CYP2C9", "+0.024", "-0.012", "same coverage defect, caught again"],
    ["Per-feature efficiency -> LD50", "+0.028", "-0.21 overall", "small-n subsampling cap"],
    ["Quantum kernel, entangling, 5 depths", "+0.071", "floor artifact", "learnability gate + random control"],
  ];
  table(s, M, 1.72, W - 2 * M, rows, [3.9, 1.5, 2.3, 4.4], { size: 11.5, rowH: 0.38 });

  s.addShape(prs.ShapeType.roundRect, {
    x: M, y: 5.0, w: W - 2 * M, h: 1.35, rectRadius: 0.08,
    fill: { color: WHITE }, line: { color: "D5DCEA", width: 1 },
  });
  s.addText(
    "Nothing in that table is a claim of advantage. Its purpose is the opposite: it is the evidence that the gate works - " +
    "and therefore that the gate is worth shipping to Excelsior Labs as the acceptance test for any future quantum-ADMET claim.",
    { x: M + 0.25, y: 5.15, w: W - 2 * M - 0.5, h: 1.05, fontFace: BODY, fontSize: 13.5, color: INK, margin: 0, valign: "middle" }
  );
  pageNo(s, 2);
  s.addNotes(
    "This is not a list of failures to hide. Every row is a result we produced, then killed with a control. " +
    "The peak column is what the raw comparison suggested; the outcome is what survived the gate. " +
    "Six of our own candidate results died here, one per control. That is the product: a gate that can fail its own authors."
  );
}

// ---------------------------------------------------------------- Slide 3
{
  const s = prs.addSlide();
  bg(s, PAPER);
  kicker(s, "The proposal and the controls", MINT);
  title(s, "A narrow, falsifiable claim - and five controls to police it");

  // Left column: the claim
  const LX = M, LW = 6.0;
  s.addText("The claim", { x: LX, y: 1.68, w: LW, h: 0.35, fontFace: HEAD, fontSize: 16, bold: true, color: NAVY, margin: 0 });
  s.addText(
    "Metabolic liability may depend on correlated electronic structure - Compound I barriers and near-degenerate spin states - that a 2D graph cannot express.",
    { x: LX, y: 2.05, w: LW, h: 1.0, fontFace: BODY, fontSize: 13, color: INK, margin: 0, valign: "top" }
  );
  s.addText("The correction", { x: LX, y: 3.1, w: LW, h: 0.35, fontFace: HEAD, fontSize: 16, bold: true, color: NAVY, margin: 0 });
  s.addText(
    "We wrote that a fingerprint 'cannot recover it'. Too strong: Morgan alone reaches 0.5855 / 0.6148 / 0.7368 AUROC on CYP2C9 / 3A4 / 2D6. 2D is insufficient, not blind.",
    { x: LX, y: 3.47, w: LW, h: 1.05, fontFace: BODY, fontSize: 13, color: INK, margin: 0, valign: "top" }
  );
  s.addText("What we can rule out", { x: LX, y: 4.6, w: LW, h: 0.35, fontFace: HEAD, fontSize: 16, bold: true, color: NAVY, margin: 0 });
  s.addText(
    "Real electronic descriptors lost twice: PySCF MP2 on 324 molecules by rho -0.11 to -0.45; 26 quantum-chemical columns added less than a cheap Gasteiger proxy on all six endpoints (-0.004 to -0.019).",
    { x: LX, y: 4.97, w: LW, h: 1.2, fontFace: BODY, fontSize: 13, color: INK, margin: 0, valign: "top" }
  );

  // Right column: the five controls
  const RX = 7.05, RW = 5.7;
  s.addShape(prs.ShapeType.roundRect, {
    x: RX, y: 1.68, w: RW, h: 4.62, rectRadius: 0.08, fill: { color: WHITE }, line: { color: "D5DCEA", width: 1 },
  });
  s.addText("The five controls", { x: RX + 0.3, y: 1.85, w: RW - 0.6, h: 0.4, fontFace: HEAD, fontSize: 18, bold: true, color: NAVY, margin: 0 });
  s.addText("Each one caught a different false result of ours.", { x: RX + 0.3, y: 2.25, w: RW - 0.6, h: 0.3, fontFace: BODY, fontSize: 12, color: MUTE, margin: 0 });

  const ctrl = [
    ["1", "One shared target transform", "+0.136 -> +0.017"],
    ["2", "Repeated scaffold k-fold", "+0.029 -> +0.017"],
    ["3", "Coverage, no zero-fill", "+0.0074 -> -0.0027"],
    ["4", "Matched-width random control", "QRC +0.117 -> withdrawn"],
    ["5", "Learnability gate", "15/15 -> artifact"],
  ];
  let cy = 2.62;
  ctrl.forEach(([n, name, caught]) => {
    s.addShape(prs.ShapeType.ellipse, { x: RX + 0.32, y: cy, w: 0.42, h: 0.42, fill: { color: NAVY }, line: { color: NAVY } });
    s.addText(n, { x: RX + 0.32, y: cy, w: 0.42, h: 0.42, fontFace: BODY, fontSize: 13, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0 });
    s.addText(name, { x: RX + 0.9, y: cy - 0.02, w: 2.9, h: 0.3, fontFace: BODY, fontSize: 12.5, bold: true, color: INK, margin: 0 });
    s.addText(caught, { x: RX + 0.9, y: cy + 0.24, w: 2.9, h: 0.26, fontFace: BODY, fontSize: 11, color: CORAL, margin: 0 });
    cy += 0.56;
  });
  s.addText(
    "A sixth check: tune the quantum arm as hard as the classical. Swept over 75 configs, it reaches 0.58-0.87 on six ADMET endpoints and loses all six - the gap's size changes, not its existence.",
    { x: RX + 0.3, y: 5.62, w: RW - 0.6, h: 0.6, fontFace: BODY, fontSize: 11.5, italic: true, color: MUTE, margin: 0 }
  );
  pageNo(s, 3);
  s.addNotes(
    "Our proposal predicts metabolic liability from correlated electronic structure. CYP450 oxidation runs through Compound I, an open-shell iron-oxo radical cation whose near-degenerate spin states need a 63-electron, 58-orbital active space. " +
    "No 12-qubit machine reaches that; we do not pretend otherwise. And we should correct our own framing here: a Morgan fingerprint alone already reaches 0.5855 to 0.7368 AUROC on the CYP substrate tasks, so 2D is insufficient, not blind. " +
    "The claim is a bar, not a forecast - nine AUROC points over the best classical anchor, above the eight-point gap we measured for selection inflation. Every effect we measured sits below it, ours included. " +
    "The gate is five controls: one shared target transform, repeated scaffold folds, per-endpoint coverage, a matched-width random control, and a learnability check. Six of our own results died there."
  );
}

// ---------------------------------------------------------------- Slide 4
{
  const s = prs.addSlide();
  bg(s, NAVY);
  kicker(s, "Architecture", MINT);
  title(s, "One pipeline, three channels, two isolated environments", WHITE);

  s.addText(
    "Env A exports the committed 70,319-molecule matrix and classical baselines. Env B holds the quantum stack. Neither can silently contaminate the other.",
    { x: M, y: 1.62, w: W - 2 * M, h: 0.5, fontFace: BODY, fontSize: 13.5, color: ICE, margin: 0 }
  );

  const cards = [
    ["01", "Classical anchor", "Morgan (2048) + RDKit (200); LightGBM / RandomForest / Ridge / MLP across 5 scaffold seeds. The bar every quantum arm must beat."],
    ["02", "Quantum chemistry", "PySCF HF/STO-3G values on 777 molecules; MP2 correlation energy on 324. The large 26-column qm_* block is empty - audited, not used."],
    ["03", "Analog reservoirs", "Rydberg QRC and Floquet / MI-Hamiltonian reservoirs. Zero variational loops: single-pass sampling, no barren plateaus."],
  ];
  const cw = 3.85, gap = 0.36, cy = 2.3, ch = 1.95;
  cards.forEach(([n, head, body], i) => {
    const x = M + i * (cw + gap);
    s.addShape(prs.ShapeType.roundRect, { x, y: cy, w: cw, h: ch, rectRadius: 0.08, fill: { color: NAVY2 }, line: { color: "2E3F6E", width: 1 } });
    s.addText(n, { x: x + 0.25, y: cy + 0.14, w: 1.2, h: 0.5, fontFace: HEAD, fontSize: 24, bold: true, color: MINT, margin: 0 });
    s.addText(head, { x: x + 0.25, y: cy + 0.6, w: cw - 0.5, h: 0.35, fontFace: HEAD, fontSize: 16, bold: true, color: WHITE, margin: 0 });
    s.addText(body, { x: x + 0.25, y: cy + 0.95, w: cw - 0.5, h: 0.9, fontFace: BODY, fontSize: 11.5, color: ICE, margin: 0, valign: "top" });
  });

  // Flow strip: what actually happens to a molecule, left to right.
  const flow = ["TDC export", "Schema audit, 38 checks", "Joint multi-task head", "Five-control gate"];
  const bw = 2.6, bgap = 0.55, fx0 = (W - (4 * bw + 3 * bgap)) / 2, fy = 4.62;
  flow.forEach((label, i) => {
    const x = fx0 + i * (bw + bgap);
    s.addShape(prs.ShapeType.roundRect, { x, y: fy, w: bw, h: 0.62, rectRadius: 0.06, fill: { color: "1A2A55" }, line: { color: MINT, width: 1 } });
    s.addText(label, { x, y: fy, w: bw, h: 0.62, fontFace: BODY, fontSize: 11.5, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0 });
    if (i < 3) {
      s.addShape(prs.ShapeType.rightArrow, { x: x + bw + 0.13, y: fy + 0.19, w: 0.29, h: 0.24, fill: { color: MINT }, line: { color: MINT } });
    }
  });

  s.addText(
    "Two study scales, stated: artifacts/ = 2,477 molecules (ablation ladder, SHAP, QRC); artifacts_full/ = 70,319 (preflight gate and all 315 pursuit cells, each fit on <=800 molecules). The small set is a strict subset.",
    { x: M, y: 5.62, w: W - 2 * M, h: 0.75, fontFace: BODY, fontSize: 12, color: "8FA2CC", margin: 0 }
  );
  pageNo(s, 4, "8FA2CC");
  s.addNotes(
    "We built a dual-environment pipeline separating classical TDC exports from the quantum stack. Three channels feed one multi-task head: a Morgan-plus-RDKit classical anchor; " +
    "a reactivity block with explicit availability masks - our audit found the large matrix carries classical descriptors while genuine PySCF values cover 777 molecules; and Rydberg and Floquet reservoirs. " +
    "We also reconstructed Benson's MI-Hamiltonian method: it improved zero of nine tasks."
  );
}

// ---------------------------------------------------------------- Slide 5
{
  const s = prs.addSlide();
  bg(s, PAPER);
  kicker(s, "Impact across six coupled endpoints", MINT);
  title(s, "Every measured effect sits at zero; the bar does not move");

  // Decision-threshold chart: each endpoint's measured effect with its seed
  // spread, against the pre-registered +0.09 falsification bar.
  const eff = [
    ["Half-Life (Spearman)", 0.004, 0.007, "6/10"],
    ["CYP3A4 (AUROC)", -0.001, 0.005, "3/10"],
    ["CYP2C9 (AUPRC)", 0.011, 0.010, "9/10"],
    ["CYP2D6 (AUPRC)", 0.002, 0.007, "6/10"],
    ["Clearance hep. (Sp.)", 0.003, 0.004, "8/10"],
    ["Clearance mic. (Sp.)", -0.000, 0.003, "5/10"],
  ];
  const CX = 3.7, CY = 1.95, CW = 5.05, CH = 3.75;
  const xMax = 0.10;
  const px = (v) => CX + (v / xMax) * CW;

  // Plot frame + zero rule + bar
  s.addShape(prs.ShapeType.line, { x: CX, y: CY, w: 0, h: CH, line: { color: "C3CCE0", width: 1 } });
  s.addShape(prs.ShapeType.line, { x: px(0), y: CY, w: 0, h: CH, line: { color: "9AA6C0", width: 1.25 } });
  s.addShape(prs.ShapeType.line, { x: px(0.09), y: CY - 0.1, w: 0, h: CH + 0.1, line: { color: CORAL, width: 2, dashType: "dash" } });
  s.addText("+0.09 falsification bar", {
    x: px(0.09) - 1.6, y: CY - 0.42, w: 1.5, h: 0.28,
    fontFace: BODY, fontSize: 10.5, bold: true, color: CORAL, align: "right", margin: 0,
  });

  // Rows
  const rowH = 0.58;
  eff.forEach(([name, d, sd, reps], i) => {
    const y = CY + 0.22 + i * rowH;
    s.addText(name, {
      x: M, y: y - 0.02, w: 1.85, h: 0.3, fontFace: BODY, fontSize: 11.5, bold: true, color: INK, margin: 0,
    });
    s.addText(reps + " positive", {
      x: M, y: y + 0.2, w: 1.85, h: 0.26, fontFace: BODY, fontSize: 10.5, color: MUTE, margin: 0,
    });
    // value, right-aligned in its own column
    s.addText((d >= 0 ? "+" : "") + d.toFixed(3), {
      x: 2.45, y: y - 0.02, w: 0.85, h: 0.3, fontFace: BODY, fontSize: 10.5, bold: true, color: NAVY, align: "right", margin: 0,
    });
    // whisker
    s.addShape(prs.ShapeType.line, { x: px(d - sd), y: y + 0.1, w: Math.max(px(d + sd) - px(d - sd), 0.01), h: 0, line: { color: "5B6780", width: 1.5 } });
    // marker
    s.addShape(prs.ShapeType.ellipse, { x: px(d) - 0.075, y: y + 0.025, w: 0.15, h: 0.15, fill: { color: NAVY }, line: { color: NAVY } });
  });

  // Axis
  [0, 0.02, 0.04, 0.06, 0.08, 0.10].forEach((t) => {
    s.addShape(prs.ShapeType.line, { x: px(t), y: CY + CH, w: 0, h: 0.06, line: { color: "9AA6C0", width: 1 } });
    s.addText(t.toFixed(2), {
      x: px(t) - 0.3, y: CY + CH + 0.08, w: 0.6, h: 0.24, fontFace: BODY, fontSize: 9.5, color: MUTE, align: "center", margin: 0,
    });
  });
  s.addText("delta vs classical anchor (AUROC / AUPRC / Spearman)", {
    x: CX - 0.3, y: CY + CH + 0.34, w: CW + 0.6, h: 0.28, fontFace: BODY, fontSize: 10, color: MUTE, align: "center", margin: 0,
  });

  // Right panel
  const RX = 9.15, RW = 3.6;
  s.addShape(prs.ShapeType.roundRect, { x: RX, y: 1.95, w: RW, h: 1.85, rectRadius: 0.08, fill: { color: WHITE }, line: { color: "D5DCEA", width: 1 } });
  s.addText("20", { x: RX + 0.24, y: 2.08, w: RW - 0.48, h: 0.7, fontFace: HEAD, fontSize: 40, bold: true, color: NAVY, margin: 0 });
  s.addText("independent Bemis-Murcko scaffold splits, matched log1p preprocessing", {
    x: RX + 0.24, y: 2.72, w: RW - 0.48, h: 0.72, fontFace: BODY, fontSize: 11.5, color: MUTE, margin: 0,
  });
  s.addText("Largest |d| = 0.011, inside its own 0.010 seed spread.", {
    x: RX + 0.24, y: 3.36, w: RW - 0.48, h: 0.4, fontFace: BODY, fontSize: 11, italic: true, color: INK, margin: 0,
  });

  s.addShape(prs.ShapeType.roundRect, { x: RX, y: 3.95, w: RW, h: 2.2, rectRadius: 0.08, fill: { color: WHITE }, line: { color: "D5DCEA", width: 1 } });
  s.addText("The ablation ladder, quoted not claimed", {
    x: RX + 0.24, y: 4.08, w: RW - 0.48, h: 0.5, fontFace: HEAD, fontSize: 12.5, bold: true, color: NAVY, margin: 0,
  });
  s.addText(
    "Ablation 2 beats 1 on Half-Life by +0.106 - the retracted headline. On 20 seeds the no-quantum head alone reaches 0.2474 vs the quantum tier's 0.2572. Most of the lift is the head.",
    { x: RX + 0.24, y: 4.55, w: RW - 0.48, h: 1.5, fontFace: BODY, fontSize: 11, color: INK, margin: 0, valign: "top" }
  );

  s.addText("Source: repeated_cv_full.json - repeated Bemis-Murcko scaffold k-fold.", {
    x: M, y: H - 0.85, w: 8.0, h: 0.3, fontFace: BODY, fontSize: 9.5, color: MUTE, margin: 0,
  });
  pageNo(s, 5);
  s.addNotes(
    "CYP3A4, CYP2C9 and CYP2D6 substrate liabilities drive hepatocyte clearance, microsome clearance and systemic half-life. Training all six TDC scaffold-split tasks jointly turns isolated alerts into one metabolic stability decision surface. " +
    "On TDC leaderboards classical SOTA remains challenging - 0.667 AUROC on CYP3A4, 0.474 AUPRC on CYP2C9. Across 20 independent scaffold folds with matched preprocessing, adding the reactivity block moves half-life by 0.004 Spearman, CYP2C9 by 0.011 AUPRC, CYP3A4 by -0.001 AUROC. No task shows a reliable gain."
  );
}

// ---------------------------------------------------------------- Slide 6
{
  // Every pooled effect the record reports, drawn natively so the numbers are
  // live text. charts/verified_effects_swimmer.json is emitted by
  // 05_leader_integration/make_swimmer_plot.py from the committed artifacts -
  // nothing on this slide is transcribed by hand. Edit that JSON, not this.
  const data = require("./charts/verified_effects_swimmer.json");
  const s = prs.addSlide();
  bg(s, PAPER);
  kicker(s, "The whole record, not one table", CORAL);
  title(s, "Ten batteries reported an effect size. None reached the bar.");

  const CX0 = 4.72, CW = 5.55, xMin = -0.04, xMax = 0.13;
  const px = (v) => CX0 + ((v - xMin) / (xMax - xMin)) * CW;

  const CY = 2.46, rowH = 0.385;
  const rows = data.rows;

  // Group bands: alternating tint, so the five families read at a glance.
  // The band, not a rotated label, carries the grouping - a rotated text box
  // auto-wraps to its pre-rotation width and shatters into stacked letters.
  let gi = -1, prev = null;
  const groups = [];
  rows.forEach((r, i) => {
    if (r.group !== prev) { gi += 1; prev = r.group; groups.push({ name: r.group, lo: i, hi: i }); }
    else groups[groups.length - 1].hi = i;
  });
  const bandW = px(0.13) - (CX0 - 0.28);
  groups.forEach((g, k) => {
    if (k % 2 === 1) {
      s.addShape(prs.ShapeType.rect, {
        x: CX0 - 0.28, y: CY + g.lo * rowH - 0.14, w: bandW,
        h: (g.hi - g.lo + 1) * rowH, fill: { color: "EAEFF8" }, line: { color: "EAEFF8" },
      });
    }
  });

  // Zero rule and the falsification bar, drawn behind the dots.
  s.addShape(prs.ShapeType.line, { x: px(0), y: CY - 0.16, w: 0, h: rows.length * rowH + 0.02, line: { color: "9AA6C0", width: 1.25 } });
  s.addShape(prs.ShapeType.line, { x: px(data.bar), y: CY - 0.16, w: 0, h: rows.length * rowH + 0.02, line: { color: CORAL, width: 2, dashType: "dash" } });
  s.addText("+" + data.bar.toFixed(2) + " falsification bar", {
    x: px(data.bar) - 1.5, y: CY - 0.5, w: 2.6, h: 0.26,
    fontFace: BODY, fontSize: 10, bold: true, color: CORAL, align: "center", margin: 0,
  });

  rows.forEach((r, i) => {
    const y = CY + i * rowH;
    // label, with the sub-arm dimmed to keep the battery name primary
    const [head, sub] = r.label.split(" - ");
    s.addText(head, {
      x: M, y: y - 0.05, w: 1.92, h: 0.26, fontFace: BODY, fontSize: 11, bold: true, color: INK, margin: 0, fit: "shrink",
    });
    if (sub) {
      s.addText(sub.replace(/_/g, " "), {
        x: 2.55, y: y - 0.035, w: 1.6, h: 0.24, fontFace: BODY, fontSize: 8, color: MUTE, margin: 0, fit: "shrink",
      });
    }
    // value, right-aligned in its own column clear of the sub-arm text
    s.addText((r.delta >= 0 ? "+" : "") + r.delta.toFixed(3), {
      x: 4.18, y: y - 0.05, w: 0.6, h: 0.26, fontFace: BODY, fontSize: 10.5, bold: true,
      color: r.delta >= data.bar ? MINT : NAVY, align: "right", margin: 0,
    });
    // connector from zero to the value, then the marker
    s.addShape(prs.ShapeType.line, { x: Math.min(px(0), px(r.delta)), y: y + 0.09, w: Math.abs(px(r.delta) - px(0)), h: 0, line: { color: "B9C4DA", width: 1.25 } });
    const reached = r.delta >= data.bar;
    s.addShape(prs.ShapeType.ellipse, {
      x: px(r.delta) - 0.075, y: y + 0.015, w: 0.15, h: 0.15,
      fill: { color: reached ? MINT : NAVY }, line: { color: reached ? MINT : NAVY },
    });
  });

  // Axis ticks below the plot
  const axisY = CY + rows.length * rowH + 0.02;
  [-0.04, -0.02, 0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12].forEach((t) => {
    s.addShape(prs.ShapeType.line, { x: px(t), y: axisY, w: 0, h: 0.05, line: { color: "9AA6C0", width: 1 } });
    s.addText(t.toFixed(2), {
      x: px(t) - 0.28, y: axisY + 0.06, w: 0.56, h: 0.22,
      fontFace: BODY, fontSize: 9, color: MUTE, align: "center", margin: 0,
    });
  });
  s.addText("reported effect per battery (delta AUROC / AUPRC / Spearman vs its matched classical control)", {
    x: CX0 - 0.4, y: axisY + 0.3, w: CW + 0.8, h: 0.26, fontFace: BODY, fontSize: 9.5, color: MUTE, align: "center", margin: 0,
  });

  // Right rail: the three numbers that carry the argument.
  const RX = 10.72, RW = 2.0;
  s.addText("+0.083", { x: RX, y: 2.32, w: RW, h: 0.52, fontFace: HEAD, fontSize: 27, bold: true, color: NAVY, margin: 0 });
  s.addText("largest effect anywhere in the record, 0.007 short of the bar", {
    x: RX, y: 2.84, w: RW, h: 0.7, fontFace: BODY, fontSize: 10, color: MUTE, margin: 0, valign: "top",
  });
  s.addText("0", { x: RX, y: 3.62, w: RW, h: 0.52, fontFace: HEAD, fontSize: 27, bold: true, color: CORAL, margin: 0 });
  s.addText("effects at or above it", { x: RX, y: 4.12, w: RW, h: 0.4, fontFace: BODY, fontSize: 10, color: MUTE, margin: 0, valign: "top" });
  s.addText("10 / 45", { x: RX, y: 4.72, w: RW, h: 0.52, fontFace: HEAD, fontSize: 27, bold: true, color: NAVY, margin: 0 });
  s.addText("artifact files that report a poolable effect at all; the rest report survivors or verdicts", {
    x: RX, y: 5.24, w: RW, h: 0.9, fontFace: BODY, fontSize: 10, color: MUTE, margin: 0, valign: "top",
  });
  s.addShape(prs.ShapeType.roundRect, { x: RX, y: 6.14, w: RW, h: 0.62, rectRadius: 0.08, fill: { color: NAVY }, line: { color: NAVY } });
  s.addText("One dot per battery: its largest reported arm.", {
    x: RX + 0.14, y: 6.2, w: RW - 0.28, h: 0.5, fontFace: BODY, fontSize: 9.5, color: ICE, margin: 0, valign: "middle",
  });

  s.addText("Read at render time from 45 quantum_*_results.json artifacts by 05_leader_integration/make_swimmer_plot.py.", {
    x: M, y: H - 0.52, w: 9.6, h: 0.28, fontFace: BODY, fontSize: 9, color: MUTE, margin: 0,
  });
  pageNo(s, 6);
  s.addNotes(
    "This is the whole record on one axis, not the six endpoints on the last slide. Ten of the forty-five artifacts report a pooled effect size; the other thirty-five report survivors or a verdict without a single number, so they cannot be placed. " +
    "The largest effect anywhere is plus 0.083 - the DYRK1A fixed-grid kernel diversity result - and it sits 0.007 below the bar we pre-registered. Nothing green appears on the right of the dashed line. " +
    "Two things worth saying plainly: the synthetic QRC positive is real and replicates, and it is still below the bar; and the DYRK1A nested-selection result collapses to plus 0.002 once the kernel family is chosen honestly, which is why the fixed-grid number is not the one we lead with."
  );
}

// ---------------------------------------------------------------- Slide 7
{
  const s = prs.addSlide();
  bg(s, PAPER);
  kicker(s, "Low data and interpretability", CORAL);
  title(s, "What we withdrew - and what the SHAP split actually says");

  // Left: low data
  const LX = M, LW = 5.9;
  s.addText("The low-data hypothesis", { x: LX, y: 1.66, w: LW, h: 0.35, fontFace: HEAD, fontSize: 16, bold: true, color: NAVY, margin: 0 });
  bulletList(s, LX, 2.02, LW, 2.0, [
    "**We withdrew +0.023**: an early learning-curve run used non-independent splits and mismatched preprocessing. Not a finding.",
    "**The replacement**: 116 cells, 29 endpoints, n = 40-640, 12 repeats x 5 scaffold folds.",
    "**Result**: negative at every n; magnitude **largest** at the smallest sample (-0.0037 at n=40).",
  ], { size: 12.5 });
  s.addShape(prs.ShapeType.roundRect, { x: LX, y: 4.25, w: LW, h: 1.45, rectRadius: 0.08, fill: { color: WHITE }, line: { color: "D5DCEA", width: 1 } });
  s.addText("Small-data advantage is not where the win is - which is why the roadmap targets correlated electronic structure, not sample efficiency.",
    { x: LX + 0.25, y: 4.4, w: LW - 0.5, h: 1.15, fontFace: BODY, fontSize: 12.5, italic: true, color: INK, margin: 0, valign: "middle" });

  // Right: SHAP bars
  const RX = 7.0, RW = 5.7;
  s.addText("SHAP importance by feature group", { x: RX, y: 1.66, w: RW, h: 0.35, fontFace: HEAD, fontSize: 16, bold: true, color: NAVY, margin: 0 });
  s.addText("CYP substrates / PK & clearance", { x: RX, y: 2.02, w: RW, h: 0.28, fontFace: BODY, fontSize: 11, color: MUTE, margin: 0 });

  const groups = [
    ["Classical 2D", 62.6, 66.4, NAVY],
    ["QRC", 28.9, 28.1, "4C6EF5"],
    ["QC/SQD", 8.6, 5.5, CORAL],
  ];
  let by = 2.4;
  groups.forEach(([name, a, b, col]) => {
    s.addText(name, { x: RX, y: by, w: 1.55, h: 0.3, fontFace: BODY, fontSize: 11.5, bold: true, color: INK, margin: 0 });
    // bar 1
    s.addShape(prs.ShapeType.rect, { x: RX + 1.6, y: by + 0.02, w: 3.0, h: 0.12, fill: { color: "E4E9F4" }, line: { color: "E4E9F4" } });
    s.addShape(prs.ShapeType.rect, { x: RX + 1.6, y: by + 0.02, w: 3.0 * (a / 100), h: 0.12, fill: { color: col }, line: { color: col } });
    s.addText(a.toFixed(1) + "%", { x: RX + 4.65, y: by - 0.04, w: 1.0, h: 0.28, fontFace: BODY, fontSize: 11, bold: true, color: col, margin: 0 });
    // bar 2
    s.addShape(prs.ShapeType.rect, { x: RX + 1.6, y: by + 0.2, w: 3.0, h: 0.12, fill: { color: "E4E9F4" }, line: { color: "E4E9F4" } });
    s.addShape(prs.ShapeType.rect, { x: RX + 1.6, y: by + 0.2, w: 3.0 * (b / 100), h: 0.12, fill: { color: col }, line: { color: col }, transparency: 35 });
    s.addText(b.toFixed(1) + "%", { x: RX + 4.65, y: by + 0.14, w: 1.0, h: 0.28, fontFace: BODY, fontSize: 11, color: col, margin: 0 });
    by += 0.78;
  });

  s.addText(
    "The 26 qm_* columns are empty in the large artifacts (QC_BLOCK_AUDIT.md), so this split is largely 2D-vs-2D-proxy. The electronic share is small but non-zero - and an earlier draft that said electronics 'drive the improvement' was corrected here rather than deleted.",
    { x: RX, y: 5.05, w: RW, h: 1.35, fontFace: BODY, fontSize: 11.5, italic: true, color: MUTE, margin: 0, valign: "top" }
  );
  pageNo(s, 7);
  s.addNotes(
    "Here is what we measured and withdrew. We first saw descriptors improve half-life by 0.029 across five splits - a comparison with two defects: one arm used a different target transform, and the splits shared one test set. " +
    "Corrected with repeated scaffold folds the effect falls to 0.004, six of ten repeats positive: null. The low-data hypothesis, tested directly at 116 cells from forty to six-forty samples, is negative at every size."
  );
}

// ---------------------------------------------------------------- Slide 8
{
  const s = prs.addSlide();
  bg(s, PAPER);
  kicker(s, "Hardware and the decisive experiment", MINT);
  title(s, "What runs today, and what the decisive test would need", INK, 0.7);

  // Left: hardware
  const LX = M, LW = 6.0;
  s.addText("What runs on hardware today", { x: LX, y: 1.62, w: LW, h: 0.35, fontFace: HEAD, fontSize: 16, bold: true, color: NAVY, margin: 0 });
  bulletList(s, LX, 1.98, LW, 1.85, [
    "**12-qubit qBraid integration**: SQD active-space circuits and analog reservoir evolutions, full device-ready transpilation.",
    "**CUDA-Q on RTX 5060**: 3,072 shots, all in the target particle-number sector - gates reached hardware cleanly.",
    "**Zero variational loops** in QRC: single-pass projective sampling, no parameter-shift gradients.",
  ], { size: 12 });

  s.addShape(prs.ShapeType.roundRect, { x: LX, y: 4.0, w: LW, h: 1.85, rectRadius: 0.08, fill: { color: WHITE }, line: { color: "D5DCEA", width: 1 } });
  s.addText("The shot budget, stated honestly", { x: LX + 0.25, y: 4.15, w: LW - 0.5, h: 0.35, fontFace: HEAD, fontSize: 13, bold: true, color: NAVY, margin: 0 });
  s.addText(
    "The shipped ansatz carries 488.8 kcal/mol error at 3,072 shots; uniform random sampling over the same 225-state sector hits zero. Our earlier 'exact energy' claim was a full-support tautology - retracted.",
    { x: LX + 0.25, y: 4.53, w: LW - 0.5, h: 1.15, fontFace: BODY, fontSize: 11.5, color: INK, margin: 0, valign: "top" }
  );

  // Right: the decisive table
  const RX = 7.1, RW = 5.6;
  s.addText("The decisive experiment", { x: RX, y: 1.62, w: RW, h: 0.35, fontFace: HEAD, fontSize: 16, bold: true, color: NAVY, margin: 0 });
  const rows = [
    ["Step", "Result"],
    ["Screen 49,115 for hardness", "succeeded - rho = 0.798"],
    ["HF+MP2 on top 373", "saturation effect"],
    ["C-H barriers, 26 molecules", "24 kcal/mol disagreement"],
    ["Does it reach ADMET error?", "rho = 0.03 at n=40 (floor 0.43)"],
    ["Does QRC transfer?", "no - 10/45 folds, 0/15 DILI"],
  ];
  table(s, RX, 2.02, RW, rows, [2.6, 3.0], { size: 10.5, rowH: 0.42 });

  s.addText(
    "Uninformative null, not evidence of no relationship - n = 40 detects only |r| >= 0.43 at 80% power.",
    { x: RX, y: 4.85, w: RW, h: 0.55, fontFace: BODY, fontSize: 11.5, italic: true, color: MUTE, margin: 0 }
  );
  s.addShape(prs.ShapeType.roundRect, { x: RX, y: 5.45, w: RW, h: 0.95, rectRadius: 0.08, fill: { color: NAVY }, line: { color: NAVY } });
  s.addText(
    "A stop rule: if the reference sits between UHF and B3LYP, even the exact answer may not change the result.",
    { x: RX + 0.22, y: 5.58, w: RW - 0.44, h: 0.7, fontFace: BODY, fontSize: 11.5, color: ICE, margin: 0, valign: "middle" }
  );
  pageNo(s, 8);
  s.addNotes(
    "Rather than guess where advantage could live, we measured. Across 49,115 compounds an sp3 predictor tracks MP2 at 0.798 held out, and real C-H barriers disagree by 24 kilocalories - yet that gap reaches ADMET error at only 0.029 - and at forty molecules we could only detect 0.43, so it excludes a large coupling, not any coupling. " +
    "Two bounded results remain. The synthetic seven-qubit reservoir wins, but fails transfer: ten of forty-five folds, zero of fifteen on DILI. On DYRK1A, fixed-grid PQK beats tested kernels, but full nested selection shrinks the mean to 0.003 AUC on scaffold splits and 0.001 on stratified splits; the two-protocol significance rule fails. " +
    "On ADMET, the earlier quantum-versus-RBF gain is kernel diversity: Laplacian recovers most, leaving 0.002 AUC. The proposal remains Compound I barriers, gated by the same five controls. Thank you."
  );
}

// ---------------------------------------------------------------- Slide 9 (closing)
{
  const s = prs.addSlide();
  bg(s, NAVY);
  s.addShape(prs.ShapeType.diamond, { x: -1.9, y: H - 1.9, w: 2.6, h: 2.6, fill: { color: NAVY2 }, line: { color: NAVY2 } });
  kicker(s, "The proposal", MINT);
  s.addText("Correlated electronic structure, gated by five controls, with a measured roadmap.", {
    x: M, y: 1.62, w: 10.2, h: 1.5, fontFace: HEAD, fontSize: 32, bold: true, color: WHITE, margin: 0, valign: "top",
  });
  s.addText(
    "We do not claim advantage. We claim a gate that has never passed anything, a measured negative across 1,370 cells, and a stop rule for the next honest experiment.",
    { x: M, y: 3.35, w: 9.6, h: 1.0, fontFace: BODY, fontSize: 16, color: ICE, margin: 0, valign: "top" }
  );
  stat(s, M, 4.65, 3.0, "+0.09", "falsification bar; nothing measured reaches it", CORAL, true);
  stat(s, M + 3.35, 4.65, 3.0, "0 / 14", "ADMET endpoints with a reliable quantum gain", WHITE, true);
  stat(s, M + 6.7, 4.65, 3.6, "10 / 45", "folds where the synthetic win transfers", WHITE, true);
  s.addText("CytoQ-ADMET - 2026 Quantum Applications Hackathon - Challenge 1 - Excelsior Labs", {
    x: M, y: H - 0.85, w: W - 2 * M, h: 0.4, fontFace: BODY, fontSize: 11, color: "8FA2CC", margin: 0,
  });
  s.addNotes(
    "Close: we set out to find quantum advantage in ADMET. We built the apparatus to test it, ran 1,370 cells, found nothing that survives matched controls, and then found that the premise behind the whole idea - " +
    "that electronic structure carries what 2D cannot - is itself largely false on the only data we could get. That is the result. The proposal is the one question the data leaves open."
  );
}

const OUT = "/e/qbraid_hackathon/04_pitch_roadmap/slides_content/DECK_7_SLIDES.pptx";
prs.writeFile({ fileName: "DECK_7_SLIDES.pptx" }).then((f) => {
  console.log("wrote", f);
});