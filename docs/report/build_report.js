// build_report.js - final project report (.docx) in a formal technical-report layout.
// Usage: node build_report.js [out.docx] [pages.json]
//   pages.json (optional) maps heading / caption ids to page numbers for the contents lists;
//   make_report.sh produces it from a first render, then builds again.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, HeadingLevel, BorderStyle, Footer, Header, PageNumber, NumberFormat, LevelFormat, TabStopType,
  Bookmark, InternalHyperlink, PageBreak, VerticalAlign, SectionType, TableLayoutType,
} = require("docx");

const FIG = path.join(__dirname, "..", "..", "results", "figures");
const OUT = process.argv[2] || path.join(__dirname, "CFAR_GPU_Final_Report_Karra_Sai_Siddartha.docx");
const PAGES = process.argv[3] && fs.existsSync(process.argv[3]) ? JSON.parse(fs.readFileSync(process.argv[3], "utf8")) : {};

// ---------------------------------------------------------------- typography
const BODY = "Times New Roman", HEAD = "Times New Roman", MONO = "Courier New";
const NAVY = "000000", INK = "000000", GREY = "404040", RULE = "A6A6A6", FILL = "F2F2F2";
const W = 9360; // text width in DXA (6.5 in)
const SHORT_TITLE = "GPU-Accelerated CFAR Target Detection";
const ROMAN = (n) => ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX", "XXI", "XXII", "XXIII", "XXIV", "XXV"][n];

// Inline markup: *italic*, **bold**, ^sup^, ~sub~
function runs(text, base = {}) {
  const out = []; const re = /(\*\*[^*]+\*\*|\*[^*]+\*|\^[^^]+\^|~[^~]+~)/g; let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else if (t.startsWith("*")) out.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    else if (t.startsWith("^")) out.push(new TextRun({ text: t.slice(1, -1), superScript: true, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), subScript: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}
const P = (t, o = {}) => new Paragraph({ children: runs(t), alignment: AlignmentType.JUSTIFIED, spacing: { after: 120, line: 240 }, ...o });
const EQ = (t, num) => new Paragraph({ tabStops: [{ type: TabStopType.CENTER, position: W / 2 }, { type: TabStopType.RIGHT, position: W }],
  spacing: { before: 80, after: 160 }, children: [new TextRun("\t"), ...runs(t), new TextRun(`\t(${num})`)] });
const BUL = (t) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 60, line: 264 }, children: runs(t) });
const NUM = (t) => new Paragraph({ numbering: { reference: "steps", level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 60, line: 264 }, children: runs(t) });
const SPACER = (pt = 6) => new Paragraph({ spacing: { after: pt * 20 }, children: [] });
const CODE = (lines) => lines.map((l, i) => new Paragraph({
  keepNext: i < lines.length - 1, shading: { type: ShadingType.CLEAR, fill: "F3F4F6", color: "auto" },
  spacing: { before: i === 0 ? 60 : 0, after: i === lines.length - 1 ? 160 : 0 }, indent: { left: 200, right: 200 },
  children: [new TextRun({ text: l || " ", font: MONO, size: 17 })] }));

// ---------------------------------------------------------------- numbering of figures and tables
// Figure numbers follow the file names in results/figures (figNN_...), so they always agree.
const FIGS = {
  window: "fig01_cfar_window_geometry.png", pipeline: "fig02_processing_pipeline.png",
  runtime: "fig03_runtime_vs_map_size.png", speedup: "fig04_speedup_vs_map_size.png",
  split: "fig05_gpu_time_breakdown.png", tiling: "fig06_tiled_vs_naive_ca_kernel.png",
  omp: "fig07_openmp_thread_scaling.png", nsys: "fig08_nsys_timeline.png",
  vscpu: "fig09_vs_cpu_usage_summary.png", flame: "fig10_vs_flame_graph.png",
  hotline: "fig11_vs_hot_path_source_line.png", pfa: "fig12_pfa_calibration.png",
  pd: "fig13_pd_vs_snr.png", mask: "fig14_masking_vs_distance.png",
  clutter: "fig15_clutter_edge_vs_cnr.png", overlay: "fig16_detection_overlays.png",
};
const figNum = (k) => parseInt(FIGS[k].slice(3, 5), 10);
const F = (k) => `Fig. ${figNum(k)}`;          // in running text
const FS = (k) => `Figure ${figNum(k)}`;        // at the start of a sentence
const TABS = ["settings", "milestones", "files", "scenarios", "kernels", "tests", "system", "experiments", "timing",
  "ncu", "nsys", "bottlenecks", "pfa", "questions", "fullTiming", "gpuSplit", "threads", "pdTable", "maskTable", "clutterTable", "evidence"];
const T = (k) => `Table ${ROMAN(TABS.indexOf(k) + 1)}`;
const figList = [], tabList = [];

function figure(key, caption, widthIn = 6.0) {
  const n = figNum(key);
  const png = fs.readFileSync(path.join(FIG, FIGS[key]));
  const w = png.readUInt32BE(16), h = png.readUInt32BE(20);
  let wpx = Math.round(widthIn * 96), hpx = Math.round(wpx * h / w);
  const maxH = 7.4 * 96; if (hpx > maxH) { wpx = Math.round(wpx * maxH / hpx); hpx = maxH; }
  figList.push({ id: `fig${n}`, label: `Fig. ${n}.`, text: caption.split(". ")[0].replace(/\*/g, "").replace(/\.$/, "") });
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160, after: 80 },
      children: [new ImageRun({ type: "png", data: png, transformation: { width: wpx, height: hpx } })] }),
    new Paragraph({ alignment: caption.length < 95 ? AlignmentType.CENTER : AlignmentType.JUSTIFIED, spacing: { after: 240, line: 240 }, indent: { left: 360, right: 360 },
      children: [new Bookmark({ id: `fig${n}`, children: [new TextRun({ text: `Fig. ${n}. `, font: HEAD, size: 20 })] }),
        ...runs(caption, { font: HEAD, size: 20 })] }),
  ];
}

// Table: navy rules top and bottom, shaded header, light inner rules, no vertical lines.
function table(key, caption, header, rows, widths, align) {
  const n = TABS.indexOf(key) + 1; if (n === 0) throw new Error("unknown table " + key);
  tabList.push({ id: `tab${n}`, label: `TABLE ${ROMAN(n)}`, text: caption.split(". ")[0].replace(/\.$/, "") });
  const total = widths.reduce((a, b) => a + b, 0);
  const al = align || header.map((_, i) => (i === 0 ? "l" : "c"));
  const A = { l: AlignmentType.LEFT, c: AlignmentType.CENTER, r: AlignmentType.RIGHT };
  const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  const navy = { style: BorderStyle.SINGLE, size: 8, color: "000000" };
  const light = { style: BorderStyle.SINGLE, size: 2, color: "BFBFBF" };
  const cell = (t, i, kind, last) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
    shading: kind === "head" ? { type: ShadingType.CLEAR, fill: FILL, color: "auto" } : undefined,
    borders: { left: none, right: none, top: kind === "head" ? navy : none, bottom: kind === "head" ? navy : (last ? navy : light) },
    margins: { top: 50, bottom: 50, left: 100, right: 100 },
    children: [new Paragraph({ alignment: A[al[i]], keepNext: !last, spacing: { after: 0, line: 240 },
      children: runs(String(t), { font: HEAD, size: 20, bold: kind === "head" ? true : undefined }) })],
  });
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 240, after: 0 },
      children: [new Bookmark({ id: `tab${n}`, children: [new TextRun({ text: `TABLE ${ROMAN(n)}`, font: HEAD, size: 20 })] })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { after: 80 }, indent: { left: 400, right: 400 },
      children: runs(caption.replace(/\.$/, ""), { font: HEAD, size: 20, smallCaps: true }) }),
    new Table({ alignment: AlignmentType.CENTER, width: { size: total, type: WidthType.DXA }, columnWidths: widths, layout: TableLayoutType.FIXED,
      rows: [new TableRow({ tableHeader: true, cantSplit: true, children: header.map((h, i) => cell(h, i, "head", false)) }),
        ...rows.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, i, "body", ri === rows.length - 1)) }))] }),
    SPACER(8),
  ];
}

// Shaded call-out box (single-cell table).
function callout(title, items) {
  const b = { style: BorderStyle.SINGLE, size: 6, color: NAVY };
  const nb = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  return [new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: [W], rows: [new TableRow({ children: [new TableCell({
    width: { size: W, type: WidthType.DXA }, shading: { type: ShadingType.CLEAR, fill: "F2F2F2", color: "auto" },
    borders: { top: nb, bottom: nb, right: nb, left: { style: BorderStyle.SINGLE, size: 24, color: NAVY } },
    margins: { top: 120, bottom: 120, left: 220, right: 220 },
    children: [new Paragraph({ spacing: { after: 80 }, children: [new TextRun({ text: title, bold: true, font: HEAD, size: 24 })] }),
      ...items.map((t) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 40, line: 240 }, children: runs(t, { size: 22 }) }))],
  })] })] }), SPACER(6)];
}

// ---------------------------------------------------------------- headings (with bookmarks for the contents)
const toc = [];
let h1n = 0, h2n = 0, appN = 0;
function H1(title, { numbered = true, appendix = false } = {}) {
  let label;
  if (appendix) { appN += 1; label = `Appendix ${String.fromCharCode(64 + appN)}`; }
  else if (numbered) { h1n += 1; h2n = 0; label = String(h1n); }
  const id = `h_${toc.length}`;
  const text = label ? (appendix ? `${label}. ${title}` : `${label}  ${title}`) : title;
  toc.push({ id, level: 1, text: label && !appendix ? `${label}\t${title}` : text });
  return new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new Bookmark({ id, children: [new TextRun(text)] })] });
}
function H2(title) {
  h2n += 1; const id = `h_${toc.length}`; const num = `${h1n}.${h2n}`;
  toc.push({ id, level: 2, text: `${num}\t${title}` });
  return new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new Bookmark({ id, children: [new TextRun(`${num}  ${title}`)] })] });
}
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] });

// ================================================================ BODY
const body = [];
const add = (...xs) => xs.forEach((x) => (Array.isArray(x) ? body.push(...x) : body.push(x)));

// ---------------------------------------------------------------- 1 Introduction
add(H1("Introduction"));
add(H2("Background and motivation"));
add(P("After the usual signal processing, a radar produces a two-dimensional map of received power: one axis is range and the other is Doppler, which is radial velocity. Most of the map is noise. A few cells contain targets, and the job of the detector is to find them, frame after frame, over millions of cells."));
add(P("A single fixed threshold does not work well, because the background is not the same everywhere. Clutter from the ground or weather, or simply a strong reflector nearby, raises the level in some regions but not in others. Constant false alarm rate (CFAR) detection handles this by estimating the background around each cell separately and scaling that estimate so that the probability of a false alarm stays fixed [1], [2]. The cost is computation: with the 11 × 11 window used here, every cell reads 112 neighbours, and ordered-statistic CFAR also has to rank them [3]."));
add(P("The problem suits this course well. Every cell is independent, neighbouring cells read overlapping data, which is exactly what caches and shared memory are for, and the two detectors differ greatly in how much arithmetic they perform per byte loaded. That makes CFAR a clean case study for comparing a multicore CPU with a GPU."));
add(H2("Objectives and research questions"));
add(P("The project implements cell-averaging (CA) and ordered-statistic (OS) CFAR on four backends and evaluates them for both speed and detection quality. Three questions guided the work:"));
add(BUL("**Question A.** At what map sizes does the GPU help once the copies to and from it are counted?"));
add(BUL("**Question B.** How much better is OS-CFAR at detection in hard scenes, and what does that cost in time?"));
add(BUL("**Question C.** Does putting the window in shared memory make the CA kernel faster, and if so, why?"));
add(P("No recorded radar data is used. The maps are generated synthetically, so the position and strength of every target is known and every experiment can be scored against that ground truth.", { spacing: { before: 100, after: 120, line: 240 } }));
add(H2("Contributions"));
add(BUL("CA-CFAR and OS-CFAR in sequential C++, OpenMP, one-thread-per-cell CUDA and, for CA, a shared-memory tiled CUDA kernel with two block shapes."));
add(BUL("Bit-identical detection masks on every backend, confirmed by 87 CPU and 57 GPU automated checks."));
add(BUL("A reproducible synthetic test bench with four scenarios, ground-truth files and six scripted experiments."));
add(BUL("Profiling with Nsight Compute, Nsight Systems and the Visual Studio CPU Usage tool (hot path and flame graph), tied back to the measured speedups."));
add(H2("Organization of this report"));
add(P("Section 2 explains CFAR and its calibration. Section 3 restates the original plan and checks each milestone. Section 4 describes the implementation and how correctness was verified, and Section 5 the test system and method. Sections 6 and 7 present the performance results and the profiling that explains them, and Section 8 the detection quality. Section 9 answers the three questions and lists the changes from the plan and the limitations, and Section 10 concludes. The appendices contain the complete result tables, the commands needed to reproduce every number, and an index of the evidence files in the repository."));

// ---------------------------------------------------------------- 2 Background
add(H1("Background: CFAR Detection"));
add(H2("Window geometry"));
add(P(`Around each cell under test (CUT) the detector places a square window (${F("window")}). The cells right next to the CUT are guard cells and are skipped, since a target's energy can spill into them. The remaining cells are training cells, and their values give the estimate *Z* of the local noise level. A cell is declared a detection when its power is strictly greater than α·*Z*, where the scale factor α is fixed beforehand from the desired false-alarm probability *P*~fa~. ${T("settings")} lists the settings used throughout the project.`));
add(...figure("window", "The 11 × 11 CFAR window. The cell under test is compared with a threshold computed from the 112 training cells; the 3 × 3 guard block around it is ignored.", 5.9));
add(...table("settings", "Detector settings used in all experiments.",
  ["Setting", "Value", "Note"],
  [["Window", "11 × 11", "guard half-width 1, training depth 4"],
   ["Guard block", "3 × 3", "excluded when |dr| ≤ 1 and |dc| ≤ 1"],
   ["Training cells N", "112", "121 − 9"],
   ["Design P~fa~", "10^−3^", "10^−2^ and 10^−4^ also tested"],
   ["α (CA)", "7.12523", "closed form, see Eq. (1)"],
   ["OS rank k", "84", "⌈0.75 N⌉"],
   ["α (OS)", "5.27813", "bisection on Eq. (2)"],
   ["Border", "5 cells", "cells without a full window are not tested"]],
  [2400, 1700, 5260], ["l", "c", "l"]));
add(H2("CA-CFAR and OS-CFAR"));
add(P("CA-CFAR uses the mean of the training cells [4]. It is cheap and optimal when the noise is uniform, but a single very large value drags the mean up. If a strong target sits a few cells from a weak one, the weak target's threshold rises with it and the weak target can be lost. This effect is called *masking*."));
add(P("OS-CFAR sorts the training values and takes the *k*-th smallest, here the 84th of 112 [1]. A few very large values end up at the top of the order and do not matter, which makes OS far more robust to masking. The price is a selection step for every cell instead of a sum."));
add(H2("Threshold calibration"));
add(P("Both detectors can be calibrated exactly when the noise power is exponentially distributed, which is the standard model after square-law detection [4]. For CA the false-alarm probability is"));
add(EQ("P~fa,CA~ = (1 + α / N)^−N^", 1));
add(P("which can be solved for α directly. For OS it is the product"));
add(EQ("P~fa,OS~ = ∏~i=0…k−1~ (N − i) / (N − i + α)", 2));
add(P("so α is found by bisection in double precision. The program computes α once on the CPU and hands the same single-precision value to every backend, so every version applies exactly the same threshold."));

// ---------------------------------------------------------------- 3 Plan and milestones
add(H1("Project Plan and Milestones"));
add(H2("Original plan"));
add(P("The proposal submitted in October set out the following order of work:"));
add(NUM("generate the test maps (exponential noise, a clutter region and targets at known positions), with no FFT or radar hardware;"));
add(NUM("write a plain sequential version of CA and OS to use as the reference;"));
add(NUM("parallelize it with OpenMP by splitting rows, and also use OpenMP for generating maps and counting results;"));
add(NUM("write CUDA kernels with one thread per cell for both detectors;"));
add(NUM("try one optimization, a shared-memory tile for the CA kernel, and measure whether it helps;"));
add(NUM("check that every version gives the same detections, compare measured and designed false-alarm rates, and study weak targets near clutter edges and near other targets;"));
add(NUM("time kernels and memory transfers separately and profile with Nsight Systems and Nsight Compute."));
add(P("The work was done in small steps, and no new piece was accepted until it matched the reference.", { spacing: { before: 100, after: 120, line: 240 } }));
add(H2("Milestone verification"));
add(P(`${T("milestones")} checks every planned item against what was delivered and points to the evidence in this report.`));
add(...table("milestones", "Planned milestones and their outcome.",
  ["Planned item", "Outcome", "Evidence"],
  [["Synthetic maps with ground truth", "Done: 4 scenarios, truth.csv per map", `§4.2, ${T("scenarios")}`],
   ["Sequential CA and OS reference", "Done", "§4.3"],
   ["OpenMP detection, generation, counting", "Done: all three use OpenMP", "§4.3, §6.4"],
   ["CUDA kernels, one thread per cell", "Done: CA and OS", `§4.4, ${T("kernels")}`],
   ["Shared-memory tiled CA kernel", "Done: 16 × 16 and 32 × 8 blocks", `§6.3, ${F("tiling")}`],
   ["Same detections on every backend", "Done: bit-identical, 144 checks", `§4.5, ${T("tests")}`],
   ["Measured vs designed P~fa~", "Done: with 95% intervals", `§8.1, ${T("pfa")}`],
   ["Weak targets near targets and clutter", "Done: masking and clutter sweeps", "§8.3, §8.4"],
   ["Separate kernel and transfer timing", "Done: CUDA events", `§6.2, ${T("gpuSplit")}`],
   ["Profiling (Nsight Compute, Nsight Systems)", "Done, plus CPU hot paths and flame graph", "§7"],
   ["Report, repository, figures", "Done", "Appendix D"]],
  [3500, 3500, 2360], ["l", "l", "l"]));

// ---------------------------------------------------------------- 4 Implementation
add(H1("Design and Implementation"));
add(H2("System overview"));
add(P(`${FS("pipeline")} shows how the pieces fit together. A generator produces the power map and a ground-truth file; one of the backends turns the map into a one-byte-per-cell detection mask; the mask is scored against the truth and every call is timed. The project is C++20 with CMake and CUDA 13.5, and no CFAR or signal-processing library is used. ${T("files")} gives the main parts of the repository.`));
add(...figure("pipeline", "Processing pipeline. Every backend produces the same detection mask, which is then scored against the ground truth and timed.", 6.4));
add(...table("files", "Main parts of the repository.",
  ["Path", "Purpose"],
  [["src/generator.cpp", "noise, clutter and target generation; map checksum"],
   ["src/cfar.cpp", "α calibration; sequential and OpenMP CA and OS; input validation"],
   ["src/cuda_cfar.cu", "CUDA kernels: CA naive, CA tiled (16 × 16, 32 × 8), OS"],
   ["src/evaluate.cpp", "scores a mask against the ground truth; overlay images"],
   ["src/main.cpp", "command-line program; timing and quality CSV output"],
   ["tests/", "87 CPU checks (test_main.cpp) and 57 GPU checks (test_gpu.cpp)"],
   ["scripts/", "experiment runner, plotting, diagrams and profiling scripts"],
   ["results/", "raw CSVs, summaries, figures and profiler evidence"]],
  [2600, 6760], ["l", "l"]));
add(H2("Test maps and ground truth"));
add(P(`Each cell's noise value is drawn from an exponential distribution with mean μ. Instead of one shared random-number stream, every value comes from a hash of the seed, map number, row and column (SplitMix64 [8]). Any thread can therefore produce any cell in any order, and the map is identical whether it is made by one thread or sixteen. This was checked with checksums; the Windows build (MSVC) and a Linux build (GCC) also produced identical checksums. Targets are added with power equal to the local mean times 10^SNR/10^, and each one is written to a truth file with its position, strength and role. ${T("scenarios")} lists the four kinds of map.`));
add(...table("scenarios", "Test scenarios.",
  ["Scenario", "Contents", "Used for"],
  [["noise", "noise only", "false alarms, timing"],
   ["isolated", "targets 16 cells apart, 4 to 12 dB SNR", "detection vs SNR"],
   ["masking", "13 dB target with a 25 dB target 1 to 7 cells away", "masking"],
   ["clutter", "middle half of the map 0 to 25 dB brighter; targets at its edges", "clutter edges"]],
  [1500, 5160, 2700], ["l", "l", "l"]));
add(H2("Sequential and OpenMP versions"));
add(P("The sequential detector is written to be obviously correct rather than fast: a loop over the map and, for every tested cell, a loop over the window that skips the guard block. For CA the sum is accumulated in single precision in a fixed order, top row to bottom row and left to right, and that order is part of what every other backend has to reproduce. OS copies the 112 values into a buffer and uses std::nth_element."));
add(P("The OpenMP version reuses the same per-cell code and splits rows across threads with a static schedule. The one trap was OS: each thread needs its own scratch buffer, otherwise the threads overwrite each other's values, so the buffer is created once per thread inside the parallel region. OpenMP [9] is also used to generate the maps and, with a reduction, to count detections and false alarms. Visual Studio supports only OpenMP 2.0, so loop counters are signed and there is no collapse clause. Before any detector runs, the program checks once that every map value is a finite, non-negative power and stops with a clear message otherwise; this check is outside the timed region."));
add(H2("CUDA kernels"));
add(P("Every kernel uses one thread per cell, so a 2048 × 2048 map launches about 4.2 million threads. A call copies the map to the GPU, runs the kernel and copies back the mask, and the three stages are timed separately with CUDA events [6]. Device buffers are kept between calls, so repeated timings do not include allocation."));
add(P("The naive CA kernel (16 × 16 blocks) reads all 112 training values straight from global memory. Neighbouring threads read windows that overlap almost completely, so every value is requested about 112 times and the caches have to absorb that reuse. The tiled kernel first has all threads of a block copy the block's area plus a five-cell halo into shared memory: 26 × 26 floats (2,704 bytes) for a 16 × 16 block, or 42 × 18 floats (3,024 bytes) for a 32 × 8 block. After a __syncthreads() barrier the window is summed from shared memory. Threads that fall outside the map still help with the load and reach the barrier before returning."));
add(P(`For OS, each thread copies its 112 values into a private array of up to 128 floats. Because k = 84 is close to the top, the 84th smallest value is the 29th largest, so the kernel makes 29 passes that find and remove the largest remaining value. This avoids sorting and recursion, neither of which suits a GPU. ${T("kernels")} lists the resources the compiler reported; the 512-byte stack frame of the OS kernel is its private array, which lives in local memory.`));
add(...table("kernels", "Kernel resources reported by ptxas (sm_120, Release build).",
  ["Kernel", "Registers", "Stack frame", "Shared memory", "Barriers", "Spills"],
  [["CA naive", "40", "0 B", "0 B", "0", "0"],
   ["CA tiled", "36", "0 B", "2,704 B (16 × 16) / 3,024 B (32 × 8)", "1", "0"],
   ["OS", "37", "512 B", "0 B", "0", "0"]],
  [1500, 1200, 1300, 3260, 1100, 1000]));
add(H2("Correctness and verification"));
add(P("A speedup is only meaningful if the fast version computes the same thing, so the goal was identical masks rather than similar ones. Because floating-point addition is not associative, this only works if every version adds the values in the same order, uses the same α and 1/N, and is compiled without fast-math. In the kernels the two multiplications are written with __fmul_rn so that the compiler cannot fuse them differently from the CPU."));
add(P(`${T("tests")} summarizes what the two test programs check. All 87 CPU checks and all 57 GPU checks pass with zero mismatched cells (Appendix D lists the screenshots). Before anything ran on the laptop, the kernels were also compiled with the same nvcc version and their bodies run on a small CPU-thread emulator, which caught indexing mistakes early.`));
add(...table("tests", "Automated test coverage.",
  ["Area", "What is checked"],
  [["Calibration", "α for CA and OS against independently computed values; P~fa~ → α → P~fa~ round trip"],
   ["Worked examples", "hand-computed window, including a masking case where CA misses and OS detects"],
   ["Edge cases", "border cells, strict >, single spike, all-zero map, ties, k = 1 and k = N vs a full sort, 11 × 11 map"],
   ["Input checks", "k = 0 or N + 1, P~fa~ of 0 or 1, NaN, infinite and negative powers all rejected"],
   ["Generator", "same map for 1 and 16 threads; scenario layout and target roles; statistics of the noise"],
   ["OpenMP", "masks identical to sequential with 1, 3 and 16 threads"],
   ["GPU kernels", "every kernel = CPU on all scenarios, odd sizes (257 × 131, 37 × 1000, 1 × 1), other windows, 2048 × 2048"],
   ["Totals", "**87 CPU checks and 57 GPU checks, all passing, 0 mismatches**"]],
  [1900, 7460], ["l", "l"]));

// ---------------------------------------------------------------- 5 Setup
add(H1("Experimental Setup"));
add(H2("Hardware and software"));
add(...table("system", "Test system.",
  ["Component", "Details"],
  [["GPU", "NVIDIA GeForce RTX 5070 Laptop GPU, 36 SMs, 7.9 GB, compute capability 12.0"],
   ["CPU", "Intel Core Ultra 9 285H, 16 cores (6 performance, 8 efficient, 2 low-power efficient), 16 threads, up to 5.4 GHz"],
   ["Operating system", "Windows 11"],
   ["Compilers", "Visual Studio 2026 (MSVC 19.51), CUDA 13.5 (nvcc), Studio driver 621.14"],
   ["Build", "CMake and Ninja, Release, OpenMP 2.0, sm_120, no fast-math"],
   ["Profilers", "Nsight Compute, Nsight Systems 2026.5, Visual Studio CPU Usage, CUDA events"]],
  [2100, 7260], ["l", "l"]));
add(H2("Measurement method"));
add(P("Each reported time is the median of five or ten runs after one untimed warm-up call, because the first CUDA call pays a one-off setup cost. CPU times come from std::chrono::steady_clock. GPU times are the CUDA-event times of the copy in, the kernel and the copy out added together, so they always include data transfer. Speedups are relative to the sequential version on one CPU core. The laptop was plugged in for all runs."));
add(H2("Experiments"));
add(P(`A single script, run_experiments.bat, runs the six experiments in ${T("experiments")} and writes one CSV file for each; plot_results.py then produces the figures and summary tables. Every setting uses fixed seeds, so every number in this report can be reproduced exactly.`));
add(...table("experiments", "Experiments.",
  ["ID", "Purpose", "Settings", "Output"],
  [["E1", "scaling with map size", "256² to 8192², all backends, CA and OS", "e1_scaling.csv"],
   ["E2", "OpenMP thread scaling", "2048², 1 to 16 threads", "e2_threads.csv"],
   ["E3", "false-alarm calibration", "2048² noise, P~fa~ 10^−2^, 10^−3^, 10^−4^, 5 seeds", "e3_pfa.csv"],
   ["E4", "detection vs SNR", "1024² isolated, 4 to 12 dB in 0.5 dB steps, 10 seeds", "e4_snr.csv"],
   ["E5", "masking", "offset 1 to 7 cells, 5 seeds", "e5_masking.csv"],
   ["E6", "clutter edges", "CNR 0 to 25 dB, 5 seeds", "e6_clutter.csv"]],
  [700, 2300, 4260, 2100], ["c", "l", "l", "l"]));

// ---------------------------------------------------------------- 6 Performance
add(H1("Performance Results"));
add(H2("Run time and speedup"));
add(P(`${FS("runtime")} shows the median time per map for every backend and ${T("timing")} gives the values at the two largest sizes that were run on all backends. Appendix A has the complete table.`));
add(...figure("runtime", "Median time per map against map size, log-log scale. GPU times include both copies. The sequential code was not run at 8192 × 8192, where a single OS run would take about 70 s.", 5.6));
add(...table("timing", "Median time in milliseconds and speedup over the sequential code.",
  ["Version", "2048 × 2048", "Speedup", "4096 × 4096", "Speedup"],
  [["CA sequential", "192.5", "1×", "784.4", "1×"],
   ["CA OpenMP, 16 threads", "49.2", "3.9×", "138.0", "5.7×"],
   ["CA CUDA naive", "2.25", "86×", "10.57", "74×"],
   ["CA CUDA tiled 32 × 8", "2.12", "91×", "10.03", "78×"],
   ["OS sequential", "4404", "1×", "17831", "1×"],
   ["OS OpenMP, 16 threads", "500.1", "8.8×", "1943", "9.2×"],
   ["OS CUDA", "40.8", "108×", "162.2", "110×"]],
  [3000, 1600, 1180, 1600, 1180], ["l", "r", "r", "r", "r"]));
add(...figure("speedup", "Speedup over the sequential code against map size, log scale.", 5.6));
add(P(`The GPU came out ahead at every size tried, including 256 × 256, where CA was 19 times and OS 114 times faster than one CPU core (${F("speedup")}). A GPU call costs only about 0.1 ms of fixed overhead, so within this range there is no size at which the CPU wins. The two detectors behave very differently, however: OS gains 108 to 168 times, CA only 19 to 91 times. ${FS("split")} shows why.`));
add(H2("Where the GPU time goes"));
add(...figure("split", "Share of GPU time spent copying the map in, in the kernel, and copying the mask back. The number above each bar is the kernel share.", 5.9));
add(P("For CA the kernel is only 25 to 34 percent of the GPU time; the rest is spent moving data over PCIe. A 2048 × 2048 map is 16.8 MB and takes about 0.85 ms to copy in, longer than the 0.73 ms the tiled kernel needs to process it. So the faster the CA kernel becomes, the less it matters. This is Amdahl's law in a very direct form: the copies are a fixed serial part of every call. OS does roughly 40 times more kernel work per cell than CA, its kernel takes about 95 percent of the GPU time, and here the GPU's arithmetic throughput shows."));
add(H2("Shared-memory tiling"));
add(...figure("tiling", "CA kernel time relative to the naive kernel (kernel only, no copies).", 5.0));
add(P(`Tiling cut the CA kernel time by 8 percent at 256 × 256 and by 33 percent at 8192 × 8192, and the two block shapes performed almost the same (${F("tiling")}). That is a real gain, but smaller than hoped, and the end-to-end change is smaller still (2.25 ms to 2.12 ms at 2048 × 2048) because the copies stay the same. Section 7.1 explains why the naive kernel was already doing better than it looks on paper.`));
add(H2("OpenMP scaling"));
add(...figure("omp", "OpenMP speedup against number of threads on a 2048 × 2048 map.", 4.0));
add(P(`OS scaled to 8.1 times on 16 threads because it is compute-heavy (${F("omp")}). CA stopped improving after four threads at about 4.4 times: it does so little arithmetic per value loaded that extra threads mostly wait for main memory. The 16 cores are also not equal: only 6 are performance cores and the other 10 are slower efficient and low-power cores, so a 16-fold speedup was never realistic. The pattern matches the GPU, where heavy arithmetic parallelizes well and light arithmetic runs into memory bandwidth.`));

// ---------------------------------------------------------------- 7 Profiling
add(H1("Profiling Analysis"));
add(P("Three profilers were used [7], [10], each answering a different question: Nsight Compute looks inside a single kernel, Nsight Systems shows how the CPU, the GPU and the copies line up in time, and the Visual Studio CPU Usage tool shows where the CPU versions spend their time."));
add(H2("Kernel metrics (Nsight Compute)"));
add(P(`Nsight Compute measured each kernel on a 2048 × 2048 map (${T("ncu")}). The profiler locks the SM clock at its base speed of 1.54 GHz, so these durations are longer than in normal runs and only the ratios should be compared.`));
add(...table("ncu", "Nsight Compute results, 2048 × 2048 map.",
  ["Metric", "CA naive", "CA tiled", "OS"],
  [["Duration under profiler", "1.26 ms", "0.92 ms", "39.4 ms"],
   ["SM (compute) throughput", "85%", "96%", "28%"],
   ["L1 hit rate", "97.7%", "17%", "8%"],
   ["L2 throughput", "4%", "6%", "95%"],
   ["DRAM throughput", "4–7%", "5–13%", "32%"],
   ["Occupancy, theoretical / achieved", "100 / 85%", "100 / 97%", "100 / 87%"],
   ["Register spills", "0", "0", "0"]],
  [3600, 1920, 1920, 1920]));
add(P("The naive CA kernel turned out not to be memory-bound at all. The L1 cache served 97.7 percent of its window reads, so the 112-fold reuse never reached DRAM, which was only 4 to 7 percent busy. What limits it is instruction issue: index arithmetic, the guard test and 112 load instructions for every cell. That is why tiling could not give a dramatic improvement. Tiling still cut the cycle count by 27 percent and raised achieved occupancy from 85 to 97 percent; the L1 hit rate falls simply because the window is now read from shared memory. With SM throughput at 96 percent, the next gain would have to come from fewer instructions per cell, for example running sums."));
add(P("OS is a different story. It is limited by the L2 cache, at 95 percent of peak, while compute sits at 28 percent. Each thread's 512-byte private array is far too large for L1 to hold for the roughly 1,300 threads resident on each SM, so every one of the 29 selection passes reads it again from L2. This is exactly what the compiler's 512-byte stack frame suggested before anything was run. Occupancy was high for all three kernels, since about 40 registers per thread allows 48 warps per SM, so occupancy was not the limiting factor."));
add(H2("Timeline (Nsight Systems)"));
add(P(`Nsight Systems recorded the whole program for one 2048 × 2048 masking map, with every backend run four times (one warm-up plus three timed runs). Its summary (${T("nsys")}) agrees with both the CUDA-event timings and Nsight Compute: the tiled CA kernel is again 27 percent faster than the naive one, and the OS kernel accounts for 96 percent of all kernel time.`));
add(...table("nsys", "Nsight Systems summary, 2048 × 2048 masking map (averages per call).",
  ["Activity", "Calls", "Average", "Comment"],
  [["OS kernel", "4", "35.1 ms", "96% of all kernel time"],
   ["CA naive kernel", "4", "0.76 ms", ""],
   ["CA tiled kernel", "4", "0.56 ms", "27% faster than naive"],
   ["Copy host to device (16.8 MB)", "12", "1.49 ms", "about 11 GB/s"],
   ["Copy device to host (4.2 MB)", "12", "0.44 ms", "about 10 GB/s"],
   ["cudaMalloc, first call", "1", "155 ms", "one-time GPU context set-up"],
   ["cudaLaunchKernel (median)", "12", "35 µs", "launch overhead"]],
  [3300, 900, 1400, 3760], ["l", "c", "r", "l"]));
add(...figure("nsys", "Nsight Systems timeline of the profiled run (about 1.2 s). Top: CPU use across 16 threads; middle: the cfar.exe process; bottom: GPU kernels (blue) and memory copies (green and red). The four wide blue blocks are the OS kernels.", 6.4));
add(P(`In ${F("nsys")} the three tall green bands on the CPU rows are the OpenMP parallel regions, where all 16 threads generate the map or count results. Between them the worker threads sit idle while the main thread talks to the GPU, so in this program the CPU and GPU take turns instead of working at the same time. On the GPU row the four OS kernels are the wide blue blocks, and the CA kernels are thin slivers next to the copies.`));
add(P(`Two observations stand out. First, a single copy of the map to the GPU takes about twice as long as the tiled CA kernel, the same conclusion as ${F("split")} seen from a different tool. The copies reach only about 10 to 11 GB/s because the host buffers are ordinary pageable memory; pinned memory would be the obvious next step. Second, the very first CUDA call costs about 155 ms while the GPU context is created. This is why every timing starts with an untimed warm-up call and why the device buffers are kept between calls.`));
add(H2("CPU hot paths and flame graph (Visual Studio)"));
add(P(`To see where the CPU versions spend their time, a 1024 × 1024 masking map was profiled with the CPU Usage tool in Visual Studio, running the sequential and OpenMP backends three times each on a RelWithDebInfo build so that function names and source lines were available. The tool gives three views of the same 19,760 samples: a summary with the top functions (${F("vscpu")}), a flame graph (${F("flame")}) and a call tree linked to the source code (${F("hotline")}).`));
add(...figure("vscpu", "Visual Studio CPU Usage summary: CPU use over time (top), the most expensive functions and the hot path (bottom).", 6.2));
add(P("About 63 percent of all CPU samples fall inside two functions of the C++ standard library, std::_Partition_by_pivot_unchecked (49 percent) and std::_Insertion_sort_unchecked (14 percent). Both are the internals of std::nth_element, the selection step of OS-CFAR. The OS estimator as a whole accounts for 85 percent of the samples, while CA does not appear among the top functions at all. The OpenMP runtime (vcomp140.dll) takes about 9 percent, mostly threads waiting at the end of parallel loops. The CPU graph shows the same thing over time: a long, low stretch where the sequential OS detector keeps one of the 16 hardware threads busy, followed by a short block near 100 percent when the OpenMP version runs."));
add(...figure("flame", "Flame graph of the same profile. Each bar is a function and its width is its share of CPU samples; callers sit above their callees. Left: the OpenMP worker threads running the OS estimator. Right: the main thread, mostly the sequential OS detector.", 6.4));
add(P(`The flame graph shows the result as a picture of the call stacks. The two widest towers both end in std::_Partition_by_pivot_unchecked: on the left under the OpenMP worker threads (runCfar$omp$1 with the OS estimator), and on the right under main and cfar::osCfarSequential. CA, map generation and file output appear only as narrow slivers at the right edge.`));
add(...figure("hotline", "Call tree with the hot path expanded (top) and the matching source lines in src/cfar.cpp (bottom). The flame icon marks the hottest function; line 48 is highlighted as the hottest line.", 6.4));
add(P(`Expanding the hot path in the call tree (${F("hotline")}) follows the most expensive branch down to its leaf. In the OpenMP branch (43.94 percent of all samples) the leaf is std::_Partition_by_pivot_unchecked with 23.68 percent total and 23.48 percent self time; self time almost equal to total time means the function does the work itself rather than calling something else. The source view connects this to the project's own code: Visual Studio attributes 7,145 samples (36.16 percent of the profile) to line 48 of src/cfar.cpp, const float t = alpha * estimate(r, c), the line where every cell calls the estimator. The loop structure around it (lines 41 to 49) costs almost nothing by comparison.`));
add(P("All three views agree: whatever the backend, the CPU spends its time selecting the 84th smallest of 112 training values. That selection is exactly the work the GPU spreads across thousands of threads, which is why OS gains far more from the GPU (108 to 168 times) than CA does."));
add(H2("Summary of bottlenecks"));
add(...table("bottlenecks", "What limits each version, and what would help next.",
  ["Version", "Limiting factor", "Evidence", "Next step"],
  [["CA, end to end on GPU", "PCIe copies (66–75% of GPU time)", `${F("split")}, ${T("nsys")}`, "pinned memory, streams"],
   ["CA naive kernel", "instruction issue", "SM 85%, L1 hit 97.7%", "running sums"],
   ["CA tiled kernel", "instruction issue", "SM 96%, occupancy 97%", "fewer instructions per cell"],
   ["OS kernel", "L2 traffic from 512 B local array", "L2 95%, SM 28%", "register bit-mask + shared tile"],
   ["OS on the CPU", "std::nth_element selection", "63% of samples, line 48", "use the GPU (done)"],
   ["CA OpenMP", "memory bandwidth", "flat beyond 4 threads", "fuse with other passes"]],
  [2050, 2600, 2400, 2310], ["l", "l", "l", "l"]));

// ---------------------------------------------------------------- 8 Detection quality
add(H1("Detection Quality"));
add(H2("False-alarm calibration"));
add(...figure("pfa", "Measured against designed false-alarm rate, five 2048 × 2048 noise maps per point (min–max bars).", 3.7));
add(P(`On noise-only maps the measured false-alarm rate was within 2 percent of the design value for both detectors at all three settings (${F("pfa")}). Because neighbouring cells share most of their window, their decisions are not independent, so each map is treated as one measurement and a 95 percent confidence interval is computed from the spread between the five maps (t-distribution, four degrees of freedom). Every one of the six intervals contains the design value (${T("pfa")}), so the calibration cannot be told apart from exact.`));
add(...table("pfa", "Measured false-alarm rate, five 2048 × 2048 noise maps per row (20.8 million tested cells).",
  ["Detector", "Design P~fa~", "Measured mean", "95% interval", "False alarms"],
  [["CA", "1 × 10^−2^", "0.9994 × 10^−2^", "0.993 – 1.005 × 10^−2^", "207,541"],
   ["CA", "1 × 10^−3^", "0.9938 × 10^−3^", "0.971 – 1.016 × 10^−3^", "20,639"],
   ["CA", "1 × 10^−4^", "1.0155 × 10^−4^", "0.943 – 1.088 × 10^−4^", "2,109"],
   ["OS", "1 × 10^−2^", "0.9997 × 10^−2^", "0.990 – 1.010 × 10^−2^", "207,606"],
   ["OS", "1 × 10^−3^", "0.9952 × 10^−3^", "0.970 – 1.021 × 10^−3^", "20,668"],
   ["OS", "1 × 10^−4^", "1.0011 × 10^−4^", "0.952 – 1.051 × 10^−4^", "2,079"]],
  [1300, 1500, 1900, 2860, 1800], ["l", "c", "c", "c", "r"]));
add(H2("Detection in clean noise"));
add(...figure("pd", "Probability of detection against SNR, ten maps and 2,340 targets per point. The shaded band is the spread between maps.", 4.6));
add(P(`With nothing nearby to interfere, CA does slightly better (${F("pd")}): at 8.5 dB it found 80 percent of targets against 74 percent for OS, and both reached 100 percent at 10 dB. This small gap is the known cost of OS, which relies on one ranked value instead of averaging all 112 [3].`));
add(H2("Masking by a nearby strong target"));
add(...figure("mask", "Detection of 13 dB targets against distance to a 25 dB target, five maps and 5,120 weak targets per point.", 4.6));
add(P(`This was the most convincing result (${F("mask")}). When the strong target was two to five cells away, inside the weak target's training cells, CA found only 8 of 5,120 weak targets while OS found all of them. At a distance of one cell the strong target falls in the guard block and is ignored, and from six cells on it is outside the window, so neither detector is affected there; the curve follows the window geometry exactly. In numbers, the strong target lifts the CA noise estimate from about 1.0 to about 3.8, the threshold climbs to about 27, and a weak target with about 21 units of power no longer clears it. The price of OS's robustness is time: about 20 to 25 times longer than CA on the CPU and about 40 times longer in the GPU kernel.`));
add(H2("Clutter edges"));
add(...figure("clutter", "Detection of 13 dB targets two cells outside a clutter region against clutter strength (five maps, 155 targets per point).", 4.6));
add(P(`Targets just outside a bright clutter region were hard for both detectors (${F("clutter")}). Up to 5 dB of clutter-to-noise ratio both found every one; at 10 dB CA found none and OS found 27 percent; from 15 dB on both missed all of them, because about 40 percent of the training window lies inside the clutter. Targets inside the clutter away from its edge, and targets in plain noise, were found every time at every setting. Sharp clutter edges need edge-aware variants such as greatest-of or smallest-of CFAR, which were outside the scope of this project.`));
add(H2("Detection overlays"));
add(...figure("overlay", "Detection overlays on 512 × 512 maps (seed 42), zoomed in. Green boxes: targets found; yellow boxes: targets missed; red squares: false alarms. Top: each pair is a 13 dB target with a 25 dB target three cells to its right. Bottom: the left edge of a 10 dB clutter region.", 4.3));
add(P(`The overlays in ${F("overlay")} make the statistics visible. In the masking scene CA misses every weak target (yellow) while OS finds all of them. At the clutter edge CA misses all four targets just outside the bright region and OS finds two, and both detectors produce extra false alarms along the inner side of the edge, where half of each window still lies in the quieter noise. The program writes these images for every run, which made them useful for spotting mistakes long before the statistics were ready.`));

// ---------------------------------------------------------------- 9 Discussion
add(H1("Discussion"));
add(H2("Answers to the research questions"));
add(...table("questions", "The three research questions and what the measurements show.",
  ["Question", "Answer", "Main evidence"],
  [["A. When does the GPU help?", "At every size from 256² to 8192², including copies: 19–91× for CA, 108–168× for OS. For CA the limit is PCIe, not the kernel.", `Figs. 3–5, ${T("timing")}`],
   ["B. Is OS worth its cost?", "In masking scenes yes: 5,120/5,120 weak targets vs 8/5,120 for CA. In clean noise CA is slightly better. OS costs about 40× more GPU kernel time.", "Figs. 13–14"],
   ["C. Does tiling help, and why?", "Yes, but modestly: 8–33% faster kernel. The naive kernel already hit 97.7% in L1 and was limited by instruction issue.", `${F("tiling")}, ${T("ncu")}`]],
  [2200, 5000, 2160], ["l", "l", "l"]));
add(H2("Changes from the plan"));
add(P("Most of the plan carried through unchanged; a few things changed along the way:"));
add(BUL("**Toolchain.** The proposal named CUDA 12.x, but the laptop has Visual Studio 2026 (MSVC 19.51), which CUDA 12 does not support, so the project moved to CUDA 13.5 with a matching Studio driver."));
add(BUL("**Correctness goal.** \"The same detections\" was tightened to bit-identical masks, which shaped the kernels: a fixed summation order, __fmul_rn, and α computed once on the host."));
add(BUL("**OS kernel design.** OS on the GPU uses 29 passes of maximum removal instead of a sort, because it needs no recursion and keeps the threads of a warp in step. Profiling later showed that its real cost is L2 traffic, which points to a better design (Section 10)."));
add(BUL("**Extra experiments.** A masking-distance sweep, a clutter-strength sweep, a multi-seed calibration with confidence intervals, CPU hot-path profiling and 0.5 dB SNR steps were added after a first run with 2 dB steps proved too coarse."));
add(BUL("**Practical problems.** Windows Smart App Control blocked the unsigned executable until it was turned off, and Nsight Compute could read GPU counters only from an administrator prompt (ERR_NVGPUCTRPERM). The schedule slipped by about a week, so nothing beyond the planned scope was attempted."));
add(H2("Limitations"));
add(BUL("All maps are synthetic with exponential noise; real radar clutter is often heavier-tailed."));
add(BUL("Quality statistics use five or ten seeds per setting rather than the fifty first considered, and spreads are reported as min–max ranges rather than interquartile ranges."));
add(BUL("Timing used square maps on one laptop GPU; false-alarm rates were not broken down by map region, and detections were not clustered into objects."));
add(BUL("Host buffers are pageable and copies are not overlapped with computation, which understates what CA could achieve end to end."));

// ---------------------------------------------------------------- 10 Conclusions
add(H1("Conclusions and Future Work"));
add(P("CA-CFAR and OS-CFAR now run on four backends that agree bit for bit, and both their speed and their detection quality were measured on maps where the right answer is known. Including transfers, the GPU was 19 to 91 times faster than one CPU core for CA and 108 to 168 times faster for OS. The difference comes down to arithmetic intensity: CA is held back by PCIe copies and instruction issue, OS by L2 traffic. Tiling made the CA kernel 8 to 33 percent faster, but because the naive kernel already hit 97.7 percent in L1, it could not change the overall picture. Profiling on the CPU side confirmed that the OS selection step is the hot path, at 63 percent of all samples, which is exactly the work the GPU accelerates most. For detection, both detectors were correctly calibrated, CA was marginally better in clean noise, and OS was far better when targets were close together, which is exactly where CA breaks down."));
add(P("With more time, the following steps would be next:"));
add(BUL("replace the OS kernel's private array with a 112-bit \"removed\" mask held in four registers and read the values from a shared-memory tile, which should remove the L2 bottleneck;"));
add(BUL("use pinned host memory and CUDA streams to overlap copies with computation, which matters most for CA;"));
add(BUL("compute the CA sums with running (summed-area) sums [5], cutting the work per cell from 112 additions to a handful;"));
add(BUL("add greatest-of and smallest-of CFAR variants for clutter edges."));

// ---------------------------------------------------------------- AI statement, references
add(H1("Statement on AI Assistance", { numbered: false }));
add(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 140, line: 276 }, children: [
  new TextRun("I used Claude (Anthropic) as a tutor and coding assistant. It explained concepts, drafted code that I reviewed and tested, helped me interpret results, and helped draft and edit the text of this report. I built and ran all code on my own laptop, and every number in this report comes from my own runs; the raw CSV files and the profiler output are in the results folder of the repository.")] }));
add(new Paragraph({ children: [new PageBreak()] }));
add(H1("References", { numbered: false }));
[
  "H. Rohling, \"Radar CFAR thresholding in clutter and multiple target situations,\" *IEEE Trans. Aerospace and Electronic Systems*, vol. AES-19, no. 4, pp. 608–621, Jul. 1983.",
  "H. M. Finn and R. S. Johnson, \"Adaptive detection mode with threshold control as a function of spatially sampled clutter-level estimates,\" *RCA Review*, vol. 29, pp. 414–464, 1968.",
  "H. Rohling, \"Ordered statistic CFAR technique – an overview,\" in *Proc. 12th Int. Radar Symposium*, Leipzig, Germany, 2011.",
  "M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed. New York: McGraw-Hill, 2014.",
  "T. Kronauge and H. Rohling, \"Fast two-dimensional CFAR procedure,\" *IEEE Trans. Aerospace and Electronic Systems*, vol. 49, no. 3, pp. 1817–1823, Jul. 2013.",
  "NVIDIA, *CUDA C++ Best Practices Guide*, CUDA Toolkit 13 documentation.",
  "NVIDIA, *Nsight Compute Profiling Guide* and *Nsight Systems User Guide*.",
  "G. L. Steele, D. Lea, and C. H. Flood, \"Fast splittable pseudorandom number generators,\" in *Proc. ACM OOPSLA*, 2014, pp. 453–472.",
  "OpenMP Architecture Review Board, *OpenMP Application Program Interface, Version 2.0*, 2002.",
  "Microsoft, \"Analyze CPU usage in Visual Studio,\" Visual Studio profiling documentation.",
].forEach((r, i) => add(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 60, line: 240 }, indent: { left: 520, hanging: 520 },
  children: [new TextRun({ text: `[${i + 1}]\t` }), ...runs(r)], tabStops: [{ type: TabStopType.LEFT, position: 520 }] })));

// ---------------------------------------------------------------- Appendices
add(new Paragraph({ children: [new PageBreak()] }));
add(H1("Complete Timing Results", { appendix: true }));
add(P("All values are medians from experiment E1 (five runs after a warm-up, 'noise' scenario) and E2. GPU times include both copies. Every GPU and OpenMP mask up to 4096 × 4096 was compared with the sequential mask and matched exactly; at 8192 × 8192 the sequential version was not run, so no speedup is given."));
const fullTiming = [
  ["CA sequential", "3.09", "13.48", "54.86", "192.5", "784.4", "–"],
  ["CA OpenMP (16)", "0.731", "1.842", "7.750", "49.15", "138.0", "522.5"],
  ["CA CUDA naive", "0.164", "0.323", "0.690", "2.251", "10.57", "40.23"],
  ["CA CUDA tiled 16 × 16", "0.169", "0.290", "0.660", "2.260", "9.847", "36.19"],
  ["CA CUDA tiled 32 × 8", "0.164", "0.287", "0.661", "2.115", "10.03", "36.08"],
  ["OS sequential", "78.09", "324.6", "1089", "4404", "17831", "–"],
  ["OS OpenMP (16)", "10.08", "41.00", "133.8", "500.1", "1943", "8806"],
  ["OS CUDA", "0.683", "1.937", "9.320", "40.80", "162.2", "591.9"]];
add(...table("fullTiming", "Median time per map in milliseconds (experiment E1).",
  ["Version", "256²", "512²", "1024²", "2048²", "4096²", "8192²"], fullTiming,
  [2520, 1140, 1140, 1140, 1140, 1140, 1140], ["l", "r", "r", "r", "r", "r", "r"]));
add(...table("gpuSplit", "GPU time breakdown in milliseconds: host-to-device copy / kernel / device-to-host copy.",
  ["Map size", "CA tiled 32 × 8", "Kernel share", "OS CUDA", "Kernel share"],
  [["256²", "0.074 / 0.046 / 0.041", "28%", "0.096 / 0.534 / 0.051", "78%"],
   ["512²", "0.118 / 0.070 / 0.097", "25%", "0.145 / 1.652 / 0.134", "86%"],
   ["1024²", "0.256 / 0.177 / 0.218", "27%", "0.311 / 8.817 / 0.266", "95%"],
   ["2048²", "0.855 / 0.727 / 0.526", "34%", "1.345 / 38.75 / 0.824", "95%"],
   ["4096²", "5.166 / 2.459 / 1.960", "26%", "4.973 / 154.3 / 2.385", "95%"],
   ["8192²", "19.57 / 9.310 / 6.746", "26%", "22.42 / 559.6 / 8.667", "95%"]],
  [1300, 2600, 1330, 2800, 1330], ["l", "c", "r", "c", "r"]));
add(...table("threads", "OpenMP thread scaling on a 2048 × 2048 map (experiment E2): median ms and speedup over 1 thread.",
  ["Threads", "CA time", "CA speedup", "OS time", "OS speedup"],
  [["1", "221.95", "1.00×", "4523.2", "1.00×"],
   ["2", "98.95", "2.24×", "2542.7", "1.78×"],
   ["4", "50.33", "4.41×", "1194.9", "3.79×"],
   ["8", "52.11", "4.26×", "718.3", "6.30×"],
   ["16", "55.29", "4.01×", "559.7", "8.08×"]],
  [1500, 1965, 1965, 1965, 1965], ["c", "r", "r", "r", "r"]));

add(H1("Complete Detection Results", { appendix: true }));
const pd = [[4.0, 0.014, 0.014], [4.5, 0.020, 0.020], [5.0, 0.022, 0.025], [5.5, 0.036, 0.039], [6.0, 0.053, 0.050], [6.5, 0.087, 0.078],
  [7.0, 0.135, 0.144], [7.5, 0.282, 0.274], [8.0, 0.517, 0.479], [8.5, 0.801, 0.737], [9.0, 0.970, 0.924], [9.5, 0.999, 0.987],
  [10.0, 1.000, 1.000], [11.0, 1.000, 1.000], [12.0, 1.000, 1.000]];
add(...table("pdTable", "Probability of detection against SNR (experiment E4, 2,340 targets per point).",
  ["SNR (dB)", "CA-CFAR", "OS-CFAR", "SNR (dB)", "CA-CFAR", "OS-CFAR"],
  pd.slice(0, 8).map((r, i) => {
    const s = pd[i + 8];
    const f = (x) => x.toFixed(3);
    return [r[0].toFixed(1), f(r[1]), f(r[2]), s ? s[0].toFixed(1) : "", s ? f(s[1]) : "", s ? f(s[2]) : ""];
  }),
  [1560, 1560, 1560, 1560, 1560, 1560], ["c", "c", "c", "c", "c", "c"]));
add(P("Values between 10 and 12 dB not shown (10.5 and 11.5 dB) were also 1.000 for both detectors."));
add(...table("maskTable", "Weak-target detection against distance to the strong target (experiment E5, 5,120 weak targets per point).",
  ["Distance (cells)", "Region of the window", "CA detected", "OS detected"],
  [["1", "guard cell", "5,120 (100%)", "5,120 (100%)"],
   ["2", "training cells", "8 (0.16%)", "5,120 (100%)"],
   ["3", "training cells", "8 (0.16%)", "5,120 (100%)"],
   ["4", "training cells", "8 (0.16%)", "5,120 (100%)"],
   ["5", "training cells", "8 (0.16%)", "5,120 (100%)"],
   ["6", "outside window", "5,120 (100%)", "5,120 (100%)"],
   ["7", "outside window", "5,120 (100%)", "5,120 (100%)"]],
  [1900, 2860, 2300, 2300], ["c", "l", "r", "r"]));
add(...table("clutterTable", "Clutter-edge results (experiment E6, five maps per row). Targets inside the clutter and in plain noise were detected at 100% in every row.",
  ["CNR (dB)", "CA edge-out", "OS edge-out", "CA false alarms in clutter", "OS false alarms in clutter"],
  [["0", "155/155", "155/155", "261", "264"],
   ["5", "155/155", "155/155", "292", "307"],
   ["10", "0/155", "42/155", "324", "344"],
   ["15", "0/155", "0/155", "339", "350"],
   ["20", "0/155", "0/155", "346", "351"],
   ["25", "0/155", "0/155", "347", "351"]],
  [1300, 1700, 1700, 2330, 2330], ["c", "r", "r", "r", "r"]));
add(P("False alarms in clutter are means per map; the overall measured P~fa~ stayed between 0.99 × 10^−3^ and 1.07 × 10^−3^ in every row."));

add(H1("Reproducing the Results", { appendix: true }));
add(P("From an x64 Native Tools Command Prompt for Visual Studio, in the repository folder:"));
add(...CODE([
  ":: build and test",
  "cmake -S . -B C:\\Builds\\cfar-gpu -G Ninja -DCMAKE_BUILD_TYPE=Release",
  "cmake --build C:\\Builds\\cfar-gpu --clean-first",
  "C:\\Builds\\cfar-gpu\\cfar_tests.exe",
  "C:\\Builds\\cfar-gpu\\cfar_gpu_tests.exe",
  "",
  ":: one benchmark on all backends",
  "C:\\Builds\\cfar-gpu\\cfar.exe --scenario masking --rows 2048 --cols 2048 --seed 42 ^",
  "     --backends seq,omp,cuda,tiled16,tiled32 --repeat 10 --out C:\\Builds\\cfar-runs\\demo",
  "",
  ":: all experiments, figures and diagrams",
  "scripts\\run_experiments.bat",
  "python scripts\\plot_results.py results\\raw results\\figures",
  "python scripts\\make_diagrams.py results\\figures",
  "",
  ":: profiling (administrator prompt for Nsight)",
  "scripts\\profile_nsys.bat",
]));
add(P("For the Visual Studio CPU profile, configure a second build with -DCMAKE_BUILD_TYPE=RelWithDebInfo, open cfar.exe in Visual Studio, choose Debug → Performance Profiler → CPU Usage, and run a 1024 × 1024 masking map with --backends seq,omp --cfar both --repeat 3.", { alignment: AlignmentType.LEFT }));

add(H1("Repository and Evidence Index", { appendix: true }));
add(P(`The repository contains the source code, the scripts, every raw CSV file and the profiler output behind this report. The report figures in results/figures carry the same number as in this report (fig01 to fig16). Raw data are in results/raw (e1_scaling.csv to e6_clutter.csv, experiment_log.txt, ncu_report_2048.txt, nsys_stats_2048.txt), and the summaries computed from them, including the confidence intervals of ${T("pfa")}, are in results/summary. Screenshots of the original program and profiler output are kept in results/evidence:`));
add(...table("evidence", "Evidence screenshots in results/evidence.",
  ["File", "Shows"],
  [["01_benchmark_2048_masking_all_backends.png", "one 2048² run on all backends, with timings and 0 mismatches"],
   ["02_experiments_E1_to_E6_and_profiling_commands.png", "the experiment script completing E1 to E6"],
   ["03_build_ptxas_register_and_stack_usage.png", "Release build with ptxas register and stack report"],
   ["04_cpu_tests_87_checks_passed.png", "CPU test program: 87 checks, 0 failed"],
   ["05_gpu_tests_57_checks_passed.png", "GPU test program: 57 checks, 0 failed"],
   ["06_nsight_systems_full_window.png", "Nsight Systems project window"],
   ["07_nsight_systems_timeline_cpu_gpu.png", "timeline of CPU threads, process and GPU"],
   ["08_nsight_systems_cfar_process_cuda_api.png", "cfar.exe threads and CUDA API calls"],
   ["09_vs_cpu_usage_top_functions_and_hot_path.png", "Visual Studio CPU Usage summary"],
   ["10_vs_cpu_flame_graph.png", "Visual Studio flame graph"],
   ["11_vs_call_tree_hot_path_and_source_line.png", "call tree with hot path and source line 48"]],
  [4900, 4460], ["l", "l"]));

// ================================================================ FRONT MATTER
const pg = (id) => (PAGES[id] !== undefined ? String(PAGES[id]) : "0");
const lead = [{ type: TabStopType.RIGHT, position: W, leader: "dot" }];
function tocLine(e) {
  const isH1 = e.level === 1;
  const parts = e.text.split("\t");
  const kids = parts.length === 2
    ? [new TextRun({ text: parts[0], bold: isH1 }), new TextRun({ text: "\t" + parts[1], bold: isH1 })]
    : [new TextRun({ text: e.text, bold: isH1 })];
  return new Paragraph({
    tabStops: [{ type: TabStopType.LEFT, position: isH1 ? 440 : 1100 }, ...lead],
    indent: { left: isH1 ? 0 : 440 },
    spacing: { before: isH1 ? 20 : 0, after: 0, line: 240 },
    children: [new InternalHyperlink({ anchor: e.id, children: [...kids.map((k) => k), new TextRun({ text: "\t" + pg(e.id), bold: isH1 })] })],
  });
}
function listLine(e, ind) {
  return new Paragraph({ tabStops: [{ type: TabStopType.LEFT, position: ind }, ...lead], indent: { left: ind, hanging: ind }, spacing: { after: 40, line: 240 },
    children: [new InternalHyperlink({ anchor: e.id, children: [new TextRun({ text: e.label }), new TextRun("\t" + e.text), new TextRun("\t" + pg(e.id))] })] });
}
const FMH = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });

const cover = [];
const C = (t, o = {}, p = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 }, ...p, children: [new TextRun({ text: t, font: HEAD, ...o })] });
const rule = (sp) => new Paragraph({ spacing: { before: sp, after: sp }, border: { bottom: { style: BorderStyle.SINGLE, size: 12, color: NAVY, space: 1 } }, children: [] });
cover.push(
  C("UNIVERSITY OF HOUSTON", { size: 30, bold: true, color: NAVY, characterSpacing: 20 }, { spacing: { before: 600, after: 60 } }),
  C("Cullen College of Engineering", { size: 24, color: GREY }, { spacing: { after: 20 } }),
  C("Department of Electrical and Computer Engineering", { size: 24, color: GREY }),
  rule(600),
  C("FINAL PROJECT REPORT", { size: 22, bold: true, color: GREY, characterSpacing: 30 }, { spacing: { before: 200, after: 300 } }),
  C("GPU-Accelerated CFAR Target Detection", { size: 48, bold: true, color: NAVY }, { spacing: { after: 80 } }),
  C("on Synthetic Range-Doppler Maps", { size: 40, color: NAVY }, { spacing: { after: 360 } }),
  C("CA-CFAR and OS-CFAR in sequential C++, OpenMP and CUDA", { size: 24, italics: true, color: GREY }, { spacing: { after: 200 } }),
  rule(400),
  new Paragraph({ spacing: { before: 700 }, children: [] }),
);
const kv = (k, v) => new TableRow({ children: [
  new TableCell({ width: { size: 3000, type: WidthType.DXA }, borders: noB(), margins: { top: 60, bottom: 60 }, children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: k, font: HEAD, size: 24, color: GREY })] })] }),
  new TableCell({ width: { size: 5000, type: WidthType.DXA }, borders: noB(), margins: { top: 60, bottom: 60, left: 300 }, children: [new Paragraph({ children: [new TextRun({ text: v, font: HEAD, size: 24, bold: true })] })] })] });
function noB() { const n = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" }; return { top: n, bottom: n, left: n, right: n }; }
cover.push(new Table({ alignment: AlignmentType.CENTER, width: { size: 8000, type: WidthType.DXA }, columnWidths: [3000, 5000], rows: [
  kv("Submitted by", "Karra Sai Siddartha"),
  kv("PSID", "2443188"),
  kv("Course", "Parallel and Heterogeneous Computing"),
  kv("Instructor", "Dr. David Mayerich"),
  kv("Term", "Fall 2026"),
] }));

const front = [...cover, new Paragraph({ children: [new PageBreak()] })];
front.push(FMH("Abstract"));
front.push(P("Constant false alarm rate (CFAR) detection decides which cells of a radar range-Doppler map hold a target by giving every cell its own threshold, estimated from the cells around it. Because each cell is tested independently, the problem suits both multicore CPUs and GPUs. This project implements cell-averaging (CA) and ordered-statistic (OS) CFAR in sequential C++, OpenMP, a one-thread-per-cell CUDA kernel and, for CA, a shared-memory tiled CUDA kernel. All versions return exactly the same detections, which 144 automated checks confirm."));
front.push(P("On an RTX 5070 Laptop GPU, and counting the time to copy data to and from the card, CA ran up to 91 times and OS up to 168 times faster than the sequential code. Profiling explains the difference: Nsight Compute shows CA limited by PCIe copies and instruction issue and OS by L2 traffic from a per-thread scratch array, while the Visual Studio CPU profiler and flame graph show that 63 percent of CPU time goes into the OS selection step. On synthetic maps with known targets both detectors matched their design false-alarm rate to within 2 percent, but a strong target two to five cells away hid 99.8 percent of nearby weak targets from CA, while OS still found every one."));
front.push(P("**Keywords:** CFAR, radar detection, GPU computing, CUDA, OpenMP, shared memory, performance profiling.", { spacing: { before: 60, after: 240 } }));
front.push(...callout("Key results", [
  "**Speedup including transfers:** CA 19–91×, OS 108–168× over one CPU core (RTX 5070 Laptop GPU).",
  "**Correctness:** bit-identical detection masks on all backends; 87 CPU + 57 GPU checks pass.",
  "**Bottlenecks:** CA end to end is PCIe-bound (kernel only 25–34% of GPU time); the OS kernel is L2-bound (95%).",
  "**Tiling:** shared memory made the CA kernel 8–33% faster; the naive kernel already hit 97.7% in L1.",
  "**Detection:** P~fa~ within 2% of design; under masking OS found 5,120/5,120 weak targets, CA 8/5,120.",
]));
front.push(new Paragraph({ children: [new PageBreak()] }));
front.push(FMH("Table of Contents"));
toc.forEach((e) => front.push(tocLine(e)));
front.push(new Paragraph({ children: [new PageBreak()] }));
front.push(FMH("List of Figures"));
figList.forEach((e) => front.push(listLine(e, 1000)));
front.push(new Paragraph({ children: [new PageBreak()] }));
front.push(FMH("List of Tables"));
tabList.forEach((e) => front.push(listLine(e, 1600)));

// consistency checks
figList.forEach((e, i) => { if (e.id !== `fig${i + 1}`) throw new Error(`figure order mismatch at ${e.id}`); });
tabList.forEach((e, i) => { if (e.id !== `tab${i + 1}`) throw new Error(`table order mismatch at ${e.id}`); });
if (tabList.length !== TABS.length) throw new Error("table count mismatch");

// ================================================================ DOCUMENT
const footer = () => new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
  children: [new TextRun({ children: [PageNumber.CURRENT], font: HEAD, size: 20 })] })] });
const header = () => new Header({ children: [new Paragraph({
  tabStops: [{ type: TabStopType.RIGHT, position: W }],
  border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "000000", space: 2 } },
  children: [new TextRun({ text: SHORT_TITLE, font: HEAD, size: 18, italics: true }),
    new TextRun({ text: "\tFinal Project Report, Fall 2026", font: HEAD, size: 18, italics: true })] })] });
const page = { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440, header: 708, footer: 708 } };

const doc = new Document({
  creator: "Karra Sai Siddartha",
  title: "GPU-Accelerated CFAR Target Detection on Synthetic Range-Doppler Maps",
  description: "Final project report, Parallel and Heterogeneous Computing",
  styles: {
    default: { document: { run: { font: BODY, size: 24, color: "000000" } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: HEAD, size: 28, bold: true, color: "000000" },
        paragraph: { spacing: { before: 360, after: 120 }, keepNext: true, keepLines: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: HEAD, size: 24, bold: true, color: "000000" },
        paragraph: { spacing: { before: 240, after: 80 }, keepNext: true, keepLines: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: HEAD, size: 24, bold: true, italics: true, color: "000000" },
        paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 520, hanging: 280 } }, run: { color: NAVY } } }] },
    { reference: "steps", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 520, hanging: 340 } } } }] },
  ] },
  sections: [
    { properties: { page: { ...page, pageNumbers: { start: 1, formatType: NumberFormat.LOWER_ROMAN } } },
      headers: { default: header() }, footers: { default: footer() }, children: front },
    { properties: { type: SectionType.NEXT_PAGE, page: { ...page, pageNumbers: { start: 1, formatType: NumberFormat.DECIMAL } } },
      headers: { default: header() }, footers: { default: footer() }, children: body },
  ],
});
Packer.toBuffer(doc).then((b) => {
  fs.writeFileSync(OUT, b);
  fs.writeFileSync(OUT.replace(/\.docx$/, ".ids.json"), JSON.stringify({
    toc: toc.map((e) => ({ id: e.id, text: e.text.replace("\t", " ") })),
    figs: figList.map((e) => ({ id: e.id, text: e.label })), tabs: tabList.map((e) => ({ id: e.id, text: e.label })) }, null, 1));
  console.log("wrote", OUT);
});
