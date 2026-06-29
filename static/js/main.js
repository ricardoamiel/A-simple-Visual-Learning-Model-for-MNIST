/**
 * main.js — Visual Learning Models · D3.js v7
 * DS5343 · UTEC · Germain Garcia-Zanabria
 *
 * Ben Shneiderman's mantra: "Overview first, zoom/filter, then details on demand."
 *
 *  OVERVIEW     : 700-pt colour-coded scatterplot + small multiples epoch strip
 *  ZOOM/FILTER  : d3.zoom + legend class-isolate + misclassification toggle
 *  DETAILS      : Right panel — pixel heatmap, metric bars, k-NN links on hover
 *
 *  T1 — Inter-Epoch  : playback controller with smooth d3.transition
 *  T2 — Inter-Layer  : clickable node-link network diagram
 */

// ════════════════════════════════════════════════════════════════════════════
//  STATE
// ════════════════════════════════════════════════════════════════════════════
const STATE = {
  data:          null,
  meta:          null,
  epoch:         "epoch_0",
  layer:         "layer_1",
  activeClass:   null,       // null = all visible
  showMisclass:  false,
  showTrails:    false,
  stickyKNN:     false,      // keep KNN links after mouseout
  hoveredId:     null,
  playInterval:  null,
  playing:       false,
};

const EPOCH_ORDER  = ["epoch_0", "epoch_10", "epoch_50", "epoch_100"];
const EPOCH_LABELS = {
  epoch_0: "Epoch 0", epoch_10: "Epoch 10",
  epoch_50: "Epoch 50", epoch_100: "Epoch 100",
};
const LAYER_LABELS = { layer_1: "Layer 1", layer_2: "Layer 2", layer_3: "Layer 3" };
const CLASS_COLORS = d3.schemeCategory10;   // palette echoes true-label colouring

// ════════════════════════════════════════════════════════════════════════════
//  BOOT
// ════════════════════════════════════════════════════════════════════════════
document.addEventListener("DOMContentLoaded", async () => {
  const [meta, data] = await Promise.all([
    fetch("/api/meta").then(r => r.json()),
    fetch("/api/data").then(r => r.json()),
  ]);

  STATE.meta = meta;
  STATE.data = data;

  document.getElementById("loading-overlay").classList.add("hidden");

  buildLegend(meta.classes);
  buildNetworkDiagram();
  buildSmallMultiples(data, meta);
  buildScatterplot(data);
  wireEpochButtons();
  wirePlayback();
  wireFilters();
  updateGlobalMetrics();
});

// ════════════════════════════════════════════════════════════════════════════
//  COLOUR HELPERS
// ════════════════════════════════════════════════════════════════════════════
function colorFor(label) {
  const idx = STATE.meta.classes.indexOf(label);
  return CLASS_COLORS[idx % CLASS_COLORS.length];
}

// Grayscale for 8×8 MNIST pixel grid: intensity 0→white, 1→black
function grayCell(v) {
  const c = Math.round((1 - v) * 255);
  return `rgb(${c},${c},${c})`;
}

// ════════════════════════════════════════════════════════════════════════════
//  LEGEND  — Zoom/Filter mantra layer (class isolation)
// ════════════════════════════════════════════════════════════════════════════
function buildLegend(classes) {
  const container = d3.select("#legend-container");
  container.selectAll("*").remove();

  classes.forEach((cls, i) => {
    const item = container.append("div")
      .attr("class", "legend-item")
      .attr("data-class", cls)
      .on("click", () => toggleClassFilter(cls));

    item.append("div")
      .attr("class", "legend-dot")
      .style("background", CLASS_COLORS[i]);

    item.append("span").attr("class", "legend-label").text(cls);
  });
}

function toggleClassFilter(cls) {
  STATE.activeClass = STATE.activeClass === cls ? null : cls;
  d3.selectAll(".legend-item")
    .classed("active", function() {
      return d3.select(this).attr("data-class") === STATE.activeClass;
    });
  applyOpacityFilter();
}

function applyOpacityFilter() {
  d3.selectAll(".scatter-dot")
    .attr("opacity", d => {
      if (STATE.showMisclass) {
        const isMiss = d.predicted_label[STATE.epoch] !== d.true_label;
        if (!isMiss) return 0.06;
      }
      if (STATE.activeClass && d.true_label !== STATE.activeClass) return 0.08;
      return 0.85;
    });
}

// ════════════════════════════════════════════════════════════════════════════
//  NETWORK DIAGRAM  — T2 layer selector
// ════════════════════════════════════════════════════════════════════════════
function buildNetworkDiagram() {
  const container = d3.select("#network-diagram");
  container.selectAll("*").remove();

  const W = 212, H = 230;
  const svg = container.append("svg")
    .attr("viewBox", `0 0 ${W} ${H}`)
    .attr("height", H);

  const nodes = [
    { id: "input",   label: "Input",   y: 20,  info: "Raw pixels\n64-dim" },
    { id: "layer_1", label: "Layer 1", y: 75,  info: "Hidden: 128\nReLU" },
    { id: "layer_2", label: "Layer 2", y: 130, info: "Hidden: 64\nReLU" },
    { id: "layer_3", label: "Layer 3", y: 185, info: "Hidden: 32\nReLU" },
  ];
  const cx = W / 2;

  for (let i = 0; i < nodes.length - 1; i++) {
    const mid = (nodes[i].y + nodes[i + 1].y) / 2;
    svg.append("path")
      .attr("class", "net-edge")
      .attr("d", `M${cx},${nodes[i].y + 14} C${cx},${mid} ${cx},${mid} ${cx},${nodes[i + 1].y - 14}`);
  }

  const nodeGroups = svg.selectAll(".net-node")
    .data(nodes)
    .enter().append("g")
    .attr("class", d => `net-node${d.id === STATE.layer ? " active" : ""}`)
    .attr("transform", d => `translate(${cx},${d.y})`)
    .style("cursor", d => d.id.startsWith("layer") ? "pointer" : "default")
    .on("click", (_, d) => {
      if (!d.id.startsWith("layer")) return;
      STATE.layer = d.id;
      d3.selectAll(".net-node").classed("active", nd => nd.id === STATE.layer);
      updateScatterplot(true);
      updateGlobalMetrics();
      updateCanvasTitle();
    });

  nodeGroups.append("circle").attr("r", d => d.id === "input" ? 12 : 16);

  nodeGroups.append("text")
    .attr("dy", "0.35em")
    .style("font-size", "9px")
    .style("font-weight", "700")
    .text(d => d.id === "input" ? "IN" : d.id.replace("layer_", "L"));

  // Labels to the right
  svg.selectAll(".net-label")
    .data(nodes)
    .enter().append("text")
    .attr("class", "axis-label")
    .attr("x", cx + 22)
    .attr("y", d => d.y)
    .attr("dy", "0.35em")
    .style("font-size", "10px")
    .text(d => d.label);

  // Info annotations to the left
  const infoGroups = svg.selectAll(".net-info-g")
    .data(nodes)
    .enter().append("g")
    .attr("class", "net-info-g");

  infoGroups.each(function(d) {
    const lines = d.info.split("\n");
    lines.forEach((line, i) => {
      d3.select(this).append("text")
        .attr("x", cx - 22)
        .attr("y", d.y - 4 + i * 10)
        .attr("text-anchor", "end")
        .attr("fill", "#6C757D")   // light-mode muted
        .style("font-size", "8px")
        .text(line);
    });
  });
}

// ════════════════════════════════════════════════════════════════════════════
//  SMALL MULTIPLES  — Overview mantra: epoch comparison strip
// ════════════════════════════════════════════════════════════════════════════
function buildSmallMultiples(data, meta) {
  const row = d3.select("#small-multiples-row");
  row.selectAll("*").remove();

  const SM_W = 110, SM_H = 70, SM_R = 1.5;

  EPOCH_ORDER.forEach(epochKey => {
    const item = row.append("div")
      .attr("class", `sm-item${epochKey === STATE.epoch ? " active" : ""}`)
      .attr("data-epoch", epochKey)
      .on("click", () => {
        setEpoch(epochKey);
        d3.selectAll(".sm-item")
          .classed("active", function() {
            return d3.select(this).attr("data-epoch") === STATE.epoch;
          });
      });

    const svg = item.append("svg").attr("width", SM_W).attr("height", SM_H);

    // White background for the mini plot
    svg.append("rect").attr("width", SM_W).attr("height", SM_H).attr("fill", "#fff");

    const projKey = `${epochKey}_${STATE.layer}`;
    const xs = data.map(d => d.projections[projKey][0]);
    const ys = data.map(d => d.projections[projKey][1]);

    const xSc = d3.scaleLinear().domain([d3.min(xs), d3.max(xs)]).range([4, SM_W - 4]);
    const ySc = d3.scaleLinear().domain([d3.min(ys), d3.max(ys)]).range([SM_H - 4, 4]);

    svg.selectAll("circle")
      .data(data)
      .enter().append("circle")
      .attr("cx", d => xSc(d.projections[projKey][0]))
      .attr("cy", d => ySc(d.projections[projKey][1]))
      .attr("r", SM_R)
      .attr("fill", d => colorFor(d.true_label))
      .attr("opacity", 0.7);

    item.append("div").attr("class", "sm-caption").text(EPOCH_LABELS[epochKey]);
  });
}

// ════════════════════════════════════════════════════════════════════════════
//  MAIN SCATTERPLOT
// ════════════════════════════════════════════════════════════════════════════
let scatter = {};

function buildScatterplot(data) {
  const container = document.getElementById("scatter-container");
  const W = container.clientWidth  || 600;
  const H = container.clientHeight || 400;
  const M = { top: 20, right: 20, bottom: 36, left: 44 };
  const IW = W - M.left - M.right;
  const IH = H - M.top  - M.bottom;

  d3.select("#scatter-container svg").remove();

  const svg = d3.select("#scatter-container")
    .append("svg")
    .attr("width", W)
    .attr("height", H)
    .style("cursor", "crosshair");

  // Explicit white background for the plot area
  svg.append("rect").attr("width", W).attr("height", H).attr("fill", "#ffffff");

  svg.append("defs").append("clipPath")
    .attr("id", "scatter-clip")
    .append("rect").attr("width", IW).attr("height", IH);

  const root = svg.append("g").attr("transform", `translate(${M.left},${M.top})`);

  // Layered groups (painted back-to-front)
  const gGrid   = root.append("g").attr("class", "grid-group");
  const gAxes   = root.append("g").attr("class", "axes-group");
  const gTrails = root.append("g").attr("class", "trails-group").attr("clip-path", "url(#scatter-clip)");
  const gLinks  = root.append("g").attr("class", "knn-links-group").attr("clip-path", "url(#scatter-clip)");
  const gDots   = root.append("g").attr("class", "dots-group").attr("clip-path", "url(#scatter-clip)");
  const gMisc   = root.append("g").attr("class", "misc-group").attr("clip-path", "url(#scatter-clip)");

  // Axis labels
  gAxes.append("text").attr("class", "axis-label")
    .attr("x", IW / 2).attr("y", IH + 30)
    .attr("text-anchor", "middle").text("t-SNE Dimension 1");
  gAxes.append("text").attr("class", "axis-label")
    .attr("transform", "rotate(-90)")
    .attr("x", -IH / 2).attr("y", -32)
    .attr("text-anchor", "middle").text("t-SNE Dimension 2");

  const gXAxis = gAxes.append("g").attr("transform", `translate(0,${IH})`);
  const gYAxis = gAxes.append("g");

  const xScale = d3.scaleLinear().range([0, IW]);
  const yScale = d3.scaleLinear().range([IH, 0]);

  // D3 zoom — all data groups move together; axes rescale
  const zoom = d3.zoom()
    .scaleExtent([0.4, 24])
    .on("zoom", ({ transform }) => {
      gDots.attr("transform", transform);
      gTrails.attr("transform", transform);
      gLinks.attr("transform", transform);
      gMisc.attr("transform", transform);
      gXAxis.call(d3.axisBottom(transform.rescaleX(xScale)).ticks(6).tickSize(-IH)).call(styleAxis);
      gYAxis.call(d3.axisLeft(transform.rescaleY(yScale)).ticks(6).tickSize(-IW)).call(styleAxis);
    });

  svg.call(zoom);

  document.getElementById("btn-reset-zoom").addEventListener("click", () =>
    svg.transition().duration(600).call(zoom.transform, d3.zoomIdentity)
  );

  const tooltip = d3.select("#tooltip");

  scatter = { svg, root, gDots, gTrails, gLinks, gMisc, gXAxis, gYAxis, xScale, yScale, zoom, IW, IH, tooltip, M, W, H };

  renderDots(data, false);
}

function styleAxis(selection) {
  selection.select(".domain").attr("stroke", "#DEE2E6");
  selection.selectAll(".tick line").attr("stroke", "#DEE2E6").attr("stroke-opacity", 0.6);
  selection.selectAll(".tick text").attr("fill", "#6C757D").attr("font-size", "9px");
}

// ── renderDots: (re)place all 1000 points for the current (epoch, layer) view ──
function renderDots(data, animate = true) {
  const { gDots, gXAxis, gYAxis, xScale, yScale, IW, IH, tooltip } = scatter;
  const projKey = `${STATE.epoch}_${STATE.layer}`;

  const xs   = data.map(d => d.projections[projKey][0]);
  const ys   = data.map(d => d.projections[projKey][1]);
  const xPad = (d3.max(xs) - d3.min(xs)) * 0.06;
  const yPad = (d3.max(ys) - d3.min(ys)) * 0.06;

  xScale.domain([d3.min(xs) - xPad, d3.max(xs) + xPad]);
  yScale.domain([d3.min(ys) - yPad, d3.max(ys) + yPad]);

  // Reset zoom so the new scale fills the canvas cleanly
  scatter.svg.call(scatter.zoom.transform, d3.zoomIdentity);

  gXAxis.call(d3.axisBottom(xScale).ticks(6).tickSize(-IH)).call(styleAxis);
  gYAxis.call(d3.axisLeft(yScale).ticks(6).tickSize(-IW)).call(styleAxis);

  // DATA JOIN
  const dots = gDots.selectAll(".scatter-dot").data(data, d => d.id);

  // ENTER — initial placement (no animation)
  dots.enter()
    .append("circle")
    .attr("class", "scatter-dot")
    .attr("r", 3.5)
    .attr("fill", d => colorFor(d.true_label))
    .attr("stroke", "none")
    .attr("cx", d => xScale(d.projections[projKey][0]))
    .attr("cy", d => yScale(d.projections[projKey][1]))
    .attr("opacity", 0.85)
    .on("mouseover", (event, d) => handleHover(event, d, true))
    .on("mousemove", event => {
      tooltip.style("left", (event.clientX + 14) + "px")
             .style("top",  (event.clientY - 20) + "px");
    })
    .on("mouseout", (event, d) => handleHover(event, d, false));

  // UPDATE — morph to new positions (T1 / T2 transition)
  const all = gDots.selectAll(".scatter-dot");
  if (animate) {
    all.transition()
      .duration(1000)
      .ease(d3.easeCubicInOut)
      .attr("cx", d => xScale(d.projections[projKey][0]))
      .attr("cy", d => yScale(d.projections[projKey][1]));
  } else {
    all.attr("cx", d => xScale(d.projections[projKey][0]))
       .attr("cy", d => yScale(d.projections[projKey][1]));
  }

  applyOpacityFilter();

  if (STATE.showTrails) renderTrails(data);
  else scatter.gTrails.selectAll("*").remove();

  renderMisclassRings(data, animate);
}

function updateScatterplot(animate = true) {
  if (!STATE.data) return;
  renderDots(STATE.data, animate);
  // Clear KNN links on view change (hovered point has moved)
  scatter.gLinks.selectAll("*").remove();
  updateSmallMultiplesHighlight();
  updateCanvasTitle();
}

function updateSmallMultiplesHighlight() {
  d3.selectAll(".sm-item").classed("active", function() {
    return d3.select(this).attr("data-epoch") === STATE.epoch;
  });
}

function updateCanvasTitle() {
  document.getElementById("canvas-title").textContent =
    `t-SNE Projection · ${EPOCH_LABELS[STATE.epoch]} · ${LAYER_LABELS[STATE.layer]}`;
}

// ════════════════════════════════════════════════════════════════════════════
//  MISCLASSIFICATION RINGS
// ════════════════════════════════════════════════════════════════════════════
function renderMisclassRings(data, animate) {
  const { gMisc, xScale, yScale } = scatter;
  gMisc.selectAll("*").remove();
  if (!STATE.showMisclass) return;

  const projKey   = `${STATE.epoch}_${STATE.layer}`;
  const misclassed = data.filter(d => d.predicted_label[STATE.epoch] !== d.true_label);

  const rings = gMisc.selectAll(".misclass-ring")
    .data(misclassed, d => d.id)
    .enter().append("circle")
    .attr("class", "misclass-ring")
    .attr("cx", d => xScale(d.projections[projKey][0]))
    .attr("cy", d => yScale(d.projections[projKey][1]))
    .attr("r", 7)
    .attr("stroke", "#DC3545")
    .attr("stroke-width", 1.8)
    .attr("fill", "none")
    .style("animation", "pulse-ring 1.5s ease-in-out infinite");

  if (animate) {
    rings.attr("r", 3).transition().duration(600).attr("r", 7);
  }
}

// ════════════════════════════════════════════════════════════════════════════
//  TRAIL PATHS  — centroid trajectories across epochs
// ════════════════════════════════════════════════════════════════════════════
function renderTrails(data) {
  const { gTrails, xScale, yScale } = scatter;
  gTrails.selectAll("*").remove();

  STATE.meta.classes.forEach((cls, ci) => {
    const classData = data.filter(d => d.true_label === cls);
    const centroids = EPOCH_ORDER.map(ek => {
      const pts = classData.map(d => d.projections[`${ek}_${STATE.layer}`]);
      return [d3.mean(pts, p => p[0]), d3.mean(pts, p => p[1])];
    });

    const line = d3.line()
      .x(p => xScale(p[0])).y(p => yScale(p[1]))
      .curve(d3.curveCatmullRom.alpha(0.5));

    gTrails.append("path")
      .attr("class", "trail-path")
      .attr("d", line(centroids))
      .attr("stroke", CLASS_COLORS[ci])
      .attr("stroke-width", 2)
      .attr("stroke-dasharray", "6,3");

    gTrails.selectAll(`.centroid-${ci}`)
      .data(centroids).enter()
      .append("circle")
      .attr("cx", p => xScale(p[0])).attr("cy", p => yScale(p[1]))
      .attr("r", 4)
      .attr("fill", CLASS_COLORS[ci])
      .attr("stroke", "#212529")
      .attr("stroke-width", 1)
      .attr("opacity", 0.9);
  });
}

// ════════════════════════════════════════════════════════════════════════════
//  KNN LINKS  — local neighbourhood paths (always shown on hover)
// ════════════════════════════════════════════════════════════════════════════
function renderKNNLinks(sampleId) {
  const { gLinks, xScale, yScale } = scatter;
  gLinks.selectAll("*").remove();
  if (sampleId === null) return;

  const projKey = `${STATE.epoch}_${STATE.layer}`;
  const target  = STATE.data.find(d => d.id === sampleId);
  if (!target) return;

  const tx = target.projections[projKey][0];
  const ty = target.projections[projKey][1];

  // 5 nearest neighbours by Euclidean distance in the current 2D projection
  const neighbours = STATE.data
    .filter(d => d.id !== sampleId)
    .map(d => {
      const dx = d.projections[projKey][0] - tx;
      const dy = d.projections[projKey][1] - ty;
      return { d, dist: Math.sqrt(dx * dx + dy * dy) };
    })
    .sort((a, b) => a.dist - b.dist)
    .slice(0, 5);

  neighbours.forEach(({ d: nb }) => {
    const sameClass = nb.true_label === target.true_label;
    gLinks.append("line")
      .attr("class", "knn-link")
      .attr("x1", xScale(tx)).attr("y1", yScale(ty))
      .attr("x2", xScale(nb.projections[projKey][0]))
      .attr("y2", yScale(nb.projections[projKey][1]))
      .attr("stroke", sameClass ? "#198754" : "#DC3545")
      .attr("stroke-width", sameClass ? 1.5 : 1)
      .attr("stroke-dasharray", sameClass ? "none" : "4,2")
      .attr("stroke-opacity", 0)
      .transition().duration(250)
      .attr("stroke-opacity", 0.7);
  });
}

// ════════════════════════════════════════════════════════════════════════════
//  HOVER HANDLER  — Details-on-Demand mantra layer
// ════════════════════════════════════════════════════════════════════════════
function handleHover(event, d, entering) {
  const tooltip = scatter.tooltip;

  if (entering) {
    STATE.hoveredId = d.id;

    // Expand dot with a dark ring visible on the white canvas
    d3.select(event.currentTarget).raise()
      .transition().duration(120)
      .attr("r", 8)
      .attr("stroke", "#212529")
      .attr("stroke-width", 1.5);

    const projKey = `${STATE.epoch}_${STATE.layer}`;
    const pred    = d.predicted_label[STATE.epoch];
    const isMiss  = pred !== d.true_label;

    tooltip.classed("hidden", false)
      .html(`<strong>${d.true_label}</strong><br>
             Pred: <span style="color:${isMiss ? "#DC3545" : "#198754"}">${pred}</span><br>
             Sil: ${d.metrics[projKey].silhouette_score.toFixed(3)}<br>
             kNN: ${(d.metrics[projKey].knn_purity * 100).toFixed(1)}%`)
      .style("left", (event.clientX + 14) + "px")
      .style("top",  (event.clientY - 20) + "px");

    populateDetailsPanel(d);

    // KNN links always drawn on hover (spec requirement)
    renderKNNLinks(d.id);

  } else {
    STATE.hoveredId = null;

    d3.select(event.currentTarget)
      .transition().duration(120)
      .attr("r", 3.5)
      .attr("stroke", "none");

    tooltip.classed("hidden", true);

    // Clear KNN links unless sticky mode is active
    if (!STATE.stickyKNN) scatter.gLinks.selectAll("*").remove();

    // Restore empty state placeholder after a brief delay
    setTimeout(() => {
      if (STATE.hoveredId === null) {
        document.getElementById("details-empty").classList.remove("hidden");
        document.getElementById("details-content").classList.add("hidden");
      }
    }, 200);
  }
}

// ════════════════════════════════════════════════════════════════════════════
//  RIGHT PANEL — Details on Demand
// ════════════════════════════════════════════════════════════════════════════
function populateDetailsPanel(d) {
  document.getElementById("details-empty").classList.add("hidden");
  document.getElementById("details-content").classList.remove("hidden");

  const projKey = `${STATE.epoch}_${STATE.layer}`;
  const pred    = d.predicted_label[STATE.epoch];
  const isMiss  = pred !== d.true_label;

  document.getElementById("d-id").textContent   = d.id;
  document.getElementById("d-true").textContent = d.true_label;
  document.getElementById("d-pred").textContent = pred;
  document.getElementById("d-pred").style.color =
    isMiss ? "var(--accent-red)" : "var(--accent-green)";

  const statusEl = document.getElementById("d-status");
  statusEl.textContent = isMiss ? "✗ Misclassified" : "✓ Correct";
  statusEl.className   = `kv-val ${isMiss ? "status-wrong" : "status-correct"}`;

  const sil = d.metrics[projKey].silhouette_score;
  const knn = d.metrics[projKey].knn_purity;
  document.getElementById("sil-fill").style.width = ((sil + 1) / 2 * 100).toFixed(1) + "%";
  document.getElementById("sil-val").textContent  = sil.toFixed(3);
  document.getElementById("knn-fill").style.width = (knn * 100).toFixed(1) + "%";
  document.getElementById("knn-val").textContent  = (knn * 100).toFixed(1) + "%";

  const [px, py] = d.projections[projKey];
  document.getElementById("d-x").textContent = px.toFixed(3);
  document.getElementById("d-y").textContent = py.toFixed(3);

  renderPixelGrid(d.image_matrix);
  renderPredTimeline(d);
}

// 8×8 grayscale heatmap — monochrome MNIST digit preview
function renderPixelGrid(matrix) {
  const svg  = d3.select("#pixel-grid");
  const CELL = 13, PAD = 1, COLS = 8;
  const SIZE = COLS * (CELL + PAD) + PAD;

  svg.attr("width", SIZE).attr("height", SIZE).selectAll("*").remove();

  svg.selectAll("rect")
    .data(matrix)
    .enter().append("rect")
    .attr("x", (_, i) => PAD + (i % COLS) * (CELL + PAD))
    .attr("y", (_, i) => PAD + Math.floor(i / COLS) * (CELL + PAD))
    .attr("width", CELL).attr("height", CELL).attr("rx", 1)
    .attr("fill", v => grayCell(v))
    .attr("opacity", 0)
    .transition().duration(250).delay((_, i) => i * 3)
    .attr("opacity", 1);
}

function renderPredTimeline(d) {
  const container = d3.select("#pred-timeline");
  container.selectAll("*").remove();

  EPOCH_ORDER.forEach(epoch => {
    const pred    = d.predicted_label[epoch];
    const correct = pred === d.true_label;
    const row     = container.append("div").attr("class", "pt-row");
    row.append("span").attr("class", "pt-epoch").text(EPOCH_LABELS[epoch]);
    row.append("span")
      .attr("class", `pt-pred ${correct ? "correct" : "wrong"}`)
      .text(pred);
  });
}

// ════════════════════════════════════════════════════════════════════════════
//  GLOBAL METRICS  — header chips
// ════════════════════════════════════════════════════════════════════════════
function updateGlobalMetrics() {
  if (!STATE.data) return;
  const projKey = `${STATE.epoch}_${STATE.layer}`;

  const sils = STATE.data.map(d => d.metrics[projKey].silhouette_score);
  const acc  = STATE.data.filter(d =>
    d.predicted_label[STATE.epoch] === d.true_label
  ).length / STATE.data.length;
  const cohesion = sils.filter(s => s > 0).length / sils.length;

  document.getElementById("global-accuracy").textContent   = `Accuracy: ${(acc * 100).toFixed(1)}%`;
  document.getElementById("global-silhouette").textContent = `Silhouette: ${d3.mean(sils).toFixed(3)}`;
  document.getElementById("global-cohesion").textContent   = `Cohesion: ${(cohesion * 100).toFixed(1)}%`;
}

// ════════════════════════════════════════════════════════════════════════════
//  EPOCH CONTROLS  — T1
// ════════════════════════════════════════════════════════════════════════════
function setEpoch(epochKey) {
  STATE.epoch = epochKey;

  d3.selectAll(".epoch-btn").classed("active", function() {
    return d3.select(this).attr("data-epoch") === epochKey;
  });

  const idx = EPOCH_ORDER.indexOf(epochKey);
  document.getElementById("epoch-fill").style.width =
    (idx / (EPOCH_ORDER.length - 1) * 100) + "%";
  document.getElementById("epoch-label").textContent = EPOCH_LABELS[epochKey];

  updateScatterplot(true);
  updateGlobalMetrics();
  applyOpacityFilter();
}

function wireEpochButtons() {
  d3.selectAll(".epoch-btn").on("click", function() {
    if (STATE.playing) stopPlayback();
    setEpoch(d3.select(this).attr("data-epoch"));
  });
}

// ════════════════════════════════════════════════════════════════════════════
//  PLAYBACK  — T1 animation controller
// ════════════════════════════════════════════════════════════════════════════
function wirePlayback() {
  document.getElementById("btn-play").addEventListener("click", startPlayback);
  document.getElementById("btn-pause").addEventListener("click", stopPlayback);
  document.getElementById("btn-step").addEventListener("click", stepForward);
}

function startPlayback() {
  if (STATE.playing) return;
  STATE.playing = true;
  document.getElementById("btn-play").disabled  = true;
  document.getElementById("btn-pause").disabled = false;

  stepForward();
  STATE.playInterval = setInterval(() => {
    if (stepForward()) stopPlayback();
  }, 1600);   // 1.6 s between steps (leaves room for 1 s d3.transition)
}

function stopPlayback() {
  STATE.playing = false;
  clearInterval(STATE.playInterval);
  STATE.playInterval = null;
  document.getElementById("btn-play").disabled  = false;
  document.getElementById("btn-pause").disabled = true;
}

function stepForward() {
  const idx  = EPOCH_ORDER.indexOf(STATE.epoch);
  const next = idx + 1;
  if (next >= EPOCH_ORDER.length) {
    setEpoch(EPOCH_ORDER[0]);
    return true;
  }
  setEpoch(EPOCH_ORDER[next]);
  return false;
}

// ════════════════════════════════════════════════════════════════════════════
//  FILTERS
// ════════════════════════════════════════════════════════════════════════════
function wireFilters() {
  document.getElementById("toggle-misclass").addEventListener("change", e => {
    STATE.showMisclass = e.target.checked;
    applyOpacityFilter();
    renderMisclassRings(STATE.data, true);
  });

  document.getElementById("toggle-trails").addEventListener("change", e => {
    STATE.showTrails = e.target.checked;
    if (STATE.showTrails) renderTrails(STATE.data);
    else scatter.gTrails.selectAll("*").remove();
  });

  // "KNN Links" toggle = sticky-KNN mode: links persist after mouseout
  document.getElementById("toggle-knn").addEventListener("change", e => {
    STATE.stickyKNN = e.target.checked;
    if (!STATE.stickyKNN) scatter.gLinks.selectAll("*").remove();
  });
}
