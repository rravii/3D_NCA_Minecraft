// Neural Cellular Automaton update rule in plain JavaScript.
// The same computation as VoxelCAModel.update in artefact_nca/model/voxel_ca_model.py,
// so a model exported by export_viewer.py grows here exactly as it does in PyTorch
// (up to float rounding and the random fire mask). Checked in tests/test_viewer_nca.py.
//
// state x: Float32Array [D*H*W*C]; cell = (d*H + h)*W + w; the C channels are contiguous:
//   0..ncat-1  block-type logits (0 = air), ncat = "alive" channel, then hidden channels.

function makeNCA(model, D, H, W) {
  const C = model.C, ncat = model.ncat, thr = model.threshold;
  const N = D * H * W, P = 3 * C;
  const pw = model.perception;               // [3C][27]  depthwise 3x3x3 conv, no bias
  const layers = model.layers;               // 1x1x1 convs: {w: [out][in], b: [out] or null, n_in, n_out}
  const acts = layers.map(l => new Float32Array(l.n_out));
  const per = new Float32Array(P);
  const offs = [];
  for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) for (let k = -1; k <= 1; k++) offs.push([i, j, k]);
  const pre = new Uint8Array(N), post = new Uint8Array(N), active = new Uint8Array(N);
  const nx = new Float32Array(N * C);

  // out[cell] = max of `get(neighbour)` over the 3x3x3 neighbourhood > threshold
  function aliveMask(x, out) {
    for (let d = 0; d < D; d++) for (let h = 0; h < H; h++) for (let w = 0; w < W; w++) {
      let m = -Infinity;
      for (let i = -1; i <= 1; i++) { const dd = d + i; if (dd < 0 || dd >= D) continue;
        for (let j = -1; j <= 1; j++) { const hh = h + j; if (hh < 0 || hh >= H) continue;
          for (let k = -1; k <= 1; k++) { const ww = w + k; if (ww < 0 || ww >= W) continue;
            const v = x[((dd * H + hh) * W + ww) * C + ncat]; if (v > m) m = v; } } }
      out[(d * H + h) * W + w] = m > thr ? 1 : 0;
    }
  }
  function dilate(src, out) {
    for (let d = 0; d < D; d++) for (let h = 0; h < H; h++) for (let w = 0; w < W; w++) {
      let on = 0;
      for (let i = -1; i <= 1 && !on; i++) { const dd = d + i; if (dd < 0 || dd >= D) continue;
        for (let j = -1; j <= 1 && !on; j++) { const hh = h + j; if (hh < 0 || hh >= H) continue;
          for (let k = -1; k <= 1; k++) { const ww = w + k; if (ww < 0 || ww >= W) continue;
            if (src[(dd * H + hh) * W + ww]) { on = 1; break; } } } }
      out[(d * H + h) * W + w] = on;
    }
  }

  // one update; fire = cell_fire_rate, rand = () => uniform [0, 1)
  function step(x, fire, rand) {
    aliveMask(x, pre);
    // Only cells next to a living cell can change the outcome: every other cell is reset
    // to air by the life mask, and its update cannot reach a living cell's post-life check.
    dilate(pre, active);
    nx.set(x);
    for (let d = 0; d < D; d++) for (let h = 0; h < H; h++) for (let w = 0; w < W; w++) {
      const cell = (d * H + h) * W + w;
      if (!active[cell] || !(rand() < fire)) continue;
      per.fill(0);                                              // perception
      for (let k = 0; k < 27; k++) {
        const dd = d + offs[k][0], hh = h + offs[k][1], ww = w + offs[k][2];
        if (dd < 0 || dd >= D || hh < 0 || hh >= H || ww < 0 || ww >= W) continue;
        const base = ((dd * H + hh) * W + ww) * C;
        for (let c = 0; c < C; c++) {
          const v = x[base + c]; if (v === 0) continue;
          const o = c * 3;
          per[o] += pw[o * 27 + k] * v; per[o + 1] += pw[(o + 1) * 27 + k] * v; per[o + 2] += pw[(o + 2) * 27 + k] * v;
        }
      }
      let inp = per;                                            // update network
      for (let l = 0; l < layers.length; l++) {
        const L = layers[l], out = acts[l], last = l === layers.length - 1;
        for (let a = 0; a < L.n_out; a++) {
          let s = L.b ? L.b[a] : 0; const r = a * L.n_in;
          for (let b = 0; b < L.n_in; b++) s += L.w[r + b] * inp[b];
          out[a] = last || s > 0 ? s : 0;                       // ReLU except after the last layer
        }
        inp = out;
      }
      const base = cell * C;
      for (let a = 0; a < C; a++) nx[base + a] += inp[a];
    }
    aliveMask(nx, post);
    for (let cell = 0; cell < N; cell++) {                      // life mask; dead cells become air
      if (pre[cell] && post[cell]) continue;
      const base = cell * C;
      for (let c = 0; c < C; c++) nx[base + c] = 0;
      nx[base] = 1;
    }
    x.set(nx);
  }
  return { step, N };
}

// The seed: one cell in the middle with the alive and hidden channels at 1 (VoxelDataset.get_seed).
function seedState(x, M) {
  x.fill(0);
  const c = ((Math.floor(M.D / 2) * M.H + Math.floor(M.H / 2)) * M.W + Math.floor(M.W / 2)) * M.C;
  for (let i = M.ncat; i < M.C; i++) x[c + i] = 1;
}

// Simulation loop; runs in a Web Worker (or on the page if workers are blocked).
function makeSim(post) {
  let nca, x, M, labels, running = true, timer = null, delay = 0, stepNo = 0, still = 0, gen = 0;
  function decode() {                                           // block type = argmax of the block logits
    let changed = 0;
    for (let i = 0; i < nca.N; i++) {
      const b = i * M.C; let best = 0, bv = x[b];
      for (let k = 1; k < M.ncat; k++) if (x[b + k] > bv) { bv = x[b + k]; best = k; }
      if (labels[i] !== best) { labels[i] = best; changed++; }
    }
    return changed;
  }
  function frame(extra) { post(Object.assign({ type: "frame", gen, labels: labels.slice(), step: stepNo, stable: still >= 12 }, extra || {})); }
  function tick() {
    timer = null;
    if (!running || !nca) return;
    nca.step(x, M.fire, Math.random); stepNo++;
    still = decode() === 0 ? still + 1 : 0;
    frame();
    if (still >= 40) return;                                    // nothing changes any more: sleep until damage/reset
    timer = setTimeout(tick, delay);
  }
  function wake() { if (running && timer === null) timer = setTimeout(tick, 0); }
  function stop() { if (timer !== null) { clearTimeout(timer); timer = null; } }
  return function onMessage(m) {
    if (m.type === "init") {
      stop(); M = m.model; gen = m.gen;
      nca = makeNCA(M, M.D, M.H, M.W);
      x = new Float32Array(nca.N * M.C); labels = new Uint8Array(nca.N);
      seedState(x, M); stepNo = 0; still = 0; decode(); frame(); wake();
    } else if (m.type === "reset") { seedState(x, M); stepNo = 0; still = 0; decode(); frame(); wake(); }
    else if (m.type === "play") { running = m.on; if (running) { still = 0; wake(); } else stop(); }
    else if (m.type === "speed") { delay = m.delay; }
    else if (m.type === "damage") {                             // cells inside a sphere become air,
      const [cd, ch, cw] = m.cell, r2 = m.r * m.r;              // as in VoxelCATrainer.damage_cells
      for (let d = 0; d < M.D; d++) for (let h = 0; h < M.H; h++) for (let w = 0; w < M.W; w++) {
        if ((d - cd) ** 2 + (h - ch) ** 2 + (w - cw) ** 2 > r2) continue;
        const b = ((d * M.H + h) * M.W + w) * M.C;
        x.fill(0, b, b + M.C); x[b] = 1;
      }
      still = 0; decode(); frame({ damaged: true }); wake();
    }
  };
}

if (typeof module !== "undefined") module.exports = { makeNCA, seedState, makeSim };
