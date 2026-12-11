/*
 * RetinoGene: browser prototype.
 * Runs the exported model (model.onnx) locally with ONNX Runtime Web (WebGPU when available, else WebAssembly).
 * Images never leave the computer; results and reviews are stored in this browser (IndexedDB).
 */
(function () {
  "use strict";

  /* ------------------------------------------------------------------ utilities */
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (x, d = 0) => (x == null || isNaN(x)) ? "–" : (100 * x).toFixed(d) + "%";
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const fmtDate = t => new Date(t).toLocaleString(undefined, { day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
  const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 8);

  function toast(msg, ms = 2600) {
    const t = $("#toast");
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => t.classList.remove("show"), ms);
  }

  const Settings = {
    get(k, d) { try { const v = localStorage.getItem("faf." + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
    set(k, v) { try { localStorage.setItem("faf." + k, JSON.stringify(v)); } catch (e) { /* storage unavailable: keep in memory only */ } },
  };

  function softmax(arr, T = 1) {
    let m = -Infinity;
    for (const v of arr) m = Math.max(m, v / T);
    const e = arr.map(v => Math.exp(v / T - m));
    const s = e.reduce((a, b) => a + b, 0);
    return e.map(v => v / s);
  }

  const b64ToBytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
  function bytesToB64(u8) {
    let s = "";
    for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
    return btoa(s);
  }
  const blobToDataURL = b => new Promise(r => { const f = new FileReader(); f.onload = () => r(f.result); f.readAsDataURL(b); });
  const dataURLToBlob = async d => (await fetch(d)).blob();

  // Gene notes (syndromic genes and their syndromes)
  const SYNDROME = {
    "USH2A (syn.)": "Usher syndrome", "ADGRV1 (syn.)": "Usher syndrome", "MYO7A (syn.)": "Usher syndrome",
    "ARSG (syn.)": "Usher syndrome (type IV)", "BBS1 (syn.)": "Bardet-Biedl syndrome", "BBS10 (syn.)": "Bardet-Biedl syndrome",
  };

  /* ------------------------------------------------------------------ model */
  // A model is one or more parts (one export, or a weighted combination of exports), each with its own
  // preprocessing. Probabilities are averaged with the weights; maps are averaged on the image.
  const M = { parts: [], meta: null, selftest: null, backend: "", loadMs: 0, check: null, times: [], variants: [], variant: null };

  // Variants: the same loaded parts with other weights, e.g. "Model 1 + D" (0.5/0.5), "Model 1" (1/0), "D" (0/1).
  // Switching only changes the weights, so it is instant. A folder without variants has one.
  function variantsOf(meta) {
    if (meta.variants && meta.variants.length) return meta.variants;
    return [{ id: "default", name: meta.name, weights: partsOf(meta).map(p => p.weight), temperature: meta.temperature || 1 }];
  }
  const variantById = id => M.variants.find(v => v.id === id) || null;
  // 'Other gene' settings of a variant: its own when it has them, the folder's for the combination
  function ogFor(variantId) {
    const base = (M.meta && M.meta.other_gene) || {};
    const v = variantById(variantId) || (variantId == null ? M.variants[0] : null);
    if (v && v.other_gene && v.other_gene.threshold !== undefined) return { ...base, ...v.other_gene };
    if (!v || v === M.variants[0]) return base;
    return { ...base, ...(v.other_gene || {}), enabled: false, threshold: null };
  }

  function partsOf(meta) {
    if (meta.components) return meta.components.map(c => ({ file: c.file, weight: c.weight, preprocess: c.preprocess, cam: c.cam, name: c.name, n_folds: c.n_folds }));
    return [{ file: "model.onnx", weight: 1, preprocess: meta.preprocess, cam: meta.cam, name: meta.name, n_folds: meta.n_folds }];
  }

  function buildVariantSelect() {
    const sel = $("#variantSelect");
    sel.innerHTML = M.variants.map(v => `<option value="${esc(v.id)}">${esc(v.name)}</option>`).join("");
    sel.value = M.variant.id;
    sel.hidden = M.variants.length < 2;
  }
  function setVariant(id) {
    const v = variantById(id);
    if (!v || v === M.variant) return;
    M.variant = v;
    M.times = [];
    Settings.set(`variant.${M.meta.name}.${M.meta.created}`, v.id);
    $("#variantSelect").value = v.id;
    setPill("ready", `${v.name} · ${M.backend.split(" ")[0]}`);
    toast(`Now using ${v.name}. New analyses use this model; earlier results keep the model that made them.`, 4500);
    if (!$("#view-model").hidden) renderModelPage();
    if (!$("#view-performance").hidden) renderPerformance();
  }
  $("#variantSelect").addEventListener("change", e => setVariant(e.target.value));

  function setPill(state, text) {
    const p = $("#modelPill");
    p.classList.remove("ready", "busy");
    if (state) p.classList.add(state);
    $("#modelPillText").textContent = text;
  }

  // ONNX Runtime 1.17 asks the graphics card for its details with adapter.requestAdapterInfo(), which Chrome
  // removed (now the adapter.info property). Without this, WebGPU fails and every image runs on the processor.
  if (typeof GPUAdapter !== "undefined" && typeof GPUAdapter.prototype.requestAdapterInfo !== "function") {
    GPUAdapter.prototype.requestAdapterInfo = function () { return Promise.resolve(this.info || {}); };
  }

  function setupOrt() {
    const wasm = new Blob([b64ToBytes(window.ORT_WASM_B64)], { type: "application/wasm" });
    const url = URL.createObjectURL(wasm);
    ort.env.wasm.numThreads = 1;      // threads need a web server with special headers; one thread works everywhere
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = { "ort-wasm-simd.jsep.wasm": url, "ort-wasm-simd.wasm": url, "ort-wasm.wasm": url };
    ort.env.logLevel = "error";
  }

  // Processor only: "?cpu" in the address, or remembered for this browser after the graphics card gave empty maps
  const forceCpu = () => new URLSearchParams(location.search).has("cpu") || Settings.get("forceCpu", false);

  async function hasWebGPU() {
    try { return !!(navigator.gpu && await navigator.gpu.requestAdapter()); } catch (e) { return false; }
  }

  async function createSession(bytes, cpu = forceCpu()) {
    // logSeverityLevel 3: hide the warning that a few small nodes (e.g. the nearest-neighbour TopK) run on the processor
    const opts = { graphOptimizationLevel: "all", logSeverityLevel: 3 };
    if (!cpu && await hasWebGPU()) {
      try {
        const s = await ort.InferenceSession.create(bytes, { ...opts, executionProviders: ["webgpu"] });
        return { session: s, backend: "WebGPU (graphics card)" };
      } catch (e) { console.warn("WebGPU failed, using WebAssembly", e); }
    }
    const s = await ort.InferenceSession.create(bytes, { ...opts, executionProviders: ["wasm"] });
    return { session: s, backend: "WebAssembly (processor)" };
  }

  async function runModel(part, tensor) {
    const S = part.preprocess.input_size;
    const t0 = performance.now();
    const out = await part.session.run({ image: new ort.Tensor("float32", tensor, [1, 3, S, S]) });
    const ms = performance.now() - t0;
    const [F, K] = out.logits.dims;
    const logits = [], sims = [];
    for (let f = 0; f < F; f++) {
      logits.push(Array.from(out.logits.data.subarray(f * K, (f + 1) * K)));
      sims.push(Array.from(out.sims.data.subarray(f * K, (f + 1) * K)));
    }
    // nearest training images per fold, sorted (models exported with the kNN 'other gene' output)
    let knn = null;
    if (out.knn) {
      const [, Kn] = out.knn.dims;
      knn = [];
      for (let f = 0; f < F; f++) knn.push(Array.from(out.knn.data.subarray(f * Kn, (f + 1) * Kn)));
    }
    const [, h, w] = out.cam.dims;
    return { logits, sims, knn, cam: out.cam.data, camH: h, camW: w, ms };
  }

  function ensembleProbs(logits, T) {
    const K = logits[0].length, p = new Array(K).fill(0);
    for (const l of logits) softmax(l, T).forEach((v, k) => { p[k] += v / logits.length; });
    return p;
  }

  // Every part on the same image: each prepares it its own way
  async function runAll(rgba, w, h, weights = M.variant.weights) {
    const results = [];
    let ms = 0;
    for (let i = 0; i < M.parts.length; i++) {
      if (!(weights[i] > 0)) continue;                  // parts not used by this variant are skipped
      const part = M.parts[i];
      const pre = FAFPre.preprocess(rgba, w, h, part.preprocess);
      const r = await runModel(part, pre.tensor);
      r.frame = pre.frame; r.weight = weights[i]; r.part = i;
      ms += r.ms;
      results.push(r);
    }
    M.times.push(ms);
    if (M.times.length > 50) M.times.shift();
    return { results, ms };
  }

  // Single export: temperature on each fold's logits. Combination: weighted mean of the parts'
  // probabilities, then the temperature on its log (fitted that way in combine_exports.py).
  function combine(results, T) {
    if (!M.meta.components) return ensembleProbs(results[0].logits, T);
    const K = results[0].logits[0].length, mix = new Array(K).fill(0);
    results.forEach(r => ensembleProbs(r.logits, 1).forEach((v, k) => { mix[k] += r.weight * v; }));
    return T === 1 ? mix : softmax(mix.map(v => Math.log(Math.max(v, 1e-12))), T);
  }

  function progress(frac, text) {
    const box = $("#loadProgress");
    box.hidden = false;
    $(".bar span", box).style.width = Math.round(frac * 100) + "%";
    $("p", box).textContent = text;
  }

  async function loadModel({ onnx, meta, selftest }, source) {
    setPill("busy", "Loading model…");
    const t0 = performance.now();
    // Free the model that is loaded now (about 1 GB in memory, shared with the graphics card on most laptops)
    // before starting another one; otherwise "Load another model" keeps both.
    for (const old of M.parts) { try { await old.session.release(); } catch (e) { /* already released */ } }
    M.parts = [];
    const parts = partsOf(meta), backends = [];
    for (let i = 0; i < parts.length; i++) {
      progress(0.3 + 0.4 * i / parts.length, parts.length > 1 ? `Starting model ${i + 1} of ${parts.length}…` : "Starting the model…");
      await sleep(30);
      const { session, backend } = await createSession(onnx[i]);
      parts[i].session = session;
      backends.push(backend);
    }
    const backend = backends.every(b => b.startsWith("WebGPU")) ? backends[0] : backends.find(b => !b.startsWith("WebGPU"));
    const variants = variantsOf(meta);
    const saved = Settings.get(`variant.${meta.name}.${meta.created}`, null);
    Object.assign(M, { parts, backend, meta, selftest, times: [], variants,
      variant: variants.find(v => v.id === saved) || variants[0] });
    progress(0.75, "Checking the model on a test image…");
    M.check = await runSelfTest();
    M.mapFallback = false;
    if (M.check.maps && !M.check.maps.ok && M.backend.startsWith("WebGPU")) {
      console.warn("Maps from the graphics card are " + M.check.maps.why + ": restarting the model on the processor");
      progress(0.8, "The graphics card gave empty maps: restarting on the processor…");
      for (const pt of M.parts) { try { await pt.session.release(); } catch (e) { /* already released */ } }
      for (let i = 0; i < M.parts.length; i++) M.parts[i].session = (await createSession(onnx[i], true)).session;
      M.backend = "WebAssembly (processor)";
      M.check = await runSelfTest();
      M.mapFallback = true;
      Settings.set("forceCpu", true);
    }
    M.loadMs = performance.now() - t0;
    progress(1, "Ready");
    setPill("ready", `${M.variant.name} · ${M.backend.split(" ")[0]}`);
    buildVariantSelect();
    renderModelPage();
    buildGeneSelects();
    if (!M.check.ok) toast("Model check failed: see the Model page", 6000);
    return source;
  }

  // The probabilities can be right while a backend returns empty maps (seen with WebGPU in Edge): a map is
  // usable when all its values are numbers and some of them survive the 8-bit storage (>= 1/255).
  function mapHealth(results) {
    for (const r of results) {
      let mx = 0;
      for (const v of r.cam) {
        if (!Number.isFinite(v)) return { ok: false, why: "not-a-number values" };
        if (v > mx) mx = v;
      }
      if (mx < 1 / 255) return { ok: false, why: "empty (all zero)" };
    }
    return { ok: true };
  }

  async function runSelfTest() {
    try {
      const img = new Image();
      img.src = "data:image/png;base64," + M.selftest.image_png_base64;
      await img.decode();
      const c = document.createElement("canvas");
      c.width = img.naturalWidth; c.height = img.naturalHeight;
      const g = c.getContext("2d", { willReadFrequently: true });
      g.drawImage(img, 0, 0);
      const data = g.getImageData(0, 0, c.width, c.height).data;
      const { results, ms } = await runAll(data, c.width, c.height, M.parts.map(() => 1));   // every part once
      const per = {};
      for (const v of M.variants) {       // each variant from the same outputs, against its own expected values
        const used = results.filter(r => v.weights[r.part] > 0).map(r => ({ ...r, weight: v.weights[r.part] }));
        const p = combine(used, 1);
        const exp = (M.selftest.variants && M.selftest.variants[v.id]) || M.selftest.expected_probs;
        per[v.id] = Math.max(...p.map((x, i) => Math.abs(x - exp[i])));
      }
      const diff = Math.max(...Object.values(per));
      return { ok: diff <= (M.selftest.tolerance || 0.02), diff, per, ms, maps: mapHealth(results) };
    } catch (e) {
      console.error(e);
      return { ok: false, diff: NaN, error: String(e) };
    }
  }

  async function readModelFiles(files) {
    const find = n => files.find(f => f.name === n);
    const fj = find("meta.json"), fs = find("selftest.json");
    if (!fj || !fs) throw new Error("The folder must contain meta.json, selftest.json and the model file(s).");
    const [meta, selftest] = await Promise.all([fj.text().then(JSON.parse), fs.text().then(JSON.parse)]);
    const names = partsOf(meta).map(p => p.file), fm = names.map(find);
    const missing = names.filter((n, i) => !fm[i]);
    if (missing.length) throw new Error(`Missing in the folder: ${missing.join(", ")}.`);
    const mb = fm.reduce((a, f) => a + f.size, 0) / 1e6;
    progress(0.1, `Reading the model (${mb.toFixed(0)} MB)…`);
    const onnx = (await Promise.all(fm.map(f => f.arrayBuffer()))).map(b => new Uint8Array(b));
    return { onnx, meta, selftest };
  }

  async function tryStoredModel() {
    try {
      const m = await FAFStore.loadModel();
      if (!m) return false;
      progress(0.1, "Opening the stored model…");
      const bufs = Array.isArray(m.onnx) ? m.onnx : [m.onnx];      // older versions stored one file
      await loadModel({ onnx: bufs.map(b => new Uint8Array(b)), meta: m.meta, selftest: m.selftest }, "stored");
      return true;
    } catch (e) { console.warn(e); return false; }
  }

  async function tryServedModel() {
    if (!/^https?:/.test(location.protocol)) return false;
    try {
      const [meta, selftest] = await Promise.all(["model/meta.json", "model/selftest.json"].map(u => fetch(u).then(r => { if (!r.ok) throw 0; return r.json(); })));
      progress(0.1, "Downloading the model…");
      const onnx = [];
      for (const p of partsOf(meta)) onnx.push(new Uint8Array(await (await fetch("model/" + p.file)).arrayBuffer()));
      await loadModel({ onnx, meta, selftest }, "served");
      return true;
    } catch (e) { return false; }
  }

  async function onModelFiles(fileList) {
    const files = [...fileList];
    try {
      const m = await readModelFiles(files);
      await loadModel(m, "files");
      if ($("#rememberModel").checked) {
        FAFStore.saveModel({ onnx: m.onnx.map(u => u.buffer), meta: m.meta, selftest: m.selftest, savedAt: Date.now() })
          .then(() => toast("Model kept on this computer"))
          .catch(() => toast("Could not keep the model in this browser: choose the folder again next time", 5000));
      }
      showView("analyse");
    } catch (e) {
      console.error(e);
      setPill("", "No model loaded");
      progress(0, String(e.message || e));
    }
  }

  /* ------------------------------------------------------------------ images */
  async function decode(file) {
    let bmp;
    try {
      bmp = await createImageBitmap(file, { imageOrientation: "none", premultiplyAlpha: "none", colorSpaceConversion: "none" });
    } catch (e) {
      throw new Error(/tiff?$/i.test(file.name) ? "This browser cannot open TIFF files. Save the image as PNG or JPEG, or use Safari." : "This file could not be opened as an image.");
    }
    const c = document.createElement("canvas");
    c.width = bmp.width; c.height = bmp.height;
    const g = c.getContext("2d", { willReadFrequently: true });
    g.drawImage(bmp, 0, 0);
    return { bmp, canvas: c, rgba: g.getImageData(0, 0, c.width, c.height).data, w: c.width, h: c.height };
  }

  function scaledCanvas(src, maxSide) {
    const s = Math.min(1, maxSide / Math.max(src.width, src.height));
    const c = document.createElement("canvas");
    c.width = Math.max(1, Math.round(src.width * s)); c.height = Math.max(1, Math.round(src.height * s));
    const g = c.getContext("2d");
    g.imageSmoothingQuality = "high";
    g.drawImage(src, 0, 0, c.width, c.height);
    return c;
  }

  const toBlob = (c, q = 0.9) => new Promise(r => c.toBlob(r, "image/jpeg", q));

  // jet colour map
  const JET = (() => {
    const lut = new Uint8ClampedArray(256 * 3);
    const cl = v => Math.max(0, Math.min(1, v));
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      lut[i * 3] = 255 * cl(1.5 - Math.abs(4 * t - 3));
      lut[i * 3 + 1] = 255 * cl(1.5 - Math.abs(4 * t - 2));
      lut[i * 3 + 2] = 255 * cl(1.5 - Math.abs(4 * t - 1));
    }
    return lut;
  })();

  // Map of gene k drawn over the image area (W x H). Each part's map is placed using where the image sits
  // in that part's square frame, the parts are averaged with their weights, then scaled to [0, 255].
  function mapCanvas(rec, k, W, H) {
    const parts = rec.cams || [{ cam: rec.cam, camH: rec.camH, camW: rec.camW, frame: rec.frame, w: 1 }];
    const acc = new Float32Array(W * H);
    for (const { cam, camH: ch, camW: cw, frame, w } of parts) {
      const off = k * ch * cw;
      for (let py = 0; py < H; py++) {
        const v = frame.y + (py + 0.5) / H * frame.h;
        let y = v * ch - 0.5; y = Math.max(0, Math.min(ch - 1, y));
        const y0 = Math.floor(y), y1 = Math.min(ch - 1, y0 + 1), fy = y - y0;
        for (let px = 0; px < W; px++) {
          const u = frame.x + (px + 0.5) / W * frame.w;
          let x = u * cw - 0.5; x = Math.max(0, Math.min(cw - 1, x));
          const x0 = Math.floor(x), x1 = Math.min(cw - 1, x0 + 1), fx = x - x0;
          const a = cam[off + y0 * cw + x0], b = cam[off + y0 * cw + x1], c2 = cam[off + y1 * cw + x0], e = cam[off + y1 * cw + x1];
          acc[py * W + px] += w * ((a * (1 - fx) + b * fx) * (1 - fy) + (c2 * (1 - fx) + e * fx) * fy);
        }
      }
    }
    let mx = 0;
    for (let i = 0; i < acc.length; i++) if (acc[i] > mx) mx = acc[i];
    const scale = mx > 0 ? 255 / mx : 0;
    const c = document.createElement("canvas");
    c.width = W; c.height = H;
    const g = c.getContext("2d");
    const im = g.createImageData(W, H), d = im.data;
    for (let i = 0; i < acc.length; i++) {
      const j = Math.min(255, Math.round(acc[i] * scale)) * 3, o = i * 4;
      d[o] = JET[j]; d[o + 1] = JET[j + 1]; d[o + 2] = JET[j + 2]; d[o + 3] = 255;
    }
    g.putImageData(im, 0, 0);
    return c;
  }

  /* ------------------------------------------------------------------ analysis */
  const session = [];            // {key, name, status, recId, error, thumb}
  let current = null;            // record shown
  let running = false;

  function topK(p, k = 5) { return p.map((v, i) => [i, v]).sort((a, b) => b[1] - a[1]).slice(0, k); }

  async function analyse(entry) {
    entry.status = "running";
    renderSession();
    const t0 = performance.now();
    try {
      const img = await decode(entry.file);
      const { results, ms } = await runAll(img.rgba, img.w, img.h);
      const T = M.variant.temperature ?? M.meta.temperature ?? 1;
      const probs = combine(results, T);
      let otherScore = 0;                                   // centroid score (older models; kept for comparison)
      for (const r of results) {
        const maxSims = r.sims.map(s => Math.max(...s));
        otherScore += r.weight * (1 - maxSims.reduce((a, b) => a + b, 0) / maxSims.length);
      }
      // kNN: similarities to the nearest training images, averaged over folds and parts (position by position).
      // Stored whole, so the 'other gene' score can use any k chosen later.
      let knnTop = null;
      if (results.every(r => r.knn)) {
        const Kn = Math.min(...results.map(r => r.knn[0].length));
        knnTop = new Array(Kn).fill(0);
        for (const r of results) for (const row of r.knn) for (let j = 0; j < Kn; j++) knnTop[j] += r.weight * row[j] / r.knn.length;
      }
      const cams = results.map(r => {
        const cam = new Uint8Array(r.cam.length);
        for (let i = 0; i < cam.length; i++) cam[i] = Math.round(Math.max(0, Math.min(1, r.cam[i])) * 255);
        return { cam, camH: r.camH, camW: r.camW, frame: r.frame, w: r.weight };
      });
      const rec = {
        id: uid(), createdAt: Date.now(), fileName: entry.file.name, caseRef: "",
        width: img.w, height: img.h, probs, top5: topK(probs).map(x => x[0]),
        otherScore, knnTop, cams,
        model: { name: M.variant.name, variant: M.variant.id, set: M.meta.name, created: M.meta.created, backend: M.backend, temperature: T },
        timing: { modelMs: Math.round(ms), totalMs: 0 },
        review: { status: null, trueGene: null, note: "", at: null },
      };
      const disp = scaledCanvas(img.canvas, 1600);
      rec.display = await toBlob(disp, 0.9);
      const th = scaledCanvas(img.canvas, 180);
      rec.thumb = th.toDataURL("image/jpeg", 0.82);
      const tm = th.getContext("2d");
      tm.globalAlpha = 0.45;
      tm.drawImage(mapCanvas(rec, rec.top5[0], th.width, th.height), 0, 0);
      rec.thumbMap = th.toDataURL("image/jpeg", 0.82);
      rec.timing.totalMs = Math.round(performance.now() - t0);
      await FAFStore.put(rec);
      img.bmp.close && img.bmp.close();
      entry.status = "done"; entry.recId = rec.id; entry.thumb = rec.thumbMap; entry.rec = rec;
      historyDirty = true;
      updateHistCount();
      if (!current || current._autoFollow) await showRecord(rec, true);
    } catch (e) {
      console.error(e);
      entry.status = "error"; entry.error = e.message || String(e);
    }
    entry.file = null;
    renderSession();
  }

  async function processQueue() {
    if (running) return;
    running = true;
    while (true) {
      const next = session.find(e => e.status === "queued");
      if (!next) break;
      await analyse(next);
    }
    running = false;
    renderSession();
  }

  function addFiles(files) {
    if (!M.parts.length) { toast("Load the model first"); showView("load"); return; }
    const imgs = [...files].filter(f => /^image\//.test(f.type) || /\.(tiff?|png|jpe?g|bmp)$/i.test(f.name));
    if (!imgs.length) { toast("No image files found"); return; }
    for (const f of imgs) session.push({ key: uid(), name: f.name, file: f, status: "queued" });
    if (current) current._autoFollow = false;
    if (!current) current = { _autoFollow: true };
    renderSession();
    showView("analyse");
    processQueue();
    toast(imgs.length === 1 ? "Analysing 1 image" : `Analysing ${imgs.length} images`);
  }

  function renderSession() {
    const ul = $("#sessionList");
    ul.innerHTML = session.map(e => {
      const rec = e.rec;
      let img = `<div class="ph">${e.status === "queued" ? "waiting" : e.status === "error" ? "error" : ""}</div>`;
      if (e.thumb) img = `<img src="${e.thumb}" alt="">`;
      let s = "";
      if (e.status === "queued") s = `<span>Waiting</span>`;
      else if (e.status === "running") s = `<span class="spinner"></span><span>Analysing</span>`;
      else if (e.status === "error") s = `<span class="badge bad">Error</span>`;
      else if (rec) s = `<b>${esc(M.meta ? M.meta.classes[rec.top5[0]] : "")}</b>&nbsp;${pct(rec.probs[rec.top5[0]])}`;
      const active = current && current.id && rec && current.id === rec.id ? " active" : "";
      return `<li class="${active}" data-key="${e.key}" title="${esc(e.error || e.name)}">${img}<div><div class="t">${esc(e.name)}</div><div class="s">${s}</div></div></li>`;
    }).join("");
    $("#sessionHint").hidden = session.length > 0;
    $("#dropzone").hidden = !!(current && current.id);
    $("#stage").hidden = !(current && current.id);
    $("#result").hidden = !(current && current.id);
  }

  $("#sessionList").addEventListener("click", async e => {
    const li = e.target.closest("li"); if (!li) return;
    const entry = session.find(x => x.key === li.dataset.key);
    if (entry && entry.rec) { await showRecord(entry.rec); }
    else if (entry && entry.status === "error") toast(entry.error, 5000);
  });

  /* ------------------------------------------------------------------ result view */
  let selGene = null, dispBmp = null;
  const viewMode = () => Settings.get("viewMode", "overlay");
  const opacity = () => Settings.get("opacity", 45) / 100;
  const threshold = () => Settings.get("threshold", 0.5);

  // 'Other gene' score as set in meta.json: kNN (1 - mean similarity to the k nearest training images)
  // when the record has it, otherwise the centroid score
  const recVariant = rec => (rec.model && rec.model.variant) || null;
  function otherScoreOf(rec) {
    const og = ogFor(recVariant(rec));
    if (og.method === "knn" && rec.knnTop) {
      const k = Math.max(1, Math.min(og.k || 5, rec.knnTop.length));
      return 1 - rec.knnTop.slice(0, k).reduce((a, b) => a + b, 0) / k;
    }
    return rec.otherScore;
  }
  function isOther(rec) {
    const og = M.meta && ogFor(recVariant(rec));
    const usable = og && (og.method !== "knn" || rec.knnTop);   // a kNN threshold does not apply to older records
    return !!(usable && og.enabled && og.threshold != null && otherScoreOf(rec) > og.threshold);
  }

  function decisionOf(rec, thr = threshold()) {
    if (isOther(rec)) return "other";
    return rec.probs[rec.top5[0]] >= thr ? "accept" : "refer";
  }

  async function showRecord(rec, auto = false) {
    if (!rec.display) rec = await FAFStore.get(rec.id);
    current = rec;
    current._autoFollow = auto && session.some(e => e.status === "queued" || e.status === "running");
    selGene = rec.top5[0];
    if (dispBmp && dispBmp.close) dispBmp.close();
    dispBmp = await createImageBitmap(rec.display);
    renderSession();
    drawStage();
    renderResult();
  }

  function drawStage() {
    const rec = current; if (!rec || !dispBmp) return;
    const mode = viewMode();
    $$("#viewMode button").forEach(b => b.setAttribute("aria-pressed", b.dataset.v === mode));
    const cv = $("#canvases");
    cv.classList.toggle("single", mode !== "side");
    cv.classList.toggle("imageonly", mode === "image");
    const W = dispBmp.width, H = dispBmp.height;
    for (const id of ["#cOrig", "#cBase"]) {
      const c = $(id); c.width = W; c.height = H;
      c.getContext("2d").drawImage(dispBmp, 0, 0);
    }
    if (mode !== "image") {
      const mW = Math.min(W, 900), mH = Math.round(H * mW / W);
      const g = $("#cBase").getContext("2d");
      g.globalAlpha = opacity();
      g.imageSmoothingQuality = "high";
      g.drawImage(mapCanvas(rec, selGene, mW, mH), 0, 0, W, H);
      g.globalAlpha = 1;
    }
    const name = M.meta.classes[selGene];
    $("#mapCaption").textContent = mode === "image" ? "Original" : `Evidence for ${name}`;
    $("#evidLabel").innerHTML = mode === "image" ? "" : `Map shows evidence for <b>${esc(name)}</b>`;
    $("#paneOrig figcaption").textContent = "Original";
    requestAnimationFrame(placeCaptions);
  }

  function placeCaptions() {
    for (const [cv, cap] of [["#cOrig", "#paneOrig figcaption"], ["#cBase", "#mapCaption"]]) {
      const c = $(cv), f = $(cap);
      f.style.left = (c.offsetLeft + 8) + "px";
      f.style.top = (c.offsetTop + 8) + "px";
    }
  }
  window.addEventListener("resize", () => { if (!$("#stage").hidden) placeCaptions(); });

  // one decimal when a whole percentage would look equal to the chosen level
  const pctVs = (p, thr) => (thr > 0 && Math.round(p * 100) === Math.round(thr * 100)) ? pct(p, 1) : pct(p);

  // Reference results: the test images (full model, as in this app) when the export has them, else validation
  function expected(meta, variantId) {
    const v = variantById(variantId) || M.variant;
    const src = v && (v.test || v.validation) ? v : meta;
    if (src.test && src.test.coverage) return { coverage: src.test.coverage, label: "test images", images: src.test.images, kind: "test", ece: src.test.ece };
    return { coverage: (src.validation && src.validation.coverage) || [], label: "validation images", images: src.validation && src.validation.images, kind: "validation" };
  }

  // Each confidence-level button also shows what that level gave on the reference images
  // (share answered · right gene first), so levels can be compared before choosing one.
  function renderLevels(ref) {
    let shown = false;
    $$("#threshold button").forEach(b => {
      const t = +b.dataset.v, name = t === 0 ? "Accept all" : pct(t);
      const r = ref.coverage.find(x => Math.abs(x.threshold - t) < 1e-6);
      if (r && r.top1 != null) {
        shown = true;
        b.innerHTML = `<span class="lv">${name}</span><span class="lv-sub">${pct(r.share)} · ${pct(r.top1)}</span>`;
        b.title = `On ${ref.label}: ${pct(r.share)} of images answered, right gene first in ${pct(r.top1)}, in the top 5 in ${pct(r.top5)}`;
      } else {
        b.textContent = name;
        b.title = "";
      }
    });
    $("#levelKey").textContent = shown ? `Under each level: images answered · right gene first, on ${ref.label}.` : "";
  }

  function renderResult() {
    const rec = current, meta = M.meta, G = meta.classes;
    const p1 = rec.probs[rec.top5[0]], thr = threshold(), dec = decisionOf(rec, thr);
    $("#rTitle").textContent = rec.fileName;
    $("#rSub").textContent = `${fmtDate(rec.createdAt)} · ${rec.width} × ${rec.height} px`;
    $("#caseRef").value = rec.caseRef || "";
    $$("#threshold button").forEach(b => b.setAttribute("aria-pressed", +b.dataset.v === thr));

    const top = G[rec.top5[0]];
    const d = $("#decision");
    if (dec === "accept") {
      d.className = "decision ok";
      d.innerHTML = `<div class="k">Top suggestion</div><div class="g">${esc(top)}</div><div class="p">${pctVs(p1, thr)} confidence${thr > 0 ? `, above your ${pct(thr)} level` : ""}</div>`;
    } else if (dec === "refer") {
      d.className = "decision warn";
      d.innerHTML = `<div class="k">Below your ${pct(thr)} confidence level</div><div class="g">Refer for genetic testing</div>
        <div class="sub">Most likely: <b>${esc(top)}</b> (${pctVs(p1, thr)}). The list below is shown for reference.</div>`;
    } else {
      d.className = "decision violet";
      d.innerHTML = `<div class="k">Unusual image for the 22 genes</div><div class="g">Possibly another gene</div>
        <div class="sub">Consider full genetic testing. Closest of the 22: <b>${esc(top)}</b> (${pct(p1)}).</div>`;
    }

    const ref = expected(meta, recVariant(rec));
    renderLevels(ref);
    const row = ref.coverage.find(r => Math.abs(r.threshold - thr) < 1e-6);
    $("#expect").textContent = row && row.top1 != null
      ? `On ${ref.label} at this level, ${pct(row.share)} were answered; the right gene was first in ${pct(row.top1)} and in the top 5 in ${pct(row.top5)}.`
      : "";

    const truth = rec.review && typeof rec.review.trueGene === "number" ? rec.review.trueGene : null;
    const cum = rec.top5.reduce((a, k) => a + rec.probs[k], 0);
    $("#top5").innerHTML = rec.top5.map((k, i) => `
      <li class="${k === selGene ? "sel" : ""}" data-k="${k}" title="Show the map for ${esc(G[k])}">
        <span class="r">${i + 1}</span>
        <span class="n">${esc(G[k].replace(" (syn.)", ""))}${G[k].includes("(syn.)") ? '<span class="tag">syndromic</span>' : ""}${k === truth ? '<span class="truth-tag">✓ true gene</span>' : ""}</span>
        <span class="v num">${pct(rec.probs[k])}</span>
        <span class="bar"><span style="width:${(rec.probs[k] * 100).toFixed(1)}%"></span></span>
      </li>`).join("") + `<li class="top5-foot" style="cursor:default;display:block">Together the five cover ${pct(cum)} of the probability.</li>`;

    $("#autoNotes").innerHTML = notesFor(rec).map(([cls, t]) => `<li class="${cls}"><span>${t}</span></li>`).join("");
    $("#notesBlock").hidden = !$("#autoNotes").children.length;

    // review
    const rv = rec.review || {};
    $("#btnRight").setAttribute("aria-pressed", rv.status === "confirmed");
    $("#btnWrong").setAttribute("aria-pressed", rv.status === "corrected");
    $("#truthBox").hidden = rv.status !== "corrected";
    $("#trueGene").value = rv.status === "corrected" && rv.trueGene != null ? String(rv.trueGene) : "";
    $("#reviewNote").value = rv.note || "";
    $("#savedFlag").textContent = rv.at ? `Saved ${fmtDate(rv.at)}` : "";

    const og = ogFor(recVariant(rec));
    $("#techDetails").innerHTML = `
      <dt>Model</dt><dd>${esc(rec.model.name)} (${esc(rec.model.created)})</dd>
      <dt>Runs on</dt><dd>${esc(rec.model.backend)}</dd>
      <dt>Time</dt><dd class="num">${rec.timing.modelMs} ms model, ${rec.timing.totalMs} ms in total</dd>
      <dt>Other-gene score</dt><dd class="num">${otherScoreOf(rec).toFixed(4)} ${og.method === "knn" && rec.knnTop ? `(k = ${og.k || 5} nearest)` : "(gene means)"} ${og.enabled ? `threshold ${(+og.threshold).toFixed(4)}` : "· not yet validated, not used"}</dd>
      <dt>Calibration</dt><dd class="num">temperature ${rec.model.temperature}</dd>`;
  }

  function notesFor(rec) {
    const G = M.meta.classes, n = [];
    const [a, b] = rec.top5, pa = rec.probs[a], pb = rec.probs[b], thr = threshold();
    if (pa - pb < 0.1) n.push(["info", `Close call: <b>${esc(G[a])}</b> (${pct(pa)}) and <b>${esc(G[b])}</b> (${pct(pb)}) are within 10 points. Consider both.`]);
    if (decisionOf(rec) === "refer") n.push(["warn", `The model's confidence (${pctVs(pa, thr)}) is below your chosen level (${pct(thr)}), so this case is suggested for genetic testing.`]);
    const ar = rec.width / rec.height;
    if (M.meta.camera === "optos" && Math.abs(ar - 1) < 0.04) n.push(["warn", "This image is square, like Heidelberg images. The model was trained on Optos images only, so this result may be unreliable."]);
    if (Math.max(rec.width, rec.height) < 1000) n.push(["warn", `Low resolution (${rec.width} × ${rec.height} px): fine details may be lost.`]);
    const syn = [...new Set(rec.top5.map(k => SYNDROME[G[k]]).filter(Boolean))];
    if (syn.length) n.push(["info", `The top 5 include syndromic forms (${syn.join(", ")}): check for associated systemic features, such as hearing loss for Usher syndrome.`]);
    const ush = G.indexOf("USH2A"), ushs = G.indexOf("USH2A (syn.)");
    if (rec.top5.includes(ush) && rec.top5.includes(ushs)) n.push(["info", "USH2A appears as both syndromic and non-syndromic: FAF cannot tell these apart; a hearing assessment decides."]);
    if (isOther(rec)) n.push(["violet", "The image looks unlike the training images of all 22 genes: the gene may be outside this list."]);
    return n;
  }

  $("#top5").addEventListener("click", e => {
    const li = e.target.closest("li[data-k]"); if (!li) return;
    selGene = +li.dataset.k;
    if (viewMode() === "image") Settings.set("viewMode", "overlay");
    drawStage(); renderResult();
  });
  $("#viewMode").addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    Settings.set("viewMode", b.dataset.v); drawStage();
  });
  $("#opacity").value = Settings.get("opacity", 45);
  let opT;
  $("#opacity").addEventListener("input", e => {
    Settings.set("opacity", +e.target.value);
    cancelAnimationFrame(opT); opT = requestAnimationFrame(drawStage);
  });
  $("#threshold").addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    Settings.set("threshold", +b.dataset.v);
    renderResult(); renderSession(); historyDirty = true;
  });

  // review (saved immediately)
  async function saveReview(patch) {
    if (!current || !current.id) return;
    current.review = { ...(current.review || {}), ...patch, at: Date.now() };
    await FAFStore.put(current);
    const e = session.find(x => x.rec && x.rec.id === current.id);
    if (e) e.rec = current;
    historyDirty = true;
    renderResult();
  }
  $("#btnRight").addEventListener("click", () => {
    const on = current.review && current.review.status === "confirmed";
    saveReview(on ? { status: null, trueGene: null } : { status: "confirmed", trueGene: current.top5[0] });
  });
  $("#btnWrong").addEventListener("click", () => {
    const on = current.review && current.review.status === "corrected";
    saveReview(on ? { status: null, trueGene: null } : { status: "corrected", trueGene: null });
  });
  $("#trueGene").addEventListener("change", e => {
    const v = e.target.value;
    saveReview({ status: "corrected", trueGene: v === "" ? null : (isNaN(+v) ? v : +v) });
  });
  let noteT;
  $("#reviewNote").addEventListener("input", e => {
    clearTimeout(noteT);
    const v = e.target.value;
    noteT = setTimeout(() => saveReview({ note: v }), 500);
  });
  $("#caseRef").addEventListener("change", async e => {
    if (!current || !current.id) return;
    current.caseRef = e.target.value.trim();
    await FAFStore.put(current); historyDirty = true; toast("Case reference saved");
  });

  function buildGeneSelects() {
    const G = M.meta.classes;
    const order = G.map((g, i) => i).sort((a, b) => G[a].localeCompare(G[b]));
    $("#trueGene").innerHTML = `<option value="">Choose the true gene…</option>` +
      order.map(i => `<option value="${i}">${esc(G[i])}</option>`).join("") +
      `<option value="other">Gene not in this list</option><option value="unknown">Not known yet (awaiting testing)</option>`;
    $("#hGene").innerHTML = `<option value="">Any suggested gene</option>` + order.map(i => `<option value="${i}">${esc(G[i])}</option>`).join("");
  }

  /* ------------------------------------------------------------------ history */
  let historyDirty = true, histCache = [];
  async function loadHistory() {
    if (historyDirty) { histCache = await FAFStore.list(); historyDirty = false; }
    return histCache;
  }
  async function updateHistCount() {
    const n = (await FAFStore.list()).length;
    $("#histCount").textContent = n ? n : "";
  }

  function reviewBadge(r) {
    const rv = r.review || {}, G = M.meta ? M.meta.classes : [];
    if (rv.status === "confirmed") return `<span class="badge ok">✓ Model right</span>`;
    if (rv.status === "corrected") {
      const t = typeof rv.trueGene === "number" ? G[rv.trueGene] : rv.trueGene === "other" ? "gene not in list" : rv.trueGene === "unknown" ? "awaiting testing" : "true gene not set";
      return `<span class="badge bad">✗ Wrong</span> <span class="sub">${esc(t)}</span>`;
    }
    return `<span class="badge muted">Not reviewed</span>`;
  }
  function decisionBadge(r) {
    const d = decisionOf(r);
    return d === "accept" ? `<span class="badge ok">Above level</span>` : d === "refer" ? `<span class="badge warn">Refer</span>` : `<span class="badge violet">Other gene?</span>`;
  }

  async function renderHistory() {
    if (!M.meta) return;
    const all = await loadHistory();
    const q = $("#hSearch").value.trim().toLowerCase(), rv = $("#hReview").value, dc = $("#hDecision").value,
      gn = $("#hGene").value, so = $("#hSort").value, G = M.meta.classes;
    fillModelSelect($("#hModel"), all, "All models", "");
    const md = $("#hModel").value;
    let rows = all.filter(r => {
      if (md && modelOf(r) !== md) return false;
      if (q && !(`${r.fileName} ${r.caseRef}`.toLowerCase().includes(q))) return false;
      const st = (r.review && r.review.status) || "unreviewed";
      if (rv && st !== rv) return false;
      if (dc && decisionOf(r) !== dc) return false;
      if (gn !== "" && r.top5[0] !== +gn) return false;
      return true;
    });
    const p1 = r => r.probs[r.top5[0]];
    rows.sort({ new: (a, b) => b.createdAt - a.createdAt, old: (a, b) => a.createdAt - b.createdAt,
      conf: (a, b) => p1(b) - p1(a), lowconf: (a, b) => p1(a) - p1(b) }[so]);
    $("#hTable tbody").innerHTML = rows.map(r => `
      <tr data-id="${r.id}">
        <td><img src="${r.thumbMap || r.thumb}" alt=""></td>
        <td class="num">${fmtDate(r.createdAt)}<div class="sub">${esc(modelOf(r))}</div></td>
        <td><div class="file">${esc(r.fileName)}</div><div class="sub">${esc(r.caseRef || "")}</div></td>
        <td><b>${esc(G[r.top5[0]])}</b> <span class="num">${pct(p1(r))}</span><div class="sub">then ${r.top5.slice(1, 3).map(k => esc(G[k])).join(", ")}</div></td>
        <td>${decisionBadge(r)}</td>
        <td>${reviewBadge(r)}</td>
        <td class="r"><button class="iconbtn" data-del="${r.id}" title="Delete" aria-label="Delete">✕</button></td>
      </tr>`).join("");
    $("#hEmpty").hidden = all.length > 0;
    const rvd = all.filter(r => r.review && r.review.status).length;
    $("#hSummary").textContent = all.length ? `${rows.length} of ${all.length} analyses shown · ${rvd} reviewed` : "";
  }
  ["#hSearch", "#hReview", "#hDecision", "#hGene", "#hSort", "#hModel"].forEach(s => $(s).addEventListener("input", renderHistory));

  // Which model made a record, and a select listing the models found in the history
  const modelOf = r => (r.model && r.model.name) || "unknown model";
  function fillModelSelect(sel, all, allLabel, preferred) {
    const names = [...new Set(all.map(modelOf))].sort();
    if (names.length < 2) { sel.innerHTML = `<option value="">${allLabel}</option>`; sel.value = ""; sel.hidden = true; return; }
    const prev = sel.dataset.filled ? sel.value : (names.includes(preferred) ? preferred : "");
    sel.innerHTML = `<option value="">${allLabel}</option>` + names.map(n => `<option value="${esc(n)}">${esc(n)}</option>`).join("");
    sel.value = names.includes(prev) || prev === "" ? prev : "";
    sel.dataset.filled = "1";
    sel.hidden = names.length < 2 && !sel.value;
  }
  $("#hTable tbody").addEventListener("click", async e => {
    const del = e.target.closest("[data-del]");
    if (del) {
      e.stopPropagation();
      if (!confirmInline(del)) return;
      await FAFStore.del(del.dataset.del);
      const i = session.findIndex(x => x.recId === del.dataset.del);
      if (i >= 0) session.splice(i, 1);
      if (current && current.id === del.dataset.del) current = null;
      historyDirty = true; renderHistory(); updateHistCount(); renderSession();
      toast("Deleted");
      return;
    }
    const tr = e.target.closest("tr[data-id]"); if (!tr) return;
    const rec = await FAFStore.get(tr.dataset.id);
    if (!session.some(x => x.recId === rec.id)) session.unshift({ key: uid(), name: rec.fileName, status: "done", recId: rec.id, rec, thumb: rec.thumbMap });
    showView("analyse");
    await showRecord(rec);
  });
  // two-step delete without browser dialogs
  function confirmInline(btn) {
    if (btn.dataset.armed) return true;
    btn.dataset.armed = "1"; btn.textContent = "Delete?"; btn.style.color = "var(--bad)";
    setTimeout(() => { if (btn.isConnected) { delete btn.dataset.armed; btn.textContent = "✕"; btn.style.color = ""; } }, 3000);
    return false;
  }
  $("#clearHistory").addEventListener("click", async e => {
    const b = e.currentTarget;
    if (!b.dataset.armed) { b.dataset.armed = "1"; b.textContent = "Click again to delete everything"; setTimeout(() => { delete b.dataset.armed; b.textContent = "Delete all history"; }, 4000); return; }
    await FAFStore.clear();
    session.length = 0; current = null; historyDirty = true;
    b.textContent = "Delete all history"; delete b.dataset.armed;
    renderHistory(); updateHistCount(); renderSession(); toast("History deleted");
  });

  function download(name, blob) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }
  const stamp = () => new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-");

  $("#exportCsv").addEventListener("click", async () => {
    const all = await FAFStore.list(), G = M.meta.classes;
    const head = ["analysed", "file", "case_ref", "model", "gene_1", "prob_1", "gene_2", "prob_2", "gene_3", "prob_3", "gene_4", "prob_4", "gene_5", "prob_5",
      "confidence_level", "decision", "other_gene_score", "review", "true_gene", "note"];
    const rows = all.map(r => {
      const rv = r.review || {};
      const t = typeof rv.trueGene === "number" ? G[rv.trueGene] : rv.trueGene || "";
      return [new Date(r.createdAt).toISOString(), r.fileName, r.caseRef, r.model.name,
        ...r.top5.flatMap(k => [G[k], r.probs[k].toFixed(4)]), threshold(), decisionOf(r), otherScoreOf(r).toFixed(4),
        rv.status || "not reviewed", t, rv.note || ""];
    });
    const csv = [head, ...rows].map(r => r.map(v => `"${String(v ?? "").replace(/"/g, '""')}"`).join(",")).join("\r\n");
    download(`faf_history_${stamp()}.csv`, new Blob(["﻿" + csv], { type: "text/csv" }));
  });

  $("#exportBackup").addEventListener("click", async () => {
    toast("Preparing the backup…");
    const all = await FAFStore.all();
    const records = [];
    for (const r of all) records.push({
      ...r, display: r.display ? await blobToDataURL(r.display) : null,
      cam: r.cam ? bytesToB64(r.cam) : undefined,
      cams: r.cams ? r.cams.map(c => ({ ...c, cam: bytesToB64(c.cam) })) : undefined,
    });
    download(`faf_backup_${stamp()}.json`, new Blob([JSON.stringify({ format: "faf-gene-assistant-backup", version: 1, exportedAt: Date.now(), records })], { type: "application/json" }));
  });

  $("#importBackup").addEventListener("change", async e => {
    const f = e.target.files[0]; e.target.value = "";
    if (!f) return;
    try {
      const data = JSON.parse(await f.text());
      if (data.format !== "faf-gene-assistant-backup") throw new Error("Not a backup file from this app");
      let n = 0;
      for (const r of data.records) {
        const rec = { ...r, display: r.display ? await dataURLToBlob(r.display) : null };
        if (r.cam) rec.cam = b64ToBytes(r.cam); else delete rec.cam;
        if (r.cams) rec.cams = r.cams.map(c => ({ ...c, cam: b64ToBytes(c.cam) })); else delete rec.cams;
        await FAFStore.put(rec);
        n++;
      }
      historyDirty = true; renderHistory(); updateHistCount();
      toast(`Restored ${n} analyses`);
    } catch (err) { toast("Could not restore: " + err.message, 5000); }
  });

  /* ------------------------------------------------------------------ performance */
  $("#pModel").addEventListener("input", () => renderPerformance());
  async function renderPerformance() {
    if (!M.meta) return;
    const G = M.meta.classes, every = await loadHistory();
    fillModelSelect($("#pModel"), every, "All models together", M.variant.name);
    const md = $("#pModel").value;
    const all = md ? every.filter(r => modelOf(r) === md) : every;
    $("#pModelNote").textContent = md ? `Cases analysed with ${md}.` : (new Set(every.map(modelOf)).size > 1 ? "Cases from all models together: choose a model to compare like with like." : "");
    const known = all.filter(r => r.review && typeof r.review.trueGene === "number");
    $("#pEmpty").hidden = known.length > 0;
    $("#pBody").hidden = known.length === 0;
    if (!known.length) return;
    const c1 = r => r.top5[0] === r.review.trueGene, c5 = r => r.top5.includes(r.review.trueGene);
    const thr = threshold(), acc = known.filter(r => r.probs[r.top5[0]] >= thr);
    const reviewed = all.filter(r => r.review && r.review.status).length;
    const outside = all.filter(r => r.review && r.review.trueGene === "other").length;
    $("#kpis").innerHTML = [
      [known.length, "reviewed cases with a known gene"],
      [pct(known.filter(c1).length / known.length), "right gene first"],
      [pct(known.filter(c5).length / known.length), "right gene in the top 5"],
      [acc.length ? pct(acc.filter(c1).length / acc.length) : "–", `right first above your ${pct(thr)} level (${acc.length} cases)`],
      [outside, "cases with a gene outside the 22"],
      [all.length - reviewed, "analyses not reviewed yet"],
    ].map(([b, s]) => `<div class="kpi"><b>${b}</b><span>${s}</span></div>`).join("");

    const levels = [];
    for (let t = 0; t <= 0.951; t += 0.05) {
      const k = known.filter(r => r.probs[r.top5[0]] >= t);
      levels.push({ t, share: k.length / known.length, top1: k.length ? k.filter(c1).length / k.length : null, top5: k.length ? k.filter(c5).length / k.length : null, n: k.length });
    }
    $("#pChart").innerHTML = lineChart(levels);
    const std = [0, 0.3, 0.5, 0.7, 0.9].map(t => levels.find(l => Math.abs(l.t - t) < 1e-6));
    const pv = md ? M.variants.find(v => v.name === md) : null;
    const ref = expected(M.meta, pv ? pv.id : undefined), val = ref.coverage;
    $("#pTable").innerHTML = `<table><thead><tr><th>Level</th><th class="r">Answered</th><th class="r">Right first</th><th class="r">In top 5</th><th class="r">${ref.kind === "test" ? "Test" : "Validation"} (${esc(pv ? pv.name : M.variant.name)}), right first</th></tr></thead><tbody>` +
      std.map(l => {
        const v = val.find(x => Math.abs(x.threshold - l.t) < 1e-6);
        return `<tr><td>${l.t === 0 ? "Accept all" : pct(l.t)}</td><td class="r">${l.n} (${pct(l.share)})</td><td class="r">${pct(l.top1)}</td><td class="r">${pct(l.top5)}</td><td class="r">${v && v.top1 != null ? pct(v.top1) : "–"}</td></tr>`;
      }).join("") + `</tbody></table>`;
    $("#pValNote").textContent = known.length < 30 ? `Only ${known.length} reviewed cases: these percentages will move a lot as you review more.` : "";

    const by = new Map();
    for (const r of known) {
      const g = r.review.trueGene;
      if (!by.has(g)) by.set(g, { n: 0, r1: 0, r5: 0, wrong: new Map() });
      const o = by.get(g); o.n++;
      if (c1(r)) o.r1++; else o.wrong.set(r.top5[0], (o.wrong.get(r.top5[0]) || 0) + 1);
      if (c5(r)) o.r5++;
    }
    $("#pGenes").innerHTML = `<table><thead><tr><th>True gene</th><th class="r">Cases</th><th class="r">Right first</th><th class="r">In top 5</th><th>Most often suggested instead</th></tr></thead><tbody>` +
      [...by.entries()].sort((a, b) => b[1].n - a[1].n).map(([g, o]) => {
        const w = [...o.wrong.entries()].sort((a, b) => b[1] - a[1])[0];
        return `<tr><td><b>${esc(G[g])}</b></td><td class="r">${o.n}</td><td class="r">${pct(o.r1 / o.n)}</td><td class="r">${pct(o.r5 / o.n)}</td><td>${w ? `${esc(G[w[0]])} (${w[1]})` : "–"}</td></tr>`;
      }).join("") + `</tbody></table>`;
  }

  function lineChart(levels) {
    const W = 560, H = 260, L = 44, R = 14, T = 12, B = 34;
    const x = t => L + (t / 0.95) * (W - L - R), y = v => T + (1 - v) * (H - T - B);
    const path = key => levels.filter(l => l[key] != null).map((l, i) => `${i ? "L" : "M"}${x(l.t).toFixed(1)},${y(l[key]).toFixed(1)}`).join("");
    let g = "";
    for (const v of [0, 0.25, 0.5, 0.75, 1]) g += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/><text x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${v * 100}%</text>`;
    for (const t of [0, 0.3, 0.5, 0.7, 0.9]) g += `<text x="${x(t)}" y="${H - 12}" text-anchor="middle">${t === 0 ? "all" : t * 100 + "%"}</text>`;
    return `<div class="chart"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Accuracy and share answered by confidence level">
      <g class="grid">${g}</g>
      <path class="ls" d="${path("share")}"/><path class="l5" d="${path("top5")}"/><path class="l1" d="${path("top1")}"/>
      <text x="${(W + L) / 2}" y="${H - 1}" text-anchor="middle">confidence level</text></svg>
      <div class="key"><span><i style="background:var(--accent)"></i>Right gene first</span><span><i style="background:var(--ok)"></i>Right gene in top 5</span><span><i style="background:var(--muted)"></i>Share of cases answered</span></div></div>`;
  }

  /* ------------------------------------------------------------------ model page */
  async function renderModelPage() {
    const m = M.meta;
    if (!m) return;
    const avg = M.times.length ? M.times.reduce((a, b) => a + b, 0) / M.times.length : null;
    const nUsed = partsOf(m).filter((p, i) => (M.variant.weights[i] || 0) > 0);
    $("#mLead").textContent = `${M.variant.name}: ${nUsed.reduce((n, p) => n + p.n_folds, 0)} networks${nUsed.length > 1 ? ` from ${nUsed.length} models` : ""} combined, ${m.components ? "for" : "trained on"} ${m.camera === "all" ? "Optos and Heidelberg" : m.camera === "optos" ? "Optos" : "Heidelberg"} images.`;
    $("#mCamera").textContent = m.camera === "optos" ? "Optos" : m.camera === "heidelberg" ? "Heidelberg" : "Optos and Heidelberg";
    const inputOf = pp => `${pp.input_size} × ${pp.input_size} px, ${pp.keep_aspect ? "proportions kept (padded)" : "stretched to a square"}`;
    const camOf = c => `${esc(c.method)}, ${c.size.join(" × ")} grid`;
    const parts = partsOf(m), V = M.variant;
    const w = i => V.weights[i] || 0;
    $("#mVariants").hidden = M.variants.length < 2;
    $("#mVariants").innerHTML = M.variants.length < 2 ? "" : `<h2>Model in use</h2>
      <p class="lead small">All of these are loaded. Switching is instant; earlier results keep the model that made them.</p>
      <div class="variants">${M.variants.map(v => {
        const r = expected(m, v.id), a = r.coverage[0] || {};
        const used = parts.filter((p, i) => v.weights[i] > 0).reduce((n, p) => n + p.n_folds, 0);
        return `<button class="variant" data-variant="${esc(v.id)}" aria-pressed="${v === V}">
          <b>${esc(v.name)}</b><span>${used} networks${v.weights.filter(x => x > 0).length > 1 ? `, ${v.weights.map(x => pct(x)).join(" / ")}` : ""}</span>
          <span>${a.top1 != null ? `${r.kind === "test" ? "Test" : "Validation"}: ${pct(a.top1)} right first · ${pct(a.top5)} in top 5` : ""}</span></button>`;
      }).join("")}</div>`;
    const partRows = parts.length === 1
      ? `<dt>Networks</dt><dd>${m.n_folds} (one per training fold, averaged)</dd>
         <dt>Image input</dt><dd>${inputOf(parts[0].preprocess)}</dd><dt>Maps</dt><dd>${camOf(parts[0].cam)}</dd>`
      : `<dt>Combines</dt><dd>${parts.filter((c, i) => w(i) > 0).length} of ${parts.length} parts in use; probabilities and maps averaged with the weights below</dd>` +
        parts.map((c, i) => `<dt>Part ${i + 1}</dt><dd><b>${esc(c.name || c.file)}</b> · ${w(i) > 0 ? `weight ${pct(w(i))}` : "not used by this model"} · ${c.n_folds} networks · ${inputOf(c.preprocess)} · maps ${camOf(c.cam)}</dd>`).join("");
    $("#mFacts").innerHTML = `
      <dt>Model</dt><dd>${esc(V.name)}${M.variants.length > 1 ? ` <span class="sub">(from the ${esc(m.name)} folder)</span>` : ""}</dd><dt>Exported</dt><dd>${esc(m.created)}</dd>
      <dt>Genes</dt><dd>${m.classes.length}</dd>${partRows}
      <dt>Calibration</dt><dd>${(V.temperature ?? m.temperature) === 1 ? "none (T = 1): a temperature fitted on validation made the full ensemble underconfident on test" : `temperature ${V.temperature ?? m.temperature}`}${expected(m).ece != null ? `; calibration error on test ${pct(expected(m).ece, 1)}` : m.calibration ? `; validation calibration error ${pct(m.calibration.val_ece_after, 1)}` : ""}</dd>
      <dt>Runs on</dt><dd>${esc(M.backend)}</dd>
      <dt>Speed</dt><dd>${avg ? Math.round(avg) + " ms per image (model only)" : "–"}; loaded in ${(M.loadMs / 1000).toFixed(1)} s</dd>`;
    const st = M.check || {}, ogM = ogFor(M.variant.id);
    const usage = await FAFStore.usage();
    const stored = await FAFStore.loadModel().then(x => !!x).catch(() => false);
    const items = [
      [st.ok ? "ok" : "bad", st.ok ? "Model check passed" : "Model check failed",
        st.ok ? `On a built-in test image, this browser gives the same probabilities as the training code (largest difference ${(st.diff * 100).toFixed(2)} points).`
          : `Probabilities differ from the training code (${isNaN(st.diff) ? esc(st.error || "error") : (st.diff * 100).toFixed(2) + " points"}). Do not use the results; contact the research team.`],
      st.maps ? [st.maps.ok ? (M.mapFallback ? "warn" : "ok") : "bad", st.maps.ok ? "Evidence maps work" : "Evidence maps do not work",
        !st.maps.ok ? `On the test image the maps are ${esc(st.maps.why)}. Predictions are still valid; contact the research team.`
          : M.mapFallback ? "The graphics card gave empty maps in this browser, so the model runs on the processor here (same results, slower)."
          : "On the built-in test image, the maps contain valid values."] : null,
      [m.verify && m.verify.max_abs_prob_diff < 1e-3 ? "ok" : "warn", "Exported model verified", m.verify ? `ONNX and PyTorch agree on ${m.verify.images} test images (largest difference ${m.verify.max_abs_prob_diff.toExponential(1)}).` : "No verification report."],
      [M.backend.startsWith("WebGPU") ? "ok" : "warn", M.backend.startsWith("WebGPU") ? "Using the graphics card" : "Using the processor",
        M.backend.startsWith("WebGPU") ? "Fastest option." : "Works everywhere but is slower. Chrome or Edge on a recent computer usually enables the graphics card."],
      [ogM.enabled ? "ok" : "warn", ogM.enabled ? "Other-gene detection on" : "Other-gene detection not active yet",
        ogM.enabled ? `Threshold ${ogM.threshold}.` : "It needs to be validated on images of other genes first. The score is computed and stored, but not shown as a result."],
      [stored ? "ok" : "warn", stored ? "Model kept on this computer" : "Model not kept", stored ? "It opens automatically next time." : "You will need to choose the model folder again next time."],
    ];
    for (let i = items.length - 1; i >= 0; i--) if (!items[i]) items.splice(i, 1);
    if (usage && usage.usage != null) items.push(["ok", "Storage", `${(usage.usage / 1e6).toFixed(0)} MB used by this app in the browser.`]);
    $("#mChecks").innerHTML = items.map(([c, t, s]) => `<li><span class="ic ${c}">${c === "ok" ? "✓" : c === "warn" ? "!" : "✕"}</span><div><b>${t}</b><small>${s}</small></div></li>`).join("");
    const ref = expected(m), cov = ref.coverage;
    $("#mExpectLead").textContent = ref.kind === "test"
      ? "Results of this exact model on test images that were never used for training or for any choice. Use this table to choose a confidence level: it shows how many images each level answers and how often it is right."
      : "Results on validation images (not seen in training). The app averages more networks, so it usually does a little better.";
    const f = v => v == null ? "–" : pct(v);
    $("#mExpect").innerHTML = cov.length ? `<table><thead><tr><th>Confidence level</th><th class="r">Images answered</th><th class="r">Right gene first</th><th class="r">Right gene in top 5</th></tr></thead><tbody>` +
      cov.map(r => `<tr><td>${r.threshold === 0 ? "Accept all" : pct(r.threshold)}</td><td class="r">${r.accepted} (${pct(r.share)})</td><td class="r">${f(r.top1)}</td><td class="r">${f(r.top5)}</td></tr>`).join("") +
      `</tbody></table><p class="hint">${ref.images} ${ref.label}.</p>` : "<p class='hint'>Not available.</p>";
    $("#mOther").textContent = ogM.enabled
      ? "Flags images that look unlike all 22 genes as possibly another gene."
      : "Detection of genes outside the 22 is being developed and is not active in this version.";
  }
  $("#mVariants").addEventListener("click", e => { const b = e.target.closest("[data-variant]"); if (b) setVariant(b.dataset.variant); });
  $("#changeModel").addEventListener("click", () => showView("load"));
  $("#forgetModel").addEventListener("click", async () => {
    await FAFStore.forgetModel().catch(() => {});
    toast("Stored model removed. It stays loaded until you close the page.");
    renderModelPage();
  });

  /* ------------------------------------------------------------------ navigation */
  function showView(v) {
    if (v !== "load" && v !== "help" && v !== "about" && !M.parts.length) v = "load";
    $$("nav button").forEach(b => b.setAttribute("aria-selected", b.dataset.view === v));
    $$(".view").forEach(s => s.hidden = s.id !== "view-" + v);
    if (v === "history") renderHistory();
    if (v === "performance") renderPerformance();
    if (v === "model") renderModelPage();
    if (v === "analyse") { renderSession(); if (current && current.id) { drawStage(); renderResult(); } }
  }
  $$("nav button").forEach(b => b.addEventListener("click", () => showView(b.dataset.view)));
  $("#modelPill").addEventListener("click", () => showView(M.parts.length ? "model" : "load"));

  // file inputs and drag & drop
  $("#modelFolder").addEventListener("change", e => onModelFiles(e.target.files));
  for (const id of ["#pickImages", "#addImages"]) $(id).addEventListener("change", e => { addFiles(e.target.files); e.target.value = ""; });

  async function filesFromDrop(dt) {
    const out = [];
    const walk = async entry => {
      if (entry.isFile) out.push(await new Promise((res, rej) => entry.file(res, rej)));
      else if (entry.isDirectory) {
        const reader = entry.createReader();
        let batch;
        do { batch = await new Promise(res => reader.readEntries(res)); for (const e of batch) await walk(e); } while (batch.length);
      }
    };
    const entries = [...dt.items].map(i => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
    if (entries.length) for (const e of entries) await walk(e);
    else out.push(...dt.files);
    return out;
  }
  function dropTarget(el, onFiles, cls = "over") {
    el.addEventListener("dragover", e => { e.preventDefault(); el.classList.add(cls); });
    el.addEventListener("dragleave", e => { if (!el.contains(e.relatedTarget)) el.classList.remove(cls); });
    el.addEventListener("drop", async e => { e.preventDefault(); el.classList.remove(cls); onFiles(await filesFromDrop(e.dataTransfer)); });
  }
  dropTarget($("#modelDrop"), onModelFiles);
  dropTarget($(".stage-wrap"), addFiles);
  $("#dropzone").addEventListener("click", e => { if (!e.target.closest("label")) $("#pickImages").click(); });

  document.addEventListener("keydown", e => {
    if ($("#view-analyse").hidden || /INPUT|TEXTAREA|SELECT/.test(e.target.tagName) || !current || !current.id) return;
    const done = session.filter(x => x.rec);
    const i = done.findIndex(x => x.rec.id === current.id);
    if (e.key === "ArrowDown" || e.key === "ArrowRight") { if (i < done.length - 1) showRecord(done[i + 1].rec); e.preventDefault(); }
    if (e.key === "ArrowUp" || e.key === "ArrowLeft") { if (i > 0) showRecord(done[i - 1].rec); e.preventDefault(); }
    if (/^[1-5]$/.test(e.key)) { selGene = current.top5[+e.key - 1]; drawStage(); renderResult(); }
  });

  window.addEventListener("beforeunload", e => {
    if (session.some(x => x.status === "queued" || x.status === "running")) { e.preventDefault(); e.returnValue = ""; }
  });

  /* ------------------------------------------------------------------ start */
  (async function start() {
    setupOrt();
    if (!(await FAFStore.available())) toast("This browser blocks local storage: results will not be kept. Avoid private windows.", 7000);
    updateHistCount().catch(() => {});
    showView("load");
    setPill("busy", "Looking for the model…");
    const ok = (await tryStoredModel()) || (await tryServedModel());
    if (ok) showView("analyse");
    else { setPill("", "No model loaded"); $("#loadProgress").hidden = true; }
  })();
})();
