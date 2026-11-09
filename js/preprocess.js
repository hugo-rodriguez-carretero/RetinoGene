/*
 * Image preprocessing, identical to training (PIL + torchvision):
 *   optional PadToSquare (shrink so the longest side <= max_side, then pad with black),
 *   Resize((S, S)) with PIL's bilinear filter, ToTensor, Normalize.
 * The resize re-implements Pillow's Resample.c (8-bit fixed-point, horizontal then vertical pass),
 * so the model receives the same numbers in the browser as in Python.
 */
(function () {
  "use strict";
  const PRECISION_BITS = 32 - 8 - 2;
  const ONE = 2 ** PRECISION_BITS;
  const HALF = 2 ** (PRECISION_BITS - 1);

  function bilinear(x) {
    if (x < 0) x = -x;
    return x < 1 ? 1 - x : 0;
  }

  // Pillow precompute_coeffs + normalize_coeffs_8bpc
  function coeffs(inSize, outSize) {
    const scale = inSize / outSize;
    const filterscale = Math.max(scale, 1);
    const support = 1.0 * filterscale;
    const ksize = Math.ceil(support) * 2 + 1;
    const bounds = new Int32Array(outSize * 2);
    const kk = new Float64Array(outSize * ksize);
    const ss = 1 / filterscale;
    for (let xx = 0; xx < outSize; xx++) {
      const center = (xx + 0.5) * scale;
      let xmin = Math.trunc(center - support + 0.5);
      if (xmin < 0) xmin = 0;
      let xmax = Math.trunc(center + support + 0.5);
      if (xmax > inSize) xmax = inSize;
      xmax -= xmin;
      let ww = 0;
      const k = xx * ksize;
      for (let x = 0; x < xmax; x++) {
        const w = bilinear((x + xmin - center + 0.5) * ss);
        kk[k + x] = w;
        ww += w;
      }
      for (let x = 0; x < xmax; x++) if (ww !== 0) kk[k + x] /= ww;
      bounds[xx * 2] = xmin;
      bounds[xx * 2 + 1] = xmax;
    }
    const ki = new Float64Array(kk.length);   // integers, kept in doubles (exact up to 2^53)
    for (let i = 0; i < kk.length; i++) {
      ki[i] = kk[i] < 0 ? Math.trunc(-0.5 + kk[i] * ONE) : Math.trunc(0.5 + kk[i] * ONE);
    }
    return { bounds, k: ki, ksize };
  }

  function clip8(v) {
    const r = Math.floor(v / ONE);
    return r < 0 ? 0 : r > 255 ? 255 : r;
  }

  // src: Uint8 RGB interleaved (w*h*3)
  function resizeH(src, w, h, outW) {
    const { bounds, k, ksize } = coeffs(w, outW);
    const out = new Uint8Array(outW * h * 3);
    for (let y = 0; y < h; y++) {
      const row = y * w * 3, orow = y * outW * 3;
      for (let xx = 0; xx < outW; xx++) {
        const xmin = bounds[xx * 2], xmax = bounds[xx * 2 + 1], kb = xx * ksize;
        let r = HALF, g = HALF, b = HALF;
        for (let x = 0; x < xmax; x++) {
          const c = k[kb + x], p = row + (x + xmin) * 3;
          r += src[p] * c; g += src[p + 1] * c; b += src[p + 2] * c;
        }
        const o = orow + xx * 3;
        out[o] = clip8(r); out[o + 1] = clip8(g); out[o + 2] = clip8(b);
      }
    }
    return out;
  }

  function resizeV(src, w, h, outH) {
    const { bounds, k, ksize } = coeffs(h, outH);
    const out = new Uint8Array(w * outH * 3);
    for (let yy = 0; yy < outH; yy++) {
      const ymin = bounds[yy * 2], ymax = bounds[yy * 2 + 1], kb = yy * ksize;
      for (let x = 0; x < w; x++) {
        let r = HALF, g = HALF, b = HALF;
        for (let y = 0; y < ymax; y++) {
          const c = k[kb + y], p = ((y + ymin) * w + x) * 3;
          r += src[p] * c; g += src[p + 1] * c; b += src[p + 2] * c;
        }
        const o = (yy * w + x) * 3;
        out[o] = clip8(r); out[o + 1] = clip8(g); out[o + 2] = clip8(b);
      }
    }
    return out;
  }

  // PIL Image.resize((outW, outH), BILINEAR)
  function resize(src, w, h, outW, outH) {
    let img = src, cw = w;
    if (outW !== w) { img = resizeH(img, w, h, outW); cw = outW; }
    if (outH !== h) img = resizeV(img, cw, h, outH);
    return img;
  }

  // Python's round(): halves go to the even neighbour
  function roundHalfEven(x) {
    const f = Math.floor(x), d = x - f;
    if (d > 0.5) return f + 1;
    if (d < 0.5) return f;
    return f % 2 === 0 ? f : f + 1;
  }

  // PadToSquare(max_side) from src/transforms.py
  function padToSquare(src, w, h, maxSide) {
    if (maxSide && Math.max(w, h) > maxSide) {
      const scale = maxSide / Math.max(w, h);
      const nw = roundHalfEven(w * scale), nh = roundHalfEven(h * scale);
      src = resize(src, w, h, nw, nh);
      w = nw; h = nh;
    }
    if (w === h) return { img: src, side: w, left: 0, top: 0, w, h };
    const side = Math.max(w, h);
    const left = Math.floor((side - w) / 2), top = Math.floor((side - h) / 2);
    const out = new Uint8Array(side * side * 3);
    for (let y = 0; y < h; y++) {
      out.set(src.subarray(y * w * 3, (y + 1) * w * 3), ((y + top) * side + left) * 3);
    }
    return { img: out, side, left, top, w, h };
  }

  function rgbaToRgb(rgba, n) {
    const out = new Uint8Array(n * 3);
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      out[i * 3] = rgba[j]; out[i * 3 + 1] = rgba[j + 1]; out[i * 3 + 2] = rgba[j + 2];
    }
    return out;
  }

  /*
   * rgba: ImageData.data of the original image (w x h).
   * Returns the model input (Float32 CHW) and where the image sits inside the model's square frame
   * (fractions 0..1), so maps can be drawn back onto the original image.
   */
  function preprocess(rgba, w, h, cfg) {
    const S = cfg.input_size;
    let rgb = rgbaToRgb(rgba, w * h);
    let frame = { x: 0, y: 0, w: 1, h: 1 };
    let sq = rgb, side = 0;
    if (cfg.keep_aspect) {
      const p = padToSquare(rgb, w, h, cfg.max_side);
      sq = p.img; side = p.side;
      frame = { x: p.left / side, y: p.top / side, w: p.w / side, h: p.h / side };
      sq = resize(sq, side, side, S, S);
    } else {
      sq = resize(rgb, w, h, S, S);
    }
    const n = S * S, x = new Float32Array(3 * n);
    const m = cfg.mean, s = cfg.std;
    for (let i = 0; i < n; i++) {
      x[i] = (sq[i * 3] / 255 - m[0]) / s[0];
      x[n + i] = (sq[i * 3 + 1] / 255 - m[1]) / s[1];
      x[2 * n + i] = (sq[i * 3 + 2] / 255 - m[2]) / s[2];
    }
    return { tensor: x, frame };
  }

  window.FAFPre = { preprocess, resize, roundHalfEven };
})();
