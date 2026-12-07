// the tiny cnn, written out by hand so there are no libraries
// input: 784 numbers (28x28, 0 = background, 1 = ink)
function conv(x, C, H, W, w, b, K) {
  const out = new Float32Array(K * H * W);
  for (let k = 0; k < K; k++)
    for (let i = 0; i < H; i++)
      for (let j = 0; j < W; j++) {
        let s = b[k];
        for (let c = 0; c < C; c++)
          for (let di = 0; di < 3; di++) {
            const y = i + di - 1;
            if (y < 0 || y >= H) continue;
            for (let dj = 0; dj < 3; dj++) {
              const z = j + dj - 1;
              if (z < 0 || z >= W) continue;
              s += x[(c * H + y) * W + z] * w[((k * C + c) * 3 + di) * 3 + dj];
            }
          }
        out[(k * H + i) * W + j] = s > 0 ? s : 0; // relu
      }
  return out;
}

function pool(x, C, H, W) {
  const h = H / 2, w = W / 2, out = new Float32Array(C * h * w);
  for (let c = 0; c < C; c++)
    for (let i = 0; i < h; i++)
      for (let j = 0; j < w; j++) {
        const p = (c * H + 2 * i) * W + 2 * j;
        out[(c * h + i) * w + j] = Math.max(x[p], x[p + 1], x[p + W], x[p + W + 1]);
      }
  return out;
}

function forward(m, x) {
  let a = pool(conv(x, 1, 28, 28, m.c1w, m.c1b, 8), 8, 28, 28);
  a = pool(conv(a, 8, 14, 14, m.c2w, m.c2b, 16), 16, 14, 14);
  const logits = [];
  for (let k = 0; k < 10; k++) {
    let s = m.fcb[k];
    for (let i = 0; i < a.length; i++) s += a[i] * m.fcw[k * a.length + i];
    logits.push(s);
  }
  return logits;
}

function softmax(l) {
  const m = Math.max(...l), e = l.map(v => Math.exp(v - m)), t = e.reduce((a, b) => a + b);
  return e.map(v => v / t);
}

if (typeof module !== "undefined") module.exports = { forward, softmax };
