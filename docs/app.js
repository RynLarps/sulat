const pad = document.getElementById("pad"), ctx = pad.getContext("2d");
const small = document.getElementById("small"), sctx = small.getContext("2d");
const bars = document.getElementById("bars");
let model = null, drawing = false, last = null;

for (let d = 0; d < 10; d++) bars.innerHTML += `<div class="bar"><span>${d}</span><div style="width:0"></div><em></em></div>`;

function clear() {
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, 280, 280);
  sctx.clearRect(0, 0, 28, 28);
  document.getElementById("guess").textContent = "?";
  document.getElementById("sure").textContent = "Waiting for a drawing";
  [...bars.children].forEach(b => { b.className = "bar"; b.children[1].style.width = 0; b.children[2].textContent = ""; });
}
clear();

function pos(e) { const r = pad.getBoundingClientRect(); return [(e.clientX - r.left) * 280 / r.width, (e.clientY - r.top) * 280 / r.height]; }
pad.addEventListener("pointerdown", e => { drawing = true; last = pos(e); pad.setPointerCapture(e.pointerId); stroke(e); });
pad.addEventListener("pointermove", e => { if (drawing) stroke(e); });
pad.addEventListener("pointerup", () => { drawing = false; });
document.getElementById("clear").onclick = clear;

function stroke(e) {
  const p = pos(e);
  ctx.strokeStyle = "#000"; ctx.lineWidth = 18; ctx.lineCap = ctx.lineJoin = "round";
  ctx.beginPath(); ctx.moveTo(...last); ctx.lineTo(...p); ctx.stroke();
  last = p;
  guess();
}

// turn the drawing into a 28x28 image the same way mnist digits were made:
// crop to the ink, shrink so the longest side is 20px, then center by "weight"
function toInput() {
  const img = ctx.getImageData(0, 0, 280, 280).data;
  let x0 = 280, y0 = 280, x1 = -1, y1 = -1;
  for (let y = 0; y < 280; y++)
    for (let x = 0; x < 280; x++)
      if (img[(y * 280 + x) * 4] < 200) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  if (x1 < 0) return null;
  const w = x1 - x0 + 1, h = y1 - y0 + 1, s = 20 / Math.max(w, h);
  const tmp = document.createElement("canvas"); tmp.width = tmp.height = 28;
  const t = tmp.getContext("2d");
  t.fillStyle = "#fff"; t.fillRect(0, 0, 28, 28);
  t.drawImage(pad, x0, y0, w, h, 14 - w * s / 2, 14 - h * s / 2, w * s, h * s);
  const d = t.getImageData(0, 0, 28, 28).data, a = new Float32Array(784);
  let m = 0, cx = 0, cy = 0;
  for (let i = 0; i < 784; i++) { a[i] = 1 - d[i * 4] / 255; m += a[i]; cx += a[i] * (i % 28); cy += a[i] * Math.floor(i / 28); }
  const dx = Math.round(13.5 - cx / m), dy = Math.round(13.5 - cy / m), out = new Float32Array(784);
  for (let y = 0; y < 28; y++)
    for (let x = 0; x < 28; x++) {
      const sx = x - dx, sy = y - dy;
      if (sx >= 0 && sx < 28 && sy >= 0 && sy < 28) out[y * 28 + x] = a[sy * 28 + sx];
    }
  return out;
}

function guess() {
  if (!model) return;
  const x = toInput();
  if (!x) return clear();
  const im = sctx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) { const v = 255 - x[i] * 255; im.data.set([v, v, v, 255], i * 4); }
  sctx.putImageData(im, 0, 0);
  const p = softmax(forward(model, x)), best = p.indexOf(Math.max(...p));
  document.getElementById("guess").textContent = best;
  document.getElementById("sure").textContent = `${Math.round(p[best] * 100)}% sure`;
  p.forEach((v, d) => {
    const b = bars.children[d];
    b.className = d === best ? "bar top" : "bar";
    b.children[1].style.width = Math.max(1, v * 160) + "px";
    b.children[2].textContent = Math.round(v * 100) + "%";
  });
}

fetch("weights.json").then(r => r.json()).then(m => {
  model = m;
  document.getElementById("acc").textContent = (m.acc * 100).toFixed(1) + "%";
});
