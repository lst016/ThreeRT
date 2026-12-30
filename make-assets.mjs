// Everything here is computed: a height field, and colour, normal and roughness maps of it. Then packed with gzip.
import { gzipSync } from "node:zlib"; import { writeFileSync } from "node:fs";
const out = process.argv[2], S = 2048;
const hash = (x, y, s) => { let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(s, 2147483647); h = Math.imul(h ^ h >>> 13, 1274126177); return ((h ^ h >>> 16) >>> 0) / 4294967296; };
const smooth = t => t * t * (3 - 2 * t);
const noise = (u, v, n, s) => { const x = u * n, y = v * n, i = Math.floor(x), j = Math.floor(y), a = smooth(x - i), b = smooth(y - j), w = k => ((k % n) + n) % n;
  return (hash(w(i), w(j), s) * (1 - a) + hash(w(i + 1), w(j), s) * a) * (1 - b) + (hash(w(i), w(j + 1), s) * (1 - a) + hash(w(i + 1), w(j + 1), s) * a) * b; };
const h = new Float32Array(S * S);
for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) { const u = x / S, v = y / S; let f = 0, a = 0.5; for (let o = 0; o < 7; o++) { f += a * (1 - Math.abs(2 * noise(u, v, 4 << o, o) - 1)); a *= 0.5; } h[y * S + x] = f; }
const color = new Uint8Array(S * S * 4), normal = new Uint8Array(S * S * 4), rough = new Uint8Array(S * S * 4);
for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
  const i = y * S + x, f = h[i], dx = (h[y * S + (x + 1) % S] - h[y * S + (x + S - 1) % S]) * 60, dy = (h[((y + 1) % S) * S + x] - h[((y + S - 1) % S) * S + x]) * 60, l = Math.hypot(dx, dy, 1);
  const moss = Math.min(1, Math.max(0, (0.62 - f) * 5)), grain = hash(x, y, 9) * 14;
  color.set([150 + 60 * f - 80 * moss + grain, 128 + 50 * f - 10 * moss + grain, 104 + 40 * f - 60 * moss + grain, 255], 4 * i);
  normal.set([127.5 - 127.5 * dx / l, 127.5 + 127.5 * dy / l, 127.5 + 127.5 / l, 255], 4 * i);
  rough.set([255, 90 + 150 * moss + grain, 0, 255], 4 * i);
}
const small = new Float32Array(512 * 512); for (let y = 0; y < 512; y++) for (let x = 0; x < 512; x++) small[y * 512 + x] = h[(y * 4) * S + x * 4];
for (const [name, a] of Object.entries({ color, normal, rough, height: small })) { const b = Buffer.from(a.buffer), z = gzipSync(b, { level: 9 }); writeFileSync(`${out}/${name}.bin.gz`, z); console.log(name, b.length, "->", z.length); }
