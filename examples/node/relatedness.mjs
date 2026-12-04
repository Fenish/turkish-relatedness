// Minimal reader for the exported table (no dependencies, Node >= 18).
//   node relatedness.mjs TABLE_DIR çay fincan    -> 97 related
//   node relatedness.mjs TABLE_DIR çay           -> 10 most related words
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const EPS = 1e-4;
const logit = (s) => { const x = Math.min(Math.max(s, EPS), 1 - EPS); return Math.log(x / (1 - x)); };
export const normalize = (w) => w.trim().normalize('NFC').replace(/İ/g, 'i').replace(/I/g, 'ı').toLocaleLowerCase('tr').normalize('NFC');

export function loadTable(dir) {
  const meta = JSON.parse(fs.readFileSync(path.join(dir, 'meta.json'), 'utf8'));
  const { n, k } = meta;
  const words = fs.readFileSync(path.join(dir, 'words.txt'), 'utf8').split('\n').slice(0, n);
  const buf = (f) => { const b = fs.readFileSync(path.join(dir, f)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
  const ids = new Int32Array(buf('ids.i32'));
  const score = new Float32Array(buf('score.f32'));
  const index = new Map(words.map((w, i) => [w, i]));
  const kx = meta.knots.map(([s]) => logit(s)), ky = meta.knots.map(([, p]) => p);

  // score -> percent 0..99, piecewise linear in logit space
  const percent = (s) => {
    const x = logit(s);
    if (x <= kx[0]) return ky[0];
    for (let i = 1; i < kx.length; i++) {
      if (x <= kx[i]) return Math.min(99, Math.round(ky[i - 1] + (ky[i] - ky[i - 1]) * (x - kx[i - 1]) / (kx[i] - kx[i - 1])));
    }
    return ky[ky.length - 1];
  };

  // percent 0-99; 0 when neither word lists the other; null for unknown words
  const relatedness = (a, b) => {
    const i = index.get(normalize(a)), j = index.get(normalize(b));
    if (i === undefined || j === undefined) return null;
    if (i === j) return 99;
    let best = 0;
    for (const [x, y] of [[i, j], [j, i]]) {
      for (let c = 0; c < k; c++) if (ids[x * k + c] === y) { best = Math.max(best, score[x * k + c]); break; }
    }
    return best > 0 ? percent(best) : 0;
  };

  const neighbors = (w, count = 10) => {
    const i = index.get(normalize(w));
    if (i === undefined) return [];
    const out = [];
    for (let c = 0; c < Math.min(count, k); c++) out.push([words[ids[i * k + c]], percent(score[i * k + c])]);
    return out;
  };

  return { meta, words, relatedness, neighbors, threshold: meta.threshold_pct ?? 40 };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [dir, a, b] = process.argv.slice(2);
  if (!dir || !a) { console.error('usage: node relatedness.mjs TABLE_DIR word [word2]'); process.exit(2); }
  const t = loadTable(dir);
  if (b) {
    const p = t.relatedness(a, b);
    if (p === null) { console.error('not in vocabulary'); process.exit(1); }
    console.log(p, p >= t.threshold ? 'related' : 'unrelated');
  } else {
    for (const [w, p] of t.neighbors(a)) console.log(String(p).padStart(3), w);
  }
}
