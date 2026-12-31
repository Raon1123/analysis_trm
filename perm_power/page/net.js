// The published network, straight from its weight file. Same formulas as SPEC.md, in float64.
function parseNet(text) {
  const N = { WQ: [], WK: [], WV: [], WO: [], Win: [], bin: [], Wout: [], bout: [], WU: [], count: 0 };
  const push = (a, i, x) => { (a[i] ||= []).push(x); };
  for (const line of text.trim().split('\n')) {
    const w = line.split(' '), v = w.slice(1).map(Number);
    if (w[0] === 'perm-power-net') continue;
    if (w.length === 2) { N[w[0]] = v[0]; continue; }
    N.count++; const x = v.at(-1) / N.den;
    if (w[0] === 'bin' || w[0] === 'bout') N[w[0]][v[0]] = x;
    else if (v.length === 4) push(N[w[0]][v[0]] ||= [], v[1], [v[2], x]);
    else push(N[w[0]], v[0], [v[1], x]);
  }
  return N;
}
const dot = (row, x, o = 0) => { let s = 0; if (row) for (const [c, w] of row) s += w * x[o + c]; return s; };
const bit = (j, b) => Math.floor(j / 2 ** b) % 2 ? 1 : -1;
const clamp1 = z => z < -1 ? -1 : z > 1 ? 1 : z;

// sigma: array of 0..n-1; k: BigInt. Returns the start state, one row of D numbers per item.
function embed(N, sigma, k) {
  const { B, K, D } = N, n = sigma.length, x = new Float64Array(n * D);
  for (let i = 0; i < n; i++) {
    for (let b = 0; b < B; b++) { x[i*D+b] = bit(i, b); x[i*D+B+b] = bit(sigma[i], b); x[i*D+2*B+b] = bit(i, b); }
    for (let j = 0; j < K; j++) x[i*D+3*B+j] = (k >> BigInt(j)) & 1n ? 1 : -1;
  }
  return x;
}
// One loop: attention over all n items with softmax, then the hidden layer. Always the same weights.
function loop(N, x, n) {
  const { D, E, H, M } = N, y = Float64Array.from(x);
  for (let h = 0; h < H; h++) {
    const Q = new Float64Array(n * E), Ky = new Float64Array(n * E), V = new Float64Array(n * E), out = new Float64Array(E), s = new Float64Array(n);
    for (let i = 0; i < n; i++) for (let e = 0; e < E; e++) {
      Q[i*E+e] = dot(N.WQ[h]?.[e], x, i*D); Ky[i*E+e] = dot(N.WK[h]?.[e], x, i*D); V[i*E+e] = dot(N.WV[h]?.[e], x, i*D);
    }
    for (let i = 0; i < n; i++) {
      let top = -Infinity, sum = 0; out.fill(0);
      for (let j = 0; j < n; j++) { let t = 0; for (let e = 0; e < E; e++) t += Q[i*E+e] * Ky[j*E+e]; s[j] = t; if (t > top) top = t; }
      for (let j = 0; j < n; j++) sum += s[j] = Math.exp(s[j] - top);
      for (let j = 0; j < n; j++) { const a = s[j] / sum; if (a > 1e-300) for (let e = 0; e < E; e++) out[e] += a * V[j*E+e]; }
      for (let c = 0; c < D; c++) y[i*D+c] += dot(N.WO[h]?.[c], out);
    }
  }
  const z = Float64Array.from(y), u = new Float64Array(M);
  for (let i = 0; i < n; i++) {
    for (let m = 0; m < M; m++) u[m] = clamp1((N.bin[m] || 0) + dot(N.Win[m], y, i*D));
    for (let c = 0; c < D; c++) z[i*D+c] += (N.bout[c] || 0) + dot(N.Wout[c], u);
  }
  return z;
}
// Answer of every item: the j < n with the largest logit, and its lead over the runner-up.
function readout(N, x, n) {
  const { B, D } = N, ans = [], lead = [];
  for (let i = 0; i < n; i++) {
    const r = Array.from({ length: B }, (_, b) => dot(N.WU[b], x, i*D)); let b1 = -Infinity, b2 = -Infinity, a = 0;
    for (let j = 0; j < n; j++) { let t = 0; for (let b = 0; b < B; b++) t += bit(j, b) * r[b]; if (t > b1) { b2 = b1; b1 = t; a = j; } else if (t > b2) b2 = t; }
    ans.push(a); lead.push(n > 1 ? b1 - b2 : Infinity);
  }
  return { ans, lead };
}
// Exact sigma^k by walking cycles, for comparison. No network involved.
function exactPower(sigma, k) {
  const n = sigma.length, out = Array(n), seen = Array(n).fill(false);
  for (let i = 0; i < n; i++) if (!seen[i]) { const c = []; for (let j = i; !seen[j]; j = sigma[j]) { seen[j] = true; c.push(j); } const s = Number(k % BigInt(c.length)); c.forEach((j, q) => out[j] = c[(q + s) % c.length]); }
  return out;
}
if (typeof module !== 'undefined') module.exports = { parseNet, embed, loop, readout, exactPower };
