// node test_net.js nets/small.txt : random permutations of random sizes, all loops, against exact powers
const { parseNet, embed, loop, readout, exactPower } = require('./net.js'), N = parseNet(require('fs').readFileSync(process.argv[2], 'utf8'));
const reps = +(process.argv[3] || 60), cap = +(process.argv[4] || 1e9); let bad = 0, items = 0, lead = Infinity; const t0 = Date.now();
for (let r = 0; r < reps; r++) {
  const n = 1 + Math.floor(Math.random() * Math.min(cap, 2 ** N.B)), s = [...Array(n).keys()]; for (let i = n - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [s[i], s[j]] = [s[j], s[i]]; }
  let k = 0n; for (let b = 0; b < N.K; b++) k = 2n * k + BigInt(Math.random() < .5); let x = embed(N, s, k); for (let t = 0; t < N.T; t++) x = loop(N, x, n);
  const o = readout(N, x, n), e = exactPower(s, k); items += n; o.ans.forEach((a, i) => { bad += a !== e[i]; lead = Math.min(lead, o.lead[i]); });
}
console.log(`${reps} runs, ${items} items, wrong ${bad}, smallest lead ${lead.toFixed(3)}, ${Date.now() - t0} ms`); process.exit(bad ? 1 : 0);
