// Leaves Jared alone in the real component and reports how much he balances, which tricks he does, and any failures.
// Usage: node scripts/watch_cartpole_component.mjs <node_modules dir> [balance policy.json] [tricks policy.json]
import { createRequire } from "node:module";
import { resolve } from "node:path";

const VISITS = 12;
const SECONDS = 180;
const DT = 1 / 120;
const [modules, balance = "src/assets/cartpole_policy.json", tricks = "src/assets/cartpole_tricks_policy.json"] = process.argv.slice(2);
const { build } = createRequire(resolve(modules, "x.js"))("esbuild");

async function main() {
  const mount = await loadComponent();
  const visits = Array.from({ length: VISITS }, () => watch(mount));
  const all = visits.flatMap((v) => v.moves);
  const kinds = {};
  for (const move of all) {
    (kinds[move.kind] ??= []).push(move.seconds);
  }
  const mean = (key) => visits.reduce((sum, v) => sum + v[key], 0) / VISITS;
  console.log(`${VISITS} visits of ${SECONDS}s: upright ${(100 * mean("upright")).toFixed(1)}% of the time, steady at center ${(100 * mean("still")).toFixed(1)}%`);
  console.log(`wall hits ${visits.reduce((sum, v) => sum + v.wallHits, 0)}, longest time not upright after first balance ${Math.max(...visits.map((v) => v.longestDown)).toFixed(1)}s`);
  for (const [kind, seconds] of Object.entries(kinds).sort()) {
    console.log(`  ${kind}: ${seconds.length} times, up to ${Math.max(...seconds).toFixed(1)}s`);
  }
}

async function loadComponent() {
  const stubs = {
    name: "stubs",
    setup(b) {
      // Matches the bare "react" and "react/jsx-runtime" imports.
      b.onResolve({ filter: /^react(\/jsx-runtime)?$/ }, () => ({ path: "react", namespace: "stub" }));
      b.onLoad({ filter: /.*/, namespace: "stub" }, () => ({
        contents: "export const useRef=()=>globalThis.refs.shift();export const useEffect=(f)=>{f()};export const jsx=()=>null,jsxs=jsx,Fragment=0;",
      }));
      // Matches the imports of the two policy files.
      b.onResolve({ filter: /cartpole_policy\.json$/ }, () => ({ path: resolve(balance) }));
      b.onResolve({ filter: /cartpole_tricks_policy\.json$/ }, () => ({ path: resolve(tricks) }));
    },
  };
  const out = await build({ entryPoints: ["src/CartPole.jsx"], bundle: true, write: false, format: "esm", jsx: "automatic", plugins: [stubs] });
  return (await import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString("base64")}`)).default;
}

function watch(mount) {
  const element = () => ({ style: { setProperty() {} }, dataset: {}, getBoundingClientRect: () => ({ width: 1030, left: 0, top: 0, bottom: 60 }) });
  const [zone, cart, pendulum] = [element(), element(), element()];
  let frame;
  globalThis.refs = [zone, cart, pendulum].map((current) => ({ current }));
  globalThis.window = {
    addEventListener() {}, matchMedia: () => ({ matches: false }), innerHeight: 800,
    requestAnimationFrame: (f) => { frame = f; return 1; },
  };
  globalThis.document = { body: { style: {} }, activeElement: null };
  const realNow = performance.now;
  performance.now = () => 0;
  mount();
  performance.now = realNow;

  const angle = () => parseFloat(pendulum.style.transform.slice("rotate(".length));
  const meters = () => parseFloat(cart.style.transform.slice("translate(".length)) * 0.0048 - 2.4;
  let [upright, still, down, longestDown, steadyFor] = [0, 0, 0, 0, 0];
  let rest = null;
  let moving = null;
  const moves = [];
  for (let i = 1; i <= SECONDS / DT; i += 1) {
    const before = angle();
    frame((i * DT + 1e-7) * 1000);
    const spin = (angle() - before) / DT;
    const isUp = Math.cos(angle()) > 0.9;
    const isStill = isUp && Math.abs(spin) < 0.5 && Math.abs(meters()) < 0.4;
    upright += isUp;
    still += isStill;
    down = isUp ? 0 : down + DT;
    if (rest !== null) longestDown = Math.max(longestDown, down);
    steadyFor = isStill ? steadyFor + DT : 0;
    if (moving) {
      moving.reach = Math.max(moving.reach, Math.abs(meters()));
      moving.turns = Math.max(moving.turns, Math.abs(angle() - rest) / (2 * Math.PI));
    }
    if (rest !== null && !isStill && !moving) moving = { start: i, reach: 0, turns: 0 };
    if (steadyFor > 1) {
      if (moving) {
        const turns = Math.round(moving.turns);
        const back = Math.round(Math.abs(angle() - rest) / (2 * Math.PI));
        const kind = turns ? `${turns} turn${turns > 1 ? "s" : ""}${back === 0 ? " and back" : ""}` : moving.reach > 1 ? "dash" : "wobble";
        moves.push({ kind, seconds: (i - moving.start) * DT - 1 });
        moving = null;
      }
      rest = angle();
    }
  }
  return { upright: (upright * DT) / SECONDS, still: (still * DT) / SECONDS, longestDown, moves, wallHits: Number(cart.dataset.wallHits) };
}

main();
