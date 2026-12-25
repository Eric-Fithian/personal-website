// Scores a policy JSON by running the real src/CartPole.jsx headlessly from page-load angles, with the training reward.
// Usage: node scripts/score_cartpole_component.mjs <node_modules dir> <policy.json>...
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";

const EPISODES = 128;
const STEPS = 1800;
const config = JSON.parse(readFileSync("config/cartpole_config.json", "utf8"));
const [modules, ...policies] = process.argv.slice(2);
const { build } = createRequire(resolve(modules, "x.js"))("esbuild");

async function main() {
  for (const path of policies) {
    const mount = await loadComponent(path);
    const policy = JSON.parse(readFileSync(path, "utf8"));
    const returns = Array.from({ length: EPISODES }, (_, i) => runEpisode(mount, policy, -Math.PI + (2 * Math.PI * (i + 0.5)) / EPISODES));
    const mean = returns.reduce((a, b) => a + b, 0) / EPISODES;
    console.log(`${path}: mean ${mean.toFixed(1)}, min ${Math.min(...returns).toFixed(1)}, max ${Math.max(...returns).toFixed(1)}`);
  }
}

async function loadComponent(policyPath) {
  const stubs = {
    name: "stubs",
    setup(b) {
      // Matches the bare "react" and "react/jsx-runtime" imports.
      b.onResolve({ filter: /^react(\/jsx-runtime)?$/ }, () => ({ path: "react", namespace: "stub" }));
      b.onLoad({ filter: /.*/, namespace: "stub" }, () => ({
        contents: "export const useRef=()=>globalThis.refs.shift();export const useEffect=(f)=>{f()};export const jsx=()=>null,jsxs=jsx,Fragment=0;",
      }));
      // Matches the import of the deployed policy file.
      b.onResolve({ filter: /cartpole_policy\.json$/ }, () => ({ path: resolve(policyPath) }));
    },
  };
  const out = await build({ entryPoints: ["src/CartPole.jsx"], bundle: true, write: false, format: "esm", jsx: "automatic", plugins: [stubs] });
  return (await import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString("base64")}`)).default;
}

function runEpisode(mount, policy, angle) {
  const width = 1030;
  const element = () => ({ style: { setProperty() {} }, dataset: {}, getBoundingClientRect: () => ({ width, left: 0, top: 0, bottom: 60 }) });
  const [zone, cart, pendulum] = [element(), element(), element()];
  let frame;
  globalThis.refs = [zone, cart, pendulum].map((current) => ({ current }));
  globalThis.window = { matchMedia: () => ({ matches: true }), addEventListener() {}, requestAnimationFrame: (f) => { frame = f; return 1; }, innerHeight: 800 };
  globalThis.document = { body: { style: {} }, activeElement: null };
  const realRandom = Math.random;
  const realNow = performance.now;
  Math.random = () => (angle + Math.PI) / (2 * Math.PI);
  performance.now = () => 0;
  mount();
  Math.random = realRandom;
  performance.now = realNow;

  const half = config.trackHalfLength;
  const dt = 1 / config.stepsPerSecond;
  // Matches the numbers in "translate(<x>px, <y>px)" and "rotate(<theta>rad)".
  const read = () => [parseFloat(cart.style.transform.match(/\((-?[\d.e+-]+)px/)[1]) * ((2 * half) / (width - 30)) - half, parseFloat(pendulum.style.transform.match(/\((-?[\d.e+-]+)rad/)[1])];
  let [x, theta] = read();
  let [xDot, thetaDot, total] = [0, 0, 0];
  for (let i = 1; i <= STEPS; i += 1) {
    const action = act(policy, [(x + half) / (2 * half), (half - x) / (2 * half), xDot / config.maxSpeed, Math.sin(theta), Math.cos(theta), thetaDot / config.thetaDotRef, 0]);
    frame((i * dt + 1e-7) * 1000);
    const [nextX, nextTheta] = read();
    xDot = (nextX - x) / dt;
    thetaDot = (nextTheta - theta) / dt;
    [x, theta] = [nextX, nextTheta];
    total += (((Math.cos(theta) + 1) / 2) * Math.max(0, 1 - Math.abs(x / half))) / (1 + (thetaDot / 5) ** 2) / (1 + action ** 2);
  }
  return total;
}

function act(policy, observation) {
  const layer = (w, b, v) => w.map((row, i) => row.reduce((sum, value, j) => sum + value * v[j], b[i]));
  const h1 = layer(policy.w1, policy.b1, observation).map(Math.tanh);
  const h2 = layer(policy.w2, policy.b2, h1).map(Math.tanh);
  return Math.tanh(layer(policy.w3, policy.b3, h2)[0]);
}

main();
