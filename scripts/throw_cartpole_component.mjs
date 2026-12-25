// Grabs, whirls and releases Jared through the real component's pointer events, then times his recovery.
// Usage: node scripts/throw_cartpole_component.mjs <node_modules dir> <CartPole.jsx> <policy.json>
import { createRequire } from "node:module";
import { resolve } from "node:path";

const THROWS = 60;
const SECONDS = 60;
const DT = 1 / 120;
const [modules, component, policyPath] = process.argv.slice(2);
const { build } = createRequire(resolve(modules, "x.js"))("esbuild");

async function main() {
  const mount = await loadComponent();
  const rows = Array.from({ length: THROWS }, (_, i) => throwOnce(mount, i));
  for (const [low, high] of [[0, 12], [12, 21], [21, 31]]) {
    const group = rows.filter((r) => r.spin >= low && r.spin < high);
    const times = group.map((r) => r.recovered).sort((a, b) => a - b);
    const ok = times.filter((t) => t < SECONDS - 1);
    console.log(`release ${low}-${high} rad/s: ${ok.length}/${group.length} recovered, median ${times[Math.floor(times.length / 2)]?.toFixed(1)}s, slowest ${times.at(-1)?.toFixed(1)}s`);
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
      // Matches the import of the deployed policy file.
      b.onResolve({ filter: /cartpole_policy\.json$/ }, () => ({ path: resolve(policyPath) }));
    },
  };
  const out = await build({ entryPoints: [component], bundle: true, write: false, format: "esm", jsx: "automatic", plugins: [stubs] });
  return (await import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString("base64")}`)).default;
}

function throwOnce(mount, index) {
  const element = () => ({ style: { setProperty() {} }, dataset: {}, getBoundingClientRect: () => ({ width: 1030, left: 0, top: 0, bottom: 60 }) });
  const [zone, cart, pendulum] = [element(), element(), element()];
  const listeners = {};
  let frame;
  let tick = 0;
  globalThis.refs = [zone, cart, pendulum].map((current) => ({ current }));
  globalThis.window = { matchMedia: () => ({ matches: true }), addEventListener: (name, f) => { listeners[name] = f; }, requestAnimationFrame: (f) => { frame = f; return 1; }, innerHeight: 800 };
  globalThis.document = { body: { style: {} }, activeElement: null };
  const realNow = performance.now;
  performance.now = () => 0;
  mount();
  performance.now = realNow;
  const angle = () => parseFloat(pendulum.style.transform.slice("rotate(".length));
  const advance = () => {
    const before = angle();
    tick += 1;
    frame((tick * DT + 1e-7) * 1000);
    return (angle() - before) / DT;
  };

  const grabX = parseFloat(cart.style.transform.slice("translate(".length)) + 15;
  const at = (clientX, clientY) => ({ button: 0, clientX, clientY, preventDefault() {} });
  listeners.pointerdown(at(grabX, 40));
  // Circular whirls of varied size, speed and direction, from a gentle wiggle to a violent spin.
  const radius = 15 + 12 * (index % 5);
  const speed = (6 + 2 * (index % 12)) * (index % 2 ? 1 : -1);
  let spin = 0;
  for (let i = 0; i < 180 + 7 * index; i += 1) {
    const phase = speed * i * DT;
    listeners.pointermove(at(grabX + radius * Math.sin(phase), 10 - radius * Math.cos(phase)));
    spin = advance();
  }
  listeners.pointerup();
  let lastDown = 0;
  for (let i = 1; i <= SECONDS / DT; i += 1) {
    advance();
    if (Math.cos(angle()) < 0.9) lastDown = i * DT;
  }
  return { spin: Math.abs(spin), recovered: lastDown };
}

main();
