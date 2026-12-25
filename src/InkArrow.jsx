import "@fontsource/caveat/latin-600.css";
import { useEffect, useRef } from "react";

const CYCLE_MS = 20000;
const FIRST_DELAY_MS = 2500;

// Each segment is a cubic Bezier: start, two controls, end.
const SHAFT = [
  [[100, 88], [122, 112], [122, 134], [102, 157]],
  [[102, 157], [82, 180], [80, 202], [100, 224]],
  [[100, 224], [118, 244], [115, 264], [102, 286]],
];
const HEAD = ["M87 269 Q96 276 102 286", "M117 270 Q107 277 102 286"];
const LINES = [
  { text: "psst... go say", x: 30, y: 30 },
  { text: "hi to Jared!", x: 46, y: 64 },
];

// Start and end of each stroke, in seconds from the start of a cycle.
const SHAFT_TIME = [0, 1.7];
const HEAD_TIMES = [[1.8, 2], [2.05, 2.25]];
const LINE_TIMES = [[2.6, 3.5], [3.65, 4.5]];
const FADE_TIME = [8, 8.8];

const SHAFT_PATH = `M${SHAFT[0][0]} ${SHAFT.map(([, a, b, end]) => `C${a} ${b} ${end}`).join(" ")}`;
const SHAFT_INK = inkOutline(SHAFT);

// A filled outline whose width swells and thins like pen pressure.
function inkOutline(segments) {
  const points = segments.flatMap(([p0, p1, p2, p3]) =>
    Array.from({ length: 30 }, (_, i) => {
      const t = i / 30;
      const u = 1 - t;
      return [0, 1].map((k) => u ** 3 * p0[k] + 3 * u * u * t * p1[k] + 3 * u * t * t * p2[k] + t ** 3 * p3[k]);
    }),
  );
  points.push(segments.at(-1)[3]);
  const sides = points.map(([x, y], i) => {
    const [ax, ay] = points[Math.max(0, i - 1)];
    const [bx, by] = points[Math.min(points.length - 1, i + 1)];
    const length = Math.hypot(bx - ax, by - ay);
    const s = i / (points.length - 1);
    const half = 0.6 + 1.3 * Math.sqrt(Math.sin(Math.PI * Math.min(1, s * 0.92 + 0.02))) + 0.25 * Math.sin(s * 23);
    const nx = (-(by - ay) / length) * half;
    const ny = ((bx - ax) / length) * half;
    return [[x + nx, y + ny], [x - nx, y - ny]];
  });
  const outline = [...sides.map(([left]) => left), ...sides.map(([, right]) => right).reverse()];
  return `M${outline.map((p) => p.map((v) => v.toFixed(2))).join("L")}Z`;
}

const progress = (time, [start, end]) => Math.min(1, Math.max(0, (time - start) / (end - start)));
const ease = (t) => (1 - Math.cos(Math.PI * t)) / 2;

function InkArrow() {
  const rootRef = useRef(null);

  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return undefined;

    const root = rootRef.current;
    const shaft = root.querySelector(".ink-shaft-mask");
    const heads = [...root.querySelectorAll(".ink-head")];
    const lines = [...root.querySelectorAll(".ink-text")];
    const clips = [...root.querySelectorAll(".ink-clip")];
    let frame = 0;
    let timer = 0;

    const draw = (time) => {
      const strokes = [[shaft, SHAFT_TIME], ...heads.map((head, i) => [head, HEAD_TIMES[i]])];
      strokes.forEach(([path, times]) => {
        const t = ease(progress(time, times));
        path.style.strokeDashoffset = 1 - t;
        path.style.visibility = t > 0 ? "visible" : "hidden";
      });
      lines.forEach((line, i) => {
        clips[i].setAttribute("width", (line.getComputedTextLength() + 6) * progress(time, LINE_TIMES[i]));
      });
      root.style.opacity = 1 - progress(time, FADE_TIME);
    };

    const run = () => {
      timer = window.setTimeout(run, CYCLE_MS);
      const started = performance.now();
      const tick = (now) => {
        const time = Math.max(0, now - started) / 1000;
        draw(time);
        if (time < FADE_TIME[1]) frame = requestAnimationFrame(tick);
      };
      frame = requestAnimationFrame(tick);
    };

    document.fonts.load('600 30px "Caveat"').then(() => {
      timer = window.setTimeout(run, FIRST_DELAY_MS);
    });

    return () => {
      window.clearTimeout(timer);
      cancelAnimationFrame(frame);
    };
  }, []);

  return (
    <svg ref={rootRef} className="ink-arrow" viewBox="0 0 200 292" aria-hidden="true">
      <defs>
        <mask id="ink-shaft" maskUnits="userSpaceOnUse" x="0" y="0" width="200" height="292">
          <path className="ink-shaft-mask ink-stroke" d={SHAFT_PATH} pathLength="1" stroke="#fff" strokeWidth="9" />
        </mask>
        {LINES.map(({ text, x, y }, i) => (
          <clipPath key={text} id={`ink-line-${i}`}>
            <rect className="ink-clip" x={x - 3} y={y - 30} width="0" height="42" />
          </clipPath>
        ))}
      </defs>
      <path className="ink-fill" d={SHAFT_INK} mask="url(#ink-shaft)" />
      {HEAD.map((d) => <path key={d} className="ink-head ink-stroke" d={d} pathLength="1" strokeWidth="3" />)}
      {LINES.map(({ text, x, y }, i) => (
        <text key={text} className="ink-text" x={x} y={y} clipPath={`url(#ink-line-${i})`}>{text}</text>
      ))}
    </svg>
  );
}

export default InkArrow;
