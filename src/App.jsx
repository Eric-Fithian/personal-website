import { useEffect, useRef } from "react";
import "./App.css";
import headshotImage from "./assets/headshot.jpg";
import uchicagoLogo from "./assets/logos/uchicago.svg";
import cuBoulderLogo from "./assets/logos/cu-boulder.svg";
import openaiLogo from "./assets/logos/openai.svg";
import cartPolePolicy from "./assets/cartpole_policy.json";
import cartPoleConfig from "../config/cartpole_config.json";

function App() {
  const cartZoneRef = useRef(null);
  const cartRef = useRef(null);
  const pendulumRef = useRef(null);

  useEffect(() => {
    const cartZone = cartZoneRef.current;
    const cart = cartRef.current;
    const pendulum = pendulumRef.current;
    if (!cartZone || !cart) {
      return undefined;
    }

    const cartWidth = 30;
    const jumpVelocityPx = 320;
    const gravityPx = 1200;
    let x = 0;
    let xDot = 0;
    let y = 0;
    let yDot = 0;
    let theta = Math.random() * 2 * Math.PI - Math.PI;
    let thetaDot = 0;
    let lastTimestamp = performance.now();
    let animationFrameId = 0;
    let accumulator = 0;
    let windForce = 0;
    let windAgeSeconds = Number.POSITIVE_INFINITY;
    let wallHitCount = 0;
    const keysPressed = new Set();

    const gravity = cartPoleConfig.gravity;
    const massCart = cartPoleConfig.massCart;
    const massPole = cartPoleConfig.massPole;
    const totalMass = massCart + massPole;
    const halfPoleLength = cartPoleConfig.halfPoleLength;
    const poleMassLength = massPole * halfPoleLength;
    const forceMag = cartPoleConfig.forceMag;
    const controlAccelerationScale = cartPoleConfig.controlAccelerationScale;
    const cartLinearDrag = cartPoleConfig.cartLinearDrag;
    const poleAngularDamping = cartPoleConfig.poleAngularDamping;
    const integrationStep = 1 / cartPoleConfig.stepsPerSecond;
    const trackHalfLength = cartPoleConfig.trackHalfLength;
    const maxSpeed = cartPoleConfig.maxSpeed;
    const windDecayPerSecond = cartPoleConfig.windDecayPerSecond;
    const windActiveDurationSeconds = cartPoleConfig.windActiveDurationSeconds;
    const throwVelocityGain = 0.8;
    const trackYpx = 52;
    const windCartCoupling = cartPoleConfig.windCartCoupling;
    const windPoleCoupling = cartPoleConfig.windPoleCoupling;
    const cartBounceRestitution = cartPoleConfig.cartBounceRestitution;
    const thetaDotRef = cartPoleConfig.thetaDotRef ?? 4 * Math.PI;
    const keyboardForce = forceMag * 0.4;

    const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
    const maxXpx = () => Math.max(0, cartZone.getBoundingClientRect().width - cartWidth);
    const metersToPixels = () => maxXpx() / (trackHalfLength * 2);
    const cartXToPixels = () => (x + trackHalfLength) * metersToPixels();
    const pixelsToMeters = () => (trackHalfLength * 2) / maxXpx();
    let isDragging = false;
    let dragXDot = 0;
    let dragYDot = 0;
    let prevXDot = 0;
    let prevYDot = 0;
    const dragHistory = [];
    const dragHistoryMaxLen = 5;

    const updateCartDamageVisual = () => {
      const damageLevel = wallHitCount >= 2 ? 3 : wallHitCount + 1;
      cart.dataset.damageLevel = String(damageLevel);
      cart.dataset.wallHits = String(Math.min(wallHitCount, 3));
    };
    const registerWallHit = () => {
      wallHitCount += 1;
      updateCartDamageVisual();
    };

    const render = () => {
      const cartPx = cartXToPixels();
      cart.style.setProperty("--cart-x", `${cartPx}px`);
      cart.style.transform = `translate(${cartPx}px, ${y}px)`;
      if (pendulum) {
        pendulum.style.transform = `rotate(${theta}rad)`;
      }
    };

    const centerCart = () => {
      x = 0;
      xDot = 0;
      y = 0;
      yDot = 0;
      prevXDot = 0;
      prevYDot = 0;
      render();
    };

    const shouldIgnoreKeyControls = () => {
      const active = document.activeElement;
      if (!active) {
        return false;
      }
      const tag = active.tagName;
      return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || active.isContentEditable;
    };

    const matVecAdd = (matrix, vector, bias) => {
      const out = new Array(matrix.length);
      for (let i = 0; i < matrix.length; i += 1) {
        let sum = bias[i];
        for (let j = 0; j < vector.length; j += 1) {
          sum += matrix[i][j] * vector[j];
        }
        out[i] = sum;
      }
      return out;
    };

    const tanhVector = (vector) => vector.map((value) => Math.tanh(value));

    const policyAction = (observation) => {
      const hidden1 = tanhVector(matVecAdd(cartPolePolicy.w1, observation, cartPolePolicy.b1));
      const hidden2 = tanhVector(matVecAdd(cartPolePolicy.w2, hidden1, cartPolePolicy.b2));
      const output = matVecAdd(cartPolePolicy.w3, hidden2, cartPolePolicy.b3);
      return Math.tanh(output[0]);
    };

    const simulateStep = (dt) => {
      windAgeSeconds += dt;
      if (windAgeSeconds > windActiveDurationSeconds) {
        windForce = 0;
      } else {
        const windDecay = Math.exp(-windDecayPerSecond * dt);
        windForce *= windDecay;
        if (Math.abs(windForce) < 0.01) {
          windForce = 0;
        }
      }

      const cartXAcc = dt > 0 ? (xDot - prevXDot) / dt : 0;
      const cartYAccPx = dt > 0 ? (yDot - prevYDot) / dt : 0;
      const cartYAccM = cartYAccPx * pixelsToMeters();
      prevXDot = xDot;
      prevYDot = yDot;

      const trackLen = trackHalfLength * 2;
      const leftNorm = (x + trackHalfLength) / trackLen;
      const rightNorm = (trackHalfLength - x) / trackLen;
      const xDotNorm = xDot / maxSpeed;
      const sinTheta = Math.sin(theta);
      const cosTheta = Math.cos(theta);
      const thetaDotNorm = thetaDot / thetaDotRef;
      const windNorm = windForce / forceMag;
      const userControlActive = keysPressed.size > 0;
      const observation = [leftNorm, rightNorm, xDotNorm, sinTheta, cosTheta, thetaDotNorm, windNorm];
      const action = userControlActive ? 0 : policyAction(observation);
      const controlForce = action * forceMag * controlAccelerationScale;
      let keyboardForceApplied = 0;
      if (keysPressed.has("ArrowLeft")) {
        keyboardForceApplied -= keyboardForce;
      }
      if (keysPressed.has("ArrowRight")) {
        keyboardForceApplied += keyboardForce;
      }
      let force = controlForce + (windCartCoupling * windForce) + keyboardForceApplied;
      if (isDragging) {
        force += totalMass * cartXAcc;
      }

      const inAir = y < 0 || yDot !== 0;
      const pendulumGravity = inAir ? gravity - cartYAccM : gravity;
      const temp = (force + poleMassLength * thetaDot * thetaDot * sinTheta - cartLinearDrag * xDot) / totalMass;
      const thetaAcc = (
        pendulumGravity * sinTheta -
        cosTheta * temp -
        poleAngularDamping * thetaDot +
        (windPoleCoupling * windForce)
      ) / (halfPoleLength * (4.0 / 3.0 - (massPole * cosTheta * cosTheta) / totalMass));
      const xAcc = temp - (poleMassLength * thetaAcc * cosTheta) / totalMass;

      xDot += xAcc * dt;
      xDot = clamp(xDot, -maxSpeed, maxSpeed);
      x += xDot * dt;
      thetaDot += thetaAcc * dt;
      theta += thetaDot * dt;

      const groundBounceRestitution = 0.22;
      if (y < 0 || yDot !== 0) {
        yDot += gravityPx * dt;
        y += yDot * dt;
        if (y >= 0) {
          y = 0;
          yDot = -Math.abs(yDot) * groundBounceRestitution;
        }
      }
      if (x < -trackHalfLength) {
        x = -trackHalfLength;
        if (xDot < 0) {
          xDot = -xDot * cartBounceRestitution;
          registerWallHit();
        }
      } else if (x > trackHalfLength) {
        x = trackHalfLength;
        if (xDot > 0) {
          xDot = -xDot * cartBounceRestitution;
          registerWallHit();
        }
      }

    };

    const simulate = (timestamp) => {
      const dt = Math.min(0.05, (timestamp - lastTimestamp) / 1000);
      lastTimestamp = timestamp;
      accumulator += dt;
      while (accumulator >= integrationStep) {
        let savedX; let savedY;
        if (isDragging) {
          savedX = x;
          savedY = y;
          xDot = dragXDot;
          yDot = dragYDot;
        }
        simulateStep(integrationStep);
        if (isDragging) {
          x = savedX;
          y = savedY;
          xDot = dragXDot;
          yDot = dragYDot;
          prevXDot = dragXDot;
          prevYDot = dragYDot;
        }
        accumulator -= integrationStep;
      }
      render();
      animationFrameId = window.requestAnimationFrame(simulate);
    };

    const getPointerInZone = (clientX, clientY) => {
      const zoneRect = cartZone.getBoundingClientRect();
      return { px: clientX - zoneRect.left, py: clientY - zoneRect.top };
    };

    const isPointerOverCart = (clientX, clientY) => {
      const cartRect = cart.getBoundingClientRect();
      const inCart = clientX >= cartRect.left && clientX <= cartRect.right &&
        clientY >= cartRect.top && clientY <= cartRect.bottom;
      if (inCart) return true;
      if (pendulum) {
        const pendRect = pendulum.getBoundingClientRect();
        return clientX >= pendRect.left && clientX <= pendRect.right &&
          clientY >= pendRect.top && clientY <= pendRect.bottom;
      }
      return false;
    };

    const onPointerDown = (event) => {
      if (shouldIgnoreKeyControls()) {
        return;
      }
      if (!isPointerOverCart(event.clientX, event.clientY)) {
        return;
      }
      event.preventDefault();
      cartZone.setPointerCapture(event.pointerId);
      isDragging = true;
      keysPressed.add("drag");
      dragXDot = 0;
      dragYDot = 0;
      const { px, py } = getPointerInZone(event.clientX, event.clientY);
      dragHistory.length = 0;
      dragHistory.push({ px, py, t: performance.now() });
      const xMeters = (px - cartWidth / 2) * pixelsToMeters() - trackHalfLength;
      x = clamp(xMeters, -trackHalfLength, trackHalfLength);
      y = Math.min(0, py - trackYpx);
    };

    const onPointerMove = (event) => {
      if (!isDragging) {
        return;
      }
      const { px, py } = getPointerInZone(event.clientX, event.clientY);
      const now = performance.now();
      if (dragHistory.length === 0 || now - dragHistory[dragHistory.length - 1].t >= 16) {
        dragHistory.push({ px, py, t: now });
        if (dragHistory.length > dragHistoryMaxLen) {
          dragHistory.shift();
        }
      } else {
        dragHistory[dragHistory.length - 1] = { px, py, t: now };
      }
      if (dragHistory.length >= 2) {
        const last = dragHistory[dragHistory.length - 1];
        const prev = dragHistory[dragHistory.length - 2];
        const dtSec = (last.t - prev.t) / 1000;
        if (dtSec > 0.001) {
          dragXDot = clamp((last.px - prev.px) * pixelsToMeters() / dtSec, -maxSpeed, maxSpeed);
          dragYDot = Math.min(0, (last.py - prev.py) / dtSec);
        }
      }
      const xMeters = (px - cartWidth / 2) * pixelsToMeters() - trackHalfLength;
      x = clamp(xMeters, -trackHalfLength, trackHalfLength);
      y = Math.min(0, py - trackYpx);
    };

    const onPointerUp = (event) => {
      if (!isDragging) {
        return;
      }
      event.preventDefault();
      isDragging = false;
      keysPressed.delete("drag");
      if (dragHistory.length >= 2) {
        const last = dragHistory[dragHistory.length - 1];
        const prev = dragHistory[0];
        const dtSec = (last.t - prev.t) / 1000;
        if (dtSec > 0.001) {
          const vxPx = (last.px - prev.px) / dtSec;
          const vyPx = (last.py - prev.py) / dtSec;
          xDot = clamp(vxPx * pixelsToMeters() * throwVelocityGain, -maxSpeed, maxSpeed);
          yDot = Math.min(0, vyPx * throwVelocityGain);
        }
      } else {
        xDot = 0;
        yDot = 0;
      }
    };

    const onWindowBlur = () => {
      windForce = 0;
      windAgeSeconds = Number.POSITIVE_INFINITY;
      keysPressed.clear();
      if (isDragging) {
        isDragging = false;
      }
    };

    const onKeyDown = (event) => {
      if (shouldIgnoreKeyControls()) {
        return;
      }
      if (event.key === " " || event.key === "ArrowUp") {
        event.preventDefault();
        keysPressed.add(event.key);
        if (!event.repeat && y >= 0) {
          yDot = -jumpVelocityPx;
        }
        return;
      }
      if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        event.preventDefault();
        keysPressed.add(event.key);
        return;
      }
    };

    const onKeyUp = (event) => {
      if (event.key === " " || event.key === "ArrowUp" || event.key === "ArrowLeft" || event.key === "ArrowRight") {
        keysPressed.delete(event.key);
      }
    };

    const onResize = () => {
      x = clamp(x, -trackHalfLength, trackHalfLength);
      render();
    };

    cartZone.addEventListener("pointerdown", onPointerDown);
    cartZone.addEventListener("pointermove", onPointerMove);
    cartZone.addEventListener("pointerup", onPointerUp);
    cartZone.addEventListener("pointercancel", onPointerUp);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onWindowBlur);
    window.addEventListener("resize", onResize);
    centerCart();
    updateCartDamageVisual();
    render();
    animationFrameId = window.requestAnimationFrame(simulate);

    return () => {
      cartZone.removeEventListener("pointerdown", onPointerDown);
      cartZone.removeEventListener("pointermove", onPointerMove);
      cartZone.removeEventListener("pointerup", onPointerUp);
      cartZone.removeEventListener("pointercancel", onPointerUp);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onWindowBlur);
      window.removeEventListener("resize", onResize);
      window.cancelAnimationFrame(animationFrameId);
    };
  }, []);

  return (
    <>
      <main className="container">
        <div className="header">
          <img className="headshot" src={headshotImage} alt="Eric Fithian" />
          <div className="header-info">
            <h1>Eric Fithian</h1>
            <div className="role">Research Professional / Predoctoral Fellow</div>
            <div className="affiliation">University of Chicago</div>
            <div className="links">
              <a href="mailto:efithian@uchicago.edu" target="_blank" rel="noopener noreferrer">Email</a>
              <a href="/cv/cv.pdf" target="_blank" rel="noopener noreferrer">CV</a>
              <a href="https://github.com/Eric-Fithian" target="_blank" rel="noopener noreferrer">GitHub</a>
              <a href="https://scholar.google.com/citations?user=elXzya4AAAAJ&hl=en" target="_blank" rel="noopener noreferrer">Scholar</a>
            </div>
          </div>
        </div>

        <section>
          <h2>About</h2>
          <p>
            I&apos;m a predoctoral fellow at the University of Chicago. I graduated from CU Boulder in 2025 with a B.S. in Computer Science (<em>summa cum laude</em>, 4.0 GPA, graduated one year early). My work spans post-training, NLP, computer vision, and agentic AI.
          </p>
        </section>

        <section>
          <h2>
            What I&apos;m reading about <span className="inline-muted">October 2026</span>
          </h2>
          <ul className="plain-list">
            <li>Long horizon post-training</li>
            <li>LLM exploration and output diversity</li>
            <li>Latent reasoning in LLMs</li>
          </ul>
        </section>

        <section>
          <h2>News</h2>
          <ul className="plain-list">
            <li>
              <span className="news-date">Dec 2026</span>
              Two papers accepted to ICLR 2027: <em>The Reward Horizon Problem</em> and <em>Don&apos;t Repeat Yourself</em>!
            </li>
            <li>
              <span className="news-date">Dec 2026</span>
              Traveling to NeurIPS 2026 in Sydney to present four workshop posters!
            </li>
          </ul>
        </section>

        <section>
          <h2>Papers</h2>
          <div className="sub-label">Published</div>
          <div className="pub-entry">
            <div className="pub-title">The Reward Horizon Problem: Learning From Delayed Feedback</div>
            <div className="pub-authors"><strong>Eric Fithian</strong>, <a href="https://suproteem.is/" target="_blank" rel="noopener noreferrer">Suproteem K. Sarkar</a></div>
            <div className="pub-meta">
              Accepted to ICLR 2027 · Poster at{" "}
              <a href="https://tai-eval.github.io/" target="_blank" rel="noopener noreferrer">TAE: Can We Trust AI Evaluation? (NeurIPS 2026 workshop)</a>
            </div>
            <div className="pub-links">
              <a href="/papers/The_Reward_Horizon_Problem.pdf" target="_blank" rel="noopener noreferrer">Paper</a>
            </div>
          </div>

          <div className="pub-entry">
            <div className="pub-title">Don&apos;t Repeat Yourself: Self-Supervised Fine-Tuning for Coverage</div>
            <div className="pub-authors"><strong>Eric Fithian</strong>, <a href="https://www.skobelev.me/" target="_blank" rel="noopener noreferrer">Kirill Skobelev</a>, <a href="https://xyhan.me/" target="_blank" rel="noopener noreferrer">X.Y. Han</a></div>
            <div className="pub-meta">
              Accepted to ICLR 2027 · Poster at{" "}
              <a href="https://pretrain2posttrain.github.io/" target="_blank" rel="noopener noreferrer">Transitioning from Pre-Training to Post-Training (NeurIPS 2026 workshop)</a>
            </div>
            <div className="pub-links">
              <a href="https://arxiv.org/abs/2609.31688" target="_blank" rel="noopener noreferrer">arXiv</a>
            </div>
          </div>

          <div className="pub-entry">
            <div className="pub-title">Leveraging Pre-Trained Transformers and Facial Embeddings for Multimodal Hirability Prediction in Job Interviews</div>
            <div className="pub-authors"><strong>Eric Fithian</strong>, <a href="https://www.colorado.edu/cs/theodora-chaspari" target="_blank" rel="noopener noreferrer">Theodora Chaspari</a></div>
            <div className="pub-meta">ACM ICMI 2025 · Poster presented in Canberra, Australia</div>
            <div className="pub-links"><a href="https://doi.org/10.1145/3716553.3750757" target="_blank" rel="noopener noreferrer">Paper</a></div>
          </div>

          <div className="sub-label">Working</div>
          <div className="pub-entry">
            <div className="pub-title">Fine-Tuning Fixes Mode Collapse and Over-Dispersion in LLMs</div>
            <div className="pub-authors"><a href="https://www.skobelev.me/" target="_blank" rel="noopener noreferrer">Kirill Skobelev</a>, <strong>Eric Fithian</strong>, <a href="https://xyhan.me/" target="_blank" rel="noopener noreferrer">X.Y. Han</a></div>
            <div className="pub-meta">
              arXiv preprint, 2026 · Presented at{" "}
              <a href="https://pretrain2posttrain.github.io/" target="_blank" rel="noopener noreferrer">Transitioning from Pre-Training to Post-Training (NeurIPS 2026 workshop)</a>
            </div>
            <div className="pub-links">
              <a href="https://arxiv.org/abs/2609.16454" target="_blank" rel="noopener noreferrer">arXiv</a>
            </div>
          </div>

          <div className="pub-entry">
            <div className="pub-title">Close Encounters of the Fourth Kind: A Journey into Solving Mathematical Problems in Operations Research with AI</div>
            <div className="pub-authors"><a href="https://faculty.chicagobooth.edu/rad-niazadeh" target="_blank" rel="noopener noreferrer">Rad Niazadeh</a>, <a href="https://pranavnuti.com/" target="_blank" rel="noopener noreferrer">Pranav Nuti</a>, <strong>Eric Fithian</strong>, Pete Westbrook, Jiechen Zhang, Michael Cho</div>
            <div className="pub-meta">
              Technical note, 2026 ·{" "}
              <a href="/papers/Solving_Open_Problems_in_Operations_Research_using_AI_poster.pdf" target="_blank" rel="noopener noreferrer">Poster</a>
              {" "}at{" "}
              <a href="https://pritishkamath.github.io/ai-tcs-stoc-2026/#posters" target="_blank" rel="noopener noreferrer">Can AI do Theory? (STOC TheoryFest 2026)</a>
              {" "}· Presented at{" "}
              <a href="https://sites.google.com/view/aieconcs26/" target="_blank" rel="noopener noreferrer">AI-Driven Research in EconCS (EC 2026)</a>
            </div>
            <div className="pub-links">
              <a href="https://ai-in-math-or.github.io/open-problems-in-or/" target="_blank" rel="noopener noreferrer">Website</a>
              <a href="https://faculty.chicagobooth.edu/-/media/faculty/rad-niazadeh/solving-open-problems-in-operations-reserach-using-ai.pdf" target="_blank" rel="noopener noreferrer">Paper</a>
            </div>
          </div>

          <div className="pub-entry">
            <div className="pub-title">A Comparative Study in Surgical AI: Potential and Limitations of Data, Compute, and Scaling</div>
            <div className="pub-authors">
              <a href="https://www.skobelev.me/" target="_blank" rel="noopener noreferrer">Kirill Skobelev</a>, <strong>Eric Fithian</strong>, <a href="https://yegorbaranovski.com/" target="_blank" rel="noopener noreferrer">Yegor Baranovski</a>, Jack Cook, Sandeep Angara, Shauna Otto, Zhuang-Fang Yi, John Zhu, Neeraj Mainkar, <a href="https://margauxmasson.com/" target="_blank" rel="noopener noreferrer">Margaux Masson-Forsythe</a>, <a href="https://developingbrainresearchlab.org/danielad-bio/" target="_blank" rel="noopener noreferrer">Daniel A. Donoho</a>, <a href="https://xyhan.me/" target="_blank" rel="noopener noreferrer">X.Y. Han</a>
            </div>
            <div className="pub-meta">
              arXiv &amp; medRxiv preprint, 2026 · Presented at{" "}
              <a href="https://genai4health.github.io/2026-NeurIPS/" target="_blank" rel="noopener noreferrer">GenAI for Health (NeurIPS 2026 workshop)</a>
              {" "}· Under review at <em>NEJM AI</em>
            </div>
            <div className="pub-links">
              <a href="https://arxiv.org/abs/2603.27341" target="_blank" rel="noopener noreferrer">arXiv</a>
              <a href="https://www.medrxiv.org/content/10.64898/2026.03.26.26349455v2" target="_blank" rel="noopener noreferrer">medRxiv</a>
            </div>
          </div>
        </section>

        <section>
          <h2>Collaborations</h2>
          <div className="sub-label">Current</div>
          <ul className="plain-list">
            <li><img className="school-logo" src={openaiLogo} alt="OpenAI" title="OpenAI" /><img className="school-logo" src={uchicagoLogo} alt="University of Chicago" title="University of Chicago" /><span className="prof">Prof. <a href="https://suproteem.is/" target="_blank" rel="noopener noreferrer">Suproteem Sarkar</a></span> — LLM post-training</li>
            <li><img className="school-logo" src={uchicagoLogo} alt="University of Chicago" title="University of Chicago" /><span className="prof">Prof. <a href="https://xyhan.me/" target="_blank" rel="noopener noreferrer">X.Y. Han</a></span> — Vision-language models for surgical AI</li>
            <li><img className="school-logo" src={uchicagoLogo} alt="University of Chicago" title="University of Chicago" /><span className="prof">Prof. <a href="https://sjabbour.github.io/" target="_blank" rel="noopener noreferrer">Sarah Jabbour</a></span> — Foundation models for chest X-rays</li>
            <li><img className="school-logo" src={uchicagoLogo} alt="University of Chicago" title="University of Chicago" /><span className="prof">Prof. <a href="https://faculty.chicagobooth.edu/rad-niazadeh" target="_blank" rel="noopener noreferrer">Rad Niazadeh</a></span> — Using LLMs to solve open problems in mathematics of operations research at scale</li>
          </ul>

          <div className="sub-label">Past</div>
          <ul className="plain-list">
            <li><img className="school-logo" src={uchicagoLogo} alt="University of Chicago" title="University of Chicago" /><span className="prof">Prof. <a href="https://jacob-conway.com/" target="_blank" rel="noopener noreferrer">Jacob Conway</a></span> — NLP pipelines across 11M news documents to study journalist political ideology ·{" "}
              <a href="https://jacob-conway.com/pdfs/journalist_ideology.pdf" target="_blank" rel="noopener noreferrer">Paper</a></li>
            <li><img className="school-logo" src={uchicagoLogo} alt="University of Chicago" title="University of Chicago" /><span className="prof">Prof. <a href="https://giovannicompiani.com/" target="_blank" rel="noopener noreferrer">Giovanni Compiani</a></span> — Pretrained embedding models for consumer choice models ·{" "}
              <a href="https://giovannicompiani.com/documents/demand-estimation-with-text-and-images.pdf" target="_blank" rel="noopener noreferrer">Paper</a></li>
            <li><img className="school-logo" src={cuBoulderLogo} alt="University of Colorado Boulder" title="University of Colorado Boulder" /><span className="prof">Prof. <a href="https://www.colorado.edu/cs/theodora-chaspari" target="_blank" rel="noopener noreferrer">Theodora Chaspari</a></span> — Multimodal hirability prediction; first-authored ICMI 2025 paper</li>
          </ul>
        </section>

        <section>
          <h2>Software</h2>
          <p>
            <strong>DELM</strong> — Python toolkit for reproducible, scalable LLM-based structured data extraction.<br />
            <span className="software-links">
              <a href="https://github.com/Center-for-Applied-AI/delm" target="_blank" rel="noopener noreferrer">GitHub</a> &nbsp;
              <a href="https://pypi.org/project/delm/" target="_blank" rel="noopener noreferrer">PyPI</a> &nbsp;
              <a href="https://center-for-applied-ai.github.io/delm/" target="_blank" rel="noopener noreferrer">Docs</a> &nbsp;
              <a href="https://arxiv.org/abs/2509.20617" target="_blank" rel="noopener noreferrer">Paper</a>
            </span>
          </p>
        </section>

        <section>
          <h2>Education &amp; Awards</h2>
          <p>
            <strong>University of Colorado Boulder</strong>, B.S. Computer Science, 2022-2025<br />
            <em>summa cum laude</em>, 4.0 GPA, Dean&apos;s List, graduated one year early
          </p>
          <ul className="plain-list education-list">
            <li><strong>1st Place</strong>, VizWiz VQA Challenge — among ~150 graduate students, as an undergraduate (2025)</li>
            <li><strong>CU Engineering Silver Medal nominee</strong> — one CS senior nominated per year (2025)</li>
            <li><strong>Chancellor&apos;s Recognition Award</strong> — awarded to fewer than 40 CU Boulder undergraduates with all A&apos;s (2025)</li>
          </ul>
        </section>

        <div className="footer">Eric Fithian · Chicago, IL</div>
      </main>

      <div className="cart-zone" ref={cartZoneRef} aria-label="Cart demo">
        <div className="cart-track"></div>
        <div className="cart" ref={cartRef} aria-hidden="true">
          <div className="pendulum" ref={pendulumRef}>
            <div className="pendulum-rod"></div>
            <div className="pendulum-bob"></div>
          </div>
          <div className="cart-shatter"></div>
          <div className="cart-fragment cart-fragment-a"></div>
          <div className="cart-fragment cart-fragment-b"></div>
          <div className="cart-fragment cart-fragment-c"></div>
          <div className="cart-body"></div>
          <div className="cart-wheel cart-wheel-left"></div>
          <div className="cart-wheel cart-wheel-right"></div>
        </div>
      </div>

      <p className="cart-hint">Try and make Jared&apos;s life harder. The Sisyphus of pendulums. Do you imagine Jared to be happy?</p>
    </>
  );
}

export default App;
