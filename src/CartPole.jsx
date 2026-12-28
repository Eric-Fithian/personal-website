import { useEffect, useRef } from "react";
import cartPolePolicy from "./assets/cartpole_policy.json";
import trickPolicy from "./assets/cartpole_tricks_policy.json";
import cartPoleConfig from "../config/cartpole_config.json";

// Each trick is a list of full-turn spins to land in turn, all at the center of the track.
const TRICKS = [[1], [2], [3], [1, -1]];
const MAX_TURNS = 3.5;
const TRICK_TIMEOUT_SECONDS = 8;
const randomTrickDelay = () => 1.5 + Math.random() * 2.5;

function CartPole() {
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
    // The cart is 30px wide with its top 37px down the zone, and the pole pivots at the middle of that top edge.
    const pivotOffsetXpx = 15;
    const cartTopPx = 37;
    const rodLengthPx = 40;
    const cartHeightPx = 18;
    const grabReachPx = 14;
    const followStiffness = 900;
    const heldSpinDamping = 1.5;
    const maxHeldSpin = 30;
    const heldSubsteps = 4;
    let held = null;
    let prevYDot = 0;
    const tricksAllowed = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let trick = null;
    let steadySeconds = 0;
    let trickDelay = randomTrickDelay();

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

    const policyAction = (policy, observation) => {
      const hidden1 = tanhVector(matVecAdd(policy.w1, observation, policy.b1));
      const hidden2 = tanhVector(matVecAdd(policy.w2, hidden1, policy.b2));
      const output = matVecAdd(policy.w3, hidden2, policy.b3);
      return Math.tanh(output[0]);
    };

    const stopTrick = () => {
      trick = null;
      steadySeconds = 0;
      trickDelay = randomTrickDelay();
    };

    const startSpin = (spins, mirror) => {
      const upright = 2 * Math.PI * Math.round(theta / (2 * Math.PI));
      const [turns, ...rest] = spins;
      trick = { theta: upright + 2 * Math.PI * turns * mirror, rest, mirror, seconds: 0 };
    };

    // Balancing always comes first: a trick starts only after Jared has been steady for a while, and any visitor input ends it.
    const updateTrick = (dt, interrupted) => {
      if (interrupted) {
        stopTrick();
        return;
      }
      if (trick) {
        trick.seconds += dt;
        const landed = Math.abs(theta - trick.theta) < 0.15 && Math.abs(thetaDot) < 1 && Math.abs(x) < 0.3;
        if (landed && trick.rest.length > 0) {
          startSpin(trick.rest, trick.mirror);
        } else if (landed || trick.seconds > TRICK_TIMEOUT_SECONDS) {
          stopTrick();
        }
        return;
      }
      const steady = Math.cos(theta) > 0.99 && Math.abs(thetaDot) < 0.5 && Math.abs(x) < 0.4;
      steadySeconds = steady ? steadySeconds + dt : 0;
      if (tricksAllowed && steadySeconds > trickDelay) {
        startSpin(TRICKS[Math.floor(Math.random() * TRICKS.length)], Math.random() < 0.5 ? -1 : 1);
      }
    };

    const chooseAction = (observation) => {
      if (!trick) {
        return policyAction(cartPolePolicy, observation);
      }
      const turnsLeft = clamp((trick.theta - theta) / (2 * Math.PI), -MAX_TURNS, MAX_TURNS);
      // The last input is where on the track to land; the policy can also dash there, but flips always land at the center.
      return policyAction(trickPolicy, [...observation, turnsLeft, 0]);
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

      const cartYAccPx = dt > 0 ? (yDot - prevYDot) / dt : 0;
      const cartYAccM = cartYAccPx * pixelsToMeters();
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
      updateTrick(dt, userControlActive || y < 0 || yDot !== 0);
      const action = userControlActive ? 0 : chooseAction(observation);
      const controlForce = action * forceMag * controlAccelerationScale;
      let keyboardForceApplied = 0;
      if (keysPressed.has("ArrowLeft")) {
        keyboardForceApplied -= keyboardForce;
      }
      if (keysPressed.has("ArrowRight")) {
        keyboardForceApplied += keyboardForce;
      }
      let force = controlForce + (windCartCoupling * windForce) + keyboardForceApplied;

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

    // While held, Jared is a rigid rod (cart mass at one end, bob mass at the other) hanging from the grabbed point,
    // which trails the pointer on a critically damped spring so that motion stays smooth and carries momentum.
    const heldStep = (dt) => {
      const zone = cartZone.getBoundingClientRect();
      const targetX = held.pointerX - zone.left + held.offsetX;
      const targetY = held.pointerY - zone.top + held.offsetY;
      const damping = 2 * Math.sqrt(followStiffness);
      const ax = followStiffness * (targetX - held.x) - damping * held.vx;
      const ay = followStiffness * (targetY - held.y) - damping * held.vy;
      held.vx += ax * dt;
      held.vy += ay * dt;
      held.x += held.vx * dt;
      held.y += held.vy * dt;

      const { along } = held;
      const lever = massPole * (1 - along) - massCart * along;
      const inertia = massCart * along * along + massPole * (1 - along) * (1 - along);
      const effectiveGravity = -ax * Math.cos(theta) + (gravityPx - ay) * Math.sin(theta);
      thetaDot += ((effectiveGravity * lever) / (rodLengthPx * inertia) - heldSpinDamping * thetaDot) * dt;
      thetaDot = clamp(thetaDot, -maxHeldSpin, maxHeldSpin);
      theta += thetaDot * dt;

      const grip = along * rodLengthPx;
      const cartPx = held.x - grip * Math.sin(theta) - pivotOffsetXpx;
      x = clamp(cartPx * pixelsToMeters() - trackHalfLength, -trackHalfLength, trackHalfLength);
      y = Math.min(0, held.y + grip * Math.cos(theta) - cartTopPx);
    };

    const release = () => {
      if (!held) {
        return;
      }
      const grip = held.along * rodLengthPx;
      const vx = held.vx - grip * Math.cos(theta) * thetaDot;
      xDot = clamp(vx * pixelsToMeters(), -maxSpeed, maxSpeed);
      yDot = held.vy - grip * Math.sin(theta) * thetaDot;
      prevYDot = yDot;
      held = null;
      document.body.style.cursor = "";
    };

    const simulate = (timestamp) => {
      const dt = Math.min(0.05, (timestamp - lastTimestamp) / 1000);
      lastTimestamp = timestamp;
      accumulator += dt;
      while (accumulator >= integrationStep) {
        if (held) {
          for (let i = 0; i < heldSubsteps; i += 1) {
            heldStep(integrationStep / heldSubsteps);
          }
        } else {
          simulateStep(integrationStep);
        }
        accumulator -= integrationStep;
      }
      render();
      animationFrameId = window.requestAnimationFrame(simulate);
    };

    // Returns where on Jared the pointer is: how far along the rod (0 is the cart) and that point in zone pixels.
    const findGrab = (clientX, clientY) => {
      const zone = cartZone.getBoundingClientRect();
      const px = clientX - zone.left;
      const py = clientY - zone.top;
      const pivotX = cartXToPixels() + pivotOffsetXpx;
      const pivotY = cartTopPx + y;
      const rodX = rodLengthPx * Math.sin(theta);
      const rodY = -rodLengthPx * Math.cos(theta);
      const along = clamp(((px - pivotX) * rodX + (py - pivotY) * rodY) / (rodLengthPx * rodLengthPx), 0, 1);
      const rodDistance = Math.hypot(px - pivotX - along * rodX, py - pivotY - along * rodY);
      const cartPointX = clamp(px, pivotX - cartWidth / 2, pivotX + cartWidth / 2);
      const cartPointY = clamp(py, pivotY, pivotY + cartHeightPx);
      const cartDistance = Math.hypot(px - cartPointX, py - cartPointY);
      if (Math.min(rodDistance, cartDistance) > grabReachPx) {
        return null;
      }
      return cartDistance <= rodDistance
        ? { along: 0, x: pivotX, y: pivotY, px, py }
        : { along, x: pivotX + along * rodX, y: pivotY + along * rodY, px, py };
    };

    const onPointerDown = (event) => {
      const grab = event.button === 0 ? findGrab(event.clientX, event.clientY) : null;
      if (!grab) {
        return;
      }
      event.preventDefault();
      held = {
        along: grab.along,
        x: grab.x,
        y: grab.y,
        vx: 0,
        vy: 0,
        offsetX: grab.x - grab.px,
        offsetY: grab.y - grab.py,
        pointerX: event.clientX,
        pointerY: event.clientY,
      };
      stopTrick();
      document.body.style.cursor = "grabbing";
    };

    const onPointerMove = (event) => {
      if (held) {
        held.pointerX = event.clientX;
        held.pointerY = event.clientY;
        return;
      }
      document.body.style.cursor = findGrab(event.clientX, event.clientY) ? "grab" : "";
    };

    // Stops a touch that lands on Jared from scrolling the page.
    const onTouchStart = (event) => {
      const [touch] = event.touches;
      if (findGrab(touch.clientX, touch.clientY)) {
        event.preventDefault();
      }
    };

    const onWindowBlur = () => {
      windForce = 0;
      windAgeSeconds = Number.POSITIVE_INFINITY;
      keysPressed.clear();
      release();
    };

    const isOffscreen = () => {
      const { top, bottom } = cartZone.getBoundingClientRect();
      return bottom < 0 || top > window.innerHeight;
    };

    const onKeyDown = (event) => {
      // Space and the arrow keys must keep scrolling a long page until the cart is in view.
      if (isOffscreen() || shouldIgnoreKeyControls()) {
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

    window.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", release);
    window.addEventListener("pointercancel", release);
    window.addEventListener("touchstart", onTouchStart, { passive: false });
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onWindowBlur);
    window.addEventListener("resize", onResize);
    centerCart();
    updateCartDamageVisual();
    render();
    animationFrameId = window.requestAnimationFrame(simulate);

    return () => {
      window.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", release);
      window.removeEventListener("pointercancel", release);
      window.removeEventListener("touchstart", onTouchStart);
      document.body.style.cursor = "";
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onWindowBlur);
      window.removeEventListener("resize", onResize);
      window.cancelAnimationFrame(animationFrameId);
    };
  }, []);

  return (
    <>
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

export default CartPole;
