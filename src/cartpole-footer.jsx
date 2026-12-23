import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import CartPole from "./CartPole.jsx";

createRoot(document.getElementById("cartpole")).render(
  <StrictMode>
    <CartPole />
  </StrictMode>,
);
