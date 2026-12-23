import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { flushSync } from "react-dom";
import "./index.css";
import App from "./App.jsx";

const root = createRoot(document.getElementById("root"));

// The page transition snapshots the first frame, so the tabs must already be in it.
flushSync(() =>
  root.render(
    <StrictMode>
      <App />
    </StrictMode>,
  ),
);
