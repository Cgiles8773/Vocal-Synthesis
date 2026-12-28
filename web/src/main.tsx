import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { DESKTOP } from "./api";
import { App } from "./App";
import "./styles.css";

// Lets styles.css adjust the page for the desktop app's window.
if (DESKTOP) document.documentElement.classList.add("desktop");

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
