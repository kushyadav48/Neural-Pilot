/* The app shell: rail behaviour, screen switching and the breadcrumb. */

import { $, show } from "./dom.js";

export function showScreen(name) {
  document.querySelectorAll("[data-screen]").forEach((screen) => {
    show(screen, screen.dataset.screen === name);
  });
  const stage = $("#stage");
  if (stage) stage.scrollTop = 0;
  window.scrollTo({ top: 0 });
}

export function setCrumbs({ current, runId = null }) {
  const currentCrumb = $("#crumb-current");
  const runCrumb = $("#crumb-run");
  if (currentCrumb) currentCrumb.textContent = current;
  if (runCrumb) {
    runCrumb.textContent = runId || "";
    show(runCrumb, Boolean(runId));
  }
}

export function initShell({ onNewRun }) {
  const app = $("#app");
  const toggle = $("#rail-toggle");
  const scrim = $("#rail-scrim");

  const setOpen = (open) => {
    app.classList.toggle("rail-open", open);
    if (toggle) toggle.setAttribute("aria-expanded", String(open));
    show(scrim, open);
  };

  toggle?.addEventListener("click", () =>
    setOpen(!app.classList.contains("rail-open")),
  );
  scrim?.addEventListener("click", () => setOpen(false));
  window.addEventListener("keydown", (event) => {
    if (event.key === "Escape") setOpen(false);
  });

  $("#new-run")?.addEventListener("click", () => {
    setOpen(false);
    onNewRun();
  });
  $("#brand")?.addEventListener("click", (event) => {
    event.preventDefault();
    setOpen(false);
    onNewRun();
  });

  return { setOpen };
}
