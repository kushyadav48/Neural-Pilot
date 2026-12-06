/* Light/dark theme, stored locally, applied before the first render. */

const KEY = "neuralpilot-theme";

function apply(theme) {
  document.documentElement.dataset.theme = theme;
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) meta.content = theme;
}

export function initTheme() {
  let stored = null;
  try {
    stored = window.localStorage.getItem(KEY);
  } catch {
    stored = null;
  }
  const preferred = window.matchMedia("(prefers-color-scheme: light)").matches
    ? "light"
    : "dark";
  apply(stored === "light" || stored === "dark" ? stored : preferred);

  document.addEventListener("click", (event) => {
    if (!event.target.closest("[data-theme-toggle]")) return;
    const next =
      document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    apply(next);
    try {
      window.localStorage.setItem(KEY, next);
    } catch {
      /* storage can be unavailable; the session theme still applies */
    }
  });
}
