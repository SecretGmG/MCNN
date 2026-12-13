import "./digits.js";
import "./go.js";

const tabs = [...document.querySelectorAll(".tab")];
function switchView() {
  const current = location.hash === "#go" ? "go" : "digits";
  for (const tab of tabs) {
    const active = tab.dataset.view === current;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-pressed", String(active));
    document
      .getElementById(tab.dataset.view)
      .classList.toggle("active", active);
  }
}
for (const tab of tabs)
  tab.onclick = () => {
    location.hash = tab.dataset.view;
  };
window.addEventListener("hashchange", switchView);
switchView();
