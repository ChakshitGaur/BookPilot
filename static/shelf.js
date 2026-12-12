// "I've read this" shelf. It lives in this browser only (localStorage) and is used to ask for recommendations.
(() => {
  const KEY = "bookpilot-shelf";
  const read = () => {
    try {
      const saved = JSON.parse(localStorage.getItem(KEY));
      return Array.isArray(saved) ? saved.filter((title) => typeof title === "string") : [];
    } catch (error) { return []; }
  };
  const write = (items) => { try { localStorage.setItem(KEY, JSON.stringify(items)); } catch (error) { /* private mode: the shelf lasts until reload */ } };

  let shelf = read();
  const panel = document.getElementById("shelf");

  function paintButtons() {
    document.querySelectorAll(".shelf-btn").forEach((button) => {
      const on = shelf.includes(button.dataset.title);
      button.classList.toggle("on", on);
      button.setAttribute("aria-pressed", String(on));
      button.textContent = on ? "✓ On your shelf" : "＋ I've read this";
    });
  }

  function paintPanel() {
    if (!panel) return;
    panel.hidden = shelf.length === 0;
    const chips = panel.querySelector(".chips");
    chips.replaceChildren();
    for (const title of shelf) {
      const chip = document.createElement("span");
      chip.className = "chip";
      const label = document.createElement("span");
      label.textContent = title;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.textContent = "×";
      remove.setAttribute("aria-label", "Remove " + title + " from your shelf");
      remove.addEventListener("click", () => toggle(title));
      chip.append(label, remove);
      chips.append(chip);
    }
  }

  function toggle(title) {
    shelf = shelf.includes(title) ? shelf.filter((item) => item !== title) : [...shelf, title];
    write(shelf);
    paintButtons();
    paintPanel();
  }

  document.addEventListener("click", (event) => {
    const button = event.target.closest(".shelf-btn");
    if (button) toggle(button.dataset.title);
  });

  const go = document.getElementById("shelf-go");
  if (go) go.addEventListener("click", () => {
    const input = document.getElementById("book");
    document.dispatchEvent(new CustomEvent("bookpilot:set-books", { detail: shelf }));  // suggest.js turns them into chips
    input.form.requestSubmit();
  });
  const clear = document.getElementById("shelf-clear");
  if (clear) clear.addEventListener("click", () => { shelf = []; write(shelf); paintButtons(); paintPanel(); });

  paintButtons();
  paintPanel();
})();
