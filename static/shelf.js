// Your shelf, in this browser only (localStorage):
//   shelf    books you have read ("I've read this")
//   disliked the shelf books you did not like (👎): left out of the results, with their other editions and the author's other books
//   hidden   books you are not interested in ("Not for me"): left out of the results
(() => {
  const KEYS = { shelf: "bookpilot-shelf", disliked: "bookpilot-disliked", hidden: "bookpilot-hidden" };
  const load = (key) => {
    try {
      const saved = JSON.parse(localStorage.getItem(key));
      return Array.isArray(saved) ? saved.filter((title) => typeof title === "string") : [];
    } catch (error) { return []; }
  };
  const save = (key, items) => { try { localStorage.setItem(key, JSON.stringify(items)); } catch (error) { /* private mode: lasts until reload */ } };

  let shelf = load(KEYS.shelf), disliked = load(KEYS.disliked), hidden = load(KEYS.hidden);
  const panel = document.getElementById("shelf");
  const go = document.getElementById("shelf-go");

  const liked = () => shelf.filter((title) => !disliked.includes(title));
  const persist = () => { save(KEYS.shelf, shelf); save(KEYS.disliked, disliked); save(KEYS.hidden, hidden); };

  function paintButtons() {
    document.querySelectorAll(".shelf-btn").forEach((button) => {
      const on = shelf.includes(button.dataset.title);
      button.classList.toggle("on", on);
      button.setAttribute("aria-pressed", String(on));
      button.textContent = on ? "✓ On your shelf" : "＋ I've read this";
    });
  }

  function dropHiddenCards() {
    document.querySelectorAll(".hide-btn").forEach((button) => {
      if (hidden.includes(button.dataset.title)) button.closest(".book-card").remove();
    });
  }

  function paintPanel() {
    if (!panel) return;
    panel.hidden = shelf.length === 0 && hidden.length === 0;
    const chips = panel.querySelector(".chips");
    chips.replaceChildren();
    for (const title of shelf) {
      const bad = disliked.includes(title);
      const chip = document.createElement("span");
      chip.className = "chip" + (bad ? " disliked" : "");
      const label = document.createElement("span");
      label.textContent = title;
      const thumb = document.createElement("button");
      thumb.type = "button";
      thumb.className = "thumb";
      thumb.textContent = "👎";
      thumb.title = bad ? "Undo: you did not like it" : "I did not like it";
      thumb.setAttribute("aria-label", (bad ? "Undo: did not like " : "Did not like ") + title);
      thumb.setAttribute("aria-pressed", String(bad));
      thumb.addEventListener("click", () => {
        disliked = bad ? disliked.filter((item) => item !== title) : [...disliked, title];
        persist(); paintPanel();
      });
      const remove = document.createElement("button");
      remove.type = "button";
      remove.textContent = "×";
      remove.setAttribute("aria-label", "Remove " + title + " from your shelf");
      remove.addEventListener("click", () => toggle(title));
      chip.append(label, thumb, remove);
      chips.append(chip);
    }
    panel.querySelector(".shelf-books").hidden = shelf.length === 0;
    if (go) {
      go.disabled = liked().length === 0;
      go.title = go.disabled ? "Add a book you liked to your shelf first" : "";
    }
    const note = panel.querySelector(".hidden-note");
    note.hidden = hidden.length === 0;
    panel.querySelector(".hidden-count").textContent = hidden.length + (hidden.length === 1 ? " book is" : " books are");
  }

  function toggle(title) {
    shelf = shelf.includes(title) ? shelf.filter((item) => item !== title) : [...shelf, title];
    disliked = disliked.filter((item) => shelf.includes(item));
    persist(); paintButtons(); paintPanel();
  }

  document.addEventListener("click", (event) => {
    const shelfButton = event.target.closest(".shelf-btn");
    if (shelfButton) { toggle(shelfButton.dataset.title); return; }
    const hideButton = event.target.closest(".hide-btn");
    if (hideButton) {
      const title = hideButton.dataset.title;
      if (!hidden.includes(title)) hidden = [...hidden, title];
      persist();
      hideButton.closest(".book-card").remove();
      paintPanel();
    }
  });

  // every search carries what you marked, so the page can leave those books out
  document.addEventListener("submit", (event) => {
    const form = event.target;
    const hide = form.querySelector("input[name=hide]"), dislike = form.querySelector("input[name=dislike]");
    if (hide) hide.value = hidden.join("; ");
    if (dislike) dislike.value = disliked.filter((title) => shelf.includes(title)).join("; ");
  });

  if (go) go.addEventListener("click", () => {
    const input = document.getElementById("book");
    document.dispatchEvent(new CustomEvent("bookpilot:set-books", { detail: liked() }));  // suggest.js turns them into chips
    input.form.requestSubmit();
  });
  const clear = document.getElementById("shelf-clear");
  if (clear) clear.addEventListener("click", () => { shelf = []; disliked = []; persist(); paintButtons(); paintPanel(); });
  const unhide = document.getElementById("unhide");
  if (unhide) unhide.addEventListener("click", () => { hidden = []; persist(); paintPanel(); });

  dropHiddenCards();
  paintButtons();
  paintPanel();
})();
