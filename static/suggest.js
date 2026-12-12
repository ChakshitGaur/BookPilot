// The title box: type, pick from the list, and the book becomes a chip. Titles are only ever put in as text.
// Without JavaScript the box still works: several titles separated by ";".
(() => {
  const input = document.getElementById("book");
  const list = document.getElementById("suggest");
  const picked = document.getElementById("picked");
  const hint = document.getElementById("search-hint");
  const button = document.getElementById("go");
  if (!input || !list) return;

  const HINTS = [
    "Pick a book from the list. Adding two or three gives more personal results.",
    "Good start. Add another book for more personal results, or press Recommend.",
    "Nice. Press Recommend, or add more books.",
  ];
  const MAX = 12;

  let chips = [], timer, items = [], active = -1, latest = 0;

  function splitTitles(text) {
    return text.split(";").map((part) => part.trim()).filter(Boolean);
  }

  function add(title) {
    title = title.trim();
    if (title && chips.length < MAX && !chips.some((c) => c.toLowerCase() === title.toLowerCase())) chips.push(title);
    paint();
  }

  function paint() {
    if (picked) {
      picked.replaceChildren();
      chips.forEach((title) => {
        const chip = document.createElement("span");
        chip.className = "chip";
        const label = document.createElement("span");
        label.textContent = title;
        const remove = document.createElement("button");
        remove.type = "button";
        remove.textContent = "×";
        remove.setAttribute("aria-label", "Remove " + title);
        remove.addEventListener("click", () => { chips = chips.filter((c) => c !== title); paint(); input.focus(); });
        chip.append(label, remove);
        picked.append(chip);
      });
    }
    if (hint) hint.textContent = HINTS[Math.min(chips.length, HINTS.length - 1)];
    input.required = false;  // chips count as input
    input.placeholder = chips.length ? "Add another book (optional)" : "Start typing a title, e.g. The Hobbit";
  }

  function hide() {
    list.hidden = true;
    active = -1;
    input.setAttribute("aria-expanded", "false");
  }

  function mark() {
    [...list.children].forEach((li, index) => li.setAttribute("aria-selected", String(index === active)));
  }

  function pick(title) {
    add(title);
    input.value = "";
    hide();
    input.focus();
  }

  function show(found) {
    items = found;
    list.replaceChildren();
    if (!found.length) { hide(); return; }
    found.forEach((book, index) => {
      const li = document.createElement("li");
      li.role = "option";
      li.id = "suggest-" + index;
      li.textContent = book.title;
      if (book.author) {
        const author = document.createElement("small");
        author.textContent = book.year ? book.author + " · " + book.year : book.author;
        li.append(author);
      }
      li.addEventListener("mousedown", (event) => { event.preventDefault(); pick(book.title); });
      list.append(li);
    });
    list.hidden = false;
    input.setAttribute("aria-expanded", "true");
    active = -1;
    mark();
  }

  // a title already in the box (a shared link, or the Back button) becomes chips
  function takeFromBox() {
    splitTitles(input.value).forEach(add);
    input.value = "";
  }

  input.addEventListener("input", () => {
    clearTimeout(timer);
    if (input.value.includes(";")) {  // typing ";" finishes a title
      const parts = input.value.split(";");
      input.value = parts.pop().trimStart();
      parts.forEach(add);
    }
    const text = input.value.trim();
    if (text.length < 2) { hide(); return; }
    timer = setTimeout(async () => {
      const mine = ++latest;
      try {
        const response = await fetch("/suggest?k=8&q=" + encodeURIComponent(text));
        const body = await response.json();
        if (mine === latest) show(body.suggestions);
      } catch (error) { hide(); }
    }, 150);
  });

  input.addEventListener("keydown", (event) => {
    if (event.key === "Backspace" && !input.value && chips.length) {
      chips.pop();
      paint();
      return;
    }
    if (list.hidden) return;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      active = (active + (event.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
      mark();
    } else if (event.key === "Enter" && active >= 0) {
      event.preventDefault();
      pick(items[active].title);
    } else if (event.key === "Escape") {
      hide();
    }
  });
  input.addEventListener("blur", () => setTimeout(hide, 120));

  // the form sends the chips plus whatever is still typed, as one ";" separated list
  const form = input.form;
  if (form) form.addEventListener("submit", (event) => {
    splitTitles(input.value).forEach(add);
    if (!chips.length) {
      event.preventDefault();
      input.focus();
      return;
    }
    input.value = chips.join("; ");
    if (button) { button.disabled = true; button.textContent = "Finding books…"; }
  });

  // the shelf's "Recommend from my shelf" replaces the chips
  document.addEventListener("bookpilot:set-books", (event) => {
    chips = [];
    event.detail.forEach(add);
    input.value = "";
  });

  // coming back with the Back button: show the button again and rebuild the chips
  window.addEventListener("pageshow", (event) => {
    if (button) { button.disabled = false; button.textContent = "✨ Recommend"; }
    if (event.persisted) { chips = []; takeFromBox(); }
  });

  takeFromBox();
  paint();
})();
