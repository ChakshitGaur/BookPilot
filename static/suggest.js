// Type-ahead for the title box. Several titles are separated by ";", so only the last one is completed.
(() => {
  const input = document.getElementById("book");
  const list = document.getElementById("suggest");
  if (!input || !list) return;

  let timer, items = [], active = -1, latest = 0;
  const lastPart = () => input.value.split(";").pop().trim();

  function hide() {
    list.hidden = true;
    active = -1;
    input.setAttribute("aria-expanded", "false");
  }

  function mark() {
    [...list.children].forEach((li, index) => li.setAttribute("aria-selected", String(index === active)));
  }

  function pick(title) {
    const parts = input.value.split(";").map((part) => part.trim());
    parts[parts.length - 1] = title;
    input.value = parts.filter(Boolean).join("; ");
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
        author.textContent = book.author;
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

  input.addEventListener("input", () => {
    clearTimeout(timer);
    const text = lastPart();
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
})();
