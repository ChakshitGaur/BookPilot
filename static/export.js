// Share and export the recommendations on the page: copy a link, or download the list as CSV.
(() => {
  const copy = document.getElementById("copy-link");
  const download = document.getElementById("download-csv");

  if (copy) copy.addEventListener("click", async () => {
    const url = new URL(copy.dataset.url, location.origin).href;
    try {
      await navigator.clipboard.writeText(url);
      copy.textContent = "Link copied";
    } catch (error) {
      window.prompt("Copy this link", url);
    }
    setTimeout(() => { copy.textContent = "Copy link"; }, 2000);
  });

  // A cell that starts with = + - @ can be run as a formula by a spreadsheet, so it gets a leading quote.
  const cell = (text) => {
    const safe = /^[=+\-@\t\r]/.test(text) ? "'" + text : text;
    return '"' + safe.replace(/"/g, '""') + '"';
  };

  if (download) download.addEventListener("click", () => {
    const rows = [["Title", "Author", "Why"]];
    document.querySelectorAll("#results .book-card").forEach((card) => {
      const text = (selector) => (card.querySelector(selector)?.textContent || "").trim();
      rows.push([text(".book-title"), text(".author"), text(".reason")]);
    });
    const csv = rows.map((row) => row.map(cell).join(",")).join("\r\n");
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    link.download = "bookpilot-recommendations.csv";
    link.click();
    URL.revokeObjectURL(link.href);
  });
})();
