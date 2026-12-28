/* The exercise on minSup in learn/ideas: frequent patterns of five receipts that the reader can change. */
document.addEventListener("DOMContentLoaded", () => {
  const place = document.getElementById("pami-try");
  if (!place) return;
  const items = ["bread", "milk", "butter", "jam", "cereal"];
  const receipts = [["bread", "milk", "butter"], ["bread", "milk"], ["bread", "butter", "jam"], ["milk", "cereal"],
    ["bread", "milk", "butter", "jam"]].map(receipt => new Set(receipt));
  place.innerHTML = '<label>minSup = <output>3</output> of 5 receipts<input type="range" min="1" max="5" value="3"></label>' +
    '<div class="parts"><div class="receipts"><p>The receipts: click to add or remove</p></div><div><p aria-live="polite"></p><ul></ul></div></div>';
  const slider = place.querySelector("input");

  function show() {
    const found = [];
    for (let mask = 1; mask < 1 << items.length; mask++) {
      const pattern = items.filter((_, k) => mask >> k & 1);
      const support = receipts.filter(receipt => pattern.every(item => receipt.has(item))).length;
      if (support >= slider.value) found.push([pattern, support]);
    }
    found.sort((a, b) => b[1] - a[1] || a[0].length - b[0].length);
    place.querySelector("output").textContent = slider.value;
    place.querySelector("[aria-live]").textContent = `${found.length} frequent pattern${found.length === 1 ? "" : "s"}`;
    place.querySelector("ul").innerHTML = found.map(([pattern, support]) => `<li><span>${pattern.join(" + ")}</span><b>${support}</b></li>`).join("");
  }

  receipts.forEach((receipt, number) => {
    const row = document.createElement("div");
    row.className = "receipt";
    row.innerHTML = `<b aria-label="receipt ${number + 1}">${number + 1}</b>`;
    items.forEach(item => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = item;
      button.setAttribute("aria-pressed", receipt.has(item));
      button.addEventListener("click", () => {
        receipt.has(item) ? receipt.delete(item) : receipt.add(item);
        button.setAttribute("aria-pressed", receipt.has(item));
        show();
      });
      row.append(button);
    });
    place.querySelector(".receipts").append(row);
  });
  slider.addEventListener("input", show);
  show();
});
