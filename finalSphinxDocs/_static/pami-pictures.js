/* The pictures of the algorithms (_ext/pami_pictures.py): mark the rows of the data that belong to a pattern. */
document.querySelectorAll(".pami-picture").forEach(picture => {
  const buttons = [...picture.querySelectorAll(".pami-found button")];
  if (!buttons.length) return;
  const all = [...picture.querySelectorAll(".pami-found li")];
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let place = 0, timer = null;
  const show = number => {
    place = number;
    const items = new Set(buttons[number].dataset.items.split("\u001f"));
    const index = String(all.indexOf(buttons[number].parentElement));
    buttons.forEach((button, other) => button.setAttribute("aria-pressed", other === number));
    picture.querySelectorAll("tr[data-in]").forEach(row => {
      const hit = row.dataset.in.split(" ").includes(index);
      row.classList.toggle("hit", hit);
      row.querySelectorAll(".pami-item").forEach(item => item.classList.toggle("on", hit && items.has(item.dataset.item)));
    });
  };
  const play = document.createElement("button");
  play.type = "button";
  play.className = "pami-play";
  const run = on => {
    clearInterval(timer);
    timer = on ? setInterval(() => show((place + 1) % buttons.length), 1800) : null;
    play.textContent = on ? "Pause" : "Play";
  };
  play.onclick = () => run(!timer);
  buttons.forEach((button, number) => { button.onclick = () => { run(false); show(number); }; });
  picture.querySelector(".pami-found").append(play);
  const sizes = buttons.map(button => button.dataset.items.split("\u001f").length);
  show(sizes.indexOf(Math.max(...sizes)));                 // the largest pattern first
  run(!still && buttons.length > 1);
});
