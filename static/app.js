const KINDS = ["PER", "LOC", "ORG", "MISC"], form = $("#form"), paper = $("#text");
let turn = 0, shown = null, examples = [];   // shown: {text, names, truth}
const plain = s => s.replace(/[&<>]/g, c => `&#${c.charCodeAt()};`);

function draw(fresh) {
  const { text, names, truth } = shown;
  let html = "", at = 0;
  names.forEach((n, i) => { html += `${plain(text.slice(at, n.begin))}<mark class="${n.kind}" style="--i:${i}" title="${t(n.kind)}">${plain(text.slice(n.begin, n.end))}</mark>`; at = n.end; });
  paper.innerHTML = html + plain(text.slice(at));
  paper.className = fresh ? "new" : "";
  $("#kinds").innerHTML = KINDS.map(k => `<li class="${k}"><i></i>${t(k)}: ${names.filter(n => n.kind === k).length}</li>`).join("");
  const same = (a, b) => a.begin === b.begin && a.end === b.end && a.kind === b.kind;
  const wrong = truth?.filter(a => !names.some(b => same(a, b))) ?? [];
  $("#truth").className = wrong.length ? "" : "good";
  $("#truth").textContent = !truth ? (names.length ? "" : t("none")) : wrong.length ? wrong.map(w => t("wrong", { name: text.slice(w.begin, w.end), kind: t(w.kind).toLowerCase() })).join(" ") : t("right");
}
async function read(text, truth) {
  const mine = ++turn;
  form.hidden = true; paper.hidden = false;
  $$("#try button").forEach((b, i) => b.setAttribute("aria-pressed", examples[i].text === text));
  shown = { text, names: [], truth: null }; draw(); paper.className = "wait"; $("#truth").textContent = "";
  try {
    const r = await ask("api/predict", { text }, m => { if (mine === turn) $("#truth").textContent = m; });
    if (mine === turn) { shown = { text, names: r.names, truth }; draw(true); }
  } catch (e) { if (mine === turn) $("#truth").textContent = problem(e); }
}
$("#try").onclick = e => { const i = $$("#try button").indexOf(e.target); if (i >= 0) read(examples[i].text, examples[i].names); };
$("#own").onclick = () => {
  ++turn; form.hidden = false; paper.hidden = true; $("#truth").textContent = ""; $("#kinds").innerHTML = "";
  $$("#try button").forEach(b => b.setAttribute("aria-pressed", false));
  form.elements.text.focus();
};
form.onsubmit = e => { e.preventDefault(); const text = form.elements.text.value.trim(); if (text) read(text); };
start(report => {
  form.elements.text.placeholder = t("write");
  if (examples.length) { if (!paper.hidden) draw(); return; }
  examples = report.examples;
  $("#try").innerHTML = examples.map(x => `<button>${x.language.toUpperCase()}</button>`).join("");
  read(examples[0].text, examples[0].names);
});
