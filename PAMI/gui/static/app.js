"use strict";
// The page of PAMI.gui. Text of a model, a dataset or a file is only ever added as text, never as HTML.

const $ = id => document.getElementById(id);
// What this tab remembers. A browser can forbid it to a page in a notebook, and behind a proxy the path tells two
// interfaces apart.
const remembered = {
  get(name) { try { return sessionStorage.getItem(name + location.pathname); } catch { return null; } },
  set(name, value) { try { sessionStorage.setItem(name + location.pathname, value); } catch { /* not remembered */ } },
};
const opened = new URLSearchParams(location.hash.slice(1));
history.replaceState(null, "", location.pathname);
let token = opened.get("token") || remembered.get("token") || "";
if (token) remembered.set("token", token);

let state = null, chat = null, busy = false, poll = null;
let lost = false;
const modelsOf = {}, tables = {}, drafts = {};

function el(tag, properties = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(properties)) {
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (name in node) node[name] = value;
    else node.setAttribute(name, value);
  }
  node.append(...children.filter(child => child !== null && child !== undefined));
  return node;
}

async function request(method, path, body, raw) {
  let response;
  try {
    response = await fetch("api/" + path, {method, headers: {"X-PAMI-Token": token},
      body: raw ? body : body === undefined ? undefined : JSON.stringify(body)});
  } catch {
    throw new Error("PAMI.gui does not answer. Is it still running in the terminal or the notebook?");
  }
  if (!response.ok) {
    const answer = await response.json().catch(() => ({}));
    throw Object.assign(new Error(answer.error || "The request failed."), answer);
  }
  return response;
}
const api = async (...call) => (await request(...call)).json();
const chatPath = rest => `chats/${chat.id}${rest ? "/" + rest : ""}`;

// ---- messages below the chat title and dialogs

function banner(text, ...buttons) {
  $("banner").replaceChildren(text || "", buttons.length ? el("div", {className: "row"}, ...buttons) : "");
  $("banner").hidden = !text;
}
const failed = error => banner(error.message, el("button", {textContent: "Close", onclick: () => banner()}));
const guard = action => async (...values) => { try { await action(...values); } catch (error) { failed(error); } };

function dialog(title, ...content) {
  $("dialog").replaceChildren(el("h2", {textContent: title}), ...content);
  if (!$("dialog").open) $("dialog").showModal();
}
const close = () => $("dialog").close();

function ask(title, text, yes) {
  return new Promise(resolve => {
    let answer = false;
    dialog(title, el("p", {className: "lines", textContent: text}), el("div", {className: "row"},
      el("button", {textContent: yes, className: "primary", onclick: () => { answer = true; close(); }}),
      el("button", {textContent: "Cancel", onclick: close})));
    $("dialog").addEventListener("close", () => resolve(answer), {once: true});
  });
}

// ---- small menus and the clipboard

function menu(anchor, ...items) {
  const box = $("menu"), place = anchor.getBoundingClientRect();
  const hide = focus => { box.hidden = true; document.removeEventListener("pointerdown", outside, true);
    document.removeEventListener("keydown", keys, true); if (focus) anchor.focus(); };
  const outside = event => { if (!box.contains(event.target)) hide(); };
  const buttons = items.filter(Boolean).map(([text, action, kind]) => action === null ? el("div", {className: "note", textContent: text})
    : el("button", {role: "menuitem", textContent: text, className: kind || "", onclick: () => { hide(); action(); }}));
  const keys = event => {
    const usable = buttons.filter(node => node.tagName === "BUTTON"), at = usable.indexOf(document.activeElement);
    if (event.key === "Escape" || event.key === "Tab") { event.preventDefault(); event.stopPropagation(); hide(true); }
    else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      usable.at((at + (event.key === "ArrowDown" ? 1 : -1)) % usable.length).focus();
    }
  };
  box.replaceChildren(...buttons);
  box.hidden = false;
  box.style.left = `${Math.max(8, Math.min(place.left, innerWidth - box.offsetWidth - 8))}px`;
  box.style.top = `${Math.max(8, place.bottom + box.offsetHeight + 8 > innerHeight ? place.top - box.offsetHeight - 4 : place.bottom + 4)}px`;
  document.addEventListener("pointerdown", outside, true);
  document.addEventListener("keydown", keys, true);
  const first = buttons.find(node => node.tagName === "BUTTON");
  if (first) first.focus();
}

function copyButton(text) {
  const button = el("button", {type: "button", className: "act", textContent: "Copy", onclick: async () => {
    try { await navigator.clipboard.writeText(text); }                 // forbidden to a page inside a notebook
    catch {
      const area = el("textarea", {value: text, className: "away"});
      document.body.append(area);
      area.select();
      document.execCommand("copy");
      area.remove();
    }
    button.textContent = "Copied";
    setTimeout(() => { button.textContent = "Copy"; }, 1500);
  }});
  return button;
}

function save(blob, name) {
  const link = el("a", {href: URL.createObjectURL(blob), download: name});
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
}

// ---- Markdown, as far as language models use it

function inline(text) {
  const parts = [], pattern = /`([^`]+)`|\*\*([^*]+)\*\*|\*([^*\s][^*]*)\*|\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g;
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    parts.push(text.slice(last, match.index));
    if (match[1]) parts.push(el("code", {textContent: match[1]}));
    else if (match[2]) parts.push(el("strong", {textContent: match[2]}));
    else if (match[3]) parts.push(el("em", {textContent: match[3]}));
    else if (URL.canParse(match[5])) parts.push(el("a", {textContent: `${match[4]} (${new URL(match[5]).host})`,
      href: match[5], target: "_blank", rel: "noopener noreferrer"}));
    else parts.push(match[0]);
    last = match.index + match[0].length;
  }
  parts.push(text.slice(last));
  return parts;
}

function markdown(text) {
  try { return blocks(text); } catch { return [el("p", {textContent: text})]; }  // no text may break the page
}

function blocks(text) {
  const nodes = [], lines = text.split("\n");
  const cells = line => line.trim().replace(/^\||\|$/g, "").split("|").map(cell => cell.trim());
  for (let i = 0; i < lines.length;) {
    const line = lines[i];
    let match;
    if (/^\s*```/.test(line)) {
      const code = [];
      for (i++; i < lines.length && !/^\s*```/.test(lines[i]); i++) code.push(lines[i]);
      i++;
      nodes.push(el("div", {className: "code"}, copyButton(code.join("\n")), el("pre", {}, el("code", {textContent: code.join("\n")}))));
    } else if ((match = line.match(/^(#+)\s+(.*)/))) {
      nodes.push(el(match[1].length < 3 ? "h3" : "h4", {}, ...inline(match[2])));
      i++;
    } else if (line.includes("|") && /^[\s|:-]+$/.test(lines[i + 1] || "") && lines[i + 1].includes("-")) {
      const body = el("tbody"), head = el("tr", {}, ...cells(line).map(cell => el("th", {}, ...inline(cell))));
      for (i += 2; i < lines.length && lines[i].includes("|"); i++)
        body.append(el("tr", {}, ...cells(lines[i]).map(cell => el("td", {}, ...inline(cell)))));
      nodes.push(el("div", {className: "scroll"}, el("table", {}, el("thead", {}, head), body)));
    } else if ((match = line.match(/^\s*([-*+]|\d+[.)])\s+/))) {
      const ordered = /\d/.test(match[1]), list = el(ordered ? "ol" : "ul");
      if (ordered) list.start = parseInt(match[1], 10);
      const item = ordered ? /^\s*\d+[.)]\s+(.*)/ : /^\s*[-*+]\s+(.*)/;
      for (; i < lines.length && (match = lines[i].match(item)); i++) list.append(el("li", {}, ...inline(match[1])));
      nodes.push(list);
    } else if (!line.trim()) {
      i++;
    } else {
      const paragraph = [line];
      for (i++; i < lines.length && lines[i].trim() && !/^\s*(```|#+\s|[-*+]\s|\d+[.)]\s)/.test(lines[i])
        && !lines[i].includes("|"); i++) paragraph.push(lines[i]);
      nodes.push(el("p", {}, ...inline(paragraph.join("\n"))));
    }
  }
  return nodes;
}

// ---- the chat

const TOOLS = {list_algorithms: "Looked at the algorithms", describe_algorithm: "Read about an algorithm",
  search_documentation: "Searched the documentation", get_dataset: "Looked at the statistics of a dataset",
  advise_minimum_support: "Tried values of minSup on a sample", propose_run: "Proposed a run",
  propose_preparation: "Proposed a preparation", test_significance: "Tested the significance of patterns",
  remember: "Kept a note (see Memory)", get_patterns: "Read patterns", teach: "Opened a lesson",
  propose_study: "Planned a study", compare_runs: "Compared two results", explain_pattern: "Looked up why a pattern was found",
  get_lesson: "Read a step of the lesson", make_quiz: "Made a quiz", write_quiz: "Wrote a quiz",
  get_quiz: "Read your answers", search_documents: "Searched your documents", get_learner: "Looked at your progress",
  get_domain_knowledge: "Read what is known about the items", propose_lookup: "Proposed a lookup",
  set_learning_preferences: "Kept your preferences (see Progress)"};
const toolLine = (name, error) => el("div", {className: "note",
  textContent: (TOOLS[name] || name) + (error ? " (not successful)" : "")});

async function loadState() {
  state = await api("GET", "state");
  await showChats();
  await showModels();
}

// ---- the list of the chats: pinned ones, sections, and the others by their day

const folded = new Set((remembered.get("folded") || "").split(" ").filter(Boolean));
const sectionOf = id => state.sections.find(item => item.id === id);
let looking = 0;

async function showChats() {
  const text = $("find").value.trim(), turn = ++looking;
  if (text) {
    const found = await api("GET", `search?text=${encodeURIComponent(text)}`);
    if (turn !== looking) return;                                      // the user has typed on
    $("chats").replaceChildren(el("div", {className: "group"}, `${found.length} chat${found.length === 1 ? "" : "s"} found`),
      ...found.map(item => chatRow(item, `${sectionOf(item.section) ? sectionOf(item.section).name + ", " : ""}${item.place}: ${item.snippet}`)));
    return;
  }
  const free = state.chats.filter(item => !item.pinned && !sectionOf(item.section)), pinned = state.chats.filter(item => item.pinned);
  const day = item => {
    const begin = new Date(), days = (begin.setHours(0, 0, 0, 0) - new Date(item.updated)) / 864e5;
    return days <= 0 ? "Today" : days <= 1 ? "Yesterday" : days <= 7 ? "Last 7 days" : "Older";
  };
  const others = ["Today", "Yesterday", "Last 7 days", "Older"].map(name => [name, free.filter(item => day(item) === name)]);
  const nodes = [];
  if (pinned.length) nodes.push(el("div", {className: "group"}, "Pinned"), ...pinned.map(item => chatRow(item)));
  nodes.push(el("div", {className: "group"}, "Sections", el("span", {className: "space"}), el("button", {className: "act",
    textContent: "+ New", "aria-label": "New section", onclick: () => sectionDialog()})));
  if (!state.sections.length) nodes.push(el("div", {className: "note hint",
    textContent: "A section keeps the chats of one project together, with its files."}));
  nodes.push(...state.sections.map(sectionRow));
  const rest = el("div", {}, ...others.filter(([, items]) => items.length).flatMap(([name, items]) =>
    [el("div", {className: "group"}, name), ...items.map(item => chatRow(item))]));
  if (!free.length && state.chats.length) rest.append(el("div", {className: "group"}, "Without a section"));
  nodes.push(dropZone(rest, null));
  $("chats").replaceChildren(...nodes);
}

function chatRow(item, about) {
  const open = guard(async () => { await openChat(item.id); if (narrow()) $("sidebar").classList.add("closed"); });
  const more = el("button", {className: "more", textContent: "\u22ef", "aria-label": `Rename, move, pin or delete ${item.title}`,
    "aria-haspopup": "menu", onclick: event => chatMenu(event.currentTarget, item)});
  const row = el("div", {className: "chat" + (chat && item.id === chat.id ? " current" : ""), draggable: true,
    ondragstart: event => { event.dataTransfer.setData("text/pami-chat", item.id); event.dataTransfer.effectAllowed = "move"; }},
  el("button", {className: "name", title: about ? "" : `${item.title}\n${new Date(item.updated).toLocaleString()}`, onclick: open},
    item.title, about ? el("div", {className: "note", textContent: about}) : null), more);
  row.addEventListener("contextmenu", event => { event.preventDefault(); chatMenu(more, item); });
  return row;
}

// a chat that is dropped on the node goes into the section, or out of its section
function dropZone(node, section) {
  const holds = event => event.dataTransfer.types.includes("text/pami-chat");
  node.addEventListener("dragover", event => { if (holds(event)) { event.preventDefault(); node.classList.add("over"); } });
  node.addEventListener("dragleave", event => { if (!node.contains(event.relatedTarget)) node.classList.remove("over"); });
  node.addEventListener("drop", event => {
    if (!holds(event)) return;
    event.preventDefault();
    node.classList.remove("over");
    guard(changeChat)(event.dataTransfer.getData("text/pami-chat"), {section});
  });
  return node;
}

function sectionRow(section) {
  const members = state.chats.filter(item => item.section === section.id && !item.pinned), shut = folded.has(section.id);
  const fold = () => {
    shut ? folded.delete(section.id) : folded.add(section.id);
    remembered.set("folded", [...folded].join(" "));
    guard(showChats)();
  };
  const files = section.documents.length;
  return dropZone(el("div", {className: "section"}, el("div", {className: "chat"},
    el("button", {className: "name", "aria-expanded": String(!shut), title: section.about, onclick: fold},
      `${shut ? "\u25b8" : "\u25be"} ${section.name}`, el("span", {className: "note", textContent: `  ${members.length}`})),
    el("button", {className: "more", textContent: "\u22ef", "aria-label": `New chat in ${section.name}, edit or delete it`,
      "aria-haspopup": "menu", onclick: event => menu(event.currentTarget, ["New chat in this section", guard(() => newChat(section.id))],
        [`Edit, and domain knowledge (${files} file${files === 1 ? "" : "s"})`, () => sectionDialog(section)],
        ["Delete the section", guard(() => deleteSection(section)), "danger"])})),
  ...(shut ? [] : members.map(item => chatRow(item)))), section.id);
}

function chatMenu(anchor, item) {
  const now = state.chats.find(one => one.id === item.id) || item;
  menu(anchor, ["Rename", () => renameChat(now)], [now.pinned ? "Unpin" : "Pin", guard(() => changeChat(now.id, {pinned: !now.pinned}))],
    ["Move to a section ...", () => menu(anchor, ["Move to", null],
      ...state.sections.filter(one => one.id !== now.section).map(one => [one.name, guard(() => changeChat(now.id, {section: one.id}))]),
      ["New section ...", () => sectionDialog(null, now.id)],
      sectionOf(now.section) ? ["No section", guard(() => changeChat(now.id, {section: null}))] : null)],
    ["Delete", guard(() => deleteChat(now)), "danger"]);
}

async function changeChat(id, change) {
  const changed = await api("PATCH", `chats/${id}`, change);
  if (chat && chat.id === id && !busy) { chat = changed; render(); }
  await loadState();
}

function renameChat(item) {
  const name = el("input", {value: item.title, maxLength: 120, "aria-label": "Title"});
  dialog("Rename the chat", el("form", {onsubmit: guard(async event => {
    event.preventDefault(); close(); await changeChat(item.id, {title: name.value}); })}, name,
  el("div", {className: "row"}, el("button", {textContent: "Rename", className: "primary"}),
    el("button", {type: "button", textContent: "Cancel", onclick: close}))));
  name.select();
}

async function deleteChat(item) {
  if (busy || !await ask(`Delete "${item.title}"?`, "Its messages, datasets and results are deleted from this computer. " +
    "Your original files are not touched.", "Delete")) return;
  await api("DELETE", `chats/${item.id}`);
  await afterDeletion();
}

async function afterDeletion() {
  state = await api("GET", "state");
  if (chat && state.chats.some(item => item.id === chat.id)) { await openChat(chat.id); return; }
  chat = null;
  await (state.chats.length ? openChat(state.chats[0].id) : newChat());
}

async function deleteSection(section) {
  const members = state.chats.filter(item => item.section === section.id).length;
  const both = el("input", {type: "checkbox"});
  let answer = false;
  dialog(`Delete the section "${section.name}"?`, el("div", {className: "stack"},
    el("p", {textContent: `Its description and its ${section.documents.length} files are deleted from PAMI. Your original files are not touched.` +
      (members ? ` Its ${members} chat${members === 1 ? " is" : "s are"} kept without a section.` : "")}),
    members ? el("label", {className: "check"}, both, `Delete its ${members} chat${members === 1 ? "" : "s"} as well, with datasets and results`) : null,
    el("div", {className: "row"}, el("button", {textContent: "Delete", className: "primary", onclick: () => { answer = true; close(); }}),
      el("button", {textContent: "Cancel", onclick: close}))));
  await new Promise(resolve => $("dialog").addEventListener("close", resolve, {once: true}));
  if (!answer || busy) return;
  await api("DELETE", `sections/${section.id}?chats=${both.checked ? "delete" : "keep"}`);
  await afterDeletion();
}

// make or change a section; the chat with the id `move` goes into a new one
function sectionDialog(section, move) {
  const name = el("input", {value: section ? section.name : "", maxLength: 80, required: true, placeholder: "For example: bakery receipts"});
  const about = el("textarea", {value: section ? section.about : "", rows: 4, maxLength: 2000,
    placeholder: "What are the data about? For example: each transaction is one receipt of a bakery; item codes that begin with B are breads."});
  const problem = el("p", {className: "error"});
  const keep = guard(async event => {
    event.preventDefault();
    try {
      const made = await api(section ? "PATCH" : "POST", section ? `sections/${section.id}` : "sections", {name: name.value, about: about.value});
      close();
      if (move) await changeChat(move, {section: made.section});
      else await afterSection();
      if (!section && !move) sectionDialog(sectionOf(made.section));   // now files can be added
    } catch (error) { problem.textContent = error.message; }
  });
  dialog(section ? `Section "${section.name}"` : "New section", el("form", {onsubmit: keep}, el("label", {}, "Name", name),
    el("label", {}, "About the data (the language model reads it in every chat of this section)", about), problem,
    el("div", {className: "row"}, el("button", {textContent: section ? "Save" : "Make the section", className: "primary"}),
      el("button", {type: "button", textContent: "Cancel", onclick: close}))),
  section ? el("div", {className: "stack"}, el("h2", {textContent: "Domain knowledge of this section"}),
    el("p", {className: "note", textContent: "Every chat of the section uses these files to explain its patterns, and cites them."}),
    ...section.documents.map(item => el("div", {className: "row"}, el("div", {textContent: item.name}), el("span", {className: "space"}),
      el("button", {textContent: "Remove", onclick: guard(async () => {
        await api("DELETE", `sections/${section.id}/documents/${item.id}`); await afterSection(); sectionDialog(sectionOf(section.id)); })}))),
    ...sources(section, () => sectionDialog(sectionOf(section.id)))) : null);
}

async function afterSection() {
  if (chat && chat.section && !busy) { chat = await api("GET", chatPath()); render(); }
  await loadState();
}

async function openChat(id) {
  if (busy) return;
  chat = await api("GET", `chats/${id}`);
  remembered.set("chat", id);
  render();
  await loadState();
  $("log").scrollTop = $("log").scrollHeight;
}

async function newChat(section = null) {
  if (busy) return;
  const model = chat && chat.model;
  chat = await api("POST", "chats", {section});
  if (model) chat = await api("PATCH", chatPath(), {model});
  await openChat(chat.id);
  $("text").focus();
}

function showDatasets() {
  $("datasets").replaceChildren(...chat.datasets.map(item => el("button", {title: item.name,
    textContent: `${item.id} ${item.name} (${item.profile.kind})`, onclick: guard(() => showDataset(item))})),
  ...chat.documents.map(item => el("button", {title: item.name, textContent: `${item.id} ${item.name} (document)`,
    onclick: guard(() => showDocument(item))})));
}

// During an answer, the text that is being written must stay: only the datasets are shown again.
const redraw = () => busy ? showDatasets() : render();

function render() {
  $("title").textContent = document.title = chat.title;
  const section = state && sectionOf(chat.section);
  $("where").hidden = !section;
  $("where").textContent = section ? `${section.name} /` : "";
  showDatasets();
  const nodes = [], studies = Object.fromEntries(chat.studies.map(item => [item.id, item]));
  // the runs of a study follow its card as soon as they have begun
  const time = item => (studies[item.study] || item).added;
  const cards = [...chat.studies.map(item => [item, studyCard]),
    ...chat.runs.filter(run => !run.study || run.status !== "proposed").map(item => [item, card]), ...chat.lessons.map(item => [item, lessonCard]),
    ...chat.lookups.map(item => [item, lookupCard]), ...chat.quizzes.map(item => [item, quizCard])].sort((a, b) => time(a[0]) < time(b[0]) ? -1 : time(a[0]) > time(b[0]) ? 1 : 0);
  const at = fits => cards.filter(([item]) => fits(item.position)).map(([item, make]) => make(item));
  chat.messages.forEach((message, index) => {
    nodes.push(...at(position => position === index));
    if (message.role === "user") nodes.push(el("div", {className: "user", textContent: message.text}),
      el("div", {className: "actions right"}, copyButton(message.text), message.changeable && !busy ? el("button", {className: "act",
        textContent: "Edit", onclick: () => editMessage(index)}) : null));
    else if (message.role === "tool" && (message.error || !["propose_run", "propose_study", "propose_lookup", "teach", "make_quiz", "write_quiz"].includes(
      message.name)))
      nodes.push(toolLine(message.name, message.error));
    else if (message.role === "assistant" && message.text) nodes.push(el("div",
      {className: "assistant"}, ...markdown(message.text), message.check ? el("p", {
        className: message.check.status === "supported" ? "note good" : "note error",
        textContent: message.check.text}) : null), el("div", {className: "actions"}, copyButton(message.text),
      index === chat.messages.length - 1 && !busy && asked(index) >= 0 ? el("button", {className: "act", textContent: "Try again",
        title: "Ask the same question again; the new answer replaces this one", onclick: guard(() => again(asked(index)))}) : null));
  });
  nodes.push(...at(position => position >= chat.messages.length));
  nodes.push(...chat.datasets.filter(item => item.preparation).map(preparationCard));
  if (!nodes.length) nodes.push(welcome());
  if (chat.answering && !busy) nodes.push(el("div", {className: "note", textContent: "The model is answering ..."}));
  $("log").replaceChildren(...nodes);
  clearTimeout(poll);
  // the slow repetition shows what another window or the terminal does in this chat
  if (!busy) poll = setTimeout(guard(refresh), chat.answering || working() ? 700 : 4000);
}

// the last message of the user before a place, or -1 if it cannot be sent again
function asked(place) {
  const index = chat.messages.findLastIndex((message, at) => at <= place && message.role === "user");
  return index >= 0 && chat.messages[index].changeable ? index : -1;
}

async function again(index, text) {
  if (busy) return;
  if (!chat.model) { await manageModels(); return; }
  const answer = await api("POST", chatPath("rewind"), {message: index});
  chat = answer.chat;
  await send(text ?? answer.text);
}

function editMessage(index) {
  const text = el("textarea", {value: chat.messages[index].text, rows: 6, "aria-label": "Message"});
  const later = chat.messages.slice(index + 1).some(message => message.role === "user");
  dialog("Edit your message", el("form", {onsubmit: guard(async event => {
    event.preventDefault();
    if (!text.value.trim()) return;
    close();
    await again(index, text.value); })}, text, el("p", {className: "note", textContent: (later ? "All messages after this one " +
    "are removed. " : "The answer is replaced. ") + "Datasets, documents and finished runs stay."}),
  el("div", {className: "row"}, el("button", {textContent: "Send", className: "primary"}),
    el("button", {type: "button", textContent: "Cancel", onclick: close}))));
  text.focus();
}

const active = run => run.status === "running" || run.status === "checking";

async function refresh() {
  if (busy) return;
  if (document.hidden) { poll = setTimeout(guard(refresh), 4000); return; }
  const id = chat.id;
  let next;
  try { next = await api("GET", chatPath()); } catch (error) {
    clearTimeout(poll);
    poll = setTimeout(guard(refresh), 4000);                           // such as after the computer has slept
    lost = true;
    throw error;
  }
  if (lost) { lost = false; banner(); }
  if (chat.id !== id || busy) return;
  const changed = JSON.stringify(next) !== JSON.stringify(chat), before = chat;
  chat = next;
  if (next.runs.some(run => run.status === "ok" && before.runs.some(old => old.id === run.id && active(old))))
    afterRun().catch(() => {});                                // a question must never disturb the work
  if (changed) render();
  else poll = setTimeout(guard(refresh), chat.answering || working() ? 700 : 4000);
}

// ---- feedback: a small question that can be ignored, and never a dialog

async function afterRun() {
  if ($("feedback").hidden && (await api("POST", "feedback", {})).ask) showFeedback();
}

function showFeedback() {
  const place = $("feedback"), hide = () => { place.hidden = true; place.replaceChildren(); };
  const rate = rating => guard(async () => {
    const answer = await api("POST", "feedback", {rating});
    const text = el("textarea", {rows: 2, maxLength: 2000, placeholder: "What should we keep or improve? (optional)",
      "aria-label": "What should we keep or improve?"});
    const link = el("a", {href: answer.address, target: "_blank", rel: "noopener noreferrer", className: "button",
      textContent: "Continue on GitHub", onclick: () => setTimeout(hide, 500)});
    text.oninput = () => {
      while (encodeURIComponent(text.value).length > 6000) text.value = [...text.value].slice(0, -20).join("");
      link.href = answer.address + (text.value.trim() ? "&comment=" + encodeURIComponent(text.value.trim()) : "");
    };
    place.replaceChildren(text, el("p", {className: "note", textContent: answer.note}),
      el("div", {className: "row"}, link, el("button", {textContent: "Close", onclick: hide})));
    text.focus();
  });
  place.replaceChildren(el("div", {className: "row"}, el("span", {textContent: "How well does PAMI work for you?"}),
    ...["bad", "fine", "good"].map(rating => el("button", {textContent: rating[0].toUpperCase() + rating.slice(1), onclick: rate(rating)})),
    el("span", {className: "space"}), el("button", {className: "quiet", textContent: "Not now", onclick: hide}),
    el("button", {className: "quiet", textContent: "Do not ask again",
      onclick: guard(async () => { await api("POST", "feedback", {never: true}); hide(); })})));
  place.hidden = false;
}

function welcome() {
  return el("div", {className: "assistant"}, el("h3", {textContent: "Find patterns in your data, or learn how it works"}),
    el("p", {textContent: "Add a dataset and say what you want to learn from it. The language model advises you, " +
      "PAMI computes the patterns on this computer, and you can save them to a file."}),
    el("p", {textContent: "Do you know the application behind the data? Add your files, a folder or a zip file as domain " +
      "knowledge. The explanations then say what the items mean, and where that is written."}),
    el("p", {textContent: "New to pattern mining, or teaching it? Open a lesson, take a quiz, or add a PDF or Word file " +
      "and ask for questions on it. Lessons and quizzes on the five topics need no language model."}),
    el("div", {className: "row"}, el("button", {textContent: "Add file", onclick: () => $("file").click()}),
      el("button", {textContent: "Domain knowledge", onclick: knowledgeDialog}),
      el("button", {textContent: "Learn", onclick: guard(learnDialog)}),
      el("button", {textContent: "Try an example dataset", onclick: guard(async () => {
        chat = await api("POST", chatPath("example"), {}); render(); })}),
      el("button", {textContent: "Choose a language model", onclick: guard(manageModels)})));
}

async function send(text) {
  if (busy || !text.trim()) return;
  if (!chat.model) { await manageModels(); return; }
  busy = true;
  banner();
  clearTimeout(poll);
  render();
  const live = el("div", {className: "assistant"}), status = el("div", {className: "note", textContent: "Waiting ..."});
  if (![chat.messages, chat.runs, chat.studies, chat.lessons, chat.quizzes, chat.lookups].some(list => list.length)) $("log").replaceChildren();
  $("log").append(el("div", {className: "user", textContent: text}), live, status);
  $("log").scrollTop = $("log").scrollHeight;
  $("send").textContent = "Stop";
  let written = "", problem = null, part = el("div");
  live.append(part);
  try {
    const response = await request("POST", chatPath("messages"), {text});
    const reader = response.body.getReader(), decoder = new TextDecoder();
    for (let rest = "", done = false; !done;) {
      const block = await reader.read();
      done = block.done;
      rest += decoder.decode(block.value || new Uint8Array(), {stream: !done});
      const lines = rest.split("\n");
      rest = lines.pop();
      const near = $("log").scrollHeight - $("log").scrollTop - $("log").clientHeight < 80;
      for (const event of lines.filter(Boolean).map(line => JSON.parse(line))) {
        if (event.type === "text") { written += event.text; status.textContent = ""; }
        else if (event.type === "restart") { written = ""; part.replaceChildren(); }
        else if (event.type === "status") status.textContent = event.text + " ...";
        else if (event.type === "notice") live.before(el("div", {className: "note", textContent: event.text}));
        else if (event.type === "tool") {
          part.replaceChildren(...markdown(written));
          live.append(toolLine(event.name), part = el("div"));
          written = "";
          status.textContent = "Working ...";
        } else if (event.type === "error") problem = new Error(event.text);
      }
      part.replaceChildren(...markdown(written));
      if (near) $("log").scrollTop = $("log").scrollHeight;
    }
  } catch (error) { problem = error; }
  busy = false;
  $("send").textContent = "Send";
  chat = await api("GET", chatPath());
  render();
  await loadState();
  if (problem) {
    if (!$("text").value) $("text").value = text;
    if (!problem.permission) throw problem;
    if (await ask("Send this chat to another computer?", `This model does not run on your computer. Your messages ` +
      `and saved notes, the description of the section of this chat, the names, columns and statistics of your datasets, and the patterns that the model asks ` +
      `for, with the names of their items, will be sent to ${problem.permission}. The rows of your datasets are not ` +
      `sent. The terms and the privacy policy of that service apply.` + (problem.documents.length ? "\n\nPassages of " +
      `your documents (${problem.documents.join(", ")}) that fit your questions are sent as well. Allow this only if ` +
      "you may share these documents." : ""), "Allow and send")) {
      await api("POST", `connections/${chat.model.connection}/permission`,
        {allow: true, documents: problem.documents.length > 0});
      $("text").value = "";
      return send(text);
    }
    return;
  }
  $("log").scrollTop = $("log").scrollHeight;
}

// ---- files: datasets and documents

const addFile = (file, as = "") => withPackage(() =>
  api("POST", chatPath(`files?name=${encodeURIComponent(file.name)}&as=${as}`), file, true));

async function withPackage(send) {
  try { return await send(); } catch (error) {
    if (!error.package) throw error;
    if (!await ask("Install a package?", `PAMI needs the free Python package ${error.package} to read a PDF. It is ` +
      "installed with pip from PyPI into the Python of PAMI.", "Install")) throw error;
    banner(`Installing ${error.package} ...`);
    await api("POST", `package/${error.package}`, {});
    return send();
  }
}

// What the user knows about the data: files, a folder, a zip file or a link. PAMI cannot know the application.
let knowledgeFor = null;                                               // the section that receives the files, or null

// The buttons and the field with which files or a link are added to a chat, or to a section.
function sources(section, done) {
  const link = el("input", {type: "url", placeholder: "https://", "aria-label": "Address of a page"}), problem = el("p", {className: "error"});
  const choose = id => () => { knowledgeFor = section; close(); $(id).click(); };
  const add = async event => {
    event.preventDefault();
    problem.textContent = "Reading ...";
    try {
      const answer = await withPackage(() => api("POST", section ? `sections/${section.id}/knowledge` : chatPath("knowledge"),
        {source: link.value.trim()}));
      if (section) await afterSection(); else { chat = answer; redraw(); }
      done();
    } catch (error) { problem.textContent = error.message; }
  };
  return [el("div", {className: "row"}, el("button", {type: "button", textContent: "Files or a zip file", className: "primary",
    onclick: choose("knowledge")}), el("button", {type: "button", textContent: "A folder", onclick: choose("folder")})),
  el("form", {className: "row", onsubmit: add}, link, el("button", {textContent: "Add the link"})), problem];
}

function knowledgeDialog() {
  const section = sectionOf(chat.section);
  const problem = el("p", {className: "error"}), run = chat.runs.filter(item => item.status === "ok" && item.patterns).at(-1);
  dialog("Domain knowledge: what do the items mean?", el("div", {className: "stack"},
    el("p", {textContent: "PAMI finds the patterns, but it cannot know what your data are about. Give it a source, and the " +
      "explanations will say what the items mean and where that is written."}),
    el("ul", {}, el("li", {textContent: "a table with one row per item, such as a price list or a code book (csv, xlsx, json);"}),
      el("li", {textContent: "documents about your application (PDF, Word, PowerPoint, web pages, text), subtitles of a video, " +
        "or pictures with text;"}), el("li", {textContent: "a folder or a zip file with any of these, or a link."})),
    ...sources(null, close),
    section ? el("p", {}, `These files are for this chat. Files for all chats of "${section.name}" belong to the section. `,
      el("button", {textContent: "Add to the section", onclick: () => sectionDialog(section)}))
      : el("p", {className: "note", textContent: "Do several chats need the same files? Make a section, and add the files there."}),
    chat.documents.length ? el("div", {className: "stack"}, el("h2", {textContent: "Already known in this chat"}), ...chat.documents.map(item =>
      el("div", {className: "row"}, el("div", {}, `${item.id} ${item.name}`, el("div", {className: "note", textContent:
        item.origin ? "from the section" : "in this chat only"})), el("span", {className: "space"}),
      el("button", {textContent: "Show", onclick: () => showDocument(item)})))) : null,
    problem,
    run ? el("div", {className: "stack"}, el("p", {className: "note", textContent: "No source? PAMI can look the items up in " +
      "Wikipedia. You see the search terms before anything is sent."}), el("div", {className: "row"},
      el("button", {textContent: `Look up the items of ${run.id}`, onclick: async () => {
        try { chat = await api("POST", chatPath(`runs/${run.id}/lookup`), {}); close(); render();
          $("log").scrollTop = $("log").scrollHeight;
        } catch (error) { problem.textContent = error.message; }}}))) : null,
    el("div", {className: "row"}, el("button", {textContent: "Close", onclick: close}))));
}

function lookupCard(item) {
  const typed = drafts[`${chat.id} ${item.id}`] ||= {};                // a new drawing must not bring an emptied term back
  const fields = Object.entries(item.terms).map(([name, words]) => [name, el("input", {value: name in typed ? typed[name] : words,
    oninput: event => { typed[name] = event.target.value; },
    disabled: item.status !== "proposed", "aria-label": `Search terms for ${name}`})]);
  const problem = el("p", {className: "error"}), box = el("div", {className: "card", "data-item": item.id},
    el("h2", {textContent: `${item.id}: look up ${fields.length} item${fields.length === 1 ? "" : "s"} in Wikipedia (${item.language})`}));
  if (item.status !== "proposed") {
    const source = chat.documents.find(one => one.id === item.document);
    box.append(el("p", {className: "note", textContent: item.status === "declined" ? "Declined; nothing was sent."
      : source ? `${source.passages} articles were found; they are kept as ${source.id}.` +
        (item.missing.length ? ` Nothing was found for ${item.missing.join(", ")}.` : "") : "No article was found."}));
    return box;
  }
  const act = (action, body) => async event => {
    event.target.disabled = true;
    problem.textContent = "";
    try { chat = await api("POST", chatPath(`lookups/${item.id}/${action}`), body()); redraw(); }
    catch (error) { problem.textContent = error.message; event.target.disabled = false; }
  };
  box.append(el("p", {textContent: "Only these search terms will be sent to Wikipedia. Change them, or empty a field to leave " +
    "an item out. An article may be about another meaning of a word."}),
    el("div", {className: "fields"}, ...fields.map(([name, input]) => el("label", {}, name, input))), problem,
    el("div", {className: "row"}, el("button", {textContent: "Send these terms", className: "primary",
      onclick: act("start", () => ({terms: Object.fromEntries(fields.map(([name, input]) => [name, input.value]))}))}),
      el("button", {textContent: "Do not send", onclick: act("decline", () => ({}))})));
  return box;
}

function showDocument(item) {
  dialog(`${item.id} ${item.name}`, el("div", {className: "stack"},
    el("p", {textContent: `${item.characters.toLocaleString()} characters, from ${item.begins} to ${item.ends}.`}),
    item.columns ? el("p", {textContent: `A table with the columns ${item.columns.join(", ")}.`}) : null,
    item.address ? el("p", {textContent: item.address}) : null,
    el("p", {className: "note", textContent: "The language model is not trained with it. It searches the document and reads " +
      "the passages that fit your question, so that it can name the page."}),
    el("div", {className: "row"},
      el("button", {textContent: "Make questions from it", className: "primary", onclick: () => { close(); $("text").value =
        `Make 5 questions of different kinds from ${item.name}.`; $("text").focus(); }}),
      item.origin ? el("button", {textContent: "Open its section", onclick: () => sectionDialog(sectionOf(chat.section))})
        : el("button", {textContent: "Remove", onclick: guard(async () => {
          chat = await api("DELETE", chatPath(`documents/${item.id}`)); close(); redraw(); })}),
      el("button", {textContent: "Close", onclick: close}))));
}

// ---- lessons and quizzes

const choices = (list, value) => el("select", {}, ...list.map(([key, text]) =>
  el("option", {value: key, textContent: text, selected: key === value})));

async function learnDialog() {
  const learner = await api("GET", "learner"), {topics, levels, formats} = state.teaching;
  const topic = choices(Object.entries(topics).map(([key, item]) => [key, item.title]), chat.topic);
  const level = choices(levels.map(name => [name, name]), learner.preferences.level || levels[0]);
  const algorithm = el("select"), data = el("select"), number = el("input", {type: "number", min: 1, max: 50, value: 5});
  const fill = () => {
    const item = topics[topic.value];
    algorithm.replaceChildren(...item.algorithms.map(name => el("option", {value: name, textContent: name})));
    data.replaceChildren(el("option", {value: "", textContent: "The example of the lesson"}), ...chat.datasets.filter(
      set => [item.database, "transactional or temporal"].includes(set.profile.kind)).map(set => el("option",
      {value: set.id, textContent: `${set.id} ${set.name} (its first 20 transactions)`})));
  };
  topic.onchange = fill;
  fill();
  const kinds = Object.entries(formats).map(([key, text]) => [key, el("input", {type: "checkbox",
    checked: !learner.preferences.formats || learner.preferences.formats.includes(key)}), text]);
  const open = make => guard(async () => { chat = await make(); close(); render(); await loadState(); showLast(); });
  dialog("Learn pattern mining", el("div", {className: "stack"},
    el("div", {className: "fields"}, el("label", {}, "Topic", topic), el("label", {}, "Level", level),
      el("label", {}, "Algorithm", algorithm), el("label", {}, "Data", data)),
    el("div", {className: "row"}, el("button", {textContent: "Open the lesson", className: "primary", onclick: open(() =>
      api("POST", chatPath("lessons"), {topic: topic.value, level: level.value, algorithm: algorithm.value,
        dataset: data.value}))})),
    el("h2", {textContent: "Or take a quiz on this topic"}),
    el("div", {className: "fields"}, el("label", {}, "Questions", number)),
    el("div", {className: "fields"}, ...kinds.map(([, box, text]) => el("label", {className: "check"}, box, text))),
    el("div", {className: "row"}, el("button", {textContent: "Open the quiz", onclick: open(() => {
      const chosen = kinds.filter(([, box]) => box.checked).map(([key]) => key);
      return api("POST", chatPath("quizzes"), {topic: topic.value, level: level.value, questions: Number(number.value),
        formats: chosen.length === kinds.length ? null : chosen}); })}),
    el("button", {textContent: "Close", onclick: close}))));
}

function showLast() {
  const cards = $("log").querySelectorAll(".card");
  if (cards.length) cards[cards.length - 1].scrollIntoView({block: "start"});
}

async function saveAs(item, format, solutions = false) {
  const response = await request("GET", chatPath(`${{L: "lessons", S: "studies"}[item.id[0]] || "quizzes"}/${item.id}/export?format=` +
    `${format}&solutions=${solutions}`));
  const name = decodeURIComponent((response.headers.get("Content-Disposition") || "").split("''")[1] || `${item.id}.${format}`);
  const link = el("a", {href: URL.createObjectURL(await response.blob()), download: name});
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}

function saveMenu(item, options) {
  const menu = el("select", {"aria-label": "Save as"}, el("option", {value: "", textContent: "Save as ..."}),
    ...options.map(([value, text]) => el("option", {value, textContent: text})));
  menu.onchange = guard(async () => {
    const [format, solutions] = menu.value.split(" ");
    menu.value = "";
    if (!format) return;
    if (item.id[0] === "Q" && !item.results && !item.revealed && (solutions || format === "gift")) {
      if (!await ask("Save the solutions?", "You have not answered this quiz yet, and the file shows the solutions.",
        "Save")) return;
      chat = await api("PATCH", chatPath(`quizzes/${item.id}`), {reveal: true});
      item.revealed = true;
    }
    await saveAs(item, format, solutions === "solutions");
  });
  return menu;
}

function lessonCard(item) {
  const last = item.steps.length - 1, step = item.steps[item.step];
  const go = to => guard(async () => { chat = await api("PATCH", chatPath(`lessons/${item.id}`), {step: to}); render();
    const node = document.querySelector(`[data-item="${item.id}"]`); if (node) node.scrollIntoView({block: "start"}); });
  return el("div", {className: "card lesson", "data-item": item.id},
    el("div", {className: "note", textContent: `Lesson ${item.id}, ${item.title}, ${item.level}: step ${item.step + 1} of ` +
      `${last + 1}`}),
    el("progress", {max: last + 1, value: item.step + 1, "aria-label": "Progress of the lesson"}),
    el("h2", {textContent: step.title}), el("div", {}, ...markdown(step.text)),
    el("div", {className: "row"}, el("button", {textContent: "Back", disabled: item.step === 0, onclick: go(item.step - 1)}),
      item.step < last ? el("button", {textContent: "Next", className: "primary", onclick: go(item.step + 1)})
        : el("button", {textContent: "Test yourself", className: "primary", onclick: guard(async () => {
          chat = await api("POST", chatPath("quizzes"), {topic: item.topic, level: item.level}); render(); showLast(); })}),
      el("button", {textContent: "Ask about this step", onclick: () => { $("text").value =
        `About step ${item.step + 1} of ${item.id} (${step.title}): `; $("text").focus(); }}),
      el("span", {className: "space"}),
      saveMenu(item, [["docx", "Word handout"], ["html", "Web page, to print"], ["ipynb", "Notebook"], ["md", "Markdown"]])));
}

const quizAnswers = {};

function quizCard(item) {
  const key = `${chat.id} ${item.id}`, open = !item.results;
  const answers = quizAnswers[key] ||= item.questions.map(() => null);
  const letter = index => String.fromCharCode(97 + index);
  const field = (question, number) => {
    const set = value => { answers[number] = value; }, name = `${item.id}-${number}`, now = answers[number];
    const pick = (type, options, chosen, change) => el("div", {className: "options"}, ...options.map((text, index) =>
      el("label", {className: "check"}, el("input", {type, name, checked: chosen(index), onchange: event =>
        change(index, event.target.checked)}), el("span", {}, `${letter(index)}) `, ...inline(text)))));
    const places = (rows, options, label) => el("div", {className: "options"}, ...rows.map((row, index) => {
      const select = choices([["", "choose ..."], ...options.map((text, i) => [String(i), `${letter(i)}) ${text}`])],
        now && now[index] !== null && now[index] !== undefined ? String(now[index]) : "");
      select.onchange = () => { const list = answers[number] || rows.map(() => null);
        list[index] = select.value === "" ? null : Number(select.value); set(list); };
      return el("label", {}, label(row, index), select);
    }));
    if (question.kind === "choice") return pick("radio", question.options, index => now === index, index => set(index));
    if (question.kind === "truefalse") return pick("radio", ["True", "False"], index => now === (index === 0),
      index => set(index === 0));
    if (question.kind === "choices") return pick("checkbox", question.options, index => (now || []).includes(index),
      (index, on) => { const rest = (answers[number] || []).filter(i => i !== index); set(on ? [...rest, index] : rest); });
    if (question.kind === "match") return places(question.left, question.right, (row, index) => `${index + 1}. ${row}`);
    if (question.kind === "order") return places(question.options, question.options, (_, index) => `Position ${index + 1}`);
    return el(question.kind === "open" ? "textarea" : "input", {value: now || "", rows: 3, "aria-label": "Your answer",
      placeholder: question.kind === "number" ? "A number" : "Your answer", oninput: event => set(event.target.value)});
  };
  const given = (question, answer) => answer === null || answer === "" ? "no answer" : question.kind === "truefalse" ?
    (answer ? "True" : "False") : Array.isArray(answer) ? answer.map((value, index) => (question.kind === "match" ?
      index + 1 : "") + (value === null ? "?" : letter(value))).join(", ") : question.kind === "choice" ? letter(answer) : answer;
  const outcome = (question, number) => {
    const result = item.results[number], open = result.points === null;
    const text = open ? "Compare with the model answer" : result.right ? "Right" : result.points ? "Partly right" : "Not right";
    return el("div", {className: "outcome"}, el("p", {className: open ? "note" : result.right ? "good" : "error",
      textContent: `${text}. Your answer: ${given(question, item.answers[number])}`}), ...markdown(result.solution),
    open ? el("div", {className: "row"}, "How well does yours agree?", ...[[1, "Well"], [0.5, "Partly"], [0, "Not"]].map(
      ([points, label]) => el("button", {textContent: label, onclick: guard(async () => { chat = await api("PATCH",
        chatPath(`quizzes/${item.id}`), {question: number + 1, points}); render(); })}))) : null);
  };
  return el("div", {className: "card quiz", "data-item": item.id}, el("h2", {textContent: `${item.id} ${item.title}`}),
    el("div", {className: "note", textContent: open ? `${item.questions.length} questions` : item.summary}),
    ...item.questions.map((question, number) => el("div", {className: "question"},
      el("div", {className: "note", textContent: `Question ${number + 1}: ${state.teaching.formats[question.kind]}` +
        (question.computed ? "" : " (written by the language model)")}),
      ...markdown(question.prompt), !open && question.options ? el("div", {}, ...question.options.map((text, index) =>
        el("div", {}, `${letter(index)}) ${text}`))) : null, !open && question.right ? el("div", {}, ...question.right.map(
        (text, index) => el("div", {}, `${letter(index)}) ${text}`))) : null,
      open ? field(question, number) : outcome(question, number))),
    el("div", {className: "row"},
      open ? el("button", {textContent: "Check my answers", className: "primary", onclick: guard(async () => {
        const empty = answers.filter(answer => answer === null || answer === "").length;
        if (empty && !await ask("Check now?", `${empty} question${empty > 1 ? "s have" : " has"} no answer.`, "Check")) return;
        chat = await api("POST", chatPath(`quizzes/${item.id}/answers`), {answers});
        delete quizAnswers[key]; render(); await loadState();
        document.querySelector(`[data-item="${item.id}"]`).scrollIntoView({block: "start"}); })})
        : el("button", {textContent: "Discuss it", className: "primary", onclick: guard(() =>
          send(`Explain what was not right in quiz ${item.id}, and tell me what to practise next.`))}),
      !open && state.teaching.topics[item.topic] ? el("button", {textContent: "Another quiz", onclick: guard(async () => {
        chat = await api("POST", chatPath("quizzes"), {topic: item.topic, level: item.level,
          questions: item.questions.length}); render(); showLast(); })}) : null,
      el("span", {className: "space"}),
      saveMenu(item, [["docx", "Word: questions"], ["docx solutions", "Word: solutions"], ["html", "Web page: questions"],
        ["html solutions", "Web page: solutions"], ["gift", "Moodle (GIFT)"], ["md", "Markdown"]])));
}

async function showProgress(found) {
  found = found && found.advice ? found : await api("GET", "learner");
  const {levels, formats} = state.teaching, wishes = found.preferences;
  const level = choices(levels.map(name => [name, name]), wishes.level || levels[0]);
  const language = el("input", {value: wishes.language || "", placeholder: "For example: Japanese"});
  const style = el("input", {value: wishes.style || "", placeholder: "For example: examples from medicine"});
  const kinds = Object.entries(formats).map(([key, text]) => [key, el("input", {type: "checkbox",
    checked: !wishes.formats || wishes.formats.includes(key)}), text]);
  const rows = Object.entries(found.results).flatMap(([topic, concepts]) => Object.entries(concepts).map(([name, [asked,
    points]]) => el("tr", {}, el("td", {textContent: (state.teaching.topics[topic] || {title: topic}).title}),
    el("td", {textContent: name}), el("td", {className: "number", textContent: `${Math.round(points * 100) / 100} of ${asked}`}))));
  dialog("Progress", el("div", {className: "stack"}, ...found.advice.map(text => el("p", {textContent: text})),
    rows.length ? el("div", {className: "scroll"}, el("table", {}, el("thead", {}, el("tr", {},
      ...["Topic", "Concept", "Points"].map(text => el("th", {textContent: text})))), el("tbody", {}, ...rows))) : null,
    el("h2", {textContent: "How do you want to learn?"}),
    el("div", {className: "fields"}, el("label", {}, "Level", level), el("label", {}, "Language of the model", language),
      el("label", {}, "Other wishes", style)),
    el("div", {className: "fields"}, ...kinds.map(([, box, text]) => el("label", {className: "check"}, box, text))),
    el("p", {className: "note", textContent: "This is kept on this computer. The language model reads it when it teaches."}),
    el("div", {className: "row"}, el("button", {textContent: "Save", className: "primary", onclick: guard(async () => {
      const chosen = kinds.filter(([, box]) => box.checked).map(([key]) => key);
      await api("PATCH", "learner", {level: level.value, language: language.value, style: style.value,
        formats: chosen.length === kinds.length ? [] : chosen}); close(); })}),
    el("button", {textContent: "Delete all", onclick: guard(async () => {
      await api("DELETE", "learner"); close(); })}), el("button", {textContent: "Close", onclick: close}))));
}

// ---- datasets

const upload = guard(async (files, as = "", section = null) => {
  const skipped = [];
  for (const file of files) {
    if (file.size > state.maxUpload) throw new Error(`${file.name} is larger than the limit of ` +
      `${state.maxUpload / 2 ** 20} MB; start PAMI.gui with a larger --max-upload.`);
    banner(`Reading ${file.name} ...`);
    const known = chat.documents.length;
    try {
      if (section) await withPackage(() => api("POST", `sections/${section.id}/files?name=${encodeURIComponent(file.name)}`, file, true));
      else chat = await addFile(file, as);
    } catch (error) {
      if (!section) redraw();                                          // the files before this one have been added
      if (!as || files.length === 1) throw error;                      // one unreadable file of a folder stops nothing
      skipped.push(`${file.name}: ${error.message}`);
    }
    if (!as && chat.documents.length > known && chat.documents.at(-1).columns) skipped.push(
      `${file.name} was read as a description of the items of your data, not as a dataset.`);
  }
  banner(skipped.slice(0, 5).join(" "), ...(skipped.length ? [el("button", {textContent: "Close", onclick: () => banner()})] : []));
  if (section) { await afterSection(); sectionDialog(sectionOf(section.id)); }
  redraw();
});

function preparationCard(item) {
  const plan = item.preparation, step = plan.next, path = chatPath(`datasets/${item.id}/preparation`);
  const answer = approve => guard(async () => {
    try { chat = await api("PATCH", path, {step: step.name, approve}); banner(); }
    finally { chat = await api("GET", chatPath()); redraw(); }
    $("log").scrollTop = $("log").scrollHeight;
    (document.querySelector(".card.step button") || $("text")).focus();            // for users of the keyboard
  });
  return el("div", {className: "card step"}, el("h2", {textContent: `Preparation of ${item.id}: ${item.name}`}),
    el("div", {className: "note", textContent: `The table becomes a ${plan.target} database. ` +
      "Your file is not changed."}),
    el("p", {}, el("strong", {textContent: `Step ${step.number}, ${step.name}: `}), step.summary),
    step.required ? el("p", {className: "note", textContent: "The preparation needs this step."}) : null,
    el("div", {className: "row"}, el("button", {textContent: "Approve", className: "primary", onclick: answer(true)}),
      el("button", {textContent: step.required ? "Refuse and end" : "Refuse", onclick: answer(false)}),
      el("span", {className: "space"}), el("button", {textContent: "Stop the preparation", onclick: guard(async () => {
        chat = await api("DELETE", path); render(); })})));
}

function prepareDialog(item) {
  const choose = (names, first) => el("select", {}, el("option", {value: "", textContent: first}),
    ...names.map(name => el("option", {value: name, textContent: name})));
  const target = el("select", {}, ...Object.entries(state.targets).map(([name, about]) =>
    el("option", {value: name, textContent: `${name}: ${about}`})));
  const header = el("select", {}, el("option", {value: "", textContent: "names of the columns"}),
    el("option", {value: "no", textContent: "data, no names"}));
  header.onchange = () => {
    for (const role of ["transaction", "item", "time", "quantity", "price"])
      inputs[role].replaceChildren(el("option", {value: "", textContent: "recognise it"}), ...item.profile.columns.map(
        (name, place) => header.value ? `column ${place + 1}` : name).map(name =>
        el("option", {value: name, textContent: name})));
  };
  const inputs = {header, layout: choose(state.layouts, "recognise it")}, problem = el("p", {className: "error"});
  for (const role of ["transaction", "item", "time", "quantity", "price"])
    inputs[role] = choose(item.profile.columns, "recognise it");
  dialog(`Prepare ${item.id} ${item.name}`, el("p", {className: "note", textContent: "PAMI turns the table into a " +
    "database in steps, and you approve every step. Name a column only if it is not recognised."}),
  el("div", {className: "stack"}, el("label", {}, "Kind of database", target), el("div", {className: "fields"},
    ...Object.entries(inputs).map(([name, input]) =>
      el("label", {}, name === "header" ? "first line" : name, input))), problem,
  el("div", {className: "row"}, el("button", {textContent: "Prepare", className: "primary", onclick: async () => {
    try {
      chat = await api("POST", chatPath(`datasets/${item.id}/preparation`), {target: target.value,
        options: Object.fromEntries(Object.entries(inputs).map(([name, input]) => [name, input.value]))});
      close();
      render();
      $("log").scrollTop = $("log").scrollHeight;
    } catch (error) { problem.textContent = error.message; }
  }}), el("button", {textContent: "Cancel", onclick: close}))));
}

async function showDataset(item) {
  const {lines} = await api("GET", chatPath(`datasets/${item.id}`)), facts = item.profile;
  const kind = el("select", {}, ...[...new Set([facts.kind, ...state.kinds])].map(name =>
    el("option", {value: name, textContent: name, selected: name === facts.kind})));
  const shown = facts.separator === "\t" ? "\\t" : facts.separator, sep = el("input", {value: shown});
  dialog(`${item.id} ${item.name}`,
    el("p", {textContent: "transactions" in facts ? `${facts.transactions} transactions, ${facts.items} items, ` +
      `${facts.averageLength} items per transaction on average` : facts.kind === "table"
      ? `A table with ${facts.rows} rows, ${facts.missingCells || 0} empty cells and ${facts.repeatedRows || 0} repeated rows. ` +
        "It must be prepared before a run." : `${facts.lines || ""} lines`}),
    el("pre", {textContent: lines.join("\n")}),
    el("p", {className: "note", textContent: "Change the kind if PAMI has not recognised it. A file of neighbours or " +
      "weights is auxiliary. Remove deletes the copy of the dataset; the patterns of its runs stay until the chat is " +
      "deleted."}),
    el("div", {className: "fields"}, el("label", {}, "Kind", kind), el("label", {}, "Separator (\\t is a tab)", sep)),
    el("div", {className: "row"},
      facts.kind === "table" ? el("button", {textContent: "Prepare", className: "primary",
        onclick: () => prepareDialog(item)}) : null,
      el("button", {textContent: "Apply", className: "primary", onclick: guard(async () => {
        close();
        chat = await api("PATCH", chatPath(`datasets/${item.id}`), {kind: kind.value === facts.kind ? undefined : kind.value,
          sep: sep.value.replaceAll("\\t", "\t") || null});
        redraw(); })}),
      el("button", {textContent: "Remove", onclick: guard(async () => {
        close(); chat = await api("DELETE", chatPath(`datasets/${item.id}`)); redraw(); })}),
      el("button", {textContent: "Close", onclick: close})));
}

// ---- runs and patterns

function parameterFields(run, values) {
  const field = (name, value, hint) => el("label", {}, name, el("input", {value, placeholder: hint || "",
    oninput: event => { values[name] = event.target.value; }}));
  return el("div", {className: "fields"},
    ...Object.entries(run.parameters).map(([name, value]) => field(name, values[name] ?? value)),
    ...Object.entries(run.optional).filter(([name]) => !(name in run.parameters)).map(([name, value]) =>
      field(name, values[name] ?? "", value === "required" ? "required" : `default: ${value}`)));
}

function card(run) {
  const box = el("div", {className: "card", id: `run-${run.id}`}, el("h2", {textContent: `${run.id}: ${run.name}`}),
    el("div", {className: "note", textContent: `${run.family} in ${run.dataset}`}));
  if (run.reason) box.append(el("p", {textContent: run.reason}));
  if ((run.request || []).length) {
    const said = {expressed: "in this run", result: "applied to the patterns after the run", "not expressed": "NOT in this run"};
    box.append(el("div", {className: "note", textContent: "What you asked for:"}), el("ul", {}, ...run.request.map(row => {
      const text = `\u201c${row.quote}\u201d: ${said[row.status] || `different, ${row.name} = ${row.used}`}`;
      return el("li", {}, ["expressed", "result"].includes(row.status) ? text : el("strong", {className: "error", textContent: text}));
    })));
  }
  const advice = Object.entries(run.advice || {});
  if (advice.length && run.status === "proposed") box.append(el("ul", {className: "note"}, ...advice.map(([name, item]) =>
    el("li", {textContent: `${name} = ${item.value}, from ${item.source}: ${item.reason}`}))));
  if (run.status === "ok" || active(run))
    box.append(el("p", {className: "note", textContent: Object.entries(run.parameters)
      .map(([name, value]) => `${name} = ${value}`).join(", ")}));
  if (active(run)) {
    box.append(el("div", {className: "row"}, run.status === "running" ? "Running ..." : "Checking the result ...",
      el("button", {textContent: "Stop", onclick: guard(() => api("POST", chatPath(`runs/${run.id}/cancel`), {}))})));
  } else if (run.status === "ok") {
    const check = (run.check || {}).status;
    box.append(el("p", {}, `${run.patterns} patterns in ${run.runtime} s. `,
      check === "validated" ? el("span", {className: "good", textContent: "The result agrees with the definition."})
        : check === "failed" ? el("strong", {className: "error", textContent: "The result does not agree with the " +
          "definition of the patterns; do not rely on it."}) : null,
      run.fulfilled ? ` ${run.fulfilled.kept} of them satisfy your conditions on the patterns.` : null));
    const key = chat.id + run.id + JSON.stringify([run.significance || null, chat.documents.map(item => item.id)]);         // a test adds a measure
    if (run.patterns) box.append(tables[key] ||= patternTable(run));
    const others = chat.runs.filter(other => other.status === "ok" && other.id !== run.id);
    if (others.length) {
      const other = el("select", {"aria-label": "Compare with"}, el("option", {value: "", textContent: "Compare with ..."}),
        ...others.map(item => el("option", {value: item.id, textContent: `${item.id}: ${item.name} in ${item.dataset}`})));
      other.onchange = guard(async () => {
        const name = other.value;
        other.value = "";
        if (name) showText(`${run.id} and ${name}`, await api("GET", chatPath(`runs/${run.id}/compare?other=${name}`)));
      });
      box.append(el("div", {className: "row"}, other));
    }
  } else {
    if (run.message) box.append(el("p", {className: "error", textContent: run.message}));
    else if (run.status !== "proposed") box.append(el("p", {className: "error", textContent: `Ended: ${run.status}`}));
    const values = drafts[chat.id + run.id] ||= {};
    box.append(parameterFields(run, values));
    const seconds = el("input", {type: "number", min: 1, value: values["#seconds"] ?? run.seconds,
      oninput: event => { values["#seconds"] = event.target.value; }});
    const memory = el("input", {type: "number", min: 64, value: values["#memory"] ?? run.memoryMB,
      oninput: event => { values["#memory"] = event.target.value; }});
    box.append(el("div", {className: "fields"}, el("label", {}, "Time limit (s)", seconds),
      el("label", {}, "Memory limit (MB)", memory)),
      el("button", {textContent: run.status === "proposed" ? "Run" : "Run again", className: "primary",
        onclick: guard(async () => {
          const changed = Object.fromEntries(Object.entries(values).filter(([name]) => !name.startsWith("#")));
          chat = await api("POST", chatPath(`runs/${run.id}/start`), {parameters: {...run.parameters, ...changed},
            seconds: Number(seconds.value), memoryMB: Number(memory.value)});
          banner();
          render(); })}));
  }
  return box;
}

function showText(title, found) {
  dialog(title, el("div", {className: "stack scroll"}, ...markdown(found.text)), el("div", {className: "row"},
    el("button", {textContent: "Close", onclick: close})));
  $("dialog").scrollTop = 0;
}

const working = () => chat.runs.some(active) || chat.studies.some(study => study.status === "running");

function studyCard(study) {
  const runs = study.runs.map(name => chat.runs.find(run => run.id === name)).filter(Boolean);
  const waiting = runs.filter(run => run.status !== "ok"), running = study.status === "running";
  const act = action => guard(async () => { chat = await api("POST", chatPath(`studies/${study.id}/${action}`), {});
    banner(); render(); });
  const states = {proposed: "waiting", ok: "done", running: "running", checking: "checking"};
  const minutes = Math.ceil(waiting.reduce((sum, run) => sum + run.seconds, 0) / 60);
  return el("div", {className: "card study", "data-item": study.id}, el("h2", {textContent: `${study.id}: ${study.title}`}),
    el("p", {textContent: study.question}),
    el("div", {className: "scroll"}, el("table", {}, el("thead", {}, el("tr", {}, ...["Run", "Algorithm", "Dataset",
      "Parameters", "Why", "State"].map(text => el("th", {textContent: text})))), el("tbody", {}, ...runs.map(run =>
      el("tr", {}, ...[run.id, run.name, run.dataset, Object.entries(run.parameters).map(([name, value]) =>
        `${name} = ${value}`).join(", "), run.reason, run.status === "ok" ? `${run.patterns} patterns` :
        states[run.status] || run.status].map(text => el("td", {textContent: text}))))))),
    running ? el("div", {className: "row"}, `${runs.length - waiting.length} of ${runs.length} runs have ended ...`,
      el("button", {textContent: "Stop", onclick: act("cancel")}))
      : el("div", {className: "row"}, waiting.length ? el("button", {className: "primary", textContent:
        study.status === "proposed" ? `Execute all ${runs.length} runs` : "Execute the runs without a result",
      onclick: act("start")}) : null,
      waiting.length ? el("span", {className: "note", textContent: `At most ${minutes} minutes and ` +
        `${Math.max(...waiting.map(run => run.memoryMB))} MB`}) : null,
      waiting.length < runs.length ? el("button", {textContent: "Explain the results", onclick: guard(() =>
        send(`The study ${study.id} has ended. Compare its runs and answer its question.`))}) : null,
      el("span", {className: "space"}), waiting.length < runs.length && study.status !== "proposed" ? saveMenu(study,
        [["docx", "Word report"], ["html", "Web page, to print"], ["ipynb", "Notebook"], ["md", "Markdown"]]) : null));
}

const SEARCHES = [["bread, milk", "with bread and with milk"], ["bread | butter", "with bread, or butter, or both"],
  ["bread, -beer", "with bread and without beer"], ["choc*", "an item that begins with choc"], ["*milk*", "an item with milk anywhere in its name"],
  ["P0?", "? stands for one sign: P01, P02 ..."], ["only: bread, milk", "no other items than these"], ["=bread, milk", "exactly these items"],
  ["bread => milk", "rules from bread to milk, or sequences in this order"], ['"salt, fine"', "a name with a comma, or with * or ? in it"]];

// A bar chart as a picture of its own: the colours are attributes, so that the saved file looks the same.
function barChart(title, measure, rows) {
  const make = (tag, properties, text) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [name, value] of Object.entries(properties)) node.setAttribute(name, value);
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const short = text => text.length > 56 ? text.slice(0, 55) + "\u2026" : text;
  const shown = value => Number.isInteger(value) ? value.toLocaleString("en") : String(Number(value.toPrecision(4)));
  const names = rows.map(([, items]) => short(items.join(" + "))), left = Math.min(410, 20 + 7.1 * Math.max(...names.map(name => name.length)));
  const width = 760, top = 58, step = 26, most = Math.max(...rows.map(([, , value]) => value)), height = top + step * rows.length + 14;
  const chart = make("svg", {xmlns: "http://www.w3.org/2000/svg", viewBox: `0 0 ${width} ${height}`, role: "img",
    "aria-label": `${measure} of ${rows.length} patterns`, "font-family": "system-ui, sans-serif", "font-size": 13});
  chart.append(make("rect", {width, height, fill: "#ffffff"}), make("text", {x: 14, y: 24, "font-size": 15, "font-weight": 600, fill: "#1d2329"}, title),
    make("text", {x: 14, y: 43, fill: "#5a6570"}, `${measure}, the ${rows.length} largest values`));
  rows.forEach(([number, items, value], index) => {
    const y = top + index * step, length = most > 0 ? Math.max(1, (width - left - 90) * Math.max(0, value) / most) : 1;
    const bar = make("rect", {x: left, y: y + 3, width: length, height: step - 8, rx: 3, fill: "#0b6e69"});
    bar.append(make("title", {}, `No. ${number}: ${items.join(" + ")}\n${measure}: ${value}`));
    chart.append(make("text", {x: left - 8, y: y + 17, "text-anchor": "end", fill: "#1d2329"}, names[index]), bar,
      make("text", {x: left + length + 6, y: y + 17, fill: "#1d2329"}, shown(value)));
  });
  return chart;
}

// a name with a sign that the search understands, such as -5 or a|b, must be written in quotation marks
const quoted = item => /^[\p{L}\p{N}_]([\p{L}\p{N}_ .]*[\p{L}\p{N}_])?$/u.test(item) && !/^(not|only|exactly)\b/i.test(item) ? item : `"${item.replaceAll('"', '""')}"`;

function patternTable(run) {
  const path = chatPath(`runs/${run.id}`), selected = new Set();
  let sort = "", descending = true, offset = 0, waiting = null;
  const names = el("datalist", {id: `items-${run.id}`}), notes = el("div", {className: "note"});
  const search = el("input", {type: "search", placeholder: "bread, milk", "aria-label": "Search patterns", size: 34,
    title: "bread, milk: both items\nbread | milk: one of them\nbread, -beer: without beer\nonly: bread, milk: no other items\n" +
      "=bread, milk: exactly these\nchoc*, *milk*: a part of a name\nP0?: one sign\nbread => milk: rules, and sequences in this order"});
  search.setAttribute("list", names.id);
  let items = null;
  // the browser compares a suggestion with the whole field, so that each one repeats what stands before the last comma
  const suggest = guard(async () => {
    items ||= (await api("GET", `${path}/items`)).items;
    const [, before, last] = search.value.match(/^(.*(?:[,|:]|=>)\s*|=?)(.*)$/), typed = last.trim().toLowerCase();
    names.replaceChildren(...items.filter(([item, name]) => `${item} ${name}`.toLowerCase().includes(typed)).slice(0, 40)
      .map(([item, name]) => el("option", {value: before + quoted(item), textContent: name})));
  });
  search.addEventListener("focus", suggest);
  search.addEventListener("input", suggest);
  const examples = el("button", {type: "button", textContent: "How to search", onclick: () => dialog("Search the patterns by their items",
    el("div", {className: "stack"}, el("table", {}, el("tbody", {}, ...SEARCHES.map(([text, about]) => el("tr", {}, el("td", {},
      el("code", {textContent: text})), el("td", {textContent: about}))))), el("p", {className: "note", textContent: "Capitals do not " +
      "matter. If you have added domain knowledge, the meaning of an item is searched as well as its name."}),
    el("div", {className: "row"}, el("button", {textContent: "Close", onclick: close}))))});
  const least = el("input", {type: "number", min: 1, value: 1, "aria-label": "Least number of items"});
  const body = el("div", {className: "scroll"}), pages = el("div", {className: "row"});
  const format = el("select", {"aria-label": "File format"}, ...state.formats.map(name =>
    el("option", {value: name, textContent: name})));
  const explain = el("button", {textContent: "Explain the patterns", onclick: guard(() => send(selected.size
    ? `Explain the patterns No. ${[...selected].sort((a, b) => a - b).join(", ")} of ${run.id}.`
    : `Explain the most interesting patterns of ${run.id}.`))});
  const why = el("button", {textContent: "Why was it found?", disabled: true, title: "Select one pattern",
    onclick: guard(async () => showText("Why was it found?", await api("GET", `${path}/why?number=${[...selected][0]}`)))});
  const tested = run.significance;
  const only = tested ? el("input", {type: "checkbox", onchange: () => { offset = 0; load(); }}) : null;
  const test = run.testable && !tested ? el("button", {textContent: "Test significance",
    title: "Which patterns are associations, and which may be due to chance?", onclick: guard(async () => {
      test.disabled = true;
      test.textContent = "Testing ...";
      try {
        chat = await api("POST", `${path}/significance`, {});
        render();
      } finally { test.disabled = false; test.textContent = "Test significance"; }})}) : null;
  const query = change => new URLSearchParams({search: search.value, minLength: least.value || 1, sort, descending,
    significant: Boolean(only && only.checked), ...change});
  let measures = [];
  const draw = guard(async event => {
    const measure = event && event.measure || (measures.includes(sort) ? sort : measures[0]);
    const page = await api("GET", `${path}/patterns?${query({sort: measure, descending: true})}&offset=0`), at = page.measures.indexOf(measure);
    const rows = page.rows.map(([number, items, values]) => [number, items.map(item => (page.meanings[item] || item).split(",")[0]),
      values[at]]).filter(([, , value]) => typeof value === "number").slice(0, 20);
    const choose = choices(measures.map(name => [name, name]), measure);
    choose.onchange = () => draw({measure: choose.value});
    const chart = rows.length ? barChart(`${run.name} in ${run.dataset}${search.value.trim() ? `: ${search.value.trim()}` : ""}`, measure, rows) : null;
    dialog(`Chart of ${run.id}`, el("div", {className: "stack"}, measures.length > 1 ? el("label", {}, "Measure", choose) : null,
      chart ? el("div", {className: "chart"}, chart) : el("p", {textContent: "No pattern of this search has a value to draw."}),
      el("div", {className: "row"}, chart ? el("button", {textContent: "Save as SVG", className: "primary", onclick: () => save(new Blob(
        [new XMLSerializer().serializeToString(chart)], {type: "image/svg+xml"}), `${run.name}_${run.id}_${measure}.svg`)}) : null,
      el("button", {textContent: "Close", onclick: close}))));
  });
  const chart = el("button", {textContent: "Chart", title: "The strongest patterns of this search as bars", onclick: () => draw()});
  let turn = 0;
  const load = guard(async () => {
    const mine = ++turn, page = await api("GET", `${path}/patterns?${query()}&offset=${offset}`);
    if (mine !== turn) return;                                         // the answer to an earlier search came late
    measures = page.measures;
    chart.hidden = !measures.length;
    notes.replaceChildren(...page.notes.map(text => el("div", {textContent: text})));
    if (search.value && !page.matching && !/[|*?:]|=>|(^|,)\s*-/.test(search.value)) notes.append(el("button", {
      textContent: "Why was it not found?", onclick: guard(async () => showText("Why was it not found?",
        await api("GET", `${path}/why?items=${encodeURIComponent(search.value)}`)))}));
    const named = item => page.meanings[item] ? el("span", {className: "note", textContent: ` (${page.meanings[item]})`}) : "";
    const cell = parts => page.single ? parts.flatMap((item, index) => [index ? ", " : "", el("button", {className: "item",
      textContent: item, title: "Search with this item", onclick: () => {
        search.value = search.value.trim() ? `${search.value.trim()}, ${quoted(item)}` : quoted(item); changed(); }}), named(item)])
      : [parts.join(", ")];
    const heading = (name, key) => el("th", {}, el("button", {
      textContent: name + (sort === key ? (descending ? " \u2193" : " \u2191") : ""),
      onclick: () => { descending = sort === key ? !descending : true; sort = key; offset = 0; load(); }}));
    body.replaceChildren(el("table", {}, el("thead", {}, el("tr", {}, el("th", {"aria-label": "Select"}),
      el("th", {textContent: "No."}), heading("Pattern", "pattern"), heading("Length", "length"),
      ...page.measures.map(name => heading(name, name)))), el("tbody", {}, ...page.rows.map(([number, items, values]) =>
      el("tr", {}, el("td", {}, el("input", {type: "checkbox", checked: selected.has(number),
        "aria-label": `Select pattern ${number}`, onchange: event => {
          event.target.checked ? selected.add(number) : selected.delete(number);
          why.disabled = selected.size !== 1;
          explain.textContent = selected.size ? `Explain ${selected.size} selected` : "Explain the patterns"; }})),
        el("td", {className: "number", textContent: number}), el("td", {}, ...cell(items)),
        el("td", {className: "number", textContent: items.length}), ...values.map(value =>
          el("td", {className: "number", textContent: value === null ? "" : Number.isInteger(value) ? value
            : Number(value.toPrecision(6))})))))));
    const last = Math.min(offset + 50, page.matching);
    pages.replaceChildren(`${page.matching ? offset + 1 : 0} to ${last} of ${page.matching}`,
      el("button", {textContent: "Previous", disabled: !offset, onclick: () => { offset -= 50; load(); }}),
      el("button", {textContent: "Next", disabled: last >= page.matching, onclick: () => { offset += 50; load(); }}));
  });
  const changed = () => { offset = 0; clearTimeout(waiting); waiting = setTimeout(load, 250); };
  search.addEventListener("input", changed);
  least.addEventListener("input", changed);
  load();
  const inquiry = chat.documents.length ? null : el("p", {className: "note"}, "PAMI does not know what these items mean in " +
    "your application. ", el("button", {textContent: "Tell PAMI what they mean", onclick: knowledgeDialog}));
  return el("div", {}, el("div", {className: "fields"}, el("label", {className: "wide"}, "Patterns with the items", search),
    el("label", {}, "Items at least", least)), el("div", {className: "row"}, examples, chart), names, notes, inquiry, tested ? el("label", {className: "check"}, only,
    `Only the ${tested.significant} significant of ${tested.tested} tested patterns (at ${tested.alpha}, corrected ` +
    `for multiple testing)` + (tested.untested ? `; ${tested.untested} were not tested` : "")) : null,
  body, pages, el("div", {className: "row"}, explain, why, test,
    el("span", {className: "space"}), el("button", {textContent: "Save the record", title: "A zip file with all values, versions and " +
      "checksums, the patterns and a program that repeats the run. It does not hold the database.", onclick: guard(async () => {
      const response = await request("GET", `${path}/record`);
      const link = el("a", {href: URL.createObjectURL(await response.blob()), download: `${run.name}_${run.id}_record.zip`});
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 60000); })}),
    format, el("button", {textContent: "Save", onclick: guard(async () => {
      const response = await request("GET", `${path}/export?${query()}&format=${format.value}`);
      const link = el("a", {href: URL.createObjectURL(await response.blob()),
        download: `${run.name}_${run.id}.${format.value}`});
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 60000); })})));
}

async function manualRun() {
  if (!chat.datasets.length) { failed(new Error("Add a dataset first.")); return; }
  const families = await api("GET", "algorithms");
  const dataset = el("select", {}, ...chat.datasets.map(item => el("option", {value: item.id,
    textContent: `${item.id} ${item.name}`})));
  const family = el("select"), algorithm = el("select"), fields = el("div"), about = el("p", {className: "note"});
  let values = {};
  const option = (value, textContent) => el("option", {value, textContent});
  const showFields = () => {
    const item = families[family.value].algorithms.find(entry => entry.id === algorithm.value);
    const required = Object.entries(item.parameters);
    values = {};
    fields.replaceChildren(parameterFields({parameters: {}, optional: Object.fromEntries(required)}, values));
  };
  const showAlgorithms = () => {
    about.replaceChildren(...inline(families[family.value].definition));
    algorithm.replaceChildren(...families[family.value].algorithms.map(item => option(item.id, item.name +
      (item.patterns === "all" ? "" : ` (${item.patterns})`) + (item.runsOn === "cpu" ? "" : `, ${item.runsOn}`))));
    showFields();
  };
  const showFamilies = () => {
    const kind = chat.datasets.find(item => item.id === dataset.value).profile.kind;
    const names = Object.keys(families), fitting = names.filter(name => families[name].database === kind);
    // the others follow, since a pattern of places reads the same file together with a file of neighbours
    const others = names.filter(name => !fitting.includes(name));
    const group = (label, members) => members.length ? [el("optgroup", {label},
      ...members.map(name => option(name, families[name].title)))] : [];
    family.replaceChildren(...group("For this dataset", fitting), ...group("Other patterns", others));
    showAlgorithms();
  };
  dataset.onchange = showFamilies;
  family.onchange = showAlgorithms;
  algorithm.onchange = showFields;
  showFamilies();
  const problem = el("p", {className: "error"});
  dialog("Run an algorithm", el("div", {className: "stack"}, el("label", {}, "Dataset", dataset),
    el("label", {}, "Patterns", family), about, el("label", {}, "Algorithm", algorithm), fields, problem,
    el("div", {className: "row"}, el("button", {textContent: "Run", className: "primary", onclick: async () => {
      try {
        chat = await api("POST", chatPath("runs"), {dataset: dataset.value, algorithm: algorithm.value,
          parameters: values});
        chat = await api("POST", chatPath(`runs/${chat.runs.at(-1).id}/start`), {});
        close();
        render();
        $("log").scrollTop = $("log").scrollHeight;
      } catch (error) { problem.textContent = error.message; }
    }}), el("button", {textContent: "Cancel", onclick: close}))));
}

// ---- language models

async function showModels() {
  const usable = state.connections.filter(item => !item.error), select = $("model");
  await Promise.all(usable.map(async item => {
    if (!(item.id in modelsOf)) {
      try { modelsOf[item.id] = await api("GET", `connections/${item.id}/models`); }
      catch (error) { item.error = error.message; }
    }
  }));
  const chosen = chat && chat.model ? JSON.stringify([chat.model.connection, chat.model.model]) : "";
  select.replaceChildren(el("option", {value: "", textContent: "Choose a model"}),
    ...usable.filter(item => modelsOf[item.id]).map(item => el("optgroup", {label: item.label},
      ...modelsOf[item.id].map(model => el("option", {value: JSON.stringify([item.id, model.id]),
        textContent: model.name})))), el("option", {value: "add", textContent: "Add a model ..."}));
  select.value = chosen;
  if (select.selectedIndex < 0) select.value = "";
}

async function useModel(choice) {
  chat = await api("PATCH", chatPath(), {model: {connection: choice.connection, model: choice.model}});
  close();
  render();
  await loadState();
}

const gigabytes = size => size >= 2 ** 30 / 10 ? `${(size / 2 ** 30).toFixed(1)} GiB`
  : `${Math.round(size / 2 ** 20)} MiB`;

let watching = false;
// "wanted" is the chat that uses the model as soon as it is there.
async function watchDownload(wanted) {
  if (watching) return;
  watching = true;
  try {
    for (;;) {
      const {download} = await api("GET", "download");
      if (!download) return;
      if (download.status === "running") {
        banner(`Downloading ${download.name}: ${gigabytes(download.received)} of ${gigabytes(download.size)}` +
          (download.received >= download.size ? ". Checking the files ..." : ""),
        el("button", {textContent: "Stop", onclick: guard(async () => { await api("DELETE", "download"); })}));
        await new Promise(resolve => setTimeout(resolve, 1000));
        continue;
      }
      if (download.status === "failed") throw new Error(`The download failed: ${download.error}`);
      if (download.status === "stopped") {
        banner(`The download of ${download.name} was stopped. Start it again to continue it.`,
          el("button", {textContent: "Close", onclick: () => banner()}));
        return;
      }
      await loadState();
      if (wanted && chat?.id === wanted && !$("dialog").open) {
        await useModel(download);
        banner(`${download.name} is ready, and this chat uses it.`,
          el("button", {textContent: "Close", onclick: () => banner()}));
        return;
      }
      banner(`${download.name} is ready.`, el("button", {textContent: "Use it in this chat", className: "primary",
        onclick: guard(async () => { banner(); await useModel(download); })}),
      el("button", {textContent: "Close", onclick: () => banner()}));
      return;
    }
  } finally { watching = false; }
}

// "item" is a found model, or {file} with the path that the user has typed.
async function useFound(item, device = "auto") {
  if (item.fits === false && !await ask("Use this model?", `${item.name} may need more memory than is free now, and ` +
    "could make this computer very slow.", "Use it")) return;
  const typed = item.id ? null : await api("POST", "connections", {vendor: "local", values: {file: item.file, device},
    label: item.file.trim().split(/[\\/]/).pop().replace(/\.gguf$/i, "")});
  const use = download => typed ? api("POST", `connections/${typed.id}/ready`, {download})
    : api("POST", "found", {id: item.id, device, download});
  const allowed = lines => ask("Download llama.cpp?", lines.join("\n"), "Download");
  let choice = null;
  try {
    if (item.download && !await allowed(item.download)) return;
    try { choice = await use(Boolean(item.download)); } catch (error) {
      if (!error.program) throw error;
      if (!await allowed(error.program)) return;
      choice = await use(true);
    }
  } finally { if (typed && !choice) await api("DELETE", `connections/${typed.id}`); }
  close();
  if (choice.download) await watchDownload(chat.id); else await useModel(choice);
}

async function startDownload(item, device = "auto") {
  if (!await ask(`Download ${item.name}?`, item.lines.join("\n"), "Download")) return;
  await api("POST", "download", {model: item.model, quantization: item.quantization, device,
    confirmed: true});
  close();
  await watchDownload(chat.id);
}

// Models on this computer and free downloads. The search takes a second or two, so the dialog is shown before.
async function showFound(place) {
  const row = (title, note, button) => el("div", {className: "row"}, el("div", {}, title,
    el("div", {className: "note", textContent: note})), el("span", {className: "space"}), button);
  try {
    const found = await api("GET", "found");
    place.replaceChildren(el("div", {className: "stack"}, el("h2", {textContent: "Found on this computer"}),
      el("div", {className: "note lines", textContent: [...found.machine, ...found.programs].join("\n")}),
      ...found.models.map(item => row(item.line, item.how, item.usable
        ? el("button", {textContent: "Use", onclick: guard(() => useFound(item))}) : null)),
      found.models.length ? null : el("p", {textContent: "There is no language model on this computer yet. " +
        "Download a free one, or add an API or a plugin."}),
      el("h2", {textContent: "Free models to download"}),
      ...found.downloads.map(item => row(item.name, item.problem || `${gigabytes(item.missing)} to download, runs on ` +
        `the ${item.device.toUpperCase()} of this computer`, item.problem ? null
        : el("button", {textContent: "Download ...", onclick: guard(() => startDownload(item))}))),
      el("p", {className: "note", textContent: found.otherPrograms}),
      el("h2", {textContent: "APIs, servers and plugins"}),
      el("p", {className: "note lines", textContent: [found.frontier, found.remoteData, found.plugin].join("\n\n")})));
  } catch (error) { place.replaceChildren(el("p", {className: "error", textContent: error.message})); }
}

async function manageModels() {
  await loadState();
  const place = el("div", {className: "stack"}, el("p", {className: "note",
    textContent: "Looking for language models on this computer ..."}));
  const rows = state.connections.map(item => el("div", {className: "row"}, el("div", {}, item.label, el("div", {
    className: item.error ? "note error" : "note", textContent: item.error || (item.remote
      ? `Sends the chat to ${item.address}${item.allowed ? " (allowed)" : ""}` : "Runs on this computer")})),
    el("span", {className: "space"}),
    item.remote && item.allowed ? el("button", {textContent: "Withdraw permission", onclick: guard(async () => {
      await api("POST", `connections/${item.id}/permission`, {allow: false}); await manageModels(); })}) : null,
    el("button", {textContent: "Remove", onclick: guard(async () => {
      await api("DELETE", `connections/${item.id}`); delete modelsOf[item.id]; await manageModels(); })})));
  const add = state.vendors.map(vendor => el("div", {className: "row"}, el("div", {}, vendor.displayName +
    (vendor.plugin ? ` (plugin ${vendor.plugin})` : ""), el("div", {className: "note",
    textContent: vendor.description})), el("span", {className: "space"}),
  el("button", {textContent: "Add", onclick: guard(() => addModel(vendor))})));
  dialog("Language models", el("div", {className: "stack"}, ...rows, place, ...add,
    ...state.failures.map(item => el("div", {className: "note error",
      textContent: `The plugin ${item.plugin} did not load: ${item.error}`})),
    el("button", {textContent: "Close", onclick: close})));
  await showFound(place);
}

async function showMemory(notes) {
  notes = Array.isArray(notes) ? notes : await api("GET", "notes");
  const text = el("input", {maxLength: 500, placeholder: "For example: the items are sensors in Fukushima"});
  dialog("Memory", el("div", {className: "stack"}, el("p", {className: "note", textContent: "These notes are kept on " +
    "this computer and given to the language model at the start of a new chat. Chats that have already received a " +
    "note still contain it."}),
  ...notes.map(note => el("div", {className: "row"}, el("div", {textContent: note.text}),
    el("span", {className: "space"}), el("button", {textContent: "Delete", onclick: guard(async () =>
      showMemory(await api("DELETE", `notes/${note.id}`)))}))),
  notes.length ? null : el("p", {textContent: "There are no notes."}),
  el("form", {className: "row", onsubmit: guard(async event => {
    event.preventDefault();
    if (text.value.trim()) await showMemory(await api("POST", "notes", {text: text.value}));
  })}, text, el("button", {textContent: "Add", className: "primary"})),
  el("button", {textContent: "Close", onclick: close})));
}

// A model that llama.cpp runs on this computer: one that is there, a free download, or a file that the user names.
async function addLocal(vendor) {
  const [where] = vendor.settings.filter(setting => setting.name === "device");
  const device = el("select", {}, ...where.choices.map(([value, name]) => el("option", {value, textContent: name})));
  device.value = where.default;
  const model = el("select", {}), file = el("input", {type: "text", autocomplete: "off",
    placeholder: "For example: /home/me/models/model.gguf"});
  const path = el("label", {hidden: true}, "Path of the GGUF file", file), note = el("span", {className: "note"});
  const problem = el("p", {className: "error"}), add = el("button", {type: "submit", className: "primary"});
  let entries = [], searches = 0;
  const chosen = () => entries[model.selectedIndex];
  const show = () => {
    const entry = chosen();
    path.hidden = entry?.kind !== "file";
    file.required = !path.hidden;
    note.textContent = !entry ? "Looking for language models on this computer ..."
      : entry.note + (/ CPU\b/.test(entry.note) ? " The first answer can take minutes on a CPU." : "");
    add.textContent = entry?.kind === "download" ? "Download ..." : "Add";
    add.disabled = !entry;
  };
  const search = async () => {
    const before = chosen()?.key, number = ++searches;
    problem.textContent = "";
    entries = [];
    model.replaceChildren();
    show();
    try {
      const found = await api("GET", `found?device=${device.value}`);
      if (number !== searches) return;                                 // the device was changed meanwhile
      for (const option of device.options) option.disabled = option.value === "gpu" && !found.gpu;
      const local = found.models.filter(item => item.local), there = new Set(local.map(item => item.file));
      // on the GPU, a model that is too large does not start; on the CPU, it is slow, and useFound asks
      const files = local.map(item => ({kind: "found", key: item.id, item, text: item.line, note: `${item.how}.`,
        disabled: device.value === "gpu" && item.fits === false}));
      const served = found.models.filter(item => !item.local && item.usable && !item.remote).map(item => ({
        kind: "found", key: item.id, item, text: item.line,
        note: `PAMI uses it ${item.how}. That program decides whether it runs on the CPU or the GPU.`}));
      const downloads = found.downloads.filter(item => !there.has(item.file)).map(item => ({kind: "download",
        key: `${item.model} download`, item, disabled: Boolean(item.problem),
        text: item.problem ? `${item.name}, not possible here` : `${item.name}, ${gigabytes(item.missing)} to download`,
        note: `Free. It runs on the ${item.device.toUpperCase()}. You see its licence and size before anything starts.`}));
      const other = [{kind: "file", key: "file", text: "Another GGUF file ...", note: [...files, ...served, ...downloads].some(entry => !entry.disabled)
        ? "A model in the GGUF format that is in another folder." : "No model on this computer and no free one fits " +
          `this choice. ${found.downloads.at(-1)?.problem || ""}`}];
      entries = [...files, ...served, ...downloads, ...other];
      const group = (label, items) => items.length ? el("optgroup", {label}, ...items.map(entry =>
        el("option", {textContent: entry.text, disabled: Boolean(entry.disabled)}))) : null;
      model.replaceChildren(...[group("On this computer", files), group("Running in other programs", served),
        group("Open-source models to download", downloads), group("Other", other)].filter(Boolean));
      const same = entries.findIndex(entry => entry.key === before && !entry.disabled);
      model.selectedIndex = same >= 0 ? same : entries.findIndex(entry => !entry.disabled);
      show();
    } catch (error) { if (number === searches) { note.textContent = ""; problem.textContent = error.message; } }
  };
  const submit = async event => {
    event.preventDefault();
    const entry = chosen();
    if (!entry || add.disabled) return;
    add.disabled = true;
    try {
      if (entry.kind === "download") await startDownload(entry.item, device.value);
      else await useFound(entry.kind === "file" ? {file: file.value.trim()} : entry.item, device.value);
    } catch (error) {
      if (!$("dialog").open) throw error;
      problem.textContent = error.message;
    } finally { add.disabled = false; }
  };
  device.onchange = search;
  model.onchange = () => { problem.textContent = ""; show(); };
  dialog(vendor.displayName, el("form", {onsubmit: guard(submit)}, el("p", {className: "note",
    textContent: vendor.description}), el("label", {}, where.label, device), el("label", {}, "Model", model, note),
  path, problem, el("div", {className: "row"}, add, el("button", {type: "button", textContent: "Cancel",
    onclick: close}))));
  await search();
}

async function addModel(vendor) {
  if (vendor.vendor === "local" && !vendor.plugin) { await addLocal(vendor); return; }
  if (vendor.package) {
    if (!await ask(`Install ${vendor.package}?`, `${vendor.displayName} needs the free Python package ` +
      `${vendor.package}. PAMI installs it with pip from PyPI into the Python that runs it.`, "Install")) return;
    banner(`Installing ${vendor.package} ...`);
    await api("POST", `package/${vendor.vendor}`, {});
    banner();
    vendor.package = null;
  }
  const inputs = {}, problem = el("p", {className: "error"});
  const fields = vendor.settings.map(setting => {
    let input;
    if (setting.kind === "choice") {
      input = el("select", {}, ...setting.choices.map(([value, name]) => el("option", {value, textContent: name})));
      input.value = setting.default;
    } else if (setting.kind === "boolean") input = el("input", {type: "checkbox", checked: setting.default});
    else input = el("input", {type: setting.kind === "secret" ? "password" : "text", autocomplete: "off",
      value: setting.default || "", required: setting.required});
    inputs[setting.name] = input;
    const help = setting.help ? el("span", {className: "note", textContent: setting.help}) : null;
    return setting.kind === "boolean" ? el("label", {className: "check"}, input, setting.label)
      : el("label", {}, setting.label, input, help);
  });
  const remember = el("input", {type: "checkbox"});
  if (vendor.settings.some(setting => setting.kind === "secret")) fields.push(el("label", {className: "check"},
    remember, "Store the key in a file that only I can read (otherwise it is forgotten at the end)"));
  const submit = async event => {
    event.preventDefault();
    try {
      const values = Object.fromEntries(Object.entries(inputs).map(([name, input]) =>
        [name, input.type === "checkbox" ? input.checked : input.value]));
      const added = await api("POST", "connections", {vendor: vendor.vendor, values, remember: remember.checked});
      try {
        modelsOf[added.id] = await api("GET", `connections/${added.id}/models`);
        if (!modelsOf[added.id].length) throw new Error("The service offers no model.");
      } catch (error) {
        await api("DELETE", `connections/${added.id}`);
        delete modelsOf[added.id];
        throw error;
      }
      chat = await api("PATCH", chatPath(), {model: {connection: added.id, model: modelsOf[added.id][0].id}});
      close();
      render();
      await loadState();
    } catch (error) { problem.textContent = error.message; }
  };
  dialog(vendor.displayName, el("form", {onsubmit: submit}, el("p", {className: "note",
    textContent: vendor.description + " Adding it asks the service for its models, with your key. No message is sent " +
      "to another computer before you allow it."}), ...fields, problem, el("div", {className: "row"},
    el("button", {type: "submit", textContent: "Add", className: "primary"}),
    el("button", {type: "button", textContent: "Cancel", onclick: close}))));
}

// ---- start

$("composer").onsubmit = guard(async event => {
  event.preventDefault();
  if (busy) { await api("POST", chatPath("stop"), {}); return; }
  const text = $("text").value;
  if (chat.model) $("text").value = "";
  await send(text);
});
$("text").onkeydown = event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!busy) $("composer").requestSubmit();
  }
};
$("newChat").onclick = guard(() => newChat());
$("find").oninput = () => { clearTimeout($("find").waiting); $("find").waiting = setTimeout(guard(showChats), 200); };
$("find").onkeydown = event => { if (event.key === "Escape") { $("find").value = ""; guard(showChats)(); } };
$("chatMenu").onclick = event => { if (chat) chatMenu(event.currentTarget, chat); };
$("where").onclick = () => sectionDialog(sectionOf(chat.section));
$("attach").onclick = () => $("file").click();
$("file").onchange = async () => { const files = [...$("file").files]; $("file").value = ""; await upload(files); };
$("about").onclick = knowledgeDialog;
for (const id of ["knowledge", "folder"]) $(id).onchange = async () => {
  const files = [...$(id).files].filter(file => !(file.webkitRelativePath || file.name).split("/").some(part =>
    part.startsWith(".") || part.startsWith("~$")));
  $(id).value = "";
  await upload(files, "knowledge", knowledgeFor);
};
$("manual").onclick = guard(manualRun);
$("memory").onclick = guard(showMemory);
$("learn").onclick = guard(learnDialog);
$("progress").onclick = guard(showProgress);
$("manageModels").onclick = guard(manageModels);
$("giveFeedback").onclick = showFeedback;
const narrow = () => matchMedia("(max-width: 760px)").matches;
$("toggle").onclick = event => { event.stopPropagation(); $("sidebar").classList.toggle("closed"); };
document.querySelector("main").onclick = () => { if (narrow()) $("sidebar").classList.add("closed"); };
document.addEventListener("keydown", event => {
  if (event.key !== "Escape" || !narrow() || $("dialog").open) return;
  $("sidebar").classList.add("closed");
  $("toggle").focus();
});
$("model").onchange = guard(async () => {
  const value = $("model").value;
  if (value === "add") { await showModels(); await manageModels(); return; }
  if (!value) { await showModels(); return; }
  const [connection, model] = JSON.parse(value);
  chat = await api("PATCH", chatPath(), {model: {connection, model}});
});
document.addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k" && !$("dialog").open) {
    event.preventDefault();
    $("sidebar").classList.remove("closed");
    $("find").focus();
  }
});
const files = event => event.dataTransfer.types.includes("Files");
document.ondragover = event => { if (files(event)) { event.preventDefault(); document.body.classList.add("drop"); } };
document.ondragleave = event => { if (!event.relatedTarget) document.body.classList.remove("drop"); };
document.ondrop = event => {
  if (!files(event)) return;
  event.preventDefault();
  document.body.classList.remove("drop");
  if (chat) upload([...event.dataTransfer.files]);
};

guard(async () => {
  if (narrow()) $("sidebar").classList.add("closed");
  if (opened.get("key")) {                                     // from a notebook; a used key is no loss after a reload
    const answer = await api("POST", "key", {key: opened.get("key")}).catch(error => { if (!token) throw error; });
    if (answer) remembered.set("token", token = answer.token);
  }
  state = await api("GET", "state");
  const last = state.chats.find(item => item.id === remembered.get("chat")) || state.chats[0];
  await (last ? openChat(last.id) : newChat());
  if (state.terms) {
    const answer = accept => guard(async () => { await api("POST", "terms", {accept}); banner(); });
    banner(state.terms, el("button", {textContent: "I accept", className: "primary", onclick: answer(true)}),
      el("button", {textContent: "I do not accept", onclick: answer(false)}));
  } else if (((await api("GET", "download")).download || {}).status === "running") await watchDownload();
})();
