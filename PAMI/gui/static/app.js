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
      nodes.push(el("pre", {}, el("code", {textContent: code.join("\n")})));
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
  $("chats").replaceChildren(...state.chats.map(item => el("button", {textContent: item.title,
    className: chat && item.id === chat.id ? "current" : "", title: new Date(item.updated).toLocaleString(),
    onclick: guard(async () => { await openChat(item.id); if (narrow()) $("sidebar").classList.add("closed"); })})));
  await showModels();
}

async function openChat(id) {
  if (busy) return;
  chat = await api("GET", `chats/${id}`);
  remembered.set("chat", id);
  render();
  await loadState();
  $("log").scrollTop = $("log").scrollHeight;
}

async function newChat() {
  if (busy) return;
  const model = chat && chat.model;
  chat = await api("POST", "chats", {});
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
    if (message.role === "user") nodes.push(el("div", {className: "user", textContent: message.text}));
    else if (message.role === "tool" && (message.error || !["propose_run", "propose_study", "propose_lookup", "teach", "make_quiz", "write_quiz"].includes(
      message.name)))
      nodes.push(toolLine(message.name, message.error));
    else if (message.role === "assistant" && message.text) nodes.push(el("div",
      {className: "assistant"}, ...markdown(message.text), message.check ? el("p", {
        className: message.check.status === "supported" ? "note good" : "note error",
        textContent: message.check.text}) : null));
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

const active = run => run.status === "running" || run.status === "checking";

async function refresh() {
  if (busy) return;
  if (document.hidden) { poll = setTimeout(guard(refresh), 4000); return; }
  const id = chat.id, next = await api("GET", chatPath());
  if (chat.id !== id || busy) return;
  const changed = JSON.stringify(next) !== JSON.stringify(chat);
  chat = next;
  if (changed) render();
  else poll = setTimeout(guard(refresh), chat.answering || working() ? 700 : 4000);
}

function welcome() {
  return el("div", {className: "assistant"}, el("h3", {textContent: "Find patterns in your data, or learn how it works"}),
    el("p", {textContent: "Add a dataset and say what you want to learn from it. The language model advises you, " +
      "PAMI computes the patterns on this computer, and you can save them to a file."}),
    el("p", {textContent: "New to pattern mining, or teaching it? Open a lesson, take a quiz, or add a PDF or Word file " +
      "and ask for questions on it. Lessons and quizzes on the five topics need no language model."}),
    el("div", {className: "row"}, el("button", {textContent: "Add file", onclick: () => $("file").click()}),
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
      `and saved notes, the names, columns and statistics of your datasets, and the patterns that the model asks ` +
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
function knowledgeDialog() {
  const link = el("input", {type: "url", placeholder: "https://", "aria-label": "Address of a page"});
  const problem = el("p", {className: "error"}), run = chat.runs.filter(item => item.status === "ok" && item.patterns).at(-1);
  const add = async event => {
    event.preventDefault();
    problem.textContent = "Reading ...";
    try {
      chat = await withPackage(() => api("POST", chatPath("knowledge"), {source: link.value.trim()}));
      close(); redraw();
    } catch (error) { problem.textContent = error.message; }
  };
  dialog("What do the items mean?", el("div", {className: "stack"},
    el("p", {textContent: "PAMI finds the patterns, but it cannot know what your data are about. Give it a source, and the " +
      "explanations will say what the items mean and where that is written."}),
    el("ul", {}, el("li", {textContent: "a table with one row per item, such as a price list or a code book (csv, xlsx, json);"}),
      el("li", {textContent: "documents about your application (PDF, Word, PowerPoint, web pages, text), subtitles of a video, " +
        "or pictures with text;"}), el("li", {textContent: "a folder or a zip file with any of these, or a link."})),
    el("div", {className: "row"}, el("button", {textContent: "Files or a zip file", className: "primary",
      onclick: () => { close(); $("knowledge").click(); }}),
      el("button", {textContent: "A folder", onclick: () => { close(); $("folder").click(); }})),
    el("form", {className: "row", onsubmit: add}, link, el("button", {textContent: "Add the link"})), problem,
    run ? el("div", {className: "stack"}, el("p", {className: "note", textContent: "No source? PAMI can look the items up in " +
      "Wikipedia. You see the search terms before anything is sent."}), el("div", {className: "row"},
      el("button", {textContent: `Look up the items of ${run.id}`, onclick: async () => {
        try { chat = await api("POST", chatPath(`runs/${run.id}/lookup`), {}); close(); render();
          $("log").scrollTop = $("log").scrollHeight;
        } catch (error) { problem.textContent = error.message; }}}))) : null,
    el("div", {className: "row"}, el("button", {textContent: "Close", onclick: close}))));
}

function lookupCard(item) {
  const fields = Object.entries(item.terms).map(([name, words]) => [name, el("input", {value: words,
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
      el("button", {textContent: "Remove", onclick: guard(async () => {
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

const upload = guard(async (files, as = "") => {
  const skipped = [];
  for (const file of files) {
    if (file.size > state.maxUpload) throw new Error(`${file.name} is larger than the limit of ` +
      `${state.maxUpload / 2 ** 20} MB; start PAMI.gui with a larger --max-upload.`);
    banner(`Reading ${file.name} ...`);
    const known = chat.documents.length;
    try { chat = await addFile(file, as); } catch (error) {
      if (!as || files.length === 1) throw error;                      // one unreadable file of a folder stops nothing
      skipped.push(`${file.name}: ${error.message}`);
    }
    if (!as && chat.documents.length > known && chat.documents.at(-1).columns) skipped.push(
      `${file.name} was read as a description of the items of your data, not as a dataset.`);
  }
  banner(skipped.slice(0, 5).join(" "), ...(skipped.length ? [el("button", {textContent: "Close", onclick: () => banner()})] : []));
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
        chat = await api("PATCH", chatPath(`datasets/${item.id}`), {kind: kind.value,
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

function patternTable(run) {
  const path = chatPath(`runs/${run.id}`), selected = new Set();
  let sort = "", descending = true, offset = 0, waiting = null;
  const names = el("datalist", {id: `items-${run.id}`}), notes = el("div", {className: "note"});
  const search = el("input", {type: "search", placeholder: "bread, milk", "aria-label": "Search patterns", size: 34,
    title: "bread, milk: both items\nbread | milk: one of them\nbread, -beer: without beer\nonly: bread, milk: no other items\n" +
      "=bread, milk: exactly these\nchoc*: the beginning of a name\nbread => milk: rules, and sequences in this order"});
  search.setAttribute("list", names.id);
  let items = null;
  // the browser compares a suggestion with the whole field, so that each one repeats what stands before the last comma
  const suggest = guard(async () => {
    items ||= (await api("GET", `${path}/items`)).items;
    const [, before, last] = search.value.match(/^(.*(?:[,|:]|=>)\s*|=?)(.*)$/), typed = last.trim().toLowerCase();
    names.replaceChildren(...items.filter(([item, name]) => `${item} ${name}`.toLowerCase().includes(typed)).slice(0, 40)
      .map(([item, name]) => el("option", {value: before + (/[,|"]/.test(item) ? `"${item}"` : item), textContent: name})));
  });
  search.addEventListener("focus", suggest);
  search.addEventListener("input", suggest);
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
  const query = () => new URLSearchParams({search: search.value, minLength: least.value || 1, sort, descending,
    significant: Boolean(only && only.checked)});
  const load = guard(async () => {
    const page = await api("GET", `${path}/patterns?${query()}&offset=${offset}`);
    notes.replaceChildren(...page.notes.map(text => el("div", {textContent: text})));
    if (search.value && !page.matching && !/[|*:]|=>|(^|,)\s*-/.test(search.value)) notes.append(el("button", {
      textContent: "Why was it not found?", onclick: guard(async () => showText("Why was it not found?",
        await api("GET", `${path}/why?items=${encodeURIComponent(search.value)}`)))}));
    const named = item => page.meanings[item] ? el("span", {className: "note", textContent: ` (${page.meanings[item]})`}) : "";
    const cell = parts => page.single ? parts.flatMap((item, index) => [index ? ", " : "", el("button", {className: "item",
      textContent: item, title: "Search with this item", onclick: () => {
        const quoted = /[,|"]/.test(item) ? `"${item}"` : item;
        search.value = search.value.trim() ? `${search.value.trim()}, ${quoted}` : quoted; changed(); }}), named(item)])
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
  return el("div", {}, el("div", {className: "fields"}, el("label", {}, "Patterns with the items", search),
    el("label", {}, "Items at least", least)), names, notes, inquiry, tested ? el("label", {className: "check"}, only,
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
async function watchDownload() {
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
      banner(`${download.name} is ready.`, el("button", {textContent: "Use it in this chat", className: "primary",
        onclick: guard(async () => { banner(); await useModel(download); })}),
      el("button", {textContent: "Close", onclick: () => banner()}));
      return;
    }
  } finally { watching = false; }
}

async function useFound(item) {
  if (item.fits === false && !await ask("Use this model?", `${item.name} may need more memory than is free now, and ` +
    "could make this computer very slow.", "Use it")) return;
  if (item.download && !await ask("Download llama.cpp?", item.download.join("\n"), "Download")) return;
  close();
  const choice = await api("POST", "found", {id: item.id, download: Boolean(item.download)});
  if (choice.download) await watchDownload(); else await useModel(choice);
}

async function startDownload(item) {
  if (!await ask(`Download ${item.name}?`, item.lines.join("\n"), "Download")) return;
  await api("POST", "download", {model: item.model, quantization: item.quantization, confirmed: true});
  await watchDownload();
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

async function addModel(vendor) {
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
$("newChat").onclick = guard(newChat);
$("attach").onclick = () => $("file").click();
$("file").onchange = async () => { const files = [...$("file").files]; $("file").value = ""; await upload(files); };
$("about").onclick = knowledgeDialog;
for (const id of ["knowledge", "folder"]) $(id).onchange = async () => {
  const files = [...$(id).files].filter(file => !(file.webkitRelativePath || file.name).split("/").some(part =>
    part.startsWith(".") || part.startsWith("~$")));
  $(id).value = "";
  await upload(files, "knowledge");
};
$("manual").onclick = guard(manualRun);
$("memory").onclick = guard(showMemory);
$("learn").onclick = guard(learnDialog);
$("progress").onclick = guard(showProgress);
$("manageModels").onclick = guard(manageModels);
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
$("rename").onclick = () => {
  const name = el("input", {value: chat.title, "aria-label": "Title"});
  dialog("Rename", el("form", {onsubmit: guard(async event => {
    event.preventDefault(); close(); chat = await api("PATCH", chatPath(), {title: name.value});
    render(); await loadState(); })}, name, el("button", {textContent: "Rename", className: "primary"})));
};
$("deleteChat").onclick = guard(async () => {
  if (busy || !await ask("Delete this chat?", "Its messages, datasets and results are deleted from this computer. " +
    "Your original files are not touched.", "Delete")) return;
  await api("DELETE", chatPath());
  state = await api("GET", "state");
  chat = null;
  await (state.chats.length ? openChat(state.chats[0].id) : newChat());
});
document.ondragover = event => { event.preventDefault(); document.body.classList.add("drop"); };
document.ondragleave = event => { if (!event.relatedTarget) document.body.classList.remove("drop"); };
document.ondrop = event => {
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
