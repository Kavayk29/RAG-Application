// The web page. It calls the same API as any other client; the browser adds the session cookie by itself.
// Login and account; the PDF list (upload, status, delete); and chats: ask, watch the answer arrive live, retry.

const $ = (id) => document.getElementById(id);

// ---------- Calling the server ----------

class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function api(method, path, body) {
  let response;
  try {
    // A file upload (FormData) is sent as it is: the browser sets its own Content-Type with the file boundary.
    const isForm = body instanceof FormData;
    response = await fetch(path, {
      method,
      headers: body && !isForm ? { "Content-Type": "application/json" } : {},
      body: isForm ? body : body ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new ApiError(0, "Cannot reach the server. Check that it is running.");
  }
  if (response.ok) return response;
  const detail = (await response.json().catch(() => ({}))).detail;
  // FastAPI sends validation problems (422) as a list, and other errors as a text.
  throw new ApiError(response.status, Array.isArray(detail) ? detail[0].msg : detail || "The server had a problem. Please try again.");
}

function showError(message) {
  $("page-error").hidden = !message;
  $("page-error").textContent = message ?? "";
}

function handleError(error) {
  if (error.status === 401) return showLogin("You were logged out. Please log in again.");
  showError(error.message);
}

// ---------- Login ----------

function showLogin(message, googleLogin = true) {
  $("app").hidden = true;
  $("login").hidden = false;
  $("google-button").hidden = !googleLogin;
  $("setup-note").hidden = googleLogin;
  $("login-error").hidden = !message;
  $("login-error").textContent = message ?? "";
}

async function start() {
  let me;
  try {
    me = await (await api("GET", "/auth/me")).json();
  } catch (error) {
    return showLogin(error.message);
  }
  const failed = new URLSearchParams(location.search).get("login") === "failed";
  if (!me.user) {
    if (failed) history.replaceState(null, "", "/");
    return showLogin(failed ? "Google login did not work. Please try again." : null, me.google_login);
  }
  $("login").hidden = true;
  $("app").hidden = false;
  $("user-name").textContent = me.user.name;
  await Promise.all([loadDocuments(), loadChats()]);
}

// ---------- PDFs ----------

const MAX_MB = 20; // the server checks this too; checking here first saves uploading a file that would be refused
const STATUS_TEXT = { uploading: "Uploading", queued: "Uploaded", processing: "Processing", ready: "Processed", failed: "Failed" };
const IN_PROGRESS = new Set(["uploading", "queued", "processing"]);
let refreshTimer;

async function loadDocuments() {
  clearTimeout(refreshTimer);
  try {
    const documents = await (await api("GET", "/documents")).json();
    renderDocuments(documents);
    // While a PDF is still being processed, ask again in a few seconds so its status updates by itself.
    if (documents.some((d) => IN_PROGRESS.has(d.status))) refreshTimer = setTimeout(loadDocuments, 3000);
  } catch (error) {
    handleError(error);
  }
}

function renderDocuments(documents) {
  $("docs-empty").hidden = documents.length > 0;
  $("documents").replaceChildren(...documents.map(documentRow));
  const ready = documents.some((d) => d.status === "ready");
  $("input").placeholder = ready ? "Ask about your PDFs" : "Upload a PDF, then ask about it";
}

function documentRow(doc) {
  // Built with textContent, never innerHTML: a file name like "<img onerror=...>.pdf" stays plain text.
  const row = document.createElement("li");
  const name = document.createElement("span");
  name.className = "name";
  name.textContent = doc.filename;
  name.title = doc.filename;
  const badge = document.createElement("span");
  badge.className = `badge ${doc.status}`;
  badge.textContent = STATUS_TEXT[doc.status];
  const remove = document.createElement("button");
  remove.className = "quiet danger remove";
  remove.textContent = "Delete";
  remove.setAttribute("aria-label", `Delete ${doc.filename}`);
  remove.onclick = () => deleteDocument(doc, remove);
  row.append(name, badge, remove);
  if (doc.status === "ready" && doc.pages) {
    const meta = document.createElement("p");
    meta.className = "meta";
    const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
    meta.textContent = `${plural(doc.pages, "page")} · ${plural(doc.chunk_count ?? 0, "chunk")}`;
    row.append(meta);
  }
  const scanned = doc.scanned_pages ?? [];
  const note = doc.status === "failed" ? doc.error
    : doc.status === "ready" && scanned.length
      ? `${scanned.length === 1 ? "Page" : "Pages"} ${scanned.join(", ")} ${scanned.length === 1 ? "is a scan" : "are scans"} and couldn't be read.`
      : null;
  if (note) {
    const why = document.createElement("p");
    why.className = doc.status === "failed" ? "why" : "why warn";
    why.textContent = note;
    row.append(why);
  }
  return row;
}

// Same two-click pattern as account delete: the first click asks, the second deletes.
async function deleteDocument(doc, button) {
  if (!button.classList.contains("sure")) {
    button.classList.add("sure");
    button.textContent = "Sure?";
    setTimeout(() => {
      button.classList.remove("sure");
      button.textContent = "Delete";
    }, 4000);
    return;
  }
  button.disabled = true;
  try {
    await api("DELETE", `/documents/${doc.id}`);
    showError(null);
  } catch (error) {
    handleError(error);
  }
  await loadDocuments();
}

function setUploadStatus(text) {
  $("upload-status").hidden = !text;
  $("upload-status").textContent = text ?? "";
}

// One file at a time, so a slow or failing file never mixes up the messages of another.
async function uploadFiles(fileList) {
  const problems = [];
  const alreadyThere = [];
  $("upload").disabled = true;
  for (const [i, file] of [...fileList].entries()) {
    setUploadStatus(`Uploading ${i + 1} of ${fileList.length}: ${file.name}`);
    if (file.size > MAX_MB * 1024 * 1024) {
      problems.push(`${file.name}: PDFs can be at most ${MAX_MB} MB`);
      continue;
    }
    const form = new FormData();
    form.append("file", file);
    try {
      const response = await api("POST", "/documents", form);
      // 202 = a new PDF. 200 = the same file (same bytes) is already in the library; nothing was added.
      if (response.status === 200) {
        const existing = await response.json();
        alreadyThere.push(file.name === existing.filename ? file.name : `${file.name} (same file as ${existing.filename})`);
      }
    } catch (error) {
      if (error.status === 401) return handleError(error);
      problems.push(`${file.name}: ${error.message}`);
    }
    await loadDocuments(); // show each PDF as soon as it is stored
  }
  $("upload").disabled = false;
  // Not an error, so it goes in the plain note under the button, not in red.
  setUploadStatus(alreadyThere.length ? `Already in your PDFs: ${alreadyThere.join(", ")}` : null);
  showError(problems.length ? problems.join(" · ") : null);
}

$("upload").onclick = () => $("file-picker").click();
$("file-picker").onchange = () => {
  const picked = $("file-picker").files;
  if (picked.length) uploadFiles(picked);
  $("file-picker").value = ""; // so picking the same file again still fires onchange
};

// ---------- Chats: the list ----------

let currentChat = null; // the open chat's id, or null for a new chat that has no question yet
let events = null; // the open chat's live stream (EventSource)

async function loadChats() {
  try {
    const chats = await (await api("GET", "/chats")).json();
    $("chats-empty").hidden = chats.length > 0;
    $("chats").replaceChildren(...chats.map(chatRow));
  } catch (error) {
    handleError(error);
  }
}

function chatRow(chat) {
  const row = document.createElement("li");
  row.classList.toggle("active", chat.id === currentChat);
  const open = document.createElement("button");
  open.className = "open";
  open.textContent = chat.title;
  open.title = chat.title;
  open.onclick = () => openChat(chat.id);
  const remove = document.createElement("button");
  remove.className = "quiet danger remove";
  remove.textContent = "Delete";
  remove.setAttribute("aria-label", `Delete chat ${chat.title}`);
  remove.onclick = () => deleteChat(chat, remove);
  row.append(open, remove);
  return row;
}

async function deleteChat(chat, button) {
  if (!button.classList.contains("sure")) {
    button.classList.add("sure");
    button.textContent = "Sure?";
    setTimeout(() => {
      button.classList.remove("sure");
      button.textContent = "Delete";
    }, 4000);
    return;
  }
  button.disabled = true;
  try {
    await api("DELETE", `/chats/${chat.id}`);
    if (chat.id === currentChat) newChat();
  } catch (error) {
    handleError(error);
  }
  await loadChats();
}

function newChat() {
  if (events) events.close();
  events = null;
  currentChat = null;
  $("title").textContent = "Ask your PDFs";
  $("messages").replaceChildren();
  $("start").hidden = false;
  showError(null);
  for (const row of $("chats").children) row.classList.remove("active");
  $("input").focus();
}

// ---------- Chats: one conversation, live ----------

// The server sends a snapshot of the whole chat first, then each change. EventSource reconnects by itself
// after a lost connection, and the new snapshot puts the page right again.
function openChat(id) {
  if (events) events.close();
  currentChat = id;
  closeMenu();
  showError(null);
  loadChats(); // marks the open chat in the list
  events = new EventSource(`/chats/${id}/events`);
  const on = (name, handler) => events.addEventListener(name, (e) => handler(JSON.parse(e.data)));
  on("snapshot", renderSnapshot);
  on("queued", (d) => { if (!turnOf(d.message_id)) setTimeout(() => !turnOf(d.message_id) && reloadChat(), 300); });
  on("started", (d) => startAnswer(d.message_id));
  on("piece", (d) => addPiece(d.message_id, d.text));
  on("reset", (d) => startAnswer(d.message_id, "Trying again…"));
  on("done", (d) => { finishAnswer(d.message_id, d.text, d.citations); loadChats(); });
  on("failed", (d) => failAnswer(d.message_id, d.error));
  on("removed", (d) => turnOf(d.message_id)?.remove());
  on("deleted", () => { newChat(); loadChats(); });
  events.onerror = () => {
    // CLOSED: the server refused the stream (logged out, or the chat is gone). Find out which.
    if (events.readyState === EventSource.CLOSED) reloadChat();
  };
}

async function reloadChat() {
  if (currentChat === null) return;
  try {
    renderSnapshot(await (await api("GET", `/chats/${currentChat}`)).json());
  } catch (error) {
    if (error.status === 404) { newChat(); loadChats(); }
    handleError(error);
  }
}

function renderSnapshot({ chat, messages }) {
  $("title").textContent = chat.title;
  $("start").hidden = messages.length > 0;
  $("messages").replaceChildren();
  for (const m of messages) {
    if (m.role === "user") {
      const turn = addTurn(m.id, m.content);
      if (m.status === "waiting") setAnswerNote(turn, "Waiting…");
      if (m.status === "processing") setAnswerNote(turn, "Thinking…");
      if (m.status === "failed") failAnswer(m.id, m.error);
    } else {
      finishAnswer(m.reply_to, m.content, m.citations);
    }
  }
  scrollDown();
}

// One turn = a question and its answer, keyed by the question's id.
function turnOf(questionId) {
  return $("messages").querySelector(`[data-question="${questionId}"]`);
}

function addTurn(questionId, question) {
  const turn = document.createElement("li");
  turn.className = "turn";
  turn.dataset.question = questionId;
  const asked = document.createElement("p");
  asked.className = "question";
  asked.textContent = question;
  const answer = document.createElement("div");
  answer.className = "answer";
  turn.append(asked, answer);
  $("messages").append(turn);
  $("start").hidden = true;
  return turn;
}

function setAnswerNote(turn, text) {
  const note = document.createElement("p");
  note.className = "thinking";
  note.textContent = text;
  turn.querySelector(".answer").replaceChildren(note);
}

function startAnswer(questionId, note = "Thinking…") {
  const turn = turnOf(questionId);
  if (turn) setAnswerNote(turn, note);
}

function addPiece(questionId, text) {
  const answer = turnOf(questionId)?.querySelector(".answer");
  if (!answer) return;
  let body = answer.querySelector(".text");
  if (!body) {
    body = document.createElement("p");
    body.className = "text";
    answer.replaceChildren(body);
  }
  body.textContent += text;
  scrollDown();
}

// The final answer replaces the live words (in case a piece was missed), with [n] marked and the sources below.
function finishAnswer(questionId, text, citations) {
  const answer = turnOf(questionId)?.querySelector(".answer");
  if (!answer) return;
  const body = document.createElement("p");
  body.className = "text";
  const byNumber = new Map((citations || []).map((c) => [c.n, c]));
  for (const part of text.split(/(\[\d+\])/)) {
    if (/^\[\d+\]$/.test(part)) {
      const source = byNumber.get(Number(part.slice(1, -1)));
      const cite = source ? sourceLink(source) : document.createElement("span");
      cite.classList.add("cite");
      cite.textContent = part;
      body.append(cite);
    } else {
      body.append(part);
    }
  }
  answer.replaceChildren(body);
  if (citations?.length) answer.append(sourcesList(citations));
  scrollDown();
}

function sourcesList(citations) {
  const list = document.createElement("ul");
  list.className = "sources";
  for (const c of citations) {
    const item = document.createElement("li");
    const pages = c.page_start === c.page_end ? `p. ${c.page_start}` : `pp. ${c.page_start}–${c.page_end}`;
    const link = sourceLink(c);
    link.textContent = `[${c.n}] ${c.filename}, ${pages}`;
    item.append(link);
    list.append(item);
  }
  return list;
}

// A citation opens its PDF in a new tab at the cited page: the browser's PDF viewer reads "#page=N".
function sourceLink(c) {
  const link = document.createElement("a");
  link.href = `/documents/${encodeURIComponent(c.document_id)}/view#page=${encodeURIComponent(c.page_start)}`;
  link.target = "_blank";
  link.rel = "noopener";  // the new tab can't reach back into this page
  link.title = `Open ${c.filename} at page ${c.page_start}`;
  return link;
}

// A failed question pauses its chat: the questions after it wait until it is retried or removed.
function failAnswer(questionId, error) {
  const answer = turnOf(questionId)?.querySelector(".answer");
  if (!answer) return;
  const note = document.createElement("p");
  note.className = "error";
  note.textContent = error || "Something went wrong while answering.";
  const retry = document.createElement("button");
  retry.className = "quiet";
  retry.textContent = "Try again";
  retry.onclick = () => questionAction("POST", `/messages/${questionId}/retry`);
  const remove = document.createElement("button");
  remove.className = "quiet danger";
  remove.textContent = "Remove question";
  remove.onclick = () => questionAction("DELETE", `/messages/${questionId}`);
  const buttons = document.createElement("div");
  buttons.className = "actions";
  buttons.append(retry, remove);
  answer.replaceChildren(note, buttons);
}

async function questionAction(method, path) {
  try {
    await api(method, path);
  } catch (error) {
    handleError(error);
  }
}

function scrollDown() {
  $("scroll").scrollTop = $("scroll").scrollHeight;
}

// ---------- Asking ----------

async function ask(question) {
  showError(null);
  $("send").disabled = true;
  try {
    if (currentChat === null) {
      // A new chat is made on the first question, so empty chats never fill the list.
      const chat = await (await api("POST", "/chats")).json();
      openChat(chat.id);
    }
    const chatId = currentChat;
    const { message_id } = await (await api("POST", `/chats/${chatId}/messages`, { question })).json();
    if (chatId === currentChat && !turnOf(message_id)) setAnswerNote(addTurn(message_id, question), "Waiting…");
    $("input").value = "";
    resizeInput();
    scrollDown();
    loadChats();
  } catch (error) {
    handleError(error);
  } finally {
    $("send").disabled = false;
  }
}

function resizeInput() {
  $("input").style.height = "auto";
  $("input").style.height = `${$("input").scrollHeight + 2}px`;
}

$("composer").onsubmit = (event) => {
  event.preventDefault();
  const question = $("input").value.trim();
  if (question) ask(question);
};
// Enter asks; Shift+Enter makes a new line.
$("input").onkeydown = (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
};
$("input").oninput = resizeInput;
$("new-chat").onclick = () => { newChat(); closeMenu(); };

// ---------- Buttons ----------

function closeMenu() {
  document.body.classList.remove("menu-open");
  $("menu").setAttribute("aria-expanded", "false");
}

$("menu").onclick = () => {
  const open = document.body.classList.toggle("menu-open");
  $("menu").setAttribute("aria-expanded", String(open));
};
$("shade").onclick = closeMenu;
document.onkeydown = (event) => {
  if (event.key === "Escape") closeMenu();
};

$("logout").onclick = async () => {
  try {
    await api("POST", "/auth/logout");
    location.assign("/");
  } catch (error) {
    handleError(error);
  }
};

// Two clicks: the first one explains what will happen, the second one deletes.
// An inline step instead of a confirm() pop-up: it says exactly what gets deleted, and it looks like the app.
let deleteTimer;
$("delete-account").onclick = async () => {
  const button = $("delete-account");
  if (!button.classList.contains("sure")) {
    button.classList.add("sure");
    button.textContent = "Yes, delete everything";
    $("delete-note").hidden = false;
    deleteTimer = setTimeout(resetDelete, 6000); // changes back if not confirmed
    return;
  }
  clearTimeout(deleteTimer);
  try {
    await api("DELETE", "/auth/me");
    location.assign("/");
  } catch (error) {
    resetDelete();
    handleError(error);
  }
};

function resetDelete() {
  $("delete-account").classList.remove("sure");
  $("delete-account").textContent = "Delete my account";
  $("delete-note").hidden = true;
}

start();
