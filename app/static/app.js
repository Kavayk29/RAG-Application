// The web page. It calls the same API as any other client; the browser adds the session cookie by itself.
// Phase 1: login, logout and delete account. Phase 2: upload, list and delete PDFs. Chat comes in later phases.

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
  await loadDocuments();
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
  $("input").placeholder = ready ? "Chat comes in a later phase" : "Upload a PDF first";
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
