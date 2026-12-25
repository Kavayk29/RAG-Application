// The web page. It calls the same API as any other client; the browser adds the session cookie by itself.
// Phase 1 is the shell: login, logout and delete account. Upload and chat are added in later phases.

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
    response = await fetch(path, {
      method,
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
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
}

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
