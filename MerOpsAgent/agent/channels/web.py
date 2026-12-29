"""Web channel: a small chat interface plus a JSON API.

The same router serves the browser UI, the JSON API and the health probe, so
a remote deployment is a single process with one port.
"""

from __future__ import annotations

import html
import json
from typing import Any

from ..config import Settings
from .base import Channel, Inbound
from .httpserver import Request, Response, Router

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__TITLE__</title>
<style>
  :root { color-scheme: light dark; --fg:#111; --bg:#f7f7f8; --card:#fff; --line:#e4e4e7; --accent:#2563eb; }
  @media (prefers-color-scheme: dark) { :root { --fg:#e8e8ea; --bg:#131316; --card:#1c1c20; --line:#2c2c33; --accent:#6ea8ff; } }
  * { box-sizing: border-box; }
  body { margin:0; font: 15px/1.55 ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
         color: var(--fg); background: var(--bg); display:flex; flex-direction:column; height:100vh; }
  header { padding: 12px 18px; border-bottom: 1px solid var(--line); display:flex; gap:12px; align-items:center; }
  header h1 { font-size: 16px; margin:0; font-weight:600; }
  header .status { font-size: 12px; opacity:.7; margin-left:auto; }
  #log { flex:1; overflow-y:auto; padding: 18px; display:flex; flex-direction:column; gap:12px; }
  .msg { max-width: 760px; padding: 10px 13px; border-radius: 12px; border:1px solid var(--line); background: var(--card); white-space: pre-wrap; }
  .msg.user { align-self: flex-end; background: var(--accent); color:#fff; border-color: transparent; }
  .msg.error { border-color:#dc2626; color:#dc2626; }
  form { display:flex; gap:10px; padding: 14px 18px; border-top:1px solid var(--line); background: var(--card); }
  input[type=text] { flex:1; padding: 11px 13px; border-radius: 9px; border:1px solid var(--line); background: var(--bg); color: var(--fg); font: inherit; }
  button { padding: 11px 18px; border-radius: 9px; border:0; background: var(--accent); color:#fff; font: inherit; font-weight:600; cursor:pointer; }
  button:disabled { opacity:.55; cursor:default; }
  .hint { font-size:12px; opacity:.65; padding: 0 18px 10px; }
  .approvals { margin: 0 18px 10px; }
  .approvals div { border:1px solid var(--line); border-radius:10px; padding:9px 12px; margin-bottom:6px; background:var(--card); font-size:13px; }
  .approvals button { padding:4px 10px; font-size:12px; margin-left:6px; }
</style>
</head>
<body>
<header>
  <h1>__TITLE__</h1>
  <span class="status" id="status">ready</span>
</header>
<div id="log"></div>
<div class="approvals" id="approvals"></div>
<form id="form">
  <input type="text" id="input" placeholder="Ask about the catalog, book a meeting, or reply to an email..." autocomplete="off" />
  <button type="submit" id="send">Send</button>
</form>
<p class="hint">Enter a message. A booking or an email is carried out when you ask for it; if something goes wrong on our side, the team is notified instead of you being sent the details.</p>
<script>
const log = document.getElementById('log'), form = document.getElementById('form'),
      input = document.getElementById('input'), send = document.getElementById('send'),
      status = document.getElementById('status');
const KEY = localStorage.getItem('merops_api_key') || '';
const userId = localStorage.getItem('merops_user_id') || ('web-' + Math.random().toString(36).slice(2,10));
localStorage.setItem('merops_user_id', userId);

function bubble(text, cls) {
  const el = document.createElement('div');
  el.className = 'msg' + (cls ? ' ' + cls : '');
  el.textContent = text;
  log.appendChild(el); log.scrollTop = log.scrollHeight;
}
async function api(path, options) {
  options = options || {};
  options.headers = Object.assign({'Content-Type':'application/json'}, options.headers || {});
  if (KEY) options.headers['X-API-Key'] = KEY;
  const res = await fetch(path, options);
  if (!res.ok) throw new Error('HTTP ' + res.status + ' ' + (await res.text()));
  return res.json();
}
async function refreshApprovals() {
  const box = document.getElementById('approvals');
  try {
    const data = await api('/api/approvals');
    box.innerHTML = '';
    (data.pending || []).forEach(function (p) {
      const row = document.createElement('div');
      row.textContent = 'Confirm ' + p.tool + ' ' + JSON.stringify(p.arguments);
      const yes = document.createElement('button'); yes.textContent = 'Approve';
      yes.onclick = async function () { await api('/api/approvals/' + p.id, {method:'POST', body: JSON.stringify({approved:true})}); refreshApprovals(); };
      const no = document.createElement('button'); no.textContent = 'Decline';
      no.onclick = async function () { await api('/api/approvals/' + p.id, {method:'POST', body: JSON.stringify({approved:false})}); refreshApprovals(); };
      row.appendChild(yes); row.appendChild(no); box.appendChild(row);
    });
  } catch (e) { /* ignore */ }
}
form.onsubmit = async function (ev) {
  ev.preventDefault();
  const text = input.value.trim(); if (!text) return;
  input.value = ''; bubble(text, 'user'); send.disabled = true; status.textContent = 'thinking...';
  try {
    const data = await api('/api/chat', {method:'POST', body: JSON.stringify({message: text, user_id: userId})});
    bubble(data.reply || '(no reply)');
    await refreshApprovals();
  } catch (e) {
    bubble(String(e.message || e), 'error');
  } finally { send.disabled = false; status.textContent = 'ready'; input.focus(); }
};
refreshApprovals();
</script>
</body>
</html>
"""


class WebChannel(Channel):
    """Browser chat + JSON API."""

    name = "web"

    def __init__(
        self,
        agent: Any,
        store: Any,
        settings: Settings,
        approvals: Any = None,
        failure_log: Any = None,
        customers: Any = None,
        notifier: Any = None,
    ) -> None:
        super().__init__(agent, store, settings, approvals, failure_log, customers, notifier)
        self.router = Router()
        self._register_routes()

    # -- auth ------------------------------------------------------------
    def _authorised(self, request: Request) -> bool:
        expected = self.settings.web_api_key
        if not expected:
            return True
        supplied = request.header("x-api-key")
        if not supplied:
            values = request.query.get("api_key") or []
            supplied = values[0] if values else ""
        return supplied == expected

    # -- routes ----------------------------------------------------------
    def _register_routes(self) -> None:
        router = self.router

        @router.route("GET", "/")
        def index(_: Request) -> Response:
            page = PAGE.replace("__TITLE__", html.escape(self.settings.agent_name))
            return Response(status=200, body=page, content_type="text/html; charset=utf-8")

        @router.route("GET", "/healthz")
        def health(_: Request) -> Response:
            return Response(status=200, body={"status": "ok"})

        @router.route("POST", "/api/chat")
        def chat(request: Request) -> Response:
            if not self._authorised(request):
                return Response(status=401, body={"error": "unauthorised"})
            payload = request.json()
            message = str(payload.get("message") or "").strip()
            if not message:
                return Response(status=400, body={"error": "message is required"})
            user_id = str(payload.get("user_id") or "anonymous")
            session_id = str(payload.get("session_id") or "")

            turn = self.turn(
                Inbound(text=message, user_id=user_id, channel=self.name, session_id=session_id)
            )
            return Response(
                status=200,
                body={
                    "reply": turn.output,
                    "ok": turn.ok,
                    "session_id": self._session_id,
                    "user_id": user_id,
                },
            )

        @router.route("GET", "/api/approvals")
        def approvals_list(request: Request) -> Response:
            if not self._authorised(request):
                return Response(status=401, body={"error": "unauthorised"})
            pending = [p.to_dict() for p in self.approvals.list_pending()]
            return Response(status=200, body={"pending": pending})

        @router.route("POST", "/api/approvals/{request_id}")
        def approvals_decide(request: Request) -> Response:
            if not self._authorised(request):
                return Response(status=401, body={"error": "unauthorised"})
            payload = request.json()
            approved = bool(payload.get("approved"))
            request_id = request.params.get("request_id", "")

            if not approved:
                self.approvals.deny(request_id, reason="declined by user")
                return Response(status=200, body={"ok": True, "approved": False})

            if not self.approvals.approve(request_id):
                return Response(status=404, body={"error": "unknown or already decided request"})

            pending = self.approvals.get(request_id)
            request_text = (pending.extra.get("request_text") if pending else "") or ""
            session_id = (pending.extra.get("session_id") if pending else "") or ""
            reply = ""
            if request_text and session_id:
                reply = self.replay(session_id, request_text).output
            return Response(status=200, body={"ok": True, "approved": True, "reply": reply})

        @router.route("POST", "/api/reset")
        def reset(request: Request) -> Response:
            if not self._authorised(request):
                return Response(status=401, body={"error": "unauthorised"})
            payload = request.json()
            user_id = str(payload.get("user_id") or "anonymous")
            session_id = self.session_for(user_id)
            self.store.clear(session_id)
            return Response(status=200, body={"ok": True, "session_id": session_id})

    # -- server ----------------------------------------------------------
    def serve_forever(self) -> None:
        from .httpserver import serve

        server = serve(
            self.router,
            self.settings.web_host,
            self.settings.web_port,
        )
        print(
            f"[web] {self.settings.agent_name} listening on "
            f"http://{self.settings.web_host}:{self.settings.web_port}"
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n[web] shutting down")
        finally:
            server.server_close()
