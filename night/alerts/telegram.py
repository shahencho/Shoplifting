"""Telegram alerts for the night watch (copied from fire/alerts/telegram.py): /start linking, one alert per event
(snapshot + clip + Qwen's reason in Armenian), camera offline notices.

Alert titles (plan §7): CONFIRMED -> "🚨 Suspicious", UNCERTAIN / timeout / error -> "⚠️ Possible, please check",
no Qwen -> "⚠️ ... (not verified)". NORMAL is never sent (dashboard only). Buttons: [Real] [False alarm].

Anyone who sends /start to the bot is linked (demo: one client, no accounts); /stop or the dashboard unlinks,
and a chat that blocked the bot is dropped on the next send.
Linked chats are kept in night/state/telegram.json. Sending runs in a background thread so detection
never waits for Telegram. For the demo the bot is fire's (NIGHT_RESUME §5): only one process may poll it at a time.

CLI (from the repo root, with the night venv; TELEGRAM_BOT_TOKEN in night/.env):
    night\\.venv\\Scripts\\python -m night.alerts.telegram link      # wait for /start messages (Ctrl+C to stop)
    night\\.venv\\Scripts\\python -m night.alerts.telegram test      # send a test alert to every linked chat
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import requests

from night.alerts import Notifier

NIGHT = Path(__file__).resolve().parents[1]
STATE = NIGHT / "state" / "telegram.json"

TEXT = {
    "en": {
        "confirmed": "🚨 Suspicious: {rule}", "possible": "⚠️ Possible, please check: {rule}",
        "unverified": "⚠️ {rule} (not verified)",
        "intrusion": "person in the watched area", "loitering": "person staying at parked cars",
        "crowd": "group gathering", "escalation": "possible fight",
        "btn_real": "✅ Real", "btn_false": "❌ False alarm",
        "fb_real": "Marked as real", "fb_false": "Marked as a false alarm",
        "offline": "📷 Camera offline for {min} min", "online": "📷 Camera back online",
        "test": "✅ Test alert from the night watch demo. Alerts will arrive here.",
        "linked": "✅ Linked as {name}. Alerts will arrive in this chat. Send /stop to unlink.",
        "unlinked": "Unlinked. No more alerts.",
        "cmd_start": "Get alerts in this chat", "cmd_stop": "Stop alerts",
    },
    "hy": {
        "confirmed": "🚨 Կասկածելի է․ {rule}", "possible": "⚠️ Հնարավոր է, խնդրում ենք ստուգել․ {rule}",
        "unverified": "⚠️ {rule} (չստուգված)",
        "intrusion": "մարդ հսկվող տարածքում", "loitering": "մարդը երկար մնում է կայանված մեքենաների մոտ",
        "crowd": "մարդկանց կուտակում", "escalation": "հնարավոր կռիվ",
        "btn_real": "✅ Իրական", "btn_false": "❌ Կեղծ ահազանգ",
        "fb_real": "Նշված է որպես իրական", "fb_false": "Նշված է որպես կեղծ ահազանգ",
        "offline": "📷 Տեսախցիկն անջատված է {min} րոպե", "online": "📷 Տեսախցիկը կրկին միացված է",
        "test": "✅ Փորձնական ծանուցում գիշերային հսկողությունից։ Ահազանգերը կգան այստեղ։",
        "linked": "✅ Կապված է որպես {name}։ Ահազանգերը կգան այս զրույցում։ Կապը հանելու համար ուղարկեք /stop։",
        "unlinked": "Կապը հանված է։ Ահազանգեր այլևս չեն գա։",
        "cmd_start": "Ստանալ ահազանգեր այս զրույցում", "cmd_stop": "Դադարեցնել ահազանգերը",
    },
}

# Telegram errors that mean the chat will never accept messages again: drop it instead of retrying forever
GONE = ("bot was blocked by the user", "chat not found", "user is deactivated", "bot was kicked")


def title(ev, lang: str) -> str:
    t = TEXT.get(lang, TEXT["en"])
    key = ev.state if ev.state in ("confirmed", "possible", "unverified") else "possible"
    return t[key].format(rule=t.get(ev.rule, ev.rule))


def mmss(s: float) -> str:
    return f"{int(s // 60)}:{s % 60:04.1f}"


def timing(ev, now: float | None = None) -> str:
    """Rule condition started -> rule fired -> sent (Qwen + clip). Video time for files, seconds since the stream
    started for cameras."""
    line = f"⏱ {mmss(ev.since)} → {mmss(ev.t)}"
    if ev.trigger_time:
        line += f" · sent +{(now or time.time()) - ev.trigger_time:.1f} s"
    return line


class TelegramNotifier(Notifier):
    def __init__(self, token: str, *, language: str = "hy", camera="camera", state_path: Path = STATE, clock=None):
        self.api = f"https://api.telegram.org/bot{token}/"
        self.on_feedback = None             # runtime: (event uid, "real" / "false") -> bool, from the alert buttons
        self.lang = language
        self.camera = camera
        self.state_path = state_path
        self.clock = clock or (lambda ev: datetime.now().strftime("%H:%M:%S"))
        self.state = self._load()
        self.lock = threading.Lock()
        self.q: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self.username = ""
        try:
            self.username = self._call("getMe").get("username", "")
        except Exception as e:
            print(f"[telegram] getMe failed: {e}", flush=True)
        t = TEXT.get(language, TEXT["en"])
        try:        # shows /start and /stop in the bot's menu
            self._call("setMyCommands", data={"commands": json.dumps(
                [{"command": "start", "description": t["cmd_start"]}, {"command": "stop", "description": t["cmd_stop"]}])})
        except Exception as e:
            print(f"[telegram] setMyCommands failed: {e}", flush=True)
        self.sender = threading.Thread(target=self._send_loop, daemon=True, name="telegram-send")
        self.sender.start()
        self.poller: threading.Thread | None = None

    # --- public ---

    @property
    def chats(self) -> list[dict]:
        with self.lock:
            return list(self.state["chats"])

    @property
    def link(self) -> str:
        return f"https://t.me/{self.username}" if self.username else ""

    def notify(self, kind: str, event=None, **info) -> None:
        self.q.put((kind, event, info))

    def unlink(self, chat_id: int, *, tell: bool = True) -> bool:
        """Remove a linked chat (dashboard ×, /stop, or a chat that blocked the bot). tell: send "Unlinked" to it."""
        with self.lock:
            before = len(self.state["chats"])
            self.state["chats"] = [c for c in self.state["chats"] if c["id"] != chat_id]
            removed = len(self.state["chats"]) < before
        if removed:
            self._save()
            print(f"[telegram] unlinked {chat_id}", flush=True)
            if tell:
                self.q.put(("unlinked", None, {"chat_id": chat_id}))
        return removed

    def start_linking(self) -> None:
        if self.poller is None:
            self.poller = threading.Thread(target=self._poll_loop, daemon=True, name="telegram-poll")
            self.poller.start()

    def close(self) -> None:
        self._stop.set()
        self.q.put(None)

    def flush(self, timeout: float = 60) -> None:
        end = time.monotonic() + timeout
        while self.q.unfinished_tasks and time.monotonic() < end:
            time.sleep(0.2)

    # --- sending ---

    def _send_loop(self) -> None:
        while True:
            item = self.q.get()
            if item is None:
                return
            try:
                self._send(*item)
            except Exception as e:
                print(f"[telegram] send failed: {e}", flush=True)
            finally:
                self.q.task_done()

    def _each(self, kind: str, send) -> int:
        """send(chat) to every linked chat; one failing chat doesn't stop the others. Returns how many got it."""
        ok = 0
        for chat in self.chats:
            try:
                send(chat)
                ok += 1
            except Exception as e:
                print(f"[telegram] {kind} to {chat.get('name', chat['id'])} failed: {e}", flush=True)
                if any(g in str(e).lower() for g in GONE):
                    self.unlink(chat["id"], tell=False)
        return ok

    def _send(self, kind: str, ev, info: dict) -> None:
        t = TEXT.get(self.lang, TEXT["en"])
        if kind == "unlinked":          # to the one chat that was just removed, not to everyone
            self._call("sendMessage", data={"chat_id": info["chat_id"], "text": t["unlinked"]})
            return
        if kind == "alert":
            cam = self.camera() if callable(self.camera) else self.camera     # current name
            caption = f"{title(ev, self.lang)}\n📷 {cam} · {self.clock(ev)}\n{timing(ev)}"
            if ev.reason:
                caption += f"\n{ev.reason}"
            photo = ev.files.get("snapshot_path")
            clip = ev.files.get("clip_path")
            buttons = self._buttons(ev, t)
            def send(chat):
                if photo and Path(photo).exists():
                    with open(photo, "rb") as f:
                        self._call("sendPhoto", data={"chat_id": chat["id"], "caption": caption[:1024], **buttons},
                                   files={"photo": f})
                else:
                    self._call("sendMessage", data={"chat_id": chat["id"], "text": caption, **buttons})
                if clip and Path(clip).exists():
                    with open(clip, "rb") as f:
                        self._call("sendVideo", data={"chat_id": chat["id"], "supports_streaming": "true",
                                                      "disable_notification": "true"}, files={"video": f})
            print(f"[telegram] alert E{ev.n} {ev.rule} {ev.state} -> {self._each(kind, send)} chat(s)", flush=True)
        else:
            text = t.get(kind, kind).format(**info)
            n = self._each(kind, lambda chat: self._call("sendMessage", data={"chat_id": chat["id"], "text": text}))
            print(f"[telegram] {kind} -> {n} chat(s)", flush=True)

    def _buttons(self, ev, t: dict) -> dict:
        uid = getattr(ev, "uid", "")
        if not uid:
            return {}
        return {"reply_markup": json.dumps({"inline_keyboard": [[
            {"text": t["btn_real"], "callback_data": f"fb:{uid}:real"},
            {"text": t["btn_false"], "callback_data": f"fb:{uid}:false"}]]})}

    def _on_button(self, cq: dict) -> None:
        """[Real] / [False alarm] under an alert: store the feedback, say so, and remove the buttons."""
        t = TEXT.get(self.lang, TEXT["en"])
        parts = (cq.get("data") or "").split(":")
        ok = (len(parts) == 3 and parts[0] == "fb" and parts[2] in ("real", "false") and self.on_feedback is not None
              and self.on_feedback(parts[1], parts[2]))
        self._call("answerCallbackQuery", data={"callback_query_id": cq["id"],
                                                "text": t["fb_" + parts[2]] if ok else "—"})
        msg = cq.get("message") or {}
        if ok and msg.get("chat"):
            self._call("editMessageReplyMarkup", data={"chat_id": msg["chat"]["id"], "message_id": msg["message_id"],
                                                       "reply_markup": json.dumps({"inline_keyboard": []})})
        print(f"[telegram] button {cq.get('data')} -> {'ok' if ok else 'ignored'}", flush=True)

    # --- linking ---

    def _poll_loop(self) -> None:
        while not self._stop.is_set():
            try:
                ups = self._call("getUpdates", data={"offset": self.state.get("offset", 0), "timeout": 25}, timeout=35)
            except Exception as e:
                print(f"[telegram] getUpdates failed: {e}", flush=True)
                self._stop.wait(5)
                continue
            for u in ups:
                self.state["offset"] = u["update_id"] + 1
                if cq := u.get("callback_query"):
                    try:
                        self._on_button(cq)
                    except Exception as e:
                        print(f"[telegram] button failed: {e}", flush=True)
                    continue
                msg = u.get("message") or {}
                text, chat = (msg.get("text") or "").strip(), msg.get("chat") or {}
                if not chat:
                    continue
                name = "@" + chat["username"] if chat.get("username") else chat.get("first_name") or str(chat["id"])
                t = TEXT.get(self.lang, TEXT["en"])
                if text.startswith("/start"):
                    with self.lock:
                        if not any(c["id"] == chat["id"] for c in self.state["chats"]):
                            self.state["chats"].append({"id": chat["id"], "name": name,
                                                        "linked_at": datetime.now().isoformat(timespec="seconds")})
                    self._call("sendMessage", data={"chat_id": chat["id"], "text": t["linked"].format(name=name)})
                    print(f"[telegram] linked {name}", flush=True)
                elif text.startswith("/stop"):
                    if not self.unlink(chat["id"]):         # not linked: still answer, so /stop never looks ignored
                        self._call("sendMessage", data={"chat_id": chat["id"], "text": t["unlinked"]})
            self._save()

    # --- plumbing ---

    def _call(self, method: str, data: dict | None = None, files: dict | None = None, timeout: float = 60):
        r = requests.post(self.api + method, data=data, files=files, timeout=timeout)
        j = r.json()
        if not j.get("ok"):
            raise RuntimeError(f"{method}: {j.get('description', r.status_code)}")
        return j["result"]

    def _load(self) -> dict:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {"chats": [], "offset": 0}

    def _save(self) -> None:
        with self.lock:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps(self.state, indent=1, ensure_ascii=False), encoding="utf-8")


def from_env(cfg: dict, camera="camera", clock=None) -> TelegramNotifier | None:
    """camera: a name, or a callable returning the current name."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        print("[telegram] TELEGRAM_BOT_TOKEN not set in night/.env: alerts are only logged", flush=True)
        return None
    return TelegramNotifier(token, language=cfg["alerts"].get("language", "hy"), camera=camera, clock=clock)


def main() -> None:
    from dotenv import load_dotenv
    import yaml

    load_dotenv(NIGHT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["link", "test"])
    args = ap.parse_args()
    cfg = yaml.safe_load((NIGHT / "config.yaml").read_text(encoding="utf-8"))
    tg = from_env(cfg)
    if tg is None:
        raise SystemExit(1)
    if args.cmd == "link":
        print(f"Open {tg.link} and press Start. Linked so far: {[c['name'] for c in tg.chats]}. Ctrl+C to stop.")
        tg.start_linking()
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
    else:
        if not tg.chats:
            raise SystemExit(f"No linked chats. Run 'link' first and press Start in {tg.link or 'the bot'}.")
        tg.notify("test")
        tg.flush()


if __name__ == "__main__":
    main()
