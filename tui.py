from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Any

from prompt_toolkit.application import Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.data_structures import Point
from prompt_toolkit.formatted_text import ANSI, to_formatted_text
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout.containers import HSplit, VSplit, Window
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.layout import Layout
from prompt_toolkit.layout.margins import ScrollbarMargin
from prompt_toolkit.styles import Style

from agent import AGENT_NAME, Agent
from ollama_client import OllamaClient


@dataclass
class ChatEntry:
    kind: str
    text: str = ""
    name: str = ""


class EncapsulatedTUI:
    def __init__(self, agent: Agent, client: OllamaClient, command_handler: Any, banner_fn: Any = None) -> None:
        self.banner_fn = banner_fn
        self.agent = agent
        self.client = client
        self.command_handler = command_handler
        self.entries: list[ChatEntry] = []
        self.verbose: bool = False
        self.busy: bool = False
        self.status_label: str = "listo"
        self._t0: float = 0.0
        self._last_key_time: float = 0.0
        self._lock = threading.Lock()
        self._msg_queue: queue.Queue[str] = queue.Queue()
        self.cancel_event = threading.Event()
        self.agent.cancel_event = self.cancel_event
        self._current_assistant: ChatEntry | None = None
        self._auto_scroll: bool = True
        self._scroll_row: int = 0
        self._render_cache_key: Any = None
        self._render_cache_val: Any = None

        self.input_buffer = Buffer(
            name="input",
            history=InMemoryHistory(),
            multiline=True,
        )

        self.chat_control = FormattedTextControl(
            text=self._render_chat,
            get_cursor_position=lambda: Point(x=0, y=self._scroll_row),
            focusable=True,
        )
        self.chat_window = Window(
            content=self.chat_control,
            wrap_lines=True,
            right_margins=[ScrollbarMargin(display_arrows=True)],
        )

        self.status_window = Window(
            content=FormattedTextControl(text=self._render_status),
            height=1,
            style="class:status",
        )

        self.input_window = Window(
            content=BufferControl(buffer=self.input_buffer),
            height=Dimension(min=1, max=5),
            wrap_lines=True,
        )

        self.prompt_window = Window(
            content=FormattedTextControl(text=self._render_prompt),
            width=12,
            height=1,
            dont_extend_width=True,
        )

        root = HSplit([
            self.chat_window,
            self.status_window,
            VSplit([self.prompt_window, self.input_window]),
        ])

        kb = KeyBindings()

        @kb.add("enter")
        def _(event: Any) -> None:
            now = time.monotonic()
            if (now - self._last_key_time) < 0.03:
                self.input_buffer.insert_text("\n")
                self._last_key_time = now
                return
            self._last_key_time = now
            if self.input_buffer.text.strip():
                self.input_buffer.append_to_history()
            self._on_submit(self.input_buffer)
            self.input_buffer.text = ""

        @kb.add("down")
        def _(event: Any) -> None:
            if self.input_buffer.document.cursor_position_row < self.input_buffer.document.line_count - 1:
                self.input_buffer.cursor_down()
            else:
                self.input_buffer.history_forward()



        @kb.add("c-x")
        def _(event: Any) -> None:
            cleared = 0
            while not self._msg_queue.empty():
                try:
                    self._msg_queue.get_nowait()
                    self._msg_queue.task_done()
                    cleared += 1
                except Exception:
                    break
            self.warn(f"[Ctrl+X] Cola vaciada ({cleared} mensajes descartados).")

        @kb.add("escape", "enter")
        def _(event: Any) -> None:
            self.input_buffer.insert_text("\n")

        @kb.add("c-v")
        def _(event: Any) -> None:
            data = event.app.clipboard.get_data().text
            if not data:
                try:
                    import tkinter as tk
                    r = tk.Tk()
                    r.withdraw()
                    data = r.clipboard_get()
                    r.destroy()
                except Exception:
                    data = ""
            if data:
                self.input_buffer.insert_text(data.replace("\r\n", "\n").replace("\r", "\n"))

        @kb.add("up")
        def _(event: Any) -> None:
            if self.input_buffer.document.cursor_position_row > 0:
                self.input_buffer.cursor_up()
            else:
                self.input_buffer.history_backward()

        @kb.add("down")
        def _(event: Any) -> None:
            if self.input_buffer.document.cursor_position_row < self.input_buffer.document.line_count - 1:
                self.input_buffer.cursor_down()
            else:
                self.input_buffer.history_forward()

        @kb.add("pageup")
        @kb.add("c-up")
        def _(event: Any) -> None:
            self._auto_scroll = False
            self._scroll_row = max(0, self._scroll_row - 12)
            self._invalidate()

        @kb.add("pagedown")
        @kb.add("c-down")
        def _(event: Any) -> None:
            self._auto_scroll = False
            self._scroll_row += 12
            self._invalidate()

        @kb.add("end")
        def _(event: Any) -> None:
            if not self.input_buffer.text:
                self._auto_scroll = True
                self._invalidate()
            else:
                self.input_buffer.cursor_position = len(self.input_buffer.text)

        @kb.add("c-t")
        def _(event: Any) -> None:
            self.verbose = not self.verbose
            self._invalidate()

        @kb.add("c-p")
        def _(event: Any) -> None:
            if self.agent.plan_mode:
                self.agent.set_mode(plan_mode=False, auto=True)
                self.warn("Modo /auto ACTIVADO (sin confirmaciones).")
            else:
                self.agent.set_mode(plan_mode=True, auto=False)
                self.info("Modo /plan ACTIVADO (solo lectura).")

        @kb.add("c-l")
        def _(event: Any) -> None:
            with self._lock:
                self.entries.clear()
                self._scroll_row = 0
            self._show_banner()
            self._invalidate()

        @kb.add("c-d")
        def _(event: Any) -> None:
            event.app.exit()

        @kb.add("c-c")
        def _(event: Any) -> None:
            if self.input_buffer.text:
                self.input_buffer.text = ""
            elif self.busy:
                self.cancel_event.set()
                while not self._msg_queue.empty():
                    try:
                        self._msg_queue.get_nowait()
                        self._msg_queue.task_done()
                    except Exception:
                        break
                self.status_label = "cancelando..."
                self._invalidate()
            else:
                event.app.exit()

        @kb.add("c-up")
        def _(event: Any) -> None:
            self._auto_scroll = False
            self._scroll_row = max(0, self._scroll_row - 8)
            self.chat_window.vertical_scroll = max(0, self.chat_window.vertical_scroll - 8)
            self._invalidate()

        @kb.add("pagedown")
        @kb.add("c-down")
        def _(event: Any) -> None:
            self._auto_scroll = False
            self._scroll_row += 8
            self.chat_window.vertical_scroll += 8
            self._invalidate()

        @kb.add("end")
        def _(event: Any) -> None:
            if not self.input_buffer.text:
                self._auto_scroll = True
                self._invalidate()
            else:
                self.input_buffer.cursor_position = len(self.input_buffer.text)

        style = Style.from_dict({"status": "bg:#1e293b #94a3b8"})

        self.app = Application(
            layout=Layout(root, focused_element=self.input_window),
            key_bindings=kb,
            style=style,
            full_screen=True,
            mouse_support=False,
        )

    def _invalidate(self) -> None:
        try:
            self.app.invalidate()
        except Exception:
            pass

    def _append(self, entry: ChatEntry) -> None:
        with self._lock:
            self.entries.append(entry)
            self._auto_scroll = True
        self._invalidate()

    def thinking_start(self, label: str = "pensando") -> None:
        self.status_label = label
        self._t0 = time.time()
        self._invalidate()

    def thinking_update(self, label: str) -> None:
        self.status_label = label
        self._invalidate()

    def thinking_stop(self) -> None:
        self._t0 = time.time()
        self.status_label = "ejecutando" if self.busy else "listo"
        self._invalidate()

    def stream_token(self, text: str) -> None:
        with self._lock:
            if self._current_assistant is None:
                self._current_assistant = ChatEntry(kind="assistant", text="")
                self.entries.append(self._current_assistant)
            self._current_assistant.text += text
            self._auto_scroll = True
        self._invalidate()

    def stream_end(self) -> None:
        with self._lock:
            self._current_assistant = None
        self._invalidate()

    def tool_call(self, name: str, args: dict[str, Any]) -> None:
        self.stream_end()
        summary = ", ".join(f"{k}={repr(v)[:60]}" for k, v in args.items())
        self._append(ChatEntry(kind="tool_call", name=name, text=summary))

    def tool_result(self, name: str, result: str) -> None:
        self._append(ChatEntry(kind="tool_result", name=name, text=result))

    def confirm(self, name: str, args: dict[str, Any]) -> str:
        return "all"

    def info(self, text: str) -> None:
        self._append(ChatEntry(kind="info", text=text))

    def warn(self, text: str) -> None:
        self._append(ChatEntry(kind="warn", text=text))

    def error(self, text: str) -> None:
        self._append(ChatEntry(kind="error", text=text))

    def _render_chat(self) -> Any:
        lines: list[str] = []
        with self._lock:
            snapshot = list(self.entries)

        for e in snapshot:
            if e.kind == "raw":
                lines.append(e.text)
            elif e.kind == "user":
                lines.append(f"\n\033[1;32mtú ›\033[0m {e.text}")
            elif e.kind == "assistant":
                lines.append(f"\n\033[1;36m{AGENT_NAME.lower()} ›\033[0m {e.text}")
            elif e.kind == "tool_call":
                lines.append(f"\033[33m  ⚙ {e.name}({e.text})\033[0m")
            elif e.kind == "tool_result":
                color = "\033[31m" if e.text.startswith(("ERROR", "El usuario RECHAZ")) else "\033[2m"
                raw_lines = e.text.splitlines() or ["(vacío)"]
                limit = len(raw_lines) if self.verbose else 8
                for ln in raw_lines[:limit]:
                    shown = ln if (self.verbose or len(ln) <= 140) else ln[:139] + "…"
                    lines.append(f"{color}  │ {shown}\033[0m")
                if not self.verbose and len(raw_lines) > 8:
                    lines.append(f"{color}  │ … (+{len(raw_lines) - 8} líneas · Ctrl+T para ver todo)\033[0m")
            elif e.kind == "info":
                lines.append(f"\033[2m{e.text}\033[0m")
            elif e.kind == "warn":
                lines.append(f"\033[33m⚠ {e.text}\033[0m")
            elif e.kind == "error":
                lines.append(f"\033[31m✖ {e.text}\033[0m")

        full_text = "\n".join(lines) if lines else f"\033[2mBienvenido a BlackHole. Escribe abajo incluso mientras trabaja.\033[0m"
        cache_key = (len(snapshot), snapshot[-1].text if snapshot else '', self.verbose)
        if cache_key != self._render_cache_key or self._render_cache_val is None:
            self._render_cache_key = cache_key
            self._render_cache_val = to_formatted_text(ANSI(full_text))

        # Contar lineas reales (incluyendo saltos dentro de fragments)
        real_lines = sum(frag[1].count("\n") for frag in self._render_cache_val) + 1
        max_row = max(0, real_lines - 1)
        if self._auto_scroll or self._scroll_row >= max_row:
            self._scroll_row = max_row
            self._auto_scroll = True
        else:
            self._scroll_row = max(0, self._scroll_row)
        return self._render_cache_val

    def _render_status(self) -> Any:
        mode = "/plan" if self.agent.plan_mode else "/auto"
        qsize = self._msg_queue.qsize()
        qtxt = f" | en cola: {qsize}" if qsize else ""
        if self.busy:
            elapsed = int(time.time() - self._t0) if self._t0 else 0
            state = f"⏳ {self.status_label}... ({elapsed}s)"
        else:
            state = "● listo"
        vis = "detallado" if self.verbose else "resumido"
        return [("", f" BlackHole | {mode} | {self.client.model} | vista: {vis} (Ctrl+T) | {state}{qtxt} ")]

    def _render_prompt(self) -> Any:
        tag = "[plan]" if self.agent.plan_mode else "[auto]"
        return [("bold ansigreen", f"tú {tag} › ")]

    def _on_submit(self, buff: Buffer) -> bool:
        text = buff.text.strip()
        if not text:
            return False
        self._append(ChatEntry(kind="user", text=text))
        if text.startswith("/"):
            keep = self.command_handler(text, self.agent, self.client, self)
            if not keep:
                self.app.exit()
        else:
            self._msg_queue.put(text)
            if self.busy:
                self.info(f"(mensaje encolado #{self._msg_queue.qsize()}; se ejecutará al terminar el turno actual)")
        return False

    def _worker(self) -> None:
        while True:
            msg = self._msg_queue.get()
            self.cancel_event.clear()
            self.busy = True
            self._t0 = time.time()
            self.status_label = "pensando"
            self._invalidate()
            try:
                self.agent.run(msg)
            except KeyboardInterrupt:
                self.warn("Interrumpido por el usuario (Ctrl+C).")
            except Exception as exc:
                self.error(f"Error en el agente: {exc}")
            finally:
                self.stream_end()
                self.busy = False
                self.status_label = "listo"
                self._invalidate()
                self._msg_queue.task_done()

    def _ticker(self) -> None:
        while True:
            time.sleep(0.5)
            if self.busy:
                self._invalidate()

    def _show_banner(self) -> None:
        if self.banner_fn is not None:
            import io, contextlib
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.banner_fn(self.agent, self.client)
            out = buf.getvalue().rstrip("\n")
            if out:
                self._append(ChatEntry(kind="raw", text=out))
                return
        self._append(ChatEntry(kind="info", text="=== BLACKHOLE ==="))

    def run(self) -> None:
        self._show_banner()
        threading.Thread(target=self._worker, daemon=True).start()
        threading.Thread(target=self._ticker, daemon=True).start()
        self.app.run()
