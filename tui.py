"""Interfaz de pantalla completa de BlackHole/Alexandria (prompt_toolkit).

Cambios respecto a la versión anterior:
  * Rueda del mouse, PageUp/PageDown y Ctrl+↑/↓ desplazan el chat de verdad (el desplazamiento
    se calcula contando filas reales, con líneas largas ajustadas al ancho).
  * Historial de mensajes (↑/↓) que funciona y se guarda en ~/.blackhole/input_history.
  * Los comandos (/help, /history, /tools, /model...) escriben dentro del chat en vez de perderse.
  * /mouse alterna la rueda (activada) y la selección de texto con el mouse.
"""
from __future__ import annotations

import contextlib
import io
import queue
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from prompt_toolkit.application import Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.data_structures import Point
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import ANSI, to_formatted_text
from prompt_toolkit.history import FileHistory, History, InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout.containers import HSplit, VSplit, Window
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.layout import Layout
from prompt_toolkit.mouse_events import MouseEvent, MouseEventType
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth

from agent import AGENT_NAME, Agent
from ollama_client import OllamaClient

WHEEL_ROWS = 3                       # filas que baja/sube cada "click" de la rueda
SPINNER = "|/-\\"                    # ASCII: los emojis (⏳, ⚙) salen como cuadros en la consola de Windows
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


@dataclass
class ChatEntry:
    kind: str
    text: str = ""
    name: str = ""


def _make_history() -> History:
    """Historial de entrada persistente; si no se puede escribir en disco, solo en memoria."""
    try:
        folder = Path.home() / ".blackhole"
        folder.mkdir(parents=True, exist_ok=True)
        return FileHistory(str(folder / "input_history"))
    except Exception:  # noqa: BLE001
        return InMemoryHistory()


def _wheel(event: MouseEvent, callback: Callable[[int], None]) -> bool:
    if event.event_type == MouseEventType.SCROLL_UP:
        callback(-WHEEL_ROWS)
        return True
    if event.event_type == MouseEventType.SCROLL_DOWN:
        callback(WHEEL_ROWS)
        return True
    return False


class _ChatControl(FormattedTextControl):
    """Texto del chat: la rueda del mouse lo desplaza."""

    def __init__(self, *args: Any, on_scroll: Callable[[int], None], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._on_scroll = on_scroll

    def mouse_handler(self, mouse_event: MouseEvent) -> Any:
        return None if _wheel(mouse_event, self._on_scroll) else NotImplemented


class _InputControl(BufferControl):
    """Caja de entrada: la rueda también desplaza el chat (no importa dónde esté el puntero)."""

    def __init__(self, *args: Any, on_scroll: Callable[[int], None], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._on_scroll = on_scroll

    def mouse_handler(self, mouse_event: MouseEvent) -> Any:
        if _wheel(mouse_event, self._on_scroll):
            return None
        return super().mouse_handler(mouse_event)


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
        self.mouse_on: bool = True
        self.supports_input: bool = False       # los comandos no pueden usar input() dentro de la TUI
        self._t0: float = 0.0
        self._last_key_time: float = 0.0
        self._lock = threading.Lock()
        self._msg_queue: queue.Queue[str] = queue.Queue()
        self.cancel_event = threading.Event()
        self.agent.cancel_event = self.cancel_event
        self._current_assistant: ChatEntry | None = None

        # Desplazamiento: None = seguir el final; un número = índice de la primera línea lógica mostrada.
        self._top: int | None = None
        self._ver = 0                                   # sube cada vez que cambia el contenido
        self._lines_key: tuple[int, bool] | None = None
        self._lines: list[str] = []
        self._widths: list[int] | None = None
        self._ansi_key: Any = None
        self._ansi_val: Any = None
        self._cursor = Point(x=0, y=0)

        self.input_buffer = Buffer(
            name="input",
            history=_make_history(),
            multiline=True,
        )

        self.chat_control = _ChatControl(
            text=self._render_chat,
            get_cursor_position=lambda: self._cursor,
            focusable=True,
            on_scroll=self._scroll_by,
        )
        self.chat_window = Window(content=self.chat_control, wrap_lines=True)

        self.status_window = Window(
            content=FormattedTextControl(text=self._render_status),
            height=1,
            style="class:status",
        )

        self.input_window = Window(
            content=_InputControl(buffer=self.input_buffer, on_scroll=self._scroll_by),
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
            if (now - self._last_key_time) < 0.03:      # Enter muy seguido = texto pegado: salto de línea
                self.input_buffer.insert_text("\n")
                self._last_key_time = now
                return
            self._last_key_time = now
            text = self.input_buffer.text.strip()
            # reset(append_to_history=True) guarda el mensaje Y recarga el historial del buffer;
            # con append_to_history() + text="" las entradas nuevas nunca aparecían con ↑.
            self.input_buffer.reset(append_to_history=bool(text))
            if text:
                self._on_submit(text)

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

        @kb.add("pageup")
        def _(event: Any) -> None:
            self._scroll_by(-max(3, self._chat_rows() - 2))

        @kb.add("pagedown")
        def _(event: Any) -> None:
            self._scroll_by(max(3, self._chat_rows() - 2))

        @kb.add("c-up")
        def _(event: Any) -> None:
            self._scroll_by(-8)

        @kb.add("c-down")
        def _(event: Any) -> None:
            self._scroll_by(8)

        @kb.add("c-home")
        def _(event: Any) -> None:
            self._scroll_top()

        @kb.add("c-end")
        def _(event: Any) -> None:
            self._scroll_bottom()

        @kb.add("end")
        def _(event: Any) -> None:
            if not self.input_buffer.text:
                self._scroll_bottom()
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
                self._ver += 1
            self._top = None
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

        style = Style.from_dict({"status": "bg:#1e293b #94a3b8"})

        self.app = Application(
            layout=Layout(root, focused_element=self.input_window),
            key_bindings=kb,
            style=style,
            full_screen=True,
            mouse_support=Condition(lambda: self.mouse_on),
        )

    # ------------------------------------------------------------------ utilidades
    def _invalidate(self) -> None:
        try:
            self.app.invalidate()
        except Exception:
            pass

    def _append(self, entry: ChatEntry) -> None:
        with self._lock:
            self.entries.append(entry)
            self._ver += 1
        if entry.kind == "user":          # al enviar un mensaje se vuelve al final; el resto no te "arrastra"
            self._top = None
        self._invalidate()

    # ------------------------------------------------------------------ estado del agente (UI contract)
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
            self._ver += 1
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

    # ------------------------------------------------------------------ contenido del chat
    def _get_lines(self) -> list[str]:
        """Líneas lógicas del chat (con códigos ANSI), cacheadas mientras no cambie el contenido."""
        with self._lock:
            ver = self._ver
            snapshot = list(self.entries)
        key = (ver, self.verbose)
        if key == self._lines_key:
            return self._lines

        parts: list[str] = []
        for e in snapshot:
            if e.kind == "raw":
                parts.append(e.text)
            elif e.kind == "user":
                parts.append(f"\n\033[1;32mtú ›\033[0m {e.text}")
            elif e.kind == "assistant":
                parts.append(f"\n\033[1;36m{AGENT_NAME.lower()} ›\033[0m {e.text}")
            elif e.kind == "tool_call":
                parts.append(f"\033[33m  » {e.name}({e.text})\033[0m")
            elif e.kind == "tool_result":
                color = "\033[31m" if e.text.startswith(("ERROR", "El usuario RECHAZ")) else "\033[2m"
                raw_lines = e.text.splitlines() or ["(vacío)"]
                limit = len(raw_lines) if self.verbose else 8
                for ln in raw_lines[:limit]:
                    shown = ln if (self.verbose or len(ln) <= 140) else ln[:139] + "…"
                    parts.append(f"{color}  │ {shown}\033[0m")
                if not self.verbose and len(raw_lines) > 8:
                    parts.append(f"{color}  │ … (+{len(raw_lines) - 8} líneas · Ctrl+T para ver todo)\033[0m")
            elif e.kind == "info":
                parts.append(f"\033[2m{e.text}\033[0m")
            elif e.kind == "warn":
                parts.append(f"\033[33m! {e.text}\033[0m")
            elif e.kind == "error":
                parts.append(f"\033[31mx {e.text}\033[0m")

        full = "\n".join(parts) if parts else "\033[2mBienvenido a BlackHole. Escribe abajo incluso mientras trabaja.\033[0m"
        self._lines = full.split("\n")
        self._widths = None
        self._lines_key = key
        return self._lines

    def _get_widths(self) -> list[int]:
        lines = self._get_lines()
        if self._widths is None or len(self._widths) != len(lines):
            self._widths = [sum(get_cwidth(c) for c in _ANSI_RE.sub("", ln)) for ln in lines]
        return self._widths

    def _render_chat(self) -> Any:
        lines = self._get_lines()
        if self._top is None:
            # Seguir el final: el cursor va AL FINAL de la última línea; así, aunque esa línea ocupe
            # varias filas al ajustarse al ancho, la ventana la muestra completa.
            visible = lines
            last_plain = _ANSI_RE.sub("", lines[-1])
            self._cursor = Point(x=len(last_plain), y=len(lines) - 1)
            top = 0
        else:
            top = max(0, min(self._top, len(lines) - 1))
            visible = lines[top:]
            self._cursor = Point(x=0, y=0)       # el cursor al inicio: la vista arranca en esa línea

        key = (self._lines_key, top, self._top is None)
        if key != self._ansi_key or self._ansi_val is None:
            self._ansi_key = key
            self._ansi_val = to_formatted_text(ANSI("\n".join(visible)))
        return self._ansi_val

    # ------------------------------------------------------------------ desplazamiento
    def _chat_rows(self) -> int:
        info = self.chat_window.render_info
        if info is not None:
            return max(3, info.window_height)
        try:
            return max(3, self.app.output.get_size().rows - 3)
        except Exception:  # noqa: BLE001
            return 20

    def _chat_cols(self) -> int:
        info = self.chat_window.render_info
        if info is not None:
            return max(10, info.window_width)
        try:
            return max(10, self.app.output.get_size().columns)
        except Exception:  # noqa: BLE001
            return 80

    def _scroll_by(self, rows: int) -> None:
        """rows < 0 sube, rows > 0 baja. Cuenta filas reales (una línea larga ocupa varias)."""
        lines = self._get_lines()
        widths = self._get_widths()
        n = len(lines)
        cols = self._chat_cols()
        window = self._chat_rows()

        def height(i: int) -> int:
            return max(1, -(-widths[i] // cols))

        def tail_fits(start: int) -> bool:
            return sum(height(i) for i in range(start, n)) <= window

        if self._top is None:
            cur, used = n, 0                      # primera línea que se ve ahora mismo
            while cur > 0 and used + height(cur - 1) <= window:
                cur -= 1
                used += height(cur)
            cur = min(cur, n - 1)
        else:
            cur = max(0, min(self._top, n - 1))

        if rows < 0:
            need = -rows
            while cur > 0 and need > 0:
                cur -= 1
                need -= height(cur)
        else:
            need = rows
            while cur < n - 1 and need > 0:
                need -= height(cur)
                cur += 1

        self._top = None if tail_fits(cur) else cur
        self._invalidate()

    def _scroll_top(self) -> None:
        self._top = 0 if len(self._get_lines()) > 1 else None
        self._invalidate()

    def _scroll_bottom(self) -> None:
        self._top = None
        self._invalidate()

    # ------------------------------------------------------------------ barra de estado y prompt
    def _render_status(self) -> Any:
        mode = "/plan" if self.agent.plan_mode else "/auto"
        qsize = self._msg_queue.qsize()
        qtxt = f" | en cola: {qsize}" if qsize else ""
        if self.busy:
            elapsed = int(time.time() - self._t0) if self._t0 else 0
            spin = SPINNER[int(time.time() * 4) % len(SPINNER)]
            state = f"{spin} {self.status_label}... ({elapsed}s)"
        else:
            state = "● listo"
        vis = "detallado" if self.verbose else "resumido"
        scroll = ""
        if self._top is not None:
            below = max(0, len(self._get_lines()) - self._top)
            scroll = f" | ↑ historial, {below} líneas debajo (End = ir al final)"
        return [("", f" BlackHole | {mode} | {self.client.model} | vista: {vis} (Ctrl+T) | {state}{qtxt}{scroll} ")]

    def _render_prompt(self) -> Any:
        tag = "[plan]" if self.agent.plan_mode else "[auto]"
        return [("bold ansigreen", f"tú {tag} › ")]

    # ------------------------------------------------------------------ comandos y mensajes
    def _toggle_mouse(self, arg: str) -> None:
        arg = arg.strip().lower()
        self.mouse_on = (arg not in ("off", "no", "0")) if arg else (not self.mouse_on)
        if self.mouse_on:
            self.info("Mouse: rueda ACTIVA para desplazar el chat. Para copiar texto mantén Shift mientras arrastras (o /mouse off).")
        else:
            self.info("Mouse: rueda desactivada; ya puedes seleccionar texto normalmente. Usa PageUp/PageDown para desplazar. (/mouse para reactivar)")
        self._invalidate()

    def _run_command(self, text: str) -> bool:
        """Ejecuta un /comando capturando lo que imprima (print) para mostrarlo dentro del chat."""
        cmd, _, arg = text.partition(" ")
        if cmd.lower() == "/mouse":
            self._toggle_mouse(arg)
            return True
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                keep = self.command_handler(text, self.agent, self.client, self)
        except Exception as exc:  # noqa: BLE001
            self.error(f"Error en el comando {cmd}: {exc}")
            return True
        out = buf.getvalue().rstrip("\n")
        if out:
            self._append(ChatEntry(kind="raw", text=out))
        return bool(keep)

    def _on_submit(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        self._append(ChatEntry(kind="user", text=text))
        if text.startswith("/"):
            if not self._run_command(text):
                self.app.exit()
        else:
            self._msg_queue.put(text)
            if self.busy:
                self.info(f"(mensaje encolado #{self._msg_queue.qsize()}; se ejecutará al terminar el turno actual)")

    # ------------------------------------------------------------------ hilos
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
