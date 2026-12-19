import json
import os
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING
from dataclasses import fields, is_dataclass
from enum import Enum
import numpy as np

if TYPE_CHECKING:
    from input.input import Input


def _child_python() -> str:
    """Interpreter for child processes. Prefer the venv's python3, since
    sys.executable may be the mjpython launcher (same main-thread problem)."""
    override = os.environ.get("VISUALIZER_PYTHON")
    if override:
        return override
    candidate = os.path.join(sys.prefix, "bin", "python3")
    return candidate if os.path.exists(candidate) else sys.executable


class PygameWindow:
    """Parent-side handle: one child process (and one window) per instance."""

    def __init__(self, kind: str, send_hz: float = 60.0):
        self.running = True
        self._period = 1.0 / send_hz
        self._last_send = 0.0
        self._proc = subprocess.Popen(
            [_child_python(), os.path.abspath(__file__), kind],
            stdin=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def send(self, **values):
        if not self.running:
            return
        if self._proc.poll() is not None:      # window was closed
            self.running = False
            return

        now = time.time()
        if now - self._last_send < self._period:
            return
        self._last_send = now

        try:
            self._proc.stdin.write(json.dumps(values) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, ValueError):
            self.running = False

    def close(self):
        try:
            self._proc.stdin.close()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=1.0)
        except Exception:
            self._proc.terminate()


class InputVisualizer(PygameWindow):
    """Joystick window. Same interface as before: update(command)."""

    def __init__(self):
        super().__init__("joystick")

    def update(self, command: "Input"):
        self.send(x=command.x, y=command.y)


class StateVisualizer(PygameWindow):
    def __init__(self):
        super().__init__("state", send_hz=20.0)

    @staticmethod
    def _vec(v) -> str:
        return "(" + ", ".join(f"{float(c):+.3f}" for c in v) + ")"

    @staticmethod
    def _is_vec3(value) -> bool:
        return (not isinstance(value, (np.ndarray, type))
                and all(hasattr(value, a) for a in ("x", "y", "z")))

    def update(self, **values):
        flattened = {}

        def flatten(name, value):
            if self._is_vec3(value):                       # Vec3 -> one line, checked first
                flattened[name] = self._vec((value.x, value.y, value.z))
            elif isinstance(value, Enum):
                flattened[name] = value.name
            elif isinstance(value, np.ndarray):
                if value.ndim == 2:
                    for i, row in enumerate(value):
                        flattened[f"{name}[{i}]"] = self._vec(row)
                elif value.ndim == 1:
                    flattened[name] = self._vec(value)
                else:
                    flattened[name] = f"{float(value):+.3f}"
            elif is_dataclass(value) and not isinstance(value, type):
                for field in fields(value):
                    attr = f"{name}.{field.name}" if name else field.name
                    flatten(attr, getattr(value, field.name))
            elif isinstance(value, np.generic):
                flatten(name, value.item())
            else:
                flattened[name] = value

        for name, value in values.items():
            flatten(name, value)

        self.send(**flattened)


# ---------------------------------------------------------------------------
# Child process side: draw functions, one per window kind
# ---------------------------------------------------------------------------
def _draw_joystick(pg, screen, font, s):
    W, R = 320, 100
    cx, cy = W // 2, 135
    x, y = s.get("x", 0.0), s.get("y", 0.0)

    pg.draw.circle(screen, (90, 95, 110), (cx, cy), R, 2)
    pg.draw.line(screen, (65, 70, 85), (cx - R, cy), (cx + R, cy), 1)
    pg.draw.line(screen, (65, 70, 85), (cx, cy - R), (cx, cy + R), 1)

    # Positive Y is up, so invert screen coordinates.
    pg.draw.circle(screen, (227, 44, 27), (int(cx + x * R), int(cy - y * R)), 10)

    screen.blit(font.render(f"X: {x:+.2f}", True, (235, 235, 240)), (30, 275))
    screen.blit(font.render(f"Y: {y:+.2f}", True, (235, 235, 240)), (170, 275))


STATE_ROW_HEIGHT = 20
STATE_TOP_PADDING = 12
STATE_BOTTOM_PADDING = 12
STATE_WIDTH = 350


def _state_window_size(s):
    height = (
        STATE_TOP_PADDING
        + len(s) * STATE_ROW_HEIGHT
        + STATE_BOTTOM_PADDING
    )
    return STATE_WIDTH, max(100, height)


def _draw_state(pg, screen, font, s):
    for i, (k, v) in enumerate(s.items()):
        if isinstance(v, bool):
            txt = f"{k}: {v}"
        elif isinstance(v, (int, float)):
            txt = f"{k}: {v:+.3f}"
        else:
            txt = f"{k}: {v}"

        y = STATE_TOP_PADDING + STATE_ROW_HEIGHT * i
        screen.blit(font.render(txt, True, (235, 235, 240)), (12, y))


# kind -> (caption, (width, height), draw function)
WINDOWS = {
    "joystick": ("Input", (320, 360), _draw_joystick),
    "state":    ("State", (STATE_WIDTH, 100), _draw_state),
}

def _worker(kind: str):
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    import pygame

    title, size, draw = WINDOWS[kind]
    state = {"alive": True, "data": {}}

    def reader():
        for line in sys.stdin:
            try:
                state["data"] = json.loads(line)
            except ValueError:
                pass
        state["alive"] = False

    def _bring_to_front():
        if sys.platform != "darwin":
            return

        try:
            from AppKit import NSApplication

            app = NSApplication.sharedApplication()
            app.activateIgnoringOtherApps_(True)
        except ImportError:
            pass

    threading.Thread(target=reader, daemon=True).start()

    pygame.init()
    screen = pygame.display.set_mode(size)
    pygame.display.set_caption(title)

    _bring_to_front()

    font = pygame.font.Font(None, 20 if kind == "state" else 26)
    clock = pygame.time.Clock()

    while state["alive"]:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                state["alive"] = False

        data = dict(state["data"])

        # Dynamically resize the State window based on parameter count.
        if kind == "state":
            required_size = _state_window_size(data)
            if screen.get_size() != required_size:
                screen = pygame.display.set_mode(required_size)

        screen.fill((25, 28, 35))
        draw(pygame, screen, font, data)
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()

if __name__ == "__main__":
    _worker(sys.argv[1] if len(sys.argv) > 1 else "joystick")