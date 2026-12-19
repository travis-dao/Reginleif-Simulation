import json
import os
import subprocess
import sys
import threading
import time
from math import hypot

LEFT_X_AXIS = 0
LEFT_Y_AXIS = 1
JUMP_BUTTON = 0             # "A" on an Xbox controller
STARTUP_TIMEOUT_S = 6.0     # parent: max wait for the child's handshake
DETECT_TIMEOUT_S = 3.0      # child: Bluetooth controllers enumerate asynchronously


def _child_python() -> str:
    override = os.environ.get("VISUALIZER_PYTHON")
    if override:
        return override
    candidate = os.path.join(sys.prefix, "bin", "python3")
    return candidate if os.path.exists(candidate) else sys.executable


class ControllerInput:
    """Parent-side handle. Latest left-stick (x, y) and A-button state from a reader subprocess.

    Raises RuntimeError if no controller is connected at startup."""

    def __init__(self, deadzone: float = 0.1):
        self._axes = (0.0, 0.0)
        self._jump = False
        self._ready = threading.Event()
        self._error = None

        # SDL settings go only into the child's environment, never os.environ.
        env = os.environ.copy()
        env["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
        env["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

        self._proc = subprocess.Popen(
            [_child_python(), os.path.abspath(__file__), str(deadzone)],
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        threading.Thread(target=self._read, daemon=True).start()

        if not self._ready.wait(timeout=STARTUP_TIMEOUT_S):
            self.stop()
            raise RuntimeError("Controller reader timed out during startup")
        if self._error:
            self.stop()
            raise RuntimeError(self._error)

    def _read(self):
        # Handshake: skip stray stdout lines until {"ready": true} or {"error": "..."}.
        msg = {}
        for line in self._proc.stdout:
            try:
                parsed = json.loads(line)
            except ValueError:
                continue
            if isinstance(parsed, dict) and ("ready" in parsed or "error" in parsed):
                msg = parsed
                break

        if "error" in msg:
            self._error = msg["error"]
        elif not msg.get("ready"):
            self._error = "Controller reader process exited before it was ready (is pygame installed?)"

        self._ready.set()
        if self._error:
            return

        for line in self._proc.stdout:
            try:
                x, y, jump = json.loads(line)
                self._axes = (float(x), float(y))
                self._jump = bool(jump)
            except (ValueError, TypeError):
                pass
        self._axes = (0.0, 0.0)          # reader died: command zero, never hold last value
        self._jump = False

    def get_axes(self) -> tuple[float, float]:
        return self._axes

    def get_jump(self) -> bool:
        return self._jump

    def stop(self):
        self._proc.terminate()
        try:
            self._proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            self._proc.kill()


# ------------------------- child process side -------------------------
def _emit(obj) -> bool:
    try:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()
        return True
    except BrokenPipeError:                          # parent exited
        # Redirect stdout so the flush at interpreter shutdown doesn't fail too.
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        return False


def _worker(deadzone: float):
    import pygame

    pygame.display.init()
    pygame.joystick.init()

    # Wait for the controller: either already enumerated, or announced by an event.
    js = None
    deadline = time.time() + DETECT_TIMEOUT_S
    while js is None and time.time() < deadline:
        if pygame.joystick.get_count() > 0:
            js = pygame.joystick.Joystick(0)
            break
        for e in pygame.event.get():
            if e.type == pygame.JOYDEVICEADDED:
                js = pygame.joystick.Joystick(e.device_index)
                break
        time.sleep(0.02)

    if js is None:
        _emit({"error": "No controller detected. Plug in an Xbox controller and try again."})
        return

    if not _emit({"ready": True}):
        return

    clock = pygame.time.Clock()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.JOYDEVICEADDED and js is None:
                js = pygame.joystick.Joystick(e.device_index)
            elif e.type == pygame.JOYDEVICEREMOVED and js is not None:
                if e.instance_id == js.get_instance_id():
                    js = None

        x = y = 0.0
        jump = False
        if js is not None:
            if js.get_numbuttons() > JUMP_BUTTON:
                jump = bool(js.get_button(JUMP_BUTTON))
            x = js.get_axis(LEFT_X_AXIS)
            y = js.get_axis(LEFT_Y_AXIS)            # stick up is negative; flip so up = +Y
            mag = hypot(x, y)
            if mag < deadzone:
                x = y = 0.0
            elif mag > 1.0:
                x, y = x / mag, y / mag

        if not _emit([x, y, jump]):
            break
        clock.tick(100)


if __name__ == "__main__":
    _worker(float(sys.argv[1]) if len(sys.argv) > 1 else 0.1)