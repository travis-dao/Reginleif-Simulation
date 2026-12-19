import threading
from math import hypot

# Pressed keys -> direction. Stick convention matches the controller: up = +Y.
_CHAR_KEYS = {
    "w": (0, 1), "s": (0, -1), "a": (-1, 0), "d": (1, 0),
}
_SPECIAL_KEYS = {
    "up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0),
}


class KeyboardInput:
    """Drop-in alternative to ControllerInput for testing without a gamepad.

    WASD or arrow keys emulate the left stick. Uses a global pynput listener,
    so it works without owning a window (on macOS, grant the terminal/IDE
    Input Monitoring / Accessibility permission).

    Space bar acts as the jump button (the "A" button on the controller).

    Same interface as ControllerInput: get_axes() -> (x, y), get_jump() -> bool, stop().
    Raises RuntimeError if pynput is unavailable."""

    def __init__(self, deadzone: float = 0.1):
        try:
            from pynput import keyboard
        except ImportError as exc:
            raise RuntimeError("Keyboard input requires pynput (pip install pynput)") from exc

        self._keyboard = keyboard
        self._deadzone = deadzone
        self._pressed: set[tuple[int, int]] = set()   # held direction vectors, by key id
        self._held: set = set()
        self._jump = False
        self._lock = threading.Lock()

        self._listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self._listener.daemon = True
        self._listener.start()

    def _key_id(self, key):
        """Return a hashable id for a mapped key, or None if unmapped."""
        char = getattr(key, "char", None)
        if char and char.lower() in _CHAR_KEYS:
            return ("c", char.lower())
        name = getattr(key, "name", None)
        if name in _SPECIAL_KEYS:
            return ("s", name)
        return None

    def _is_jump(self, key) -> bool:
        return key == self._keyboard.Key.space

    def _on_press(self, key):
        if self._is_jump(key):
            with self._lock:
                self._jump = True
            return
        kid = self._key_id(key)
        if kid is not None:
            with self._lock:
                self._held.add(kid)

    def _on_release(self, key):
        if self._is_jump(key):
            with self._lock:
                self._jump = False
            return
        kid = self._key_id(key)
        if kid is not None:
            with self._lock:
                self._held.discard(kid)

    def get_axes(self) -> tuple[float, float]:
        x = y = 0.0
        with self._lock:
            for kind, k in self._held:
                dx, dy = (_CHAR_KEYS if kind == "c" else _SPECIAL_KEYS)[k]
                x += dx
                y += dy
        mag = hypot(x, y)
        if mag < self._deadzone:
            return (0.0, 0.0)
        if mag > 1.0:
            x, y = x / mag, y / mag      # diagonals normalized, like the stick
        return (x, y)

    def get_jump(self) -> bool:
        with self._lock:
            return self._jump

    def stop(self):
        self._listener.stop()
        with self._lock:
            self._held.clear()
            self._jump = False