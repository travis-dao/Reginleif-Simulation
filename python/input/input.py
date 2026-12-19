import os
from dataclasses import dataclass

from input.controller import ControllerInput
from input.keyboard import KeyboardInput


@dataclass
class Input:
    x: float = 0.0
    y: float = 0.0
    jump: bool = False


class InputController:
    """Pick the input device with `device`:
        "controller" - gamepad only (raises if none connected)
        "keyboard"   - WASD / arrow keys only
        "auto"       - gamepad if present, otherwise keyboard
    Defaults to the INPUT_DEVICE environment variable, or "auto"."""

    def __init__(self, device: str = "auto"):
        device = (device or os.environ.get("INPUT_DEVICE", "auto")).lower()
        if device == "keyboard":
            self.controls = KeyboardInput()
        elif device == "controller":
            self.controls = ControllerInput()
        elif device == "auto":
            try:
                self.controls = ControllerInput()
            except RuntimeError as e:
                print(f"[input] {e} Falling back to keyboard (WASD / arrows).")
                self.controls = KeyboardInput()
        else:
            raise ValueError(f"Unknown input device: {device!r}")
        self.input_ = Input()

    def get_input(self) -> Input:
        self.input_.x, self.input_.y = self.controls.get_axes()
        self.input_.jump = self.controls.get_jump()
        return self.input_

    def get_jump_input(self) -> bool:
        return self.controls.get_jump()

    def stop(self):
        self.controls.stop()