from dataclasses import dataclass
from input.controller import ControllerInput


@dataclass
class Input:
    x: float = 0.0
    y: float = 0.0


class InputController:
    def __init__(self):
        self.controls = ControllerInput()
        self.input_ = Input()

    def get_input(self) -> Input:
        self.input_.x, self.input_.y = self.controls.get_axes()
        return self.input_

    def stop(self):
        self.controls.stop()