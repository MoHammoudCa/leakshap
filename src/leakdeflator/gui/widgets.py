"""Small parts of the window that Tkinter does not have ready-made."""
from __future__ import annotations

import tkinter as tk

from leakdeflator.gui import theme

STEPS = (("inputs", "Inputs"), ("findings", "Findings"), ("results", "Results"))


def step_states(current: str, reachable) -> dict[str, str]:
    """What the header shows for each step.

    "current" is the step on screen, "done" a reachable step before it, "open" a reachable step after it
    (the user went back), and "locked" a step whose content does not exist yet.
    """
    names = [name for name, _ in STEPS]
    here = names.index(current)
    states = {}
    for position, name in enumerate(names):
        if name == current:
            states[name] = "current"
        elif name not in reachable:
            states[name] = "locked"
        else:
            states[name] = "done" if position < here else "open"
    return states


class StepHeader(tk.Canvas):
    """The three steps as a row of flat tabs. A click on a finished or open step calls `on_select(name)`.

    The current step is in the accent colour with a line under it; a locked step is grey.
    """

    HEIGHT, SPACE, RULE = 44, 30, 3

    def __init__(self, master, on_select) -> None:
        super().__init__(master, width=10, height=self.HEIGHT, highlightthickness=0, background=theme.BACKGROUND)
        self.on_select = on_select
        self.states = step_states("inputs", {"inputs"})
        self._draw()

    def set(self, current: str, reachable) -> None:
        self.states = step_states(current, reachable)
        self._draw()

    def click(self, name: str) -> None:
        if self.states[name] in ("done", "open"):
            self.on_select(name)

    def _draw(self) -> None:
        self.delete("all")
        left = 0
        for number, (name, title) in enumerate(STEPS, start=1):
            state = self.states[name]
            tag = f"step-{name}"
            ink = {"current": theme.ACCENT, "locked": theme.LOCKED}.get(state, theme.TEXT)
            font = "LDStrong" if state == "current" else "LDBody"
            item = self.create_text(left, self.HEIGHT / 2, text=f"{number}  {title}", anchor="w", fill=ink,
                                    font=font, tags=tag)
            x0, _, x1, _ = self.bbox(item)
            if state == "current":
                self.create_rectangle(x0 - 6, self.HEIGHT - self.RULE, x1 + 6, self.HEIGHT, fill=theme.ACCENT,
                                      outline="")
            self.tag_bind(tag, "<Button-1>", lambda _event, step=name: self.click(step))
            reachable = state in ("done", "open")
            self.tag_bind(tag, "<Enter>", lambda _event, hand=reachable: self.configure(cursor="hand2" if hand else ""))
            self.tag_bind(tag, "<Leave>", lambda _event: self.configure(cursor=""))
            left = x1 + self.SPACE
        self.configure(width=max(10, left - self.SPACE + 8))
