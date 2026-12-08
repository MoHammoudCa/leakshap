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
    """The three steps in a row. A click on a finished or open step calls `on_select(name)`."""

    CIRCLE, GAP, LINE = 26, 150, 44

    def __init__(self, master, on_select) -> None:
        background = master.winfo_toplevel().cget("background")
        super().__init__(master, width=self.GAP * len(STEPS) - 30, height=self.CIRCLE + 8, highlightthickness=0,
                         background=background)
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
        size, top = self.CIRCLE, 4
        for number, (name, title) in enumerate(STEPS, start=1):
            state = self.states[name]
            left = (number - 1) * self.GAP + 2
            middle = top + size / 2
            tag = f"step-{name}"
            fill, outline, ink, label, weight = {
                "current": (theme.ACCENT, theme.ACCENT, "#ffffff", theme.TEXT, "LDStrong"),
                "done": (theme.ACCENT_SOFT, theme.ACCENT_SOFT, theme.ACCENT, theme.HINT, "LDBody"),
                "open": ("", theme.ACCENT, theme.ACCENT, theme.TEXT, "LDBody"),
                "locked": ("", "#8a8a8a", theme.HINT, theme.HINT, "LDBody"),
            }[state]
            self.create_oval(left, top, left + size, top + size, fill=fill, outline=outline, tags=tag)
            if state == "done":     # a tick
                self.create_line(left + 7, middle + 1, left + 11, middle + 5, left + 19, middle - 4, fill=ink,
                                 width=2, capstyle="round", joinstyle="round", tags=tag)
            else:
                self.create_text(left + size / 2, middle, text=str(number), fill=ink, font="LDStrong", tags=tag)
            self.create_text(left + size + 8, middle, text=title, anchor="w", fill=label, font=weight, tags=tag)
            if number < len(STEPS):
                self.create_line(left + self.GAP - self.LINE - 6, middle, left + self.GAP - 6, middle, fill="#c8c8c8")
            self.tag_bind(tag, "<Button-1>", lambda _event, step=name: self.click(step))
            reachable = state in ("done", "open")
            self.tag_bind(tag, "<Enter>", lambda _event, hand=reachable: self.configure(cursor="hand2" if hand else ""))
            self.tag_bind(tag, "<Leave>", lambda _event: self.configure(cursor=""))
