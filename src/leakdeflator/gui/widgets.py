"""The parts of the window that Tkinter does not have ready-made: rounded panels and buttons, the steps in the
side bar, tick marks, tags, bars, links and a page that scrolls. Each is drawn on a canvas in the colours of
`theme.py`."""
from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

from leakdeflator.gui import theme
from leakdeflator.gui.theme import px

STEPS = (("inputs", "Set up"), ("findings", "What we find"), ("results", "The answer"))


def step_states(current: str, reachable) -> dict[str, str]:
    """What the side bar shows for each step.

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


def rounded(canvas: tk.Canvas, x0, y0, x1, y1, radius, **options) -> int:
    """A rectangle with rounded corners, as one smooth polygon."""
    r = max(0, min(radius, (x1 - x0) / 2, (y1 - y0) / 2))
    points = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1, x1 - r, y1, x0 + r, y1, x0, y1,
              x0, y1 - r, x0, y0 + r, x0, y0]
    return canvas.create_polygon(points, smooth=True, splinesteps=24, **options)


def draw_tick(canvas: tk.Canvas, x, y, size, colour="#ffffff", **options) -> int:
    """A tick inside the square at (x, y) of side `size`."""
    middle = y + size / 2
    return canvas.create_line(x + size * 0.28, middle + 1, x + size * 0.44, middle + size * 0.17,
                              x + size * 0.72, middle - size * 0.16, fill=colour, width=max(2, size / 12),
                              capstyle="round", joinstyle="round", **options)


def pixels(widget, option: str) -> int:
    """A size option of a widget as a whole number. Tk 8.6 hands some of them back as an object, not as
    text, and `int()` does not take that object."""
    return int(float(str(widget.cget(option))))


def background_of(widget) -> str:
    """The colour behind a widget, so a canvas drawn on it blends in."""
    try:
        return widget.cget("background")
    except tk.TclError:                      # a ttk frame: its colour is the page's
        return theme.BACKGROUND


class Panel(tk.Canvas):
    """A rounded box. Put its content in `.body`; the panel grows to the height of what is inside."""

    def __init__(self, master, fill=theme.PANEL, radius=14, padding=22, width=0) -> None:
        radius, padding = px(radius), px(padding)
        super().__init__(master, highlightthickness=0, background=background_of(master), height=10,
                         width=px(width) if width else 10)
        self.fill, self.radius, self.padding = fill, radius, padding
        self.body = tk.Frame(self, background=fill)
        self.window = self.create_window(padding, padding, window=self.body, anchor="nw")
        self.body.bind("<Configure>", self._fit)
        self.bind("<Configure>", self._draw)
        self.bind("<Destroy>", self._forget)
        # A canvas does not lay out a window that lies outside its visible part, and a new panel is only a
        # few pixels high: the first fit cannot wait for the body to be shown.
        self._pending = None
        self._fit_later()

    def _fit_later(self) -> None:
        if self._pending is None:
            self._pending = self.after_idle(self._fit_now)

    def _fit_now(self) -> None:
        self._pending = None
        self._fit()

    def _forget(self, event) -> None:
        """A panel that is destroyed must not be asked to fit itself afterwards."""
        if event.widget is self and self._pending is not None:
            self.after_cancel(self._pending)
            self._pending = None

    def _fit(self, _event=None) -> None:
        if self.winfo_exists():
            self.body.update_idletasks()
            wanted = self.body.winfo_reqheight() + 2 * self.padding
            if pixels(self, "height") != wanted:
                self.configure(height=wanted)

    def _draw(self, event) -> None:
        self.delete("shape")
        rounded(self, 0, 0, event.width, event.height, self.radius, fill=self.fill, outline="", tags="shape")
        self.tag_lower("shape")
        self.itemconfigure(self.window, width=max(1, event.width - 2 * self.padding))
        self._fit_later()                    # a new width can wrap the text onto more lines


class PillButton(tk.Canvas):
    """A rounded button. `kind` is "primary" (filled, the step's main action), "outline" or "toggle" (an
    outline button that stays filled while `selected`). It answers `configure(state=...)`, `cget("state")`
    and `invoke()` like a ttk button, so the rest of the window need not know it is drawn by hand."""

    def __init__(self, master, text, command=None, kind="outline", height=44, pad=18, font=None) -> None:
        self.font = tkfont.nametofont(font or ("LDButton" if kind == "primary" else "LDBody"), root=master)
        height, pad = px(height), px(pad)
        super().__init__(master, highlightthickness=0, background=background_of(master), height=height,
                         width=self.font.measure(text) + 2 * pad, takefocus=1)
        self.kind, self.text, self.command, self.pad = kind, text, command, pad
        self.state, self.selected, self.hover = "normal", False, False
        self.bind("<Configure>", lambda _e: self._draw())
        self.bind("<Enter>", lambda _e: self._hover(True))
        self.bind("<Leave>", lambda _e: self._hover(False))
        self.bind("<Button-1>", lambda _e: self.invoke())
        self.bind("<Return>", lambda _e: self.invoke())
        self.bind("<space>", lambda _e: self.invoke())
        self.bind("<FocusIn>", lambda _e: self._draw())
        self.bind("<FocusOut>", lambda _e: self._draw())

    # the few options of a ttk button that the window uses
    def configure(self, cnf=None, **options):
        options = {**(cnf or {}), **options}
        redraw = False
        for name in ("state", "text", "command", "selected"):
            if name in options:
                setattr(self, name, str(options.pop(name)) if name == "state" else options.pop(name))
                redraw = True
        if redraw:
            super().configure(width=self.font.measure(self.text) + 2 * self.pad)
            self._draw()
        return super().configure(**options) if options else None

    config = configure

    def cget(self, key):
        return getattr(self, key) if key in ("state", "text", "kind", "selected") else super().cget(key)

    def invoke(self) -> None:
        if self.state == "normal" and self.command is not None:
            self.command()

    def _hover(self, inside: bool) -> None:
        self.hover = inside and self.state == "normal"
        super().configure(cursor="hand2" if self.hover else "")
        self._draw()

    def _colours(self) -> tuple[str, str, str]:
        """Fill, outline and text."""
        off = self.state != "normal"
        if self.kind == "primary":
            fill = theme.ACCENT_FADED if off else (theme.ACCENT_DARK if self.hover else theme.ACCENT)
            return fill, fill, "#ffffff"
        if self.kind == "toggle" and self.selected:
            return theme.ACCENT_SOFT, theme.ACCENT, theme.ACCENT_DARK
        return ("#eef2f3" if self.hover else theme.PANEL), theme.LINE, (theme.LOCKED if off else theme.INK)

    def _draw(self) -> None:
        self.delete("all")
        width, height = self.winfo_width(), self.winfo_height()
        if width < 4:
            width, height = pixels(self, "width"), pixels(self, "height")
        fill, outline, ink = self._colours()
        if self.focus_displayof() is self and self.state == "normal":       # a ring for keyboard users
            rounded(self, 0, 0, width - 1, height - 1, 12, fill="", outline=theme.ACCENT_SOFT, width=3)
        rounded(self, 2, 2, width - 3, height - 3, 10, fill=fill, outline=outline)
        self.create_text(width / 2, height / 2, text=self.text, font=self.font, fill=ink)


class SideSteps(tk.Canvas):
    """The three steps down the side. A click on a finished or open step calls `on_select(name)`.

    The current step has a ring, a finished one a tick, and one that cannot be opened yet is grey. Under each
    name is a short note: "Now", or what the step holds ("2 files"), or "Next".
    """

    ROW, DOT = 60, 14

    def __init__(self, master, on_select) -> None:
        super().__init__(master, width=px(170), height=px(self.ROW * len(STEPS)), highlightthickness=0,
                         background=background_of(master))
        self.on_select = on_select
        self.notes: dict[str, str] = {}
        self.states = step_states("inputs", {"inputs"})
        self._draw()

    def set(self, current: str, reachable, notes: dict | None = None) -> None:
        self.states = step_states(current, reachable)
        if notes is not None:
            self.notes = dict(notes)
        self._draw()

    def click(self, name: str) -> None:
        if self.states[name] in ("done", "open"):
            self.on_select(name)

    def _draw(self) -> None:
        self.delete("all")
        dot = self.DOT
        for position, (name, title) in enumerate(STEPS):
            self._draw_step(position, name, title, dot)
        if theme.SCALE != 1.0:
            self.scale("all", 0, 0, theme.SCALE, theme.SCALE)   # shapes; the text grows with its font

    def _draw_step(self, position, name, title, dot) -> None:
        """One step of the side bar, drawn in pixels at scale 1."""
        state = self.states[name]
        top = 8 + position * self.ROW
        tag = f"step-{name}"
        reachable = state in ("done", "open")
        if position < len(STEPS) - 1:
            self.create_line(11, top + dot, 11, top + self.ROW, width=2,
                             fill=theme.ACCENT if state == "done" else "#d5dcdf")
        if state == "current":
            self.create_oval(0, top - 4, 22, top + dot + 4, fill=theme.ACCENT_SOFT, outline="", tags=tag)
            self.create_oval(4, top, 4 + dot, top + dot, fill=theme.ACCENT, outline=theme.ACCENT, tags=tag)
        elif state == "done":
            self.create_oval(3, top - 1, 19, top + 15, fill=theme.ACCENT, outline=theme.ACCENT, tags=tag)
            draw_tick(self, 3, top - 1, 16, tags=tag)
        else:
            self.create_oval(5, top + 1, 17, top + 13, width=2, tags=tag,
                             outline=theme.ACCENT if state == "open" else theme.LOCKED)
        ink = theme.INK if state != "locked" else theme.HINT
        self.create_text(30, top - 3, text=title, anchor="nw", fill=ink, tags=tag,
                         font="LDStrong" if state == "current" else "LDBody")
        later = "Last" if position == len(STEPS) - 1 else "Next"
        note = "Now" if state == "current" else (self.notes.get(name) or ("Done" if reachable else later))
        self.create_text(30, top + 15, text=note, anchor="nw", fill=theme.HINT, font="LDCaption", tags=tag)
        self.tag_bind(tag, "<Button-1>", lambda _event, step=name: self.click(step))
        self.tag_bind(tag, "<Enter>", lambda _event, hand=reachable: self.configure(cursor="hand2" if hand else ""))
        self.tag_bind(tag, "<Leave>", lambda _event: self.configure(cursor=""))


class Mark(tk.Canvas):
    """The round mark in front of a question: its number, or a tick once it is answered."""

    SIZE = 30

    def __init__(self, master, number: int) -> None:
        super().__init__(master, width=px(self.SIZE + 2), height=px(self.SIZE + 2), highlightthickness=0,
                         background=background_of(master))
        self.number, self.done = number, False
        self._draw()

    def set(self, done: bool) -> None:
        if done != self.done:
            self.done = done
            self._draw()

    def _draw(self) -> None:
        self.delete("all")
        size = px(self.SIZE)
        if self.done:
            self.create_oval(1, 1, size, size, fill=theme.ACCENT, outline=theme.ACCENT)
            draw_tick(self, 1, 1, size - 1)
        else:
            self.create_oval(2, 2, size - 1, size - 1, outline=theme.ACCENT, width=2)
            self.create_text(size / 2 + 1, size / 2 + 1, text=str(self.number), font="LDStrong", fill=theme.ACCENT_DARK)


class CheckBox(tk.Canvas):
    """A tick box in the window's own colour, tied to a `tk.BooleanVar` (the theme's own box is always blue)."""

    BOX = 20

    def __init__(self, master, text, variable: tk.BooleanVar, command=None) -> None:
        self.font = tkfont.nametofont("LDStrong", root=master)
        box = px(self.BOX)
        super().__init__(master, highlightthickness=0, background=background_of(master), height=box + px(6),
                         width=box + px(16) + self.font.measure(text), takefocus=1, cursor="hand2")
        self.text, self.variable, self.command = text, variable, command
        self.bind("<Button-1>", lambda _e: self.toggle())
        self.bind("<space>", lambda _e: self.toggle())
        self.bind("<Return>", lambda _e: self.toggle())
        self.bind("<FocusIn>", lambda _e: self._draw())
        self.bind("<FocusOut>", lambda _e: self._draw())
        self._trace = variable.trace_add("write", lambda *_: self._draw())
        self.bind("<Destroy>", lambda _e: self._forget())
        self._draw()

    def _forget(self) -> None:
        try:
            self.variable.trace_remove("write", self._trace)
        except tk.TclError:
            pass

    def cget(self, key):
        return self.text if key == "text" else super().cget(key)

    def toggle(self) -> None:
        self.variable.set(not self.variable.get())
        if self.command is not None:
            self.command()

    def _draw(self) -> None:
        if not self.winfo_exists():
            return
        self.delete("all")
        box, edge = px(self.BOX), px(2)
        if self.focus_displayof() is self:            # a ring for keyboard users, as on the buttons
            rounded(self, 0, 0, box + edge * 2, box + edge * 2 + 1, px(7), fill="", outline=theme.ACCENT, width=2,
                    tags="focus")
        if self.variable.get():
            rounded(self, edge, edge + 1, box + edge, box + edge + 1, px(5), fill=theme.ACCENT, outline=theme.ACCENT)
            draw_tick(self, edge, edge + 1, box)
        else:
            rounded(self, edge + 1, edge + 2, box + edge - 1, box + edge, px(5), fill=theme.PANEL, outline="#8b979e",
                    width=2)
        self.create_text(box + px(14), box / 2 + edge + 1, text=self.text, anchor="w", font=self.font,
                         fill=theme.INK)


class Tag(tk.Canvas):
    """A small rounded word next to a title, such as "Found"."""

    HEIGHT = 22

    def __init__(self, master, text, fill=theme.FOUND_FILL, ink=theme.FOUND_TEXT) -> None:
        font = tkfont.nametofont("LDKicker", root=master)
        width, height = font.measure(text) + px(20), px(self.HEIGHT)
        super().__init__(master, width=width, height=height, highlightthickness=0,
                         background=background_of(master))
        self.text = text
        rounded(self, 0, 0, width, height, px(8), fill=fill, outline="")
        self.create_text(width / 2, height / 2, text=text, font=font, fill=ink)

    def cget(self, key):
        return self.text if key == "text" else super().cget(key)


class Bar(tk.Canvas):
    """A rounded bar filled up to `part` (0 to 1) of its length.

    A `diverging` bar is drawn from a centre line: `part` runs from -1 to 1, to the right for a value above zero
    and to the left for one below.
    """

    def __init__(self, master, part: float, colour=theme.INFLATION, height=12, diverging: bool = False) -> None:
        super().__init__(master, height=px(height), width=40, highlightthickness=0, background=background_of(master))
        low = -1.0 if diverging else 0.0
        self.part, self.colour, self.diverging = max(low, min(1.0, part)), colour, diverging
        self.bind("<Configure>", lambda _e: self._draw())

    def _draw(self) -> None:
        self.delete("all")
        width, height = self.winfo_width(), self.winfo_height()
        rounded(self, 0, 0, width, height, height / 2, fill=theme.TRACK, outline="")
        if self.diverging:
            middle = width / 2
            reach = max(height / 2, abs(self.part) * middle) if self.part else 0
            if self.part > 0:
                rounded(self, middle, 0, middle + reach, height, height / 2, fill=self.colour, outline="")
            elif self.part < 0:
                rounded(self, middle - reach, 0, middle, height, height / 2, fill=self.colour, outline="")
            self.create_line(middle, -2, middle, height + 2, fill=theme.HINT, width=2, tags="centre")
        elif self.part > 0:                                # a share too small to see still gets a dot
            rounded(self, 0, 0, max(height, width * self.part), height, height / 2, fill=self.colour, outline="")


class TickList(tk.Canvas):
    """Names with a tick in front of each, after a few words in bold. They run on to as many lines as they need."""

    LINE, TICK, GAP = 26, 15, 18

    def __init__(self, master, lead: str, names) -> None:
        super().__init__(master, height=px(self.LINE), width=40, highlightthickness=0,
                         background=background_of(master))
        self.lead, self.names = lead, list(names)
        self.line, self.tick, self.gap = px(self.LINE), px(self.TICK), px(self.GAP)
        self.bold = tkfont.nametofont("LDStrong", root=master)
        self.plain = tkfont.nametofont("LDBody", root=master)
        self.bind("<Configure>", lambda _e: self._draw())

    def _draw(self) -> None:
        self.delete("all")
        width = max(self.winfo_width(), 40)
        self.create_text(0, 2, text=self.lead, anchor="nw", font=self.bold, fill=theme.INK)
        x, y = self.bold.measure(self.lead) + self.gap, 0
        for name in self.names:
            wide = self.tick + px(6) + self.plain.measure(name)
            if x > 0 and x + wide > width:                 # no room left on this line
                x, y = 0, y + self.line
            draw_tick(self, x, y + px(3), self.tick, colour=theme.ACCENT)
            self.create_text(x + self.tick + px(6), y + 2, text=name, anchor="nw", font=self.plain, fill=theme.HINT)
            x += wide + self.gap
        if pixels(self, "height") != y + self.line:
            self.configure(height=y + self.line)


class Link(tk.Label):
    """Underlined text that runs `command` on a click. `configure(state="disabled")` greys it out."""

    def __init__(self, master, text, command) -> None:
        super().__init__(master, text=text, font="LDLink", foreground=theme.ACCENT, cursor="hand2",
                         background=background_of(master), disabledforeground=theme.LOCKED,
                         activeforeground=theme.ACCENT_DARK, takefocus=1, highlightthickness=2,
                         highlightcolor=theme.ACCENT, highlightbackground=background_of(master))
        self.command = command
        self.bind("<Button-1>", lambda _e: self.invoke())
        self.bind("<Return>", lambda _e: self.invoke())
        self.bind("<space>", lambda _e: self.invoke())

    def invoke(self) -> None:
        if str(self.cget("state")) != "disabled":
            self.command()


class ScrollFrame(tk.Frame):
    """A column that scrolls when it is taller than the window. Put the content in `.body`."""

    def __init__(self, master) -> None:
        super().__init__(master, background=background_of(master))
        self.canvas = tk.Canvas(self, highlightthickness=0, background=background_of(master))
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.body = tk.Frame(self.canvas, background=background_of(master))
        self.window = self.canvas.create_window(0, 0, window=self.body, anchor="nw")
        self.body.bind("<Configure>", lambda _e: self._fit())
        self.canvas.bind("<Configure>", self._resize)
        for sequence, step in (("<MouseWheel>", None), ("<Button-4>", -1), ("<Button-5>", 1)):
            self.canvas.bind_all(sequence, lambda event, s=step: self._scroll(event, s), add="+")

    def _resize(self, event) -> None:
        self.canvas.itemconfigure(self.window, width=event.width)
        self._fit()

    def _fit(self) -> None:
        self.canvas.configure(scrollregion=(0, 0, self.body.winfo_reqwidth(), self.body.winfo_reqheight()))
        needed = self.body.winfo_reqheight() > self.canvas.winfo_height() > 1
        # Whether the bar is packed, not whether it is on screen: in a hidden window nothing is mapped, and on
        # macOS such a window still has a size, so asking `winfo_ismapped` packed the bar again on every
        # layout pass and each pack started another pass.
        packed = bool(self.bar.winfo_manager())
        if needed and not packed:
            self.bar.pack(side="right", fill="y", padx=(8, 0))
        elif not needed and packed:
            self.bar.pack_forget()
            self.canvas.yview_moveto(0)

    def _under_pointer(self) -> bool:
        """Whether the pointer is over this column (the wheel is heard by the whole window)."""
        try:
            widget = self.winfo_containing(*self.winfo_pointerxy())
        except (tk.TclError, KeyError):
            return False
        while widget is not None:
            if widget is self:
                return True
            widget = widget.master
        return False

    def _scroll(self, event, step) -> None:
        if self.winfo_exists() and self.bar.winfo_ismapped() and self._under_pointer():
            self.canvas.yview_scroll(step if step is not None else (-1 if event.delta > 0 else 1), "units")
