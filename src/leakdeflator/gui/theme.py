"""The window's look: colours, fonts and the ttk theme under them.

The window draws its own panels, buttons and step marks (see `widgets.py`) in the colours below. Boxes the user
types in or opens (entries, drop-downs) are ttk widgets. With sv-ttk installed (it comes with
`pip install "leakdeflator[gui]"`) they use the Sun Valley theme; without it they use a built-in theme. The
window looks nearly the same either way, and the layout code never asks which one is in use.
"""
from __future__ import annotations

import os
import sys
from tkinter import font as tkfont
from tkinter import ttk

BACKGROUND = "#f4f6f7"        # the page
PANEL = "#ffffff"             # a panel on it
INK = "#16202a"               # text
HINT = "#55636e"              # quieter text
ACCENT = "#0f766e"            # the main button, the current step, a tick
ACCENT_DARK = "#0b534d"       # the same, pressed or as text on a light ground
ACCENT_SOFT = "#cfe7e4"       # the ring around the current step
ACCENT_FADED = "#9cc5c0"      # the main button when it cannot be pressed
LINE = "#c9d2d6"              # the outline of a box, and of a button that cannot be pressed
BUTTON_LINE = "#7d8a91"       # the outline of a quiet button and of an empty tick box: 3:1 on every ground
HOVER = "#eef2f3"             # a quiet button under the pointer
RULE = "#e4e9eb"              # a thin line between two groups
TRACK = "#eceff1"             # the empty part of a bar
LOCKED = "#aeb9bf"            # a step that cannot be opened yet
INFLATION = "#b4321f"         # the number leakage added, and the bar of the largest leak
INFLATION_SOFT = "#c45a43"    # the bars of the other leaks (3.7:1 on the track; shapes need 3:1)
FOUND_FILL, FOUND_TEXT = "#fbe3de", "#8f2716"
CHECK_FILL, CHECK_TEXT = "#fdf0d5", "#7a4d00"   # a column waiting for the user's call; a warning to read first
LOWERS = "#76838a"            # the bar of a fix that raised the score: neither inflation nor the accent
NOTE_FILL = "#f4f6f7"         # a box inside a panel

# The first family the computer has is used. Tk's own default is hard to read at these sizes.
FAMILIES = {
    "win32": ["Segoe UI Variable Text", "Segoe UI Variable", "Segoe UI"],
    "darwin": [".AppleSystemUIFont", "SF Pro Text", "Helvetica Neue", "Helvetica"],
    "linux": ["Inter", "Noto Sans", "Ubuntu", "Cantarell", "DejaVu Sans", "Liberation Sans", "Helvetica", "Arial"],
}
# name: (size in pixels, weight). Tk reads a negative size as pixels.
FONTS = {"LDCaption": (12, "normal"), "LDKicker": (12, "bold"), "LDSmall": (13, "normal"),
         "LDBody": (14, "normal"), "LDStrong": (14, "bold"), "LDLead": (15, "normal"), "LDButton": (15, "bold"),
         "LDQuestion": (18, "bold"), "LDWord": (18, "bold"), "LDCount": (26, "bold"), "LDTitle": (30, "bold"),
         "LDNumber": (34, "bold")}
# How much larger than at 96 pixels per inch the window is drawn (see `ui_scale`). Set by `apply`.
SCALE = 1.0
SCALE_VARIABLE = "LEAKDEFLATOR_UI_SCALE"


def ui_scale(root) -> float:
    """How much to enlarge the window's text and the sizes that hold it.

    Fonts and sizes are set in pixels. Windows draws them at that size even at 150% or 200% scaling, so they
    look a third to a half smaller there: on Windows the scale is the screen's pixels per inch over 96, never
    below 1. macOS scales by itself (Tk reports 72 pixels per inch there, which must not shrink the window) and
    Linux is left at 1. The environment variable LEAKDEFLATOR_UI_SCALE sets the scale by hand.
    """
    chosen = os.environ.get(SCALE_VARIABLE, "").strip()
    if chosen:
        try:
            return max(0.5, min(4.0, float(chosen)))
        except ValueError:
            pass
    if sys.platform == "win32":
        return max(1.0, round(root.winfo_fpixels("1i") / 96, 2))
    return 1.0


def px(size: float) -> int:
    """A size in pixels at the window's scale."""
    return int(round(size * SCALE))


SUN_VALLEY_FONTS = ("SunValleyCaptionFont", "SunValleyBodyFont", "SunValleyBodyStrongFont",
                    "SunValleyBodyLargeFont", "SunValleySubtitleFont", "SunValleyTitleFont",
                    "SunValleyTitleLargeFont", "SunValleyDisplayFont")


def has_sun_valley() -> bool:
    try:
        import sv_ttk  # noqa: F401
    except ImportError:
        return False
    return True


def pick_family(candidates, available) -> str | None:
    """The first of `candidates` that is among `available`, spelled as the computer spells it.

    Tk ignores the case of a family name, and some systems list every family in lower case.
    """
    spelled = {name.lower(): name for name in available}
    return next((spelled[name.lower()] for name in candidates if name.lower() in spelled), None)


def font_family(root) -> str:
    """The family the window's text uses on this computer."""
    platform = sys.platform if sys.platform in FAMILIES else "linux"
    found = pick_family(FAMILIES[platform], set(tkfont.families(root)))
    return found or tkfont.nametofont("TkDefaultFont", root=root).actual("family")


def _make_fonts(root, family: str) -> None:
    """Our named fonts. Made through Tk itself: a `tkfont.Font` object deletes its font when it is collected."""
    existing = set(tkfont.names(root))
    for name, (size, weight) in FONTS.items():
        action = "configure" if name in existing else "create"
        root.tk.call("font", action, name, "-family", family, "-size", -px(size), "-weight", weight)


def _plain(style: ttk.Style) -> None:
    """A built-in theme for the boxes, on a computer without sv-ttk."""
    if "clam" in style.theme_names():
        style.theme_use("clam")
    style.configure(".", foreground=INK, font="LDBody", bordercolor=LINE, lightcolor=PANEL, darkcolor=PANEL,
                    troughcolor=TRACK, focuscolor=ACCENT)
    for name in ("TEntry", "TCombobox", "TSpinbox"):
        style.configure(name, fieldbackground=PANEL, padding=7)
    style.map("TCombobox", fieldbackground=[("readonly", PANEL), ("disabled", "#eef1f2")])
    style.configure("TButton", background=PANEL, padding=(12, 7))
    style.map("TButton", background=[("active", "#eef2f3"), ("disabled", "#eef1f2")], foreground=[("disabled", LOCKED)])
    style.configure("Treeview", fieldbackground=PANEL, background=PANEL)
    style.configure("Treeview.Heading", font="LDStrong", background="#eef1f2")


def _our_styles(style: ttk.Style) -> None:
    """What both looks share: the page colour under every ttk widget, and a few named styles."""
    root = style.master
    root.tk_setPalette(background=BACKGROUND, foreground=INK, highlightColor=ACCENT, selectBackground=ACCENT,
                       selectForeground="#ffffff")
    root.configure(background=BACKGROUND)
    style.configure(".", background=BACKGROUND)
    for name in ("TFrame", "TLabel", "TRadiobutton", "TCheckbutton", "TLabelframe", "TLabelframe.Label"):
        style.configure(name, background=BACKGROUND)
    style.configure("Panel.TFrame", background=PANEL)
    style.configure("Panel.TLabel", background=PANEL)
    style.configure("Panel.TCheckbutton", background=PANEL)
    style.configure("Head.TLabel", font="LDQuestion")
    style.configure("Big.TLabel", font="LDQuestion")
    style.configure("Hint.TLabel", font="LDSmall", foreground=HINT)
    style.configure("TProgressbar", background=ACCENT, troughcolor=TRACK)
    linespace = tkfont.nametofont("LDBody", root=root).metrics("linespace")
    style.configure("Treeview", rowheight=max(px(26), linespace + 10))


WHEEL_CLASSES = ("TCombobox", "TSpinbox")
# How Tk names the wheel: Windows and macOS, X11's buttons 4 and 5, and the touchpad of Tk 9.
WHEEL_EVENTS = ("MouseWheel", "Button-4", "Button-5", "TouchpadScroll")


def keep_the_wheel_for_the_page(root) -> None:
    """Take the mouse wheel away from drop-downs and number boxes.

    Tk binds the wheel on both to "next value". On a page that scrolls, a user scrolling down with the pointer
    over a box would change its value without seeing it (the target, the group column, the number of bootstrap
    samples). Without these bindings the wheel reaches the page's own binding and scrolls the page. A value is
    still changed with a click, the arrows or the keyboard; an open drop-down list is a Listbox and still scrolls.
    """
    for name in WHEEL_CLASSES:
        for sequence in root.bind_class(name):
            if any(word in sequence for word in WHEEL_EVENTS):
                root.bind_class(name, sequence, "")


def apply(root) -> str:
    """Give the window its look. Returns "sun-valley" or "plain"."""
    global SCALE
    SCALE = ui_scale(root)
    family = font_family(root)
    _make_fonts(root, family)
    style = ttk.Style(root)
    if has_sun_valley():
        import sv_ttk

        sv_ttk.set_theme("light", root)
        # sv-ttk recolours every existing widget each time Tk announces a theme change, and Tk announces
        # one after every style setting. That writes the theme's grey and black into each label and would
        # paint over our own colours. Let it run once now, while no widget of ours exists, then switch it
        # off: the colours are set below, once.
        root.update_idletasks()
        root.unbind_class(root.winfo_class(), "<<ThemeChanged>>")
        for name in SUN_VALLEY_FONTS:
            font = tkfont.nametofont(name, root=root)
            weight = "bold" if "Semibold" in font.cget("family") or font.cget("weight") == "bold" else "normal"
            font.configure(family=family, weight=weight)
        look = "sun-valley"
    else:
        _plain(style)
        # Tk handles a theme change later, when it is idle. On macOS (Tk 8.6), when that work was still
        # pending as the window's widgets were built, Tk kept itself busy with events forever and `update()`
        # never returned (found by the macOS CI job, 10 December 2026). Doing it now, while no widget of ours
        # exists, as the Sun Valley branch above does, kept it quiet in a diagnosis on the runner (the full
        # macOS test run is still to confirm it, see ROADMAP).
        root.update_idletasks()
        look = "plain"
    _our_styles(style)
    keep_the_wheel_for_the_page(root)
    return look
