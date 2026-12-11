"""The LeakDeflator desktop interface: audit a dataset and its split without writing code.

Start it with `python -m leakdeflator` or the `leakdeflator-gui` command.
The window has three steps that follow the audit: inputs, findings, results.
Long steps run in a background thread so the window stays responsive and can be cancelled.
"""
from __future__ import annotations

import queue
import sys
from pathlib import Path
import threading
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont
from types import SimpleNamespace

from leakdeflator.core.errors import AuditCancelled, InputError, LeakDeflatorError
from leakdeflator.gui import controller as ctl
from leakdeflator.gui import theme
from leakdeflator.gui.theme import px
from leakdeflator.gui.widgets import (Bar, CheckBox, Mark, Panel, PillButton, ScrollFrame, SideSteps, Tag,
                                      TickList, pixels)

DATA_TYPES = [("Data files", "*.csv *.tsv *.txt *.data *.dat *.xlsx *.xls *.parquet"), ("All files", "*.*")]
SCRIPT_TYPES = [("Python scripts and notebooks", "*.py *.ipynb"), ("All files", "*.*")]
# The key held with Enter or 1, 2, 3. Command exists on macOS only; elsewhere Tk may read it as Control and run
# each key twice, so only one of the two is ever bound.
SHORTCUT_KEY = "Command" if sys.platform == "darwin" else "Control"
PAD = 6
POLL_MS = 100
EDGE = 40        # space between the window's edge and its content
SIDE = 190       # width of the side bar with the three steps
PAGE_LEFT = 20   # space between the side bar and a page
RAIL = 262       # width of the panel on the right of a page
SPLIT_KINDS = {"column": "In a column of the data", "file": "In a separate file"}
# The answers the findings are built from, and the options only the measurement uses (names of the window's
# variables). A change to the first clears the findings and the answer; a change to the second, the answer only.
AUDIT_ANSWERS = ("data_path", "split_mode", "split_column", "split_file", "predictions_path", "script_path", "target",
                 "group_col", "time_col", "id_col", "batch_col", "date_format", "seed", "review_mode", "reported_text",
                 "reported_metric")
MEASURE_OPTIONS = ("metric", "model", "n_boot", "ci_method", "n_repeats")
PAGE_TITLES = {
    "inputs": ("What should we check?", "Three short answers and LeakDeflator can start. Nothing leaves this "
                                        "computer."),
    "findings": ("What we find", "The leaks found in the data and its split, before anything is measured."),
    "results": ("The answer", "The score with the leaks, the score once they are fixed, and what each leak "
                              "accounts for."),
}
# The box at the top of a review's answer: its colour and the colour of its words, by how the check came out.
VERDICT_COLOURS = {"not_reproduced": (theme.FOUND_FILL, theme.FOUND_TEXT),
                   "consistent": (theme.ACCENT_SOFT, theme.ACCENT_DARK),
                   "not_checked": (theme.TRACK, theme.HINT)}
# The colours of a tag, by its word: a leak found, a column to check, or a finding that is only reported.
TAG_COLOURS = {"Found": (theme.FOUND_FILL, theme.FOUND_TEXT), "Check": (theme.CHECK_FILL, theme.CHECK_TEXT),
               "Possible": (theme.TRACK, theme.HINT), "Reported": (theme.TRACK, theme.HINT)}
TILE_COLOURS = {"leaky": theme.INK, "corrected": theme.ACCENT_DARK, "inflation": theme.INFLATION}
BAR_COLOURS = {"main": theme.INFLATION, "other": theme.INFLATION_SOFT, "lowers": theme.LOWERS}


def enable_dpi_awareness() -> None:
    """Sharp text on high-resolution Windows screens."""
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass


class App(tk.Tk):
    """The main window."""

    def __init__(self) -> None:
        super().__init__()
        self.title("LeakDeflator: data-leakage audit")

        self.audit = None
        self.result = None
        self.table_info = None
        self.proxy_vars: dict[str, tk.BooleanVar] = {}
        self.messages: queue.Queue = queue.Queue()
        self.cancel_event: threading.Event | None = None
        self.busy = False
        self._summary_text = ""
        self.loaded_path = None          # the data file whose columns are in the form
        self.audit_answers = None        # the answers the findings on screen were built from
        self.measure_options = None      # the options the answer on screen was measured with
        self._measuring = None           # (audit, options) of the measurement that is running
        self.form_error = None           # (where, message) of the mistake written in the form, if any
        self.exported_folder = None      # where the last report was saved

        self._make_vars()
        self._make_layout()             # sets the theme, and with it the scale of the window
        width, height, smallest_width, smallest_height = ctl.initial_size(
            self.winfo_screenwidth(), self.winfo_screenheight(), theme.SCALE)
        self.geometry(f"{width}x{height}")
        self.minsize(smallest_width, smallest_height)
        self._bind_keys()
        self._set_controls("normal")
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(POLL_MS, self._poll)

    # ------------------------------------------------------------------ state
    def _make_vars(self) -> None:
        self.review_mode = tk.StringVar(value="own")
        self.reported_text = tk.StringVar()
        self.reported_metric = tk.StringVar()
        self.estimand_hint = tk.StringVar()
        self.data_path = tk.StringVar()
        self.split_mode = tk.StringVar(value="column")
        self.split_column = tk.StringVar()
        self.split_file = tk.StringVar()
        self.predictions_path = tk.StringVar()
        self.script_path = tk.StringVar()
        self.target = tk.StringVar()
        self.group_col = tk.StringVar(value=ctl.NONE)
        self.time_col = tk.StringVar(value=ctl.NONE)
        self.id_col = tk.StringVar(value=ctl.NONE)
        self.batch_col = tk.StringVar(value=ctl.NONE)
        self.date_format = tk.StringVar(value="")
        self.metric = tk.StringVar(value="auto")
        self.model = tk.StringVar(value="boosting")
        self.n_boot = tk.StringVar(value="2000")
        self.ci_method = tk.StringVar(value="bca")
        self.n_repeats = tk.StringVar(value="5")
        self.seed = tk.StringVar(value="42")
        self.data_note = tk.StringVar()          # what was read from the data file
        self.status = tk.StringVar(value=ctl.START_STATUS)
        self.progress = tk.DoubleVar(value=0.0)
        self.fixes_head = tk.StringVar()          # "2 leaks to fix"
        self.fixes_names = tk.StringVar()         # the leaks by name
        self.fixes_text = tk.StringVar()          # what measuring will do with them
        self.verdict_text = tk.StringVar()
        self.estimand_text = tk.StringVar()
        self.proxy_text = tk.StringVar()
        self.sensitivity_text = tk.StringVar()
        self.sensitivity_hint = tk.StringVar(value=ctl.SENSITIVITY_HINT)
        self.copy_inputs = tk.BooleanVar(value=False)

    # ----------------------------------------------------------------- layout
    def _make_layout(self) -> None:
        self.look = theme.apply(self)   # "sun-valley", or "plain" where sv-ttk is not installed
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        # The side bar: the tool's name and the three steps.
        side = tk.Frame(self, background=theme.BACKGROUND, width=px(SIDE))
        side.grid(row=0, column=0, rowspan=2, sticky="ns")
        side.grid_propagate(False)
        word = tk.Frame(side, background=theme.BACKGROUND)
        word.pack(anchor="w", padx=(34, 0), pady=(26, 30))
        self._text(word, "Leak", "LDWord").pack(side="left")
        self._text(word, "Deflator", "LDWord", theme.ACCENT).pack(side="left")
        self.header = SideSteps(side, on_select=self.show_step)
        self.header.pack(anchor="w", padx=(30, 0))

        self._make_footer()

        # The three pages share one place; only the current step is on screen. Each opens with a title
        # and one line under it.
        stack = tk.Frame(self, background=theme.BACKGROUND)
        stack.grid(row=0, column=1, sticky="nsew")
        stack.columnconfigure(0, weight=1)
        stack.rowconfigure(0, weight=1)
        # A page: its title and line, its content under them, and a place on the right for a side panel
        # that starts level with the title.
        self.pages, self.page_titles, self.rails, bodies = {}, {}, {}, {}
        for name, (title, line) in PAGE_TITLES.items():
            page = tk.Frame(stack, background=theme.BACKGROUND)
            page.columnconfigure(0, weight=1)
            page.rowconfigure(2, weight=1)
            top = tk.Frame(page, background=theme.BACKGROUND)
            top.grid(row=0, column=0, sticky="w", padx=(PAGE_LEFT, 0), pady=(22, 0))
            head = self._text(top, title, "LDTitle")
            head.pack(side="left")
            lead = self._text(page, line, "LDLead", theme.HINT)
            lead.grid(row=1, column=0, sticky="w", padx=(PAGE_LEFT, 0), pady=(6, 16))
            bodies[name] = tk.Frame(page, background=theme.BACKGROUND)
            bodies[name].grid(row=2, column=0, sticky="nsew", padx=(PAGE_LEFT, 0))
            self._wrap(lead, bodies[name])        # a long line under the title runs on, it is not cut
            if name != "results":                 # the answer's title is fitted with its number, see below
                self._wrap(head, bodies[name])
            self.rails[name] = tk.Frame(page, background=theme.BACKGROUND)
            self.rails[name].grid(row=0, column=1, rowspan=3, sticky="n", padx=(30, EDGE), pady=(28, 0))
            self.pages[name], self.page_titles[name] = page, (head, lead)
        self.actions = {name: tk.Frame(self.action_bar, background=theme.BACKGROUND) for name in self.pages}
        self.backs = {name: tk.Frame(self.back_bar, background=theme.BACKGROUND) for name in self.pages}
        self.inputs_tab, self.findings_tab, self.results_tab = bodies.values()
        self.reachable = {"inputs"}
        self.step = "inputs"

        self._make_inputs()
        self._make_findings()
        self._make_results()
        self.show_step("inputs")

    def _text(self, parent, text="", font="LDBody", colour=theme.INK, **options) -> tk.Label:
        """A line of text on the colour of whatever it sits on."""
        if "textvariable" not in options:
            options["text"] = text
        return tk.Label(parent, font=font, foreground=colour, background=parent.cget("background"),
                        anchor="w", justify="left", padx=0, pady=0, borderwidth=0, **options)

    def _wrap(self, label, inside, margin: int = 0) -> None:
        """Keep the lines of `label` as wide as `inside`, less `margin`, whatever the window's width."""
        def fit(event) -> None:
            width = max(160, event.width - margin)
            if label.winfo_exists() and pixels(label, "wraplength") != width:
                label.configure(wraplength=width)

        inside.bind("<Configure>", fit, add="+")

    def _rule(self, parent, **pack) -> None:
        tk.Frame(parent, background=theme.RULE, height=1).pack(fill="x", **pack)

    def show_step(self, name: str) -> None:
        """Put a step on screen, if its content exists."""
        if name not in self.reachable:
            if self.step in self.reachable:
                return
            name = "inputs"                 # the step on screen was cleared: go back to the first one
        for other, page in self.pages.items():
            if other != name:
                page.grid_remove()
        self.pages[name].grid(row=0, column=0, sticky="nsew")
        for rows in (self.actions, self.backs):
            for other, row in rows.items():
                if other == name:
                    row.pack(side="left")
                else:
                    row.pack_forget()
        moved, self.step = name != self.step, name
        self.header.set(name, self.reachable, self._step_notes())
        if moved and not self.busy:         # the line says what this step waits for, not what another one said
            self.status.set(self._resting_status(name))

    def _resting_status(self, step: str) -> str:
        stand_in = self.audit is not None and self.audit.estimand == "reviewer_filter"
        return ctl.resting_status(step, loaded=self.table_info is not None, checked=self.audit is not None,
                                  flagged=bool(self.proxy_vars), stand_in=stand_in,
                                  ready=bool(self.marks) and all(mark.done for mark in self.marks))

    def _step_notes(self) -> dict[str, str]:
        """The short note under each finished step in the side bar: what it holds."""
        files = [self.data_path.get().strip(),
                 self.split_file.get().strip() if self.split_mode.get() == "file" else "",
                 self.predictions_path.get().strip(), self.script_path.get().strip()]
        count = sum(1 for path in files if path)
        notes = {"inputs": f"{count} file{'' if count == 1 else 's'}" if count else ""}
        if self.audit is not None:
            findings = list(self.audit.findings.values())
            found, checks = ctl.leak_count(findings), ctl.check_count(findings)
            notes["findings"] = f"{found} leak{'' if found == 1 else 's'}" + (f", {checks} to check" if checks else "")
        return notes

    def _file_row(self, parent, var, command):
        """A path box with its 'Choose file' button."""
        line = tk.Frame(parent, background=parent.cget("background"))
        button = ttk.Button(line, text="Choose file", command=command)
        button.pack(side="right", ipady=3)              # packed first, so a narrow row shrinks the box, not it
        entry = ttk.Entry(line, textvariable=var, width=8)
        entry.pack(side="left", fill="x", expand=True, padx=(0, 10), ipady=4)
        return line, entry, button

    def _stack_when_narrow(self, holder, parts, gap: int = 12, anchor: str = "w"):
        """Lay `parts` (widget, fill) side by side in `holder`, or one under the other when `holder` is narrower
        than their widths together. Nothing is then cut off at the smallest window size. `anchor` says how
        parts of different heights line up side by side. Returns the function that does the fitting.

        The parts are stacked only when the window decides the holder's width. While the form's scroll area has
        no width of its own (a hidden window on Windows, a window that is not laid out yet), the holder is as
        wide as its content asks, so stacking would change the very width it is judged by, and the layout would
        go back and forth without end. As a second guard, a holder that still flips four times at one window
        width stays stacked until the window is resized.
        """
        seen = {"window": None, "flips": 0}

        def fit(_event=None) -> None:
            width = holder.winfo_width()
            need = sum(widget.winfo_reqwidth() for widget, _ in parts) + gap * (len(parts) - 1)
            window = self.winfo_width()
            if window != seen["window"]:
                seen.update(window=window, flips=0)
            sized = self.inputs_scroll.canvas.winfo_width() > 1
            side = "left" if width <= 1 or not sized or need <= width else "top"
            packed = parts[0][0].winfo_manager() and parts[0][0].pack_info().get("side")
            if packed == side:
                return
            if packed:                                   # a change of mind, not the first layout
                if side == "left" and seen["flips"] >= 4:
                    return
                seen["flips"] += 1
            for position, (widget, fill) in enumerate(parts):
                last = position == len(parts) - 1
                widget.pack_forget()
                if side == "left":
                    widget.pack(side="left", anchor=anchor, fill="x" if fill else None, expand=bool(fill),
                                padx=(0, 0 if last else gap))
                else:
                    widget.pack(side="top", anchor="w", fill="x" if fill else None, pady=(0, 0 if last else 8))

        holder.bind("<Configure>", fit, add="+")
        fit()
        return fit

    def _question(self, parent, number: int, text: str) -> tk.Frame:
        """A numbered question. Returns the frame its answer goes into; the mark turns into a tick later."""
        row = tk.Frame(parent, background=theme.BACKGROUND)
        row.pack(fill="x", pady=(0, 22))
        mark = Mark(row, number)
        mark.pack(side="left", anchor="n", padx=(0, 14))
        answer = tk.Frame(row, background=theme.BACKGROUND)
        answer.pack(side="left", fill="x", expand=True)
        label = self._text(answer, text, "LDQuestion")
        label.pack(anchor="w", pady=(2, 8))
        self._wrap(label, answer)                 # onto a second line in a narrow window, not cut off
        self.marks.append(mark)
        self.questions.append(label)
        return answer

    def _form_note(self, parent) -> tk.Label:
        """A line in red for a mistake in the form. It is put on screen by `_form_error` only."""
        note = self._text(parent, "", "LDSmall", theme.FOUND_TEXT)
        self._wrap(note, parent)
        return note

    def _make_inputs(self) -> None:
        page = self.inputs_tab
        page.columnconfigure(0, weight=1)
        page.rowconfigure(0, weight=1)
        column = self.inputs_scroll = ScrollFrame(page)
        column.grid(row=0, column=0, sticky="nsew")
        main = column.body
        self.marks, self.questions = [], []

        # -- 1. the data
        answer = self._question(main, 1, "Where is your data?")
        line, self.data_entry, _ = self._file_row(answer, self.data_path, self._browse_data)
        line.pack(fill="x")
        self.data_entry.bind("<Return>", lambda _e: self._load_columns())
        self.data_entry.bind("<FocusOut>", lambda _e: self._read_typed_path(), add="+")
        self.form_notes = {"data": self._form_note(answer)}
        self._text(answer, font="LDSmall", colour=theme.ACCENT_DARK, textvariable=self.data_note).pack(
            anchor="w", pady=(5, 0))

        # -- 2. the split
        answer = self._question(main, 2, "How was it split into training and test rows?")
        line = tk.Frame(answer, background=theme.BACKGROUND)
        line.pack(fill="x")
        self.split_kind = tk.StringVar(value=SPLIT_KINDS["column"])
        kind = ttk.Combobox(line, textvariable=self.split_kind, values=list(SPLIT_KINDS.values()),
                            state="readonly", width=22)
        kind.bind("<<ComboboxSelected>>", lambda _e: self._split_kind_chosen())
        self.split_holder = tk.Frame(line, background=theme.BACKGROUND)     # the one split field that applies
        self._stack_when_narrow(line, [(kind, False), (self.split_holder, True)], gap=10)
        self.split_combo = ttk.Combobox(self.split_holder, textvariable=self.split_column, state="readonly")
        self.split_file_row, self.split_entry, self.split_button = self._file_row(
            self.split_holder, self.split_file, self._browse_split)
        self.split_hint = self._text(answer, "A split file needs the columns 'row_id' and 'split'; the labels "
                                             "are 'train' and 'test'.", "LDSmall", theme.HINT)
        self._wrap(self.split_hint, answer)
        self.form_notes["split"] = self._form_note(answer)

        # -- 3. the columns
        answer = self._question(main, 3, "Which column does the model predict?")
        pair = tk.Frame(answer, background=theme.BACKGROUND)
        pair.pack(fill="x")
        pair.columnconfigure((0, 1), weight=1, uniform="pair")
        self.role_combos = {}
        for position, (caption, var, key) in enumerate((("The model predicts", self.target, "target"),
                                                        ("Rows belong to", self.group_col, "group"))):
            cell = tk.Frame(pair, background=theme.BACKGROUND)
            cell.grid(row=0, column=position, sticky="ew", padx=(0, 7) if position == 0 else (7, 0))
            self._text(cell, caption, "LDCaption", theme.HINT).pack(anchor="w", pady=(0, 2))
            combo = ttk.Combobox(cell, textvariable=var, state="readonly")
            combo.pack(fill="x", ipady=4)
            self.role_combos[key] = combo
        hint = tk.Frame(answer, background=theme.BACKGROUND)
        hint.pack(anchor="w", pady=(8, 0))
        words = self._text(hint, "The second box says which rows belong together, such as one patient.", "LDSmall",
                           theme.HINT)
        words.pack(side="left")
        self.suggest_button = PillButton(hint, "Suggest it for me", self._suggest_groups, height=30, pad=12,
                                         font="LDSmall")
        self.suggest_button.pack(side="left", padx=(8, 0))
        self._wrap(words, answer, margin=self.suggest_button.winfo_reqwidth() + 16)
        self.suggest_label = self._text(answer, "", "LDSmall", theme.HINT)
        self.suggest_label.pack(anchor="w")
        self._wrap(self.suggest_label, answer)
        self.form_notes["target"] = self._form_note(answer)

        # -- the rarer things, each behind a button
        more = tk.Frame(main, background=theme.BACKGROUND)
        more.pack(fill="x", padx=(46, 0))
        more.columnconfigure(0, weight=1)           # rows: buttons, review, extra files, the advanced button, a
        self.form_notes["more"] = self._form_note(more)     # note in red for a mistake in these, the options
        buttons = tk.Frame(more, background=theme.BACKGROUND)
        buttons.grid(row=0, column=0, sticky="ew")
        self.review_button = PillButton(buttons, "I am reviewing someone else's result", self._toggle_review,
                                        kind="toggle", height=42)
        self.extras_button = PillButton(buttons, "Add predictions or the script", self._toggle_extras,
                                        kind="toggle", height=42)
        self._stack_when_narrow(buttons, [(self.review_button, False), (self.extras_button, False)])
        self.advanced_button = PillButton(more, "Advanced options", self.toggle_advanced, kind="toggle",
                                          height=42)             # on its own line: three do not fit side by side
        self.advanced_button.grid(row=3, column=0, sticky="w", pady=(12, 0))

        self.reported_row = tk.Frame(more, background=theme.BACKGROUND)      # shown in a review only
        score = tk.Frame(self.reported_row, background=theme.BACKGROUND)
        self._text(score, "Reported score", "LDStrong").grid(row=0, column=0, sticky="w")
        self.reported_entry = ttk.Entry(score, textvariable=self.reported_text, width=10)
        self.reported_entry.grid(row=0, column=1, sticky="w", padx=(8, 0), ipady=3)
        # Under the box, not beside it: beside it the row is wider than the smallest window.
        self.reported_hint = self._text(score, "e.g. 0.80 or 80%", "LDCaption", theme.HINT)
        self.reported_hint.grid(row=1, column=1, sticky="w", padx=(8, 0), pady=(2, 0))
        which = tk.Frame(self.reported_row, background=theme.BACKGROUND)
        self._text(which, "Reported metric", "LDStrong").pack(side="left")
        self.reported_combo = self._labelled_combo(which, self.reported_metric, "metric",
                                                   ctl.REPORTED_METRIC_CHOICES, width=18)
        self.reported_combo.pack(side="left", padx=(8, 0), ipady=3)
        # By their tops: the score has its hint under it, and the two boxes should stay on one line.
        self._stack_when_narrow(self.reported_row, [(score, False), (which, False)], gap=20, anchor="nw")

        self.extras_row = tk.Frame(more, background=theme.BACKGROUND)        # predictions and the script
        self.extras_shown = False
        fields = (("Predictions file", self.predictions_path, self._browse_predictions,
                   "With predictions ('row_id', 'prediction', optional 'score'), LeakDeflator scores that model "
                   "without retraining. Leave empty to retrain LeakDeflator's reference model."),
                  ("Script or notebook", self.script_path, self._browse_script,
                   "The code that produced the result (.py or .ipynb). It is read, never run, for leaks that "
                   "only the code shows, such as a scaler fitted before the split."))
        entries, cells = [], []
        for caption, var, command, help_text in fields:
            cell = tk.Frame(self.extras_row, background=theme.BACKGROUND)
            self._text(cell, caption, "LDStrong").pack(anchor="w", pady=(0, 4))
            line, entry, _ = self._file_row(cell, var, command)
            line.pack(fill="x")
            said = self._text(cell, help_text, "LDSmall", theme.HINT, wraplength=px(270))
            said.pack(anchor="w", pady=(4, 0))
            self._wrap(said, cell)
            entries.append(entry)
            cells.append((cell, True))
        self.predictions_entry, self.script_entry = entries
        self._stack_when_narrow(self.extras_row, cells, gap=16)

        self.advanced_open = False
        self.advanced_body = tk.Frame(more, background=theme.BACKGROUND)
        body = self.advanced_body
        body.columnconfigure((0, 1), weight=1, uniform="advanced")
        self.role_combos["time"] = ttk.Combobox(body, textvariable=self.time_col, state="readonly")
        self.role_combos["id"] = ttk.Combobox(body, textvariable=self.id_col, state="readonly")
        self.role_combos["batch"] = ttk.Combobox(body, textvariable=self.batch_col, state="readonly")
        for key in ("time", "id", "batch"):
            self.role_combos[key].configure(width=10)
        self.date_format_entry = ttk.Entry(body, textvariable=self.date_format, width=10)
        self.metric_combo = self._labelled_combo(body, self.metric, "metric", ctl.METRIC_CHOICES, width=10)
        self.model_combo = self._labelled_combo(body, self.model, "model", ctl.MODEL_CHOICES, width=10)
        self.n_boot_box = ttk.Spinbox(body, from_=0, to=10000, increment=100, textvariable=self.n_boot, width=8)
        self.ci_combo = self._labelled_combo(body, self.ci_method, "ci_method", ctl.CI_METHOD_CHOICES, width=10)
        self.n_repeats_box = ttk.Spinbox(body, from_=0, to=50, textvariable=self.n_repeats, width=8)
        self.seed_box = ttk.Spinbox(body, from_=0, to=2 ** 31 - 1, textvariable=self.seed, width=8)
        note = self._text(body, "For experts. The defaults are right for most audits.", "LDSmall", theme.HINT)
        note.grid(row=0, column=0, columnspan=2, sticky="w", pady=(4, 0))
        fields = [("Time column", self.role_combos["time"]), ("Row ID column", self.role_combos["id"]),
                  ("Batch or site column (reported)", self.role_combos["batch"]),
                  ("Date format, e.g. %d/%m/%Y", self.date_format_entry),
                  ("Metric", self.metric_combo), ("Reference model", self.model_combo),
                  ("Bootstrap samples (for the ranges)", self.n_boot_box), ("Interval method", self.ci_combo),
                  ("Repeats with other random splits", self.n_repeats_box), ("Random seed", self.seed_box)]
        captions = []
        for i, (caption, widget) in enumerate(fields):          # two columns: a value is never cut short
            row, col = 1 + (i // 2) * 2, i % 2
            pad = (0, 8) if col == 0 else (8, 0)
            label = self._text(body, caption, "LDCaption", theme.HINT)
            label.grid(row=row, column=col, sticky="w", padx=pad, pady=(10, 2))
            widget.grid(row=row + 1, column=col, sticky="ew", padx=pad, ipady=3)
            captions.append(label)

        def wrap_captions(event) -> None:            # a caption runs on to a second line, it is not cut
            width = max(60, event.width // 2 - 12)
            for label in captions:
                if pixels(label, "wraplength") != width:
                    label.configure(wraplength=width)

        body.bind("<Configure>", wrap_captions, add="+")

        # -- the side panel: what is not on the page (who is audited, what the scores will describe) and what
        # the form still lacks. It does not repeat the answers; the ticks on the questions show those.
        rail = Panel(self.rails["inputs"], width=RAIL)
        rail.pack()
        self._text(rail.body, "YOUR AUDIT", "LDKicker", theme.HINT).pack(anchor="w", pady=(0, 12))
        self.summary_vars = {key: tk.StringVar() for key in ("mode", "needed", "group")}
        self._text(rail.body, "Auditing", "LDCaption", theme.HINT).pack(anchor="w")
        self._text(rail.body, font="LDStrong", textvariable=self.summary_vars["mode"]).pack(anchor="w")
        self._text(rail.body, font="LDCaption", colour=theme.HINT, textvariable=self.estimand_hint,
                   wraplength=px(RAIL - 48)).pack(anchor="w", pady=(2, 0))
        tk.Frame(rail.body, background=theme.RULE, height=1).pack(fill="x", pady=12)
        self._text(rail.body, "Before you start", "LDCaption", theme.HINT).pack(anchor="w")
        self._text(rail.body, font="LDStrong", textvariable=self.summary_vars["needed"],
                   wraplength=px(RAIL - 48)).pack(anchor="w", pady=(2, 0))
        self.group_note = self._text(rail.body, font="LDCaption", colour=theme.HINT,
                                     textvariable=self.summary_vars["group"], wraplength=px(RAIL - 48))

        self.detect_button = PillButton(self.actions["inputs"], "Look for leaks", self._detect, kind="primary",
                                        height=48, pad=28)
        self.detect_button.pack(side="right")

        for var in (self.data_path, self.split_mode, self.split_column, self.split_file, self.target,
                    self.group_col, self.review_mode):
            var.trace_add("write", lambda *_: self._answers_changed())
        for var in (self.predictions_path, self.script_path):
            var.trace_add("write", lambda *_: self._extras_changed())
        self.predictions_path.trace_add("write", lambda *_: self._update_hint())
        for name in AUDIT_ANSWERS:
            getattr(self, name).trace_add("write", lambda *_: self._answers_moved())
        for name in MEASURE_OPTIONS:
            getattr(self, name).trace_add("write", lambda *_: self._options_moved())
        for name in AUDIT_ANSWERS + MEASURE_OPTIONS:      # a mistake's note goes once an answer changes
            getattr(self, name).trace_add("write", lambda *_: self._clear_form_error())
        self._split_mode_changed()
        self._review_changed()
        self._answers_changed()

    def _labelled_combo(self, parent, code_var, kind: str, codes, **options) -> ttk.Combobox:
        """A drop-down that shows words ("Gradient boosting (default)") while `code_var` keeps the code.

        The words are written into the drop-down itself, not through a second variable: the code variable is
        the one place the choice is kept, and the drop-down follows it."""
        combo = ttk.Combobox(parent, values=[ctl.choice_label(kind, c) for c in codes], state="readonly", **options)

        def show(*_) -> None:
            combo.set(ctl.choice_label(kind, code_var.get()))

        combo.bind("<<ComboboxSelected>>", lambda _e: code_var.set(ctl.choice_code(kind, combo.get())))
        code_var.trace_add("write", show)
        show()
        return combo

    def _answers_changed(self) -> None:
        """Tick the questions that are answered, and say in the side panel what the form still lacks."""
        data = self.data_path.get().strip()
        by_column = self.split_mode.get() == "column"
        split = self.split_column.get().strip() if by_column else self.split_file.get().strip()
        target, group = self.target.get().strip(), ctl.optional(self.group_col.get())
        loaded = self.table_info is not None and bool(data) and data == self.loaded_path
        for mark, done in zip(self.marks, (loaded, bool(split), bool(target))):
            mark.set(done)
        self.summary_vars["needed"].set(ctl.still_needed(loaded, bool(split), bool(target)))
        self.summary_vars["group"].set(ctl.NO_GROUP_NOTE if loaded and group is None else "")
        if self.summary_vars["group"].get():
            self.group_note.pack(anchor="w", pady=(8, 0))
        else:
            self.group_note.pack_forget()
        self.summary_vars["mode"].set("Someone else's result" if self.review_mode.get() == "review"
                                      else "My own work")
        waiting = (ctl.START_STATUS, ctl.ANSWERING_STATUS, ctl.READY_STATUS)
        if self.step == "inputs" and not self.busy and self.status.get() in waiting:
            self.status.set(self._resting_status("inputs"))     # "ready" once the third answer is in

    # ------------------------------------------------------------ a mistake in the form
    # Where each kind of mistake is written: under its question, or under the rarer fields (which are opened).
    FORM_PLACES = {"data": "data", "split": "split", "target": "target", "predictions": "more", "review": "more",
                   "options": "more"}

    def _form_error(self, where: str, message: str) -> None:
        """Write a mistake in the form under the question it belongs to, in red, and bring it into view.
        No pop-up: the message sits where the answer is given."""
        self._clear_form_error()
        self.form_error = (where, message)
        if where == "predictions" and not self.extras_shown:
            self._show_extras(True)
        if where == "review" and self.review_mode.get() != "review":
            self._toggle_review()
        if where == "options" and not self.advanced_open:
            self.toggle_advanced()
        self.form_error = (where, message)          # opening a part of the form may have cleared it
        note = self.form_notes[self.FORM_PLACES.get(where, "more")]
        note.configure(text=message)
        if note is self.form_notes["more"]:
            note.grid(row=4, column=0, sticky="w", pady=(10, 0))
        elif where == "data":
            note.pack(anchor="w", pady=(6, 0), after=self.data_entry.master)
        else:
            note.pack(anchor="w", pady=(6, 0))
        self.show_step("inputs")
        self.status.set(ctl.FORM_ERROR_STATUS)
        self.update_idletasks()
        body, canvas = self.inputs_scroll.body, self.inputs_scroll.canvas
        if body.winfo_height() > canvas.winfo_height() > 1:        # scroll so the note is on screen
            top = (note.winfo_rooty() - body.winfo_rooty() - canvas.winfo_height() / 2) / body.winfo_height()
            canvas.yview_moveto(max(0.0, min(1.0, top)))

    def _clear_form_error(self) -> None:
        if self.form_error is None:
            return
        self.form_error = None
        if self.status.get() == ctl.FORM_ERROR_STATUS:
            self.status.set(self._resting_status(self.step))
        for name, note in self.form_notes.items():
            note.configure(text="")
            if name == "more":
                note.grid_remove()
            else:
                note.pack_forget()

    # ----------------------------------------------------- answers that changed after the checks
    def _values_of(self, names) -> tuple[str, ...]:
        return tuple(str(getattr(self, name).get()).strip() for name in names)

    def _answers_moved(self) -> None:
        """An answer changed: findings built from the old answers are cleared, never shown as current."""
        if self.audit_answers is not None and self._values_of(AUDIT_ANSWERS) != self.audit_answers:
            self._forget_findings()
            self.status.set(ctl.CHANGED_STATUS)

    def _options_moved(self) -> None:
        """An option of the measurement changed: the answer measured with the old options is cleared."""
        if self.measure_options is not None and self._values_of(MEASURE_OPTIONS) != self.measure_options:
            self._forget_answer()
            self.status.set(ctl.OPTIONS_CHANGED_STATUS)

    def _forget_answer(self) -> None:
        self.result = self.measure_options = None
        self._clear_answer()
        self.reachable.discard("results")
        self.show_step(self.step if self.step in self.reachable else "findings")
        if not self.busy:
            self._set_controls("normal")

    def _forget_findings(self) -> None:
        self.audit = self.audit_answers = None
        self._forget_answer()
        self._clear_findings()
        for var in (self.fixes_head, self.fixes_names, self.fixes_text):
            var.set("")
        self.reachable = {"inputs"}
        self.show_step("inputs")

    def _split_kind_chosen(self) -> None:
        """The user picked, in the drop-down, where the split is kept."""
        chosen = self.split_kind.get()
        self.split_mode.set(next(mode for mode, words in SPLIT_KINDS.items() if words == chosen))
        self._split_mode_changed()

    def _toggle_review(self) -> None:
        self.review_mode.set("own" if self.review_mode.get() == "review" else "review")
        self._review_changed()

    def _toggle_extras(self) -> None:
        self._show_extras(not self.extras_shown)

    def _show_extras(self, show: bool) -> None:
        self.extras_shown = show
        if show:
            self.extras_row.grid(row=2, column=0, sticky="ew", pady=(16, 0))
        else:
            self.extras_row.grid_remove()
        self.extras_button.configure(selected=show)

    def _extras_changed(self) -> None:
        """A predictions file or a script that is set is never hidden."""
        if (self.predictions_path.get().strip() or self.script_path.get().strip()) and not self.extras_shown:
            self._show_extras(True)

    def toggle_advanced(self) -> None:
        """Show or fold the options that are rarely changed."""
        self.advanced_open = not self.advanced_open
        self.advanced_button.configure(selected=self.advanced_open)
        if self.advanced_open:
            self.advanced_body.grid(row=5, column=0, sticky="ew", pady=(16, 20))
        else:
            self.advanced_body.grid_remove()

    def _make_findings(self) -> None:
        """The second step. Its column is filled by `_show_findings` once the checks have run."""
        tab = self.findings_tab
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=1)
        self.findings_scroll = ScrollFrame(tab)
        self.findings_scroll.grid(row=0, column=0, sticky="nsew")
        self.findings_scroll.body.columnconfigure(0, weight=1)
        self._clear_findings()

        rail = Panel(self.rails["findings"], width=RAIL)
        rail.pack()
        self._text(rail.body, "WHAT HAPPENS NEXT", "LDKicker", theme.HINT).pack(anchor="w", pady=(0, 12))
        self.fixes_title = self._text(rail.body, font="LDQuestion", textvariable=self.fixes_head)
        self.fixes_title.pack(anchor="w")
        self.fixes_list = self._text(rail.body, font="LDSmall", colour=theme.HINT, textvariable=self.fixes_names,
                                     wraplength=px(RAIL - 48))       # packed only while there is a leak to name
        self._rule(rail.body, pady=12)
        self._text(rail.body, font="LDSmall", colour=theme.HINT, textvariable=self.fixes_text,
                   wraplength=px(RAIL - 48)).pack(anchor="w")

        PillButton(self.backs["findings"], "Back to set up", lambda: self.show_step("inputs")).pack(
            side="left", padx=(0, 14))
        self.quantify_button = PillButton(self.actions["findings"], "Measure the inflation", self._quantify,
                                          kind="primary", height=48, pad=28)
        self.quantify_button.pack(side="right")

    def _clear_findings(self) -> None:
        for child in self.findings_scroll.body.winfo_children():
            child.destroy()
        self.proxy_vars = {}
        self.finding_cards = {}                  # leak -> its panel, what it shows and its tick boxes
        self.clean_names, self.skipped_names, self.script_lines = [], [], []
        self.check_details = self.details_button = self.script_panel = self.warnings_panel = None
        head, lead = self.page_titles["findings"]
        head.configure(text=PAGE_TITLES["findings"][0])
        lead.configure(text=PAGE_TITLES["findings"][1])

    def _show_findings(self, findings) -> None:
        """Fill the second step: a panel per leak found, then the script, the warnings and the clean checks."""
        self._clear_findings()
        column = self.findings_scroll.body
        head, lead = self.page_titles["findings"]
        self.script_lines = ctl.script_lines(self.audit)
        title, line = ctl.findings_title(findings, in_script=len(self.script_lines))
        head.configure(text=title)
        lead.configure(text=line)

        stand_in = self.audit.estimand == "reviewer_filter"
        flagged: dict[str, list[str]] = {}
        for name, leak in self.audit.flagged_columns().items():
            flagged.setdefault(leak, []).append(name)
        row = 0
        for info in ctl.finding_cards(findings):
            card = self._finding_card(column, info, flagged.get(info.leak, []), stand_in)
            card.panel.grid(row=row, column=0, sticky="ew", pady=(0, 16))
            self.finding_cards[info.leak] = card
            row += 1

        if self.script_lines:
            self.script_panel = self._lines_panel(
                column, "In your script", "Read from the code, not from the data. These are not among the fixes; "
                "where it can be measured, the next step says what each one did to the score.", self.script_lines)
            self.script_panel.grid(row=row, column=0, sticky="ew", pady=(0, 16))
        if self.audit.warnings:
            self.warnings_panel = self._notes_panel(column, "About your files", self.audit.warnings)
            self.warnings_panel.grid(row=row + 1, column=0, sticky="ew", pady=(0, 16))
        row += 2

        clean, skipped = ctl.clean_checks(findings), ctl.skipped_checks(findings)
        if self.audit.sources.get("script") and not self.script_lines:
            clean.append(("Script", "No leak was found in the code."))
        self.clean_names = [name for name, _ in clean]
        self.skipped_names = [name for name, _ in skipped]
        if clean:
            TickList(column, "Checked and clean", self.clean_names).grid(row=row, column=0, sticky="ew", pady=(4, 0))
        if skipped:
            words = self._text(column, "Not run: " + ctl.join_names(self.skipped_names) + ".", "LDBody", theme.HINT)
            words.grid(row=row + 1, column=0, sticky="w", pady=(4, 0))
            self._wrap(words, column)
        if clean or skipped:
            self.details_button = PillButton(column, "What each check said", self._toggle_details, kind="toggle",
                                             height=36, pad=14)
            self.details_button.grid(row=row + 2, column=0, sticky="w", pady=(10, 0))
            self.check_details = Panel(column, padding=18)
            for name, message in clean + skipped:
                self._text(self.check_details.body, name, "LDStrong").pack(anchor="w")
                said = self._text(self.check_details.body, message, "LDSmall", theme.HINT)
                said.pack(anchor="w", pady=(0, 10))
                self._wrap(said, self.check_details.body)
        tk.Frame(column, background=theme.BACKGROUND, height=12).grid(row=row + 4, column=0)

    def _toggle_details(self) -> None:
        """Show or fold what each clean or skipped check said."""
        show = not self.check_details.winfo_manager()
        self.details_button.configure(selected=show)
        if show:
            self.check_details.grid(row=self.details_button.grid_info()["row"] + 1, column=0, sticky="ew",
                                    pady=(10, 0))
        else:
            self.check_details.grid_remove()

    def _finding_card(self, parent, info, columns, stand_in: bool):
        """The panel of one leak: its name, what was seen, how much, and the columns that need the user's word."""
        panel = Panel(parent)
        body = panel.body
        body.columnconfigure(0, weight=1)
        top = tk.Frame(body, background=theme.PANEL)
        top.grid(row=0, column=0, sticky="w")
        self._text(top, info.name, "LDQuestion").pack(side="left")
        Tag(top, info.tag, *TAG_COLOURS.get(info.tag, TAG_COLOURS["Reported"])).pack(side="left", padx=(12, 0))
        margin = 0
        if info.count:
            side = tk.Frame(body, background=theme.PANEL)
            side.grid(row=0, column=1, rowspan=2, sticky="ne", padx=(24, 0))
            self._text(side, info.count, "LDCount").pack(anchor="e")
            self._text(side, info.unit, "LDCaption", theme.HINT).pack(anchor="e")
            margin = 24 + max(tkfont.nametofont("LDCount", root=self).measure(info.count),
                              tkfont.nametofont("LDCaption", root=self).measure(info.unit))
        sentence = self._text(body, info.sentence, "LDBody", theme.HINT)
        sentence.grid(row=1, column=0, sticky="w", pady=(8, 0))
        self._wrap(sentence, body, margin)

        boxes, call = [], None
        if columns:
            note = Panel(body, fill=theme.NOTE_FILL, radius=10, padding=16)
            note.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(14, 0))
            self._text(note.body, "Your call", "LDStrong").pack(anchor="w")
            call = self._text(note.body, ctl.call_text(info.leak, len(columns), stand_in), "LDSmall", theme.HINT)
            call.pack(anchor="w", pady=(2, 10))
            self._wrap(call, note.body)
            ticks = tk.Frame(note.body, background=theme.NOTE_FILL)
            ticks.pack(anchor="w")
            for position, name in enumerate(columns):
                var = tk.BooleanVar(value=False)
                box = CheckBox(ticks, name, var, command=self._update_fixes)
                box.grid(row=position // 3, column=position % 3, sticky="w", padx=(0, 24), pady=(0, 4))
                self.proxy_vars[name] = var
                boxes.append(box)
        return SimpleNamespace(panel=panel, info=info, boxes=boxes, call=call)

    def _lines_panel(self, parent, title: str, about: str, lines) -> Panel:
        """A panel of findings read from the script: a title, a tag and where it is, then what was seen."""
        panel = Panel(parent)
        body = panel.body
        self._text(body, title, "LDQuestion").pack(anchor="w")
        words = self._text(body, about, "LDSmall", theme.HINT)
        words.pack(anchor="w", pady=(4, 0))
        self._wrap(words, body)
        for name, tag, where, message in lines:
            self._rule(body, pady=(14, 12))
            top = tk.Frame(body, background=theme.PANEL)
            top.pack(fill="x")
            self._text(top, name, "LDStrong").pack(side="left")
            colours = () if tag == "Found" else (theme.TRACK, theme.HINT)
            Tag(top, tag, *colours).pack(side="left", padx=(10, 0))
            self._text(top, where, "LDSmall", theme.HINT).pack(side="right")
            said = self._text(body, message, "LDSmall", theme.HINT)
            said.pack(anchor="w", pady=(6, 0))
            self._wrap(said, body)
        return panel

    def _notes_panel(self, parent, title: str, notes) -> Panel:
        """A panel of plain remarks, one under the other."""
        panel = Panel(parent)
        self._text(panel.body, title, "LDQuestion").pack(anchor="w", pady=(0, 2))
        for note in notes:
            words = self._text(panel.body, note, "LDSmall", theme.HINT)
            words.pack(anchor="w", pady=(6, 0))
            self._wrap(words, panel.body)
        return panel

    def _make_results(self) -> None:
        """The third step. Its column is filled by `_show_answer` once the scores exist."""
        tab = self.results_tab
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=1)
        self.results_scroll = ScrollFrame(tab)
        self.results_scroll.grid(row=0, column=0, sticky="nsew")
        self.results_scroll.body.columnconfigure(0, weight=1)
        head, _ = self.page_titles["results"]
        self.answer_number = self._text(head.master, "", "LDTitle", theme.INFLATION)   # the fixed score, after the words
        self.answer_number.pack(side="left")
        self.results_tab.bind("<Configure>", self._fit_answer_title, add="+")
        self._clear_answer()

        rail = Panel(self.rails["results"], width=RAIL)
        rail.pack()
        body = rail.body
        self._text(body, "TAKE IT WITH YOU", "LDKicker", theme.HINT).pack(anchor="w", pady=(0, 12))
        self.export_button = PillButton(body, "Export the report", self._export, kind="primary", height=46)
        self.export_button.pack(fill="x")
        # shown under the note below, once a report has been saved
        self.open_folder_button = PillButton(body, "Open the report's folder", self._open_folder, height=46)
        self.copy_button = PillButton(body, "Copy the summary", self._copy_summary, height=46)
        self.copy_button.pack(fill="x", pady=(12, 0))
        self.sensitivity_button = PillButton(body, "Check the preprocessing", self._sensitivity, height=46)
        self.sensitivity_button.pack(fill="x", pady=(12, 0))
        self._text(body, font="LDCaption", colour=theme.HINT, textvariable=self.sensitivity_hint,
                   wraplength=px(RAIL - 48)).pack(anchor="w", pady=(4, 0))
        self.copy_inputs_box = CheckBox(body, "Include the input files", self.copy_inputs)
        self.copy_inputs_box.pack(anchor="w", pady=(16, 0))
        self._text(body, "A copy of them goes into the zip.", "LDCaption", theme.HINT,
                   wraplength=px(RAIL - 48)).pack(anchor="w", pady=(2, 0))
        self._rule(body, pady=14)
        self.export_note = self._text(body, ctl.EXPORT_NOTE, "LDSmall", theme.HINT, wraplength=px(RAIL - 48))
        self.export_note.pack(anchor="w")
        self.restart_button = PillButton(body, "Start another audit", self._restart, height=46)
        self.restart_button.pack(fill="x", pady=(14, 0))

        PillButton(self.backs["results"], "Back to what we find", lambda: self.show_step("findings")).pack(
            side="left", padx=(0, 14))

    def _clear_answer(self) -> None:
        for child in self.results_scroll.body.winfo_children():
            child.destroy()
        self.tile_vars, self.tile_intervals = {}, {}
        self.facts, self.share_bars, self.bar_canvases, self.interaction_lines = [], [], [], []
        self.script_result_lines = []
        self.verdict_panel = self.proxy_panel = self.script_result_panel = self.notes_panel = None
        self.key_panel = self.details_box = self.details_toggle = None
        self.combination_text = ""
        self.sensitivity_panel = self.summary_panel = self.summary_button = self.summary = None
        self._summary_text = ""
        self.sensitivity_text.set("")
        head, lead = self.page_titles["results"]
        head.configure(text=PAGE_TITLES["results"][0])
        lead.configure(text=PAGE_TITLES["results"][1])
        self.answer_number.configure(text="")

    def _show_answer(self, result) -> None:
        """Fill the third step: the answer in a sentence, the three numbers, a bar per leak, and the rest."""
        self._clear_answer()
        column = self.results_scroll.body
        head, lead = self.page_titles["results"]
        words, number = ctl.answer_title(result)
        head.configure(text=words)
        self.answer_number.configure(text=number)
        lead.configure(text=ctl.answer_lead(result))
        self._fit_answer_title()

        # -- a review opens with whether the published score could be reproduced
        text, status = ctl.verdict(result)
        self.verdict_text.set(text)
        if text:
            fill, ink = VERDICT_COLOURS.get(status, VERDICT_COLOURS["not_checked"])
            self.verdict_panel = Panel(column, fill=fill, padding=18)
            said = self._text(self.verdict_panel.body, text, "LDStrong", ink)
            said.pack(anchor="w")
            self._wrap(said, self.verdict_panel.body)
            self.verdict_panel.grid(row=0, column=0, sticky="ew", pady=(0, 16))

        # -- the three numbers and their small print
        panel = Panel(column)
        panel.grid(row=1, column=0, sticky="ew", pady=(0, 16))
        tiles = tk.Frame(panel.body, background=theme.PANEL)
        tiles.pack(fill="x")
        for position, tile in enumerate(ctl.score_tiles(result)):
            tiles.columnconfigure(position, weight=1, uniform="tiles")
            box = tk.Frame(tiles, background=theme.PANEL)
            box.grid(row=0, column=position, sticky="w")
            self.tile_vars[tile.kind] = tk.StringVar(value=tile.value)
            self.tile_intervals[tile.kind] = tk.StringVar(value=tile.interval)
            colour = TILE_COLOURS[tile.kind] if tile.kind != "inflation" or number else theme.INK
            self._text(box, tile.label, "LDSmall", theme.HINT).pack(anchor="w")
            self._text(box, font="LDNumber", colour=colour, textvariable=self.tile_vars[tile.kind]).pack(anchor="w")
            self._text(box, font="LDCaption", colour=theme.HINT,
                       textvariable=self.tile_intervals[tile.kind]).pack(anchor="w")
        # -- the warnings that change what these numbers mean, right under them
        key, rest = ctl.key_warnings(result.warnings)
        if key:
            self.key_panel = Panel(panel.body, fill=theme.CHECK_FILL, radius=10, padding=14)
            self.key_panel.pack(fill="x", pady=(14, 0))
            for warning in key:
                said = self._text(self.key_panel.body, warning, "LDSmall", theme.CHECK_TEXT)
                said.pack(anchor="w", pady=(0, 2))
                self._wrap(said, self.key_panel.body)
        self._rule(panel.body, pady=(14, 12))
        self.estimand_text.set(ctl.estimand_text(result))
        said = self._text(panel.body, font="LDSmall", colour=theme.HINT, textvariable=self.estimand_text)
        said.pack(anchor="w", pady=(0, 6))
        self._wrap(said, panel.body)
        # the same in the paper's terms, folded until asked for
        self.details_toggle = PillButton(panel.body, "Details", self._toggle_details_box, kind="toggle", height=32,
                                         pad=12, font="LDSmall")
        self.details_toggle.pack(anchor="w", pady=(2, 0))
        self.details_box = tk.Frame(panel.body, background=theme.PANEL)
        detail = self._text(self.details_box, ctl.estimand_detail(result), "LDCaption", theme.HINT)
        detail.pack(anchor="w", pady=(6, 4))
        self._wrap(detail, panel.body)
        self.facts = ctl.result_facts(result)
        table = tk.Frame(self.details_box, background=theme.PANEL)
        table.pack(fill="x")
        table.columnconfigure(1, weight=1)
        caption = tkfont.nametofont("LDCaption", root=self)
        margin = 18 + max((caption.measure(name) for name, _ in self.facts), default=0)
        for position, (name, value) in enumerate(self.facts):
            self._text(table, name, "LDCaption", theme.HINT).grid(row=position, column=0, sticky="nw", pady=2,
                                                                  padx=(0, 18))
            words = self._text(table, value, "LDSmall")
            words.grid(row=position, column=1, sticky="w", pady=2)
            self._wrap(words, panel.body, margin)

        # -- what each leak accounts for
        panel = Panel(column)
        panel.grid(row=2, column=0, sticky="ew", pady=(0, 16))
        body = panel.body
        self._text(body, "Where the difference comes from", "LDQuestion").pack(anchor="w")
        self.combination_text = ctl.combination_sentence(result)
        if self.combination_text:            # leaks that mask or overlap change how the bars read: say so first
            said = self._text(body, self.combination_text, "LDBody")
            said.pack(anchor="w", pady=(8, 0))
            self._wrap(said, body)
        self.share_bars = ctl.share_bars(result)
        if not self.share_bars:
            self._text(body, "No leak was fixed, so there is no difference to split.", "LDSmall", theme.HINT).pack(
                anchor="w", pady=(8, 0))
        for bar in self.share_bars:
            top = tk.Frame(body, background=theme.PANEL)
            top.pack(fill="x", pady=(18, 0))
            self._text(top, bar.name, "LDStrong").pack(side="left")
            self._text(top, bar.interval, "LDBody", theme.HINT).pack(side="right")
            self._text(top, bar.share, "LDStrong").pack(side="right", padx=(0, 10))
            drawn = Bar(body, bar.part, BAR_COLOURS[bar.kind], diverging=bar.diverging)
            drawn.pack(fill="x", pady=(8, 6))
            self.bar_canvases.append(drawn)
            said = self._text(body, bar.note, "LDSmall", theme.HINT)
            said.pack(anchor="w")
            self._wrap(said, body)
        self.interaction_lines = ctl.interaction_lines(result)
        if self.interaction_lines:
            self._rule(body, pady=(18, 12))
            self._text(body, "How the leaks combine", "LDStrong").pack(anchor="w")
            for line in self.interaction_lines:
                said = self._text(body, line, "LDSmall", theme.HINT)
                said.pack(anchor="w", pady=(4, 0))
                self._wrap(said, body)

        # -- what was checked apart from the leaks, each in a panel of its own
        check = self.audit.proxy_check
        self.proxy_text.set(ctl.proxy_check_text(check) if check is not None else "")
        if check is not None:
            self.proxy_panel = self._notes_panel(column, "Checked with a stand-in model", [self.proxy_text.get()])
            self.proxy_panel.grid(row=3, column=0, sticky="ew", pady=(0, 16))
        self.script_result_lines = ctl.script_lines(self.audit)
        if self.script_result_lines:
            self.script_result_panel = self._lines_panel(
                column, "What the script's steps did", "Measured apart from the leaks above, with LeakDeflator's "
                "own model. The script itself is not run.", self.script_result_lines)
            self.script_result_panel.grid(row=4, column=0, sticky="ew", pady=(0, 16))
        if rest:
            self.notes_panel = self._notes_panel(column, "Before you quote these numbers", rest)
            self.notes_panel.grid(row=5, column=0, sticky="ew", pady=(0, 16))

        self.sensitivity_panel = Panel(column)          # shown once the preprocessing check has been run
        self._text(self.sensitivity_panel.body, "Preprocessing check", "LDQuestion").pack(anchor="w", pady=(0, 8))
        said = self._text(self.sensitivity_panel.body, font="LDSmall", colour=theme.HINT,
                          textvariable=self.sensitivity_text)
        said.pack(anchor="w")
        self._wrap(said, self.sensitivity_panel.body)

        self.summary_button = PillButton(column, "Show the summary as plain text", self._toggle_summary,
                                         kind="toggle", height=36, pad=14)
        self.summary_button.grid(row=7, column=0, sticky="w", pady=(0, 10))
        self.summary_panel = Panel(column, padding=18)
        self.summary = tk.Text(self.summary_panel.body, height=6, wrap="word", relief="flat", borderwidth=0,
                               highlightthickness=0, font="LDSmall", background=theme.PANEL,
                               foreground=theme.INK)
        self.summary.pack(fill="x")
        self._set_summary(self._result_summary())
        tk.Frame(column, background=theme.BACKGROUND, height=12).grid(row=9, column=0)

    def _fit_answer_title(self, _event=None) -> None:
        """Keep the answer's title inside the page: the words wrap, and the number goes under them when the two
        do not fit on one line. On a narrow window the number is the part that must not be cut off."""
        head, _ = self.page_titles["results"]
        width = self.results_tab.winfo_width()
        if width <= 1:
            return
        title = tkfont.nametofont("LDTitle", root=self)
        words, number = str(head.cget("text")), str(self.answer_number.cget("text"))
        side = "left" if not number or title.measure(words) + title.measure(number) <= width else "top"
        if pixels(head, "wraplength") != width:
            head.configure(wraplength=width)
        if head.pack_info().get("side") != side:
            head.pack_configure(side=side, anchor="w")
            self.answer_number.pack_configure(side=side, anchor="w")

    def _toggle_details_box(self) -> None:
        """Show or fold the answer's details: the estimand, the metric, the intervals and the no-skill score."""
        if self.details_box.winfo_manager():
            self.details_box.pack_forget()
            self.details_toggle.configure(text="Details", selected=False)
        else:
            self.details_box.pack(fill="x", after=self.details_toggle)
            self.details_toggle.configure(text="Hide details", selected=True)

    def _toggle_summary(self) -> None:
        """Show or fold the summary as text that can be selected."""
        if self.summary_panel.winfo_manager():
            self.summary_panel.grid_remove()
            self.summary_button.configure(text="Show the summary as plain text", selected=False)
        else:
            self.summary_panel.grid(row=8, column=0, sticky="ew", pady=(0, 16))
            self.summary_button.configure(text="Hide the plain-text summary", selected=True)

    def _make_footer(self) -> None:
        """The foot of the window: the way back, what is happening, and the step's main button."""
        bar = tk.Frame(self, background=theme.BACKGROUND)
        bar.grid(row=1, column=1, sticky="ew", padx=(PAGE_LEFT, EDGE), pady=(8, 22))
        self.back_bar = tk.Frame(bar, background=theme.BACKGROUND)
        self.back_bar.pack(side="left")
        self.action_bar = tk.Frame(bar, background=theme.BACKGROUND)
        self.action_bar.pack(side="right")
        self.cancel_button = PillButton(bar, "Cancel", self._cancel, height=42)
        self.cancel_button.configure(state="disabled")
        self.progress_bar = ttk.Progressbar(bar, variable=self.progress, maximum=1.0, length=150)
        # Cancel and the bar are shown only while something runs. The status line is packed last: when the
        # window is narrow it is the line that gives way, not a button.
        self.status_label = self._text(bar, font="LDBody", colour=theme.HINT, textvariable=self.status)
        self.status_label.pack(side="left", fill="x", expand=True)

        def wrap_status(event) -> None:     # a long status runs on to a second line, never under the button
            if pixels(self.status_label, "wraplength") != event.width:
                self.status_label.configure(wraplength=max(1, event.width))

        self.status_label.bind("<Configure>", wrap_status, add="+")

    # ---------------------------------------------------------------- browsing
    def _browse_data(self) -> None:
        path = filedialog.askopenfilename(title="Choose the data file", filetypes=DATA_TYPES)
        if path:
            self.data_path.set(path)
            self._load_columns()

    def _browse_split(self) -> None:
        path = filedialog.askopenfilename(title="Choose the split file", filetypes=DATA_TYPES)
        if path:
            self.split_file.set(path)
            self.split_mode.set("file")
            self._split_mode_changed()

    def _browse_predictions(self) -> None:
        path = filedialog.askopenfilename(title="Choose the predictions file", filetypes=DATA_TYPES)
        if path:
            self.predictions_path.set(path)

    def _browse_script(self) -> None:
        path = filedialog.askopenfilename(title="Choose the script or notebook", filetypes=SCRIPT_TYPES)
        if path:
            self.script_path.set(path)

    def _review_changed(self) -> None:
        review = self.review_mode.get() == "review"
        self.reported_entry.configure(state="normal" if review else "disabled")
        self.reported_combo.configure(state="readonly" if review else "disabled")
        if review:                          # the published score is asked for in a review only
            self.reported_row.grid(row=1, column=0, sticky="ew", pady=(14, 0))
            self.metric.set("auto")         # a review is scored with the reported metric
        else:
            self.reported_row.grid_remove()
        self.review_button.configure(selected=review)
        self.metric_combo.configure(state="disabled" if review else "readonly")
        self._update_hint()

    def _update_hint(self) -> None:
        has_predictions = ctl.optional(self.predictions_path.get()) is not None
        self.estimand_hint.set(ctl.estimand_hint(self.review_mode.get() == "review", has_predictions))

    def _split_mode_changed(self) -> None:
        by_column = self.split_mode.get() == "column"
        self.split_kind.set(SPLIT_KINDS["column" if by_column else "file"])
        self.split_combo.configure(state="readonly" if by_column else "disabled")
        self.split_entry.configure(state="disabled" if by_column else "normal")
        self.split_button.configure(state="disabled" if by_column else "normal")
        if by_column:                       # only the field that applies is shown
            self.split_file_row.pack_forget()
            self.split_hint.pack_forget()
            self.split_combo.pack(fill="x", ipady=4)
        else:
            self.split_combo.pack_forget()
            self.split_file_row.pack(fill="x")
            self.split_hint.pack(anchor="w", pady=(5, 0))

    def _load_columns(self, then=None) -> None:
        """Read the data file's columns into the form; `then` runs once they are in."""
        path = self.data_path.get().strip()
        if not path:
            return

        def loaded(info) -> None:
            self.loaded_path = path
            self._columns_loaded(info)
            if then is not None:
                self.after_idle(then)       # after the task has finished, so `then` can start one of its own

        self._start("Reading the data file…", lambda cancel, progress: ctl.inspect_table(path), loaded,
                    cancellable=False)

    def _path_unread(self) -> bool:
        """Whether the data box holds a path whose columns are not in the form yet."""
        path = self.data_path.get().strip()
        return bool(path) and path != self.loaded_path

    def _read_typed_path(self) -> None:
        """A path typed or pasted into the data box is read when the box loses focus, without Enter."""
        if self.busy or not self._path_unread():
            return
        if Path(self.data_path.get().strip()).is_file():
            self._load_columns()
        else:
            self.data_note.set("No file at this path.")

    def _columns_loaded(self, info: ctl.TableInfo) -> None:
        self.table_info = info
        columns = info.columns
        optional = [ctl.NONE, *columns]
        self.split_combo.configure(values=columns)
        self.role_combos["target"].configure(values=columns)
        for key in ("group", "time", "id", "batch"):
            self.role_combos[key].configure(values=optional)
        if info.split_guess:
            self.split_column.set(info.split_guess)
            self.split_mode.set("column")
        elif self.split_column.get() not in columns:
            self.split_column.set("")
            self.split_mode.set("file")
        self._split_mode_changed()
        if self.target.get() not in columns:
            self.target.set("")
        for var in (self.group_col, self.time_col, self.id_col, self.batch_col):
            if var.get() not in optional:
                var.set(ctl.NONE)
        note = f"{info.n_rows:,} rows and {len(columns)} columns read"
        if "row_id" in columns and ctl.optional(self.id_col.get()) is None:
            self.id_col.set("row_id")          # what a split or predictions file's 'row_id' refers to
            note += "; rows are matched by their 'row_id' column (Advanced options)"
        self.data_note.set(note)
        self._answers_changed()
        self.status.set(self._resting_status("inputs"))     # the note under the box says what was read

    def _suggest_groups(self) -> None:
        path, target = self.data_path.get().strip(), self.target.get()
        if not path or not target:
            self._form_error("target", "Choose the data file and the target column first.")
            return
        self._start("Looking for entity columns…", lambda cancel, progress: ctl.group_suggestions(path, target),
                    self._groups_suggested, cancellable=False)

    def _groups_suggested(self, names) -> None:
        if not names:
            self.suggest_label.configure(text="No likely entity columns found.")
            self.status.set("No likely entity columns found.")
            return
        self.suggest_label.configure(text="Suggestions: " + ", ".join(names))
        if ctl.optional(self.group_col.get()) is None:
            self.group_col.set(names[0])
        self.status.set(f"Suggested group column: {names[0]}. Check that it identifies one entity.")

    # ------------------------------------------------------------------- audit
    def request(self) -> ctl.AuditRequest:
        """Read the form into an AuditRequest (raises InputError on bad numbers)."""
        try:
            n_boot, n_repeats, seed = int(self.n_boot.get()), int(self.n_repeats.get()), int(self.seed.get())
        except ValueError as exc:
            raise InputError("Bootstrap samples, seed repeats and the random seed must be whole numbers.") from exc
        by_column = self.split_mode.get() == "column"
        return ctl.AuditRequest(
            data_path=self.data_path.get().strip(),
            target=self.target.get().strip(),
            split_column=ctl.optional(self.split_column.get()) if by_column else None,
            split_file=None if by_column else ctl.optional(self.split_file.get()),
            group_col=ctl.optional(self.group_col.get()),
            time_col=ctl.optional(self.time_col.get()),
            id_col=ctl.optional(self.id_col.get()),
            batch_col=ctl.optional(self.batch_col.get()),
            date_format=self.date_format.get().strip() or None,
            predictions_path=ctl.optional(self.predictions_path.get()),
            script_path=self.script_path.get().strip() or None,
            seed=seed, metric=self.metric.get(), model=self.model.get(), n_boot=n_boot, n_repeats=n_repeats,
            ci_method=self.ci_method.get(),
            review=self.review_mode.get() == "review",
            reported_text=self.reported_text.get().strip() or None,
            reported_metric=ctl.optional(self.reported_metric.get()),
        )

    def _detect(self) -> None:
        if self._path_unread() and Path(self.data_path.get().strip()).is_file():
            self._load_columns(then=self._detect)    # a typed path is read first, so the form knows its columns
            return
        self._clear_form_error()
        try:
            req = self.request()
        except InputError as exc:                   # a number box that does not hold a number
            self._form_error("options", str(exc))
            return
        problem = req.problem()
        if problem is not None:
            self._form_error(*problem)
            return

        def work(cancel, progress):
            audit = ctl.build_audit(req)
            progress(0.05, "Files read. Running the checks…")
            findings = audit.detect(batch_col=req.batch_col, date_format=req.date_format,
                                    progress=lambda f, m: progress(0.05 + 0.95 * f, m), cancel=cancel)
            return audit, findings

        answers = self._values_of(AUDIT_ANSWERS)
        self._start("Loading files and running the detectors…", work,
                    lambda value: self._detected(value, answers), cancellable=True)

    def _detected(self, value, answers=None) -> None:
        if answers is not None and answers != self._values_of(AUDIT_ANSWERS):
            self.status.set(ctl.CHANGED_STATUS)          # the answers changed while the checks ran
            return
        self.audit, findings = value
        self.audit_answers = answers if answers is not None else self._values_of(AUDIT_ANSWERS)
        self.measure_options = None
        self.result = None
        self.reachable.discard("results")
        self._clear_answer()
        self._show_findings(findings)
        self._update_fixes()
        self.reachable.add("findings")
        self.show_step("findings")
        self.status.set(self._resting_status("findings"))

    def confirmed_proxies(self) -> list[str]:
        return [name for name, var in self.proxy_vars.items() if var.get()]

    def _update_fixes(self) -> None:
        """Say, in the side panel, what measuring will do with the columns ticked so far."""
        if self.audit is None:
            return
        head, names, text = ctl.next_step(self.audit, self.confirmed_proxies())
        self.fixes_head.set(head)
        self.fixes_names.set(names)
        self.fixes_text.set(text)
        if names:
            self.fixes_list.pack(anchor="w", pady=(4, 0), after=self.fixes_title)
        else:
            self.fixes_list.pack_forget()

    def _quantify(self) -> None:
        if self.audit is None:
            return
        try:
            req = self.request()
            self.audit.confirm_proxies(self.confirmed_proxies())
        except InputError as exc:
            self._error(str(exc))
            return
        audit = self.audit

        def work(cancel, progress):
            result = audit.quantify(metric=req.metric, n_boot=req.n_boot, n_repeats=req.n_repeats,
                                    model=req.model, ci_method=req.ci_method, progress=progress, cancel=cancel)
            if audit.estimand == "reviewer_filter" and audit.confirmed_columns():
                progress(1.0, "Checking the ticked features with a stand-in model…")
                audit.proxy_side_check(n_boot=req.n_boot, model=req.model)
            return result

        options = self._values_of(MEASURE_OPTIONS)
        self._measuring = (audit, options)
        self._start("Scoring every combination of fixes…", work, self._quantified, cancellable=True)

    def _quantified(self, result) -> None:
        if self._measuring is not None:
            audit, options = self._measuring
            self._measuring = None
            if audit is not self.audit:
                self.status.set(ctl.CHANGED_STATUS)      # the answers changed while measuring
                return
            if options != self._values_of(MEASURE_OPTIONS):
                self.status.set(ctl.OPTIONS_CHANGED_STATUS)
                return
            self.measure_options = options
        self.result = result
        self._show_answer(result)
        self.copy_inputs.set(result.review is not None)
        self.reachable.add("results")
        self.show_step("results")
        self.status.set(ctl.DONE_STATUS)

    def _result_summary(self) -> str:
        """The result's summary in the page's words, with the stand-in proxy check when it was run."""
        check = self.audit.proxy_check
        return ctl.plain_summary(self.result, ctl.proxy_check_text(check) if check is not None else "")

    def _set_summary(self, text: str) -> None:
        self._summary_text = text
        self.summary.configure(state="normal", height=min(18, max(4, text.count("\n") + 2)))
        self.summary.delete("1.0", "end")
        self.summary.insert("1.0", text)
        self.summary.configure(state="disabled")

    def _copy_summary(self) -> None:
        if self.result is None:
            return
        self.clipboard_clear()
        self.clipboard_append(self._summary_text)
        self.status.set("Summary copied to the clipboard.")

    def _sensitivity(self) -> None:
        if self.result is None:
            return
        audit = self.audit
        self._start("Comparing leaky and correct preprocessing…",
                    lambda cancel, progress: audit.preprocessing_sensitivity(), self._sensitivity_done,
                    cancellable=False)

    def _sensitivity_done(self, sensitivity) -> None:
        text = ctl.sensitivity_text(sensitivity)
        self.sensitivity_text.set(text)
        self.sensitivity_panel.grid(row=6, column=0, sticky="ew", pady=(0, 16))
        self._set_summary(self._result_summary() + "\n\nPreprocessing check\n" + text)
        self.status.set("The preprocessing check is on the page and in the summary.")

    def _restart(self) -> None:
        """Ask first: the result on screen is gone once the window is cleared."""
        if self.busy:
            return
        if messagebox.askokcancel("Start another audit", "This clears the files, the findings and the result on "
                                  "screen. A report you have exported stays where it is.", parent=self):
            self.start_over()

    def start_over(self) -> None:
        """Clear the files, the columns and everything found, and go back to the first step. The options
        under "Advanced options" stay as they are set."""
        self.audit = self.result = self.table_info = None
        self.loaded_path = self.audit_answers = self.measure_options = self._measuring = None
        self.exported_folder = None
        self.export_note.configure(text=ctl.EXPORT_NOTE)
        self.open_folder_button.pack_forget()
        self._clear_form_error()
        self.reachable = {"inputs"}
        for var in (self.data_path, self.split_file, self.split_column, self.predictions_path, self.script_path,
                    self.target, self.reported_text, self.reported_metric, self.date_format, self.data_note):
            var.set("")
        for var in (self.group_col, self.time_col, self.id_col, self.batch_col):
            var.set(ctl.NONE)
        self.split_combo.configure(values=[])
        self.role_combos["target"].configure(values=[])
        for key in ("group", "time", "id", "batch"):
            self.role_combos[key].configure(values=[ctl.NONE])
        self.split_mode.set("column")
        self.review_mode.set("own")
        self._split_mode_changed()
        self._review_changed()
        self._show_extras(False)
        self.suggest_label.configure(text="")
        self._answers_changed()
        self._clear_findings()
        self._clear_answer()
        for var in (self.fixes_head, self.fixes_names, self.fixes_text):
            var.set("")
        self.show_step("inputs")
        self._set_controls("normal")
        self.status.set(ctl.START_STATUS)

    def _export(self) -> None:
        if self.result is None:
            return
        target = filedialog.asksaveasfilename(title="Save the report", defaultextension=".zip",
                                              initialfile=ctl.export_name(self.audit),
                                              filetypes=[("Zip file", "*.zip")])
        if target:
            if not target.lower().endswith(".zip"):
                target += ".zip"
            self.export_to(target)

    def export_to(self, target) -> None:
        """Write the report to `target`: one zip file if it ends in .zip, a folder otherwise."""
        audit, copy_inputs = self.audit, self.copy_inputs.get()
        self._start("Writing the report…", lambda cancel, progress: audit.export(target, copy_inputs=copy_inputs),
                    self._exported, cancellable=False)

    def _exported(self, paths) -> None:
        if not paths:
            self.status.set("Nothing was written.")
            return
        title, message = ctl.exported_message(paths)
        self.status.set(title)
        self.exported_folder = Path(paths[0]).parent
        self.export_note.configure(text=ctl.exported_note(paths))      # where it went, in place of what it holds
        self.open_folder_button.pack(fill="x", pady=(10, 0), after=self.export_note)
        messagebox.showinfo(title, message, parent=self)

    def _open_folder(self) -> None:
        """Show the folder of the last saved report in the computer's file manager."""
        if self.exported_folder is None:
            return
        if not ctl.open_folder(self.exported_folder):
            self.status.set(f"Could not open the folder. The report is in {self.exported_folder}")

    # ------------------------------------------------------- background tasks
    def _start(self, message, work, on_done, cancellable: bool) -> None:
        """Run `work(cancel_event, progress)` in a thread and call `on_done(result)` in the main thread."""
        if self.busy:
            return
        self.busy = True
        self.cancel_event = threading.Event()
        self._set_controls("disabled")
        self.cancel_button.configure(state="normal" if cancellable else "disabled")
        self.status.set(message)
        self.cancel_button.pack(side="right", padx=(0, 12), before=self.status_label)
        self.progress_bar.pack(side="right", padx=(0, 14), before=self.status_label)
        if cancellable:
            self.progress_bar.configure(mode="determinate")
            self.progress.set(0.0)
        else:
            self.progress_bar.configure(mode="indeterminate")
            self.progress_bar.start(12)

        cancel = self.cancel_event
        post = self.messages.put

        def progress(fraction, text):
            post(("progress", fraction, text))

        def runner():
            try:
                value = work(cancel, progress)
            except AuditCancelled:
                post(("cancelled",))
            except LeakDeflatorError as exc:
                post(("error", str(exc)))
            except Exception:
                post(("crash", traceback.format_exc()))
            else:
                post(("done", on_done, value))

        threading.Thread(target=runner, daemon=True).start()

    def _poll(self) -> None:
        try:
            while True:
                self._handle(self.messages.get_nowait())
        except queue.Empty:
            pass
        try:
            self.after(POLL_MS, self._poll)
        except tk.TclError:
            pass

    def _handle(self, message) -> None:
        kind = message[0]
        if kind == "progress":
            _, fraction, text = message
            self.progress.set(max(0.0, min(1.0, float(fraction))))
            if text:
                self.status.set(text)
            return
        self._finish()
        if kind == "done":
            _, on_done, value = message
            on_done(value)
            self._set_controls("normal")  # again, now that on_done may have stored a result
        elif kind == "cancelled":
            self.status.set("Cancelled.")
        elif kind == "error":
            self.status.set("Stopped: see the message.")
            self._error(message[1])
        elif kind == "crash":
            self.status.set("Unexpected error.")
            self._error("Something went wrong. Please report this with the details below.\n\n"
                        + message[1][-1500:])

    def _finish(self) -> None:
        self.busy = False
        self.progress_bar.stop()
        self.progress_bar.configure(mode="determinate")
        self.progress.set(0.0)
        self.progress_bar.pack_forget()
        self.cancel_button.pack_forget()
        self.cancel_button.configure(state="disabled")
        self._set_controls("normal")

    def _set_controls(self, state: str) -> None:
        for button in (self.detect_button, self.quantify_button, self.export_button, self.copy_button,
                       self.sensitivity_button, self.suggest_button, self.restart_button):
            button.configure(state=state)
        if state == "normal" and (self.result is None or self.result.mode != "retrain"):
            self.sensitivity_button.configure(state="disabled")
        self.sensitivity_hint.set(ctl.sensitivity_hint(self.result))
        if state == "normal" and self.result is None:
            self.export_button.configure(state="disabled")
            self.copy_button.configure(state="disabled")

    def _cancel(self) -> None:
        if self.cancel_event is not None:
            self.cancel_event.set()
            self.status.set("Cancelling after the current step…")

    def _error(self, text: str) -> None:
        messagebox.showerror("LeakDeflator", text, parent=self)

    def _bind_keys(self) -> None:
        """Keys for the window: Ctrl+Enter (Cmd+Enter on macOS) runs the step's main button, Escape cancels a
        running task, and Ctrl+1, 2, 3 open a step that can be opened."""
        def bind(sequence, action) -> None:
            try:
                self.bind(sequence, lambda _e: action(), add="+")
            except tk.TclError:              # a modifier this platform does not have
                pass

        bind(f"<{SHORTCUT_KEY}-Return>", self._main_action)
        for number, step in enumerate(PAGE_TITLES, start=1):
            bind(f"<{SHORTCUT_KEY}-Key-{number}>", lambda step=step: self.show_step(step))
        bind("<Escape>", lambda: self._cancel() if self.busy else None)

    def _main_action(self) -> None:
        {"inputs": self.detect_button, "findings": self.quantify_button,
         "results": self.export_button}[self.step].invoke()

    def _on_close(self) -> None:
        """Close the window. While a step runs, ask first: closing stops it and its result is lost."""
        if self.busy and not messagebox.askokcancel(
                "Close LeakDeflator", "A step is still running. Close the window and stop it?", parent=self):
            return
        if self.cancel_event is not None:
            self.cancel_event.set()
        self.destroy()


def run() -> None:
    """Open the LeakDeflator window."""
    enable_dpi_awareness()
    App().mainloop()


if __name__ == "__main__":
    run()
