"""The LeakDeflator desktop interface: audit a dataset and its split without writing code.

Start it with `python -m leakdeflator` or the `leakdeflator-gui` command.
The window has three steps that follow the audit: inputs, findings, results.
Long steps run in a background thread so the window stays responsive and can be cancelled.
"""
from __future__ import annotations

import queue
import sys
import threading
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from leakdeflator.core.errors import AuditCancelled, InputError, LeakDeflatorError
from leakdeflator.gui import controller as ctl
from leakdeflator.gui import theme
from leakdeflator.gui.widgets import CheckBox, Link, Mark, Panel, PillButton, ScrollFrame, SideSteps

DATA_TYPES = [("Data files", "*.csv *.tsv *.txt *.data *.dat *.xlsx *.xls *.parquet"), ("All files", "*.*")]
SCRIPT_TYPES = [("Python scripts and notebooks", "*.py *.ipynb"), ("All files", "*.*")]
PAD = 6
POLL_MS = 100
EDGE = 40        # space between the window's edge and its content
SIDE = 190       # width of the side bar with the three steps
PAGE_LEFT = 20   # space between the side bar and a page
RAIL = 262       # width of the panel on the right of a page
SPLIT_KINDS = {"column": "In a column of the data", "file": "In a separate file"}
PAGE_TITLES = {
    "inputs": ("What should we check?", "Three short answers and LeakDeflator can start. Nothing leaves this "
                                        "computer."),
    "findings": ("What we find", "Nothing has been measured yet. Tick the flagged features to drop, then see "
                                 "what the leaks did to the score."),
    "results": ("The answer", "The score with the leaks, the score once they are fixed, and what each leak "
                              "accounts for."),
}
PROXY_TITLE = ("Flagged features: tick those to drop (a value not known at prediction time, a record number, "
               "or a column whose empty cells give the answer away)")
PROXY_SIDE_TITLE = ("Flagged features: tick those to check with a stand-in model (their predictions cannot "
                    "show the effect of dropping a feature)")
VERDICT_COLORS = {"not_reproduced": "#b3261e", "consistent": "#1e6b34", "not_checked": "gray"}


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
        self.geometry("1180x800")
        self.minsize(980, 680)

        self.audit = None
        self.result = None
        self.table_info = None
        self.proxy_vars: dict[str, tk.BooleanVar] = {}
        self.messages: queue.Queue = queue.Queue()
        self.cancel_event: threading.Event | None = None
        self.busy = False
        self.figure = None
        self.canvas = None

        self._make_vars()
        self._make_layout()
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
        self.status = tk.StringVar(value="Start with your data file.")
        self.progress = tk.DoubleVar(value=0.0)
        self.fixes_text = tk.StringVar()
        self.verdict_text = tk.StringVar()
        self.estimand_text = tk.StringVar()
        self.proxy_text = tk.StringVar()
        self.copy_inputs = tk.BooleanVar(value=False)
        self.headline_vars = {key: tk.StringVar(value="–") for key in
                              ("metric", "mode", "reported", "reproduced", "leaky", "corrected", "inflation",
                               "chance", "basis", "single", "without_oversampling")}

    # ----------------------------------------------------------------- layout
    def _make_layout(self) -> None:
        self.look = theme.apply(self)   # "sun-valley", or "plain" where sv-ttk is not installed
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        # The side bar: the tool's name and the three steps.
        side = tk.Frame(self, background=theme.BACKGROUND, width=SIDE)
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
            head = self._text(page, title, "LDTitle")
            head.grid(row=0, column=0, sticky="w", padx=(PAGE_LEFT, 0), pady=(22, 0))
            lead = self._text(page, line, "LDLead", theme.HINT)
            lead.grid(row=1, column=0, sticky="w", padx=(PAGE_LEFT, 0), pady=(6, 16))
            bodies[name] = tk.Frame(page, background=theme.BACKGROUND)
            bodies[name].grid(row=2, column=0, sticky="nsew", padx=(PAGE_LEFT, 0))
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

    def show_step(self, name: str) -> None:
        """Put a step on screen, if its content exists."""
        if name not in self.reachable:
            return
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
        self.step = name
        self.header.set(name, self.reachable, self._step_notes())

    def _step_notes(self) -> dict[str, str]:
        """The short note under each finished step in the side bar: what it holds."""
        files = [self.data_path.get().strip(),
                 self.split_file.get().strip() if self.split_mode.get() == "file" else "",
                 self.predictions_path.get().strip(), self.script_path.get().strip()]
        count = sum(1 for path in files if path)
        notes = {"inputs": f"{count} file{'' if count == 1 else 's'}" if count else ""}
        if self.audit is not None:
            found = sum(1 for finding in self.audit.findings.values() if finding.detected)
            notes["findings"] = f"{found} leak{'' if found == 1 else 's'}"
        return notes

    def _file_row(self, parent, var, command):
        """A path box with its 'Choose file' button."""
        line = tk.Frame(parent, background=parent.cget("background"))
        entry = ttk.Entry(line, textvariable=var)
        entry.pack(side="left", fill="x", expand=True, padx=(0, 10), ipady=4)
        button = ttk.Button(line, text="Choose file", command=command)
        button.pack(side="left", ipady=3)
        return line, entry, button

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
        self.marks.append(mark)
        self.questions.append(label)
        return answer

    def _make_inputs(self) -> None:
        page = self.inputs_tab
        page.columnconfigure(0, weight=1)
        page.rowconfigure(0, weight=1)
        column = ScrollFrame(page)
        column.grid(row=0, column=0, sticky="nsew")
        main = column.body
        self.marks, self.questions = [], []

        # -- 1. the data
        answer = self._question(main, 1, "Where is your data?")
        line, self.data_entry, _ = self._file_row(answer, self.data_path, self._browse_data)
        line.pack(fill="x")
        self.data_entry.bind("<Return>", lambda _e: self._load_columns())
        self._text(answer, font="LDSmall", colour=theme.ACCENT_DARK, textvariable=self.data_note).pack(
            anchor="w", pady=(5, 0))

        # -- 2. the split
        answer = self._question(main, 2, "How was it split into training and test rows?")
        line = tk.Frame(answer, background=theme.BACKGROUND)
        line.pack(fill="x")
        self.split_kind = tk.StringVar(value=SPLIT_KINDS["column"])
        kind = ttk.Combobox(line, textvariable=self.split_kind, values=list(SPLIT_KINDS.values()),
                            state="readonly", width=22)
        kind.pack(side="left", padx=(0, 10), ipady=4)
        kind.bind("<<ComboboxSelected>>", lambda _e: self._split_kind_chosen())
        self.split_holder = tk.Frame(line, background=theme.BACKGROUND)     # the one split field that applies
        self.split_holder.pack(side="left", fill="x", expand=True)
        self.split_combo = ttk.Combobox(self.split_holder, textvariable=self.split_column, state="readonly")
        self.split_file_row, self.split_entry, self.split_button = self._file_row(
            self.split_holder, self.split_file, self._browse_split)
        self.split_hint = self._text(answer, "A split file needs the columns 'row_id' and 'split'; the labels "
                                             "are 'train' and 'test'.", "LDSmall", theme.HINT)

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
        self._text(hint, "The second box says which rows belong together, such as one patient.", "LDSmall",
                   theme.HINT).pack(side="left")
        self.suggest_button = Link(hint, "Suggest it for me", self._suggest_groups)
        self.suggest_button.pack(side="left", padx=(6, 0))
        self.suggest_label = self._text(answer, "", "LDSmall", theme.HINT)
        self.suggest_label.pack(anchor="w")

        # -- the rarer things, each behind a button
        more = tk.Frame(main, background=theme.BACKGROUND)
        more.pack(fill="x", padx=(46, 0))
        more.columnconfigure(0, weight=1)           # rows: buttons, review, extra files, the link, its options
        buttons = tk.Frame(more, background=theme.BACKGROUND)
        buttons.grid(row=0, column=0, sticky="w")
        self.review_button = PillButton(buttons, "I am reviewing someone else's result", self._toggle_review,
                                        kind="toggle", height=42)
        self.review_button.pack(side="left", padx=(0, 12))
        self.extras_button = PillButton(buttons, "Add predictions or the script", self._toggle_extras,
                                        kind="toggle", height=42)
        self.extras_button.pack(side="left")
        self.advanced_link = Link(more, "Advanced options", self.toggle_advanced)
        self.advanced_link.grid(row=3, column=0, sticky="w", pady=(12, 0))

        self.reported_row = tk.Frame(more, background=theme.BACKGROUND)      # shown in a review only
        self._text(self.reported_row, "Reported score", "LDStrong").pack(side="left")
        self.reported_entry = ttk.Entry(self.reported_row, textvariable=self.reported_text, width=10)
        self.reported_entry.pack(side="left", padx=(8, 20), ipady=3)
        self._text(self.reported_row, "Reported metric", "LDStrong").pack(side="left")
        self.reported_combo = ttk.Combobox(self.reported_row, textvariable=self.reported_metric,
                                           values=ctl.REPORTED_METRIC_CHOICES, state="readonly", width=18)
        self.reported_combo.pack(side="left", padx=(8, 0), ipady=3)

        self.extras_row = tk.Frame(more, background=theme.BACKGROUND)        # predictions and the script
        self.extras_row.columnconfigure((0, 1), weight=1, uniform="extras")
        self.extras_shown = False
        fields = (("Predictions file", self.predictions_path, self._browse_predictions,
                   "With predictions ('row_id', 'prediction', optional 'score'), LeakDeflator scores that model "
                   "without retraining. Leave empty to retrain LeakDeflator's reference model."),
                  ("Script or notebook", self.script_path, self._browse_script,
                   "The code that produced the result (.py or .ipynb). It is read, never run, for leaks that "
                   "only the code shows, such as a scaler fitted before the split."))
        entries = []
        for position, (caption, var, command, help_text) in enumerate(fields):
            cell = tk.Frame(self.extras_row, background=theme.BACKGROUND)
            cell.grid(row=0, column=position, sticky="new", padx=(0, 8) if position == 0 else (8, 0))
            self._text(cell, caption, "LDStrong").pack(anchor="w", pady=(0, 4))
            line, entry, _ = self._file_row(cell, var, command)
            line.pack(fill="x")
            self._text(cell, help_text, "LDSmall", theme.HINT, wraplength=270).pack(anchor="w", pady=(4, 0))
            entries.append(entry)
        self.predictions_entry, self.script_entry = entries

        self.advanced_open = False
        self.advanced_body = tk.Frame(more, background=theme.BACKGROUND)
        body = self.advanced_body
        body.columnconfigure((0, 1, 2), weight=1, uniform="advanced")
        self.role_combos["time"] = ttk.Combobox(body, textvariable=self.time_col, state="readonly")
        self.role_combos["id"] = ttk.Combobox(body, textvariable=self.id_col, state="readonly")
        self.role_combos["batch"] = ttk.Combobox(body, textvariable=self.batch_col, state="readonly")
        self.date_format_entry = ttk.Entry(body, textvariable=self.date_format)
        self.metric_combo = ttk.Combobox(body, textvariable=self.metric, values=ctl.METRIC_CHOICES, state="readonly")
        self.model_combo = ttk.Combobox(body, textvariable=self.model, values=ctl.MODEL_CHOICES, state="readonly")
        self.n_boot_box = ttk.Spinbox(body, from_=0, to=10000, increment=100, textvariable=self.n_boot)
        self.ci_combo = ttk.Combobox(body, textvariable=self.ci_method, values=ctl.CI_METHOD_CHOICES,
                                     state="readonly")
        self.n_repeats_box = ttk.Spinbox(body, from_=0, to=50, textvariable=self.n_repeats)
        self.seed_box = ttk.Spinbox(body, from_=0, to=2 ** 31 - 1, textvariable=self.seed)
        fields = [("Time column", self.role_combos["time"]), ("Row ID column", self.role_combos["id"]),
                  ("Batch or site column (reported)", self.role_combos["batch"]),
                  ("Date format, such as %d/%m/%Y", self.date_format_entry),
                  ("Metric", self.metric_combo), ("Reference model", self.model_combo),
                  ("Bootstrap samples", self.n_boot_box), ("Interval method", self.ci_combo),
                  ("Seed repeats", self.n_repeats_box), ("Random seed", self.seed_box)]
        for i, (caption, widget) in enumerate(fields):
            row, col = (i // 3) * 2, i % 3
            pad = (0 if col == 0 else 6, 0 if col == 2 else 6)
            self._text(body, caption, "LDCaption", theme.HINT).grid(row=row, column=col, sticky="w", padx=pad,
                                                                    pady=(10, 2))
            widget.grid(row=row + 1, column=col, sticky="ew", padx=pad, ipady=3)

        # -- the panel that repeats the answers
        rail = Panel(self.rails["inputs"], width=RAIL)
        rail.pack()
        self._text(rail.body, "YOUR AUDIT SO FAR", "LDKicker", theme.HINT).pack(anchor="w", pady=(0, 12))
        self.summary_vars = {key: tk.StringVar() for key in ("data", "split", "target", "group", "mode")}
        for caption, key in (("Data", "data"), ("Split", "split"), ("Predicts", "target"),
                             ("Rows belong to", "group")):
            self._text(rail.body, caption, "LDCaption", theme.HINT).pack(anchor="w")
            self._text(rail.body, font="LDStrong", textvariable=self.summary_vars[key], wraplength=RAIL - 48).pack(
                anchor="w", pady=(0, 12))
        tk.Frame(rail.body, background=theme.RULE, height=1).pack(fill="x", pady=(2, 12))
        self._text(rail.body, "Auditing", "LDCaption", theme.HINT).pack(anchor="w")
        self._text(rail.body, font="LDStrong", textvariable=self.summary_vars["mode"]).pack(anchor="w")
        self._text(rail.body, font="LDCaption", colour=theme.HINT, textvariable=self.estimand_hint,
                   wraplength=RAIL - 48).pack(anchor="w", pady=(2, 0))

        self.detect_button = PillButton(self.actions["inputs"], "Look for leaks", self._detect, kind="primary",
                                        height=48, pad=28)
        self.detect_button.pack(side="right")

        for var in (self.data_path, self.split_mode, self.split_column, self.split_file, self.target,
                    self.group_col, self.review_mode):
            var.trace_add("write", lambda *_: self._answers_changed())
        for var in (self.predictions_path, self.script_path):
            var.trace_add("write", lambda *_: self._extras_changed())
        self.predictions_path.trace_add("write", lambda *_: self._update_hint())
        self._split_mode_changed()
        self._review_changed()
        self._answers_changed()

    def _answers_changed(self) -> None:
        """Tick the questions that are answered, and repeat the answers in the side panel."""
        from pathlib import Path

        data = self.data_path.get().strip()
        by_column = self.split_mode.get() == "column"
        split = self.split_column.get().strip() if by_column else self.split_file.get().strip()
        target, group = self.target.get().strip(), ctl.optional(self.group_col.get())
        loaded = self.table_info is not None and bool(data)
        for mark, done in zip(self.marks, (loaded, bool(split), bool(target))):
            mark.set(done)
        missing = "Not chosen yet"
        self.summary_vars["data"].set(Path(data).name if data else missing)
        self.summary_vars["split"].set((f"Column '{split}'" if by_column else Path(split).name) if split else missing)
        self.summary_vars["target"].set(target or missing)
        self.summary_vars["group"].set(group or "Not set")
        self.summary_vars["mode"].set("Someone else's result" if self.review_mode.get() == "review"
                                      else "My own work")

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
        if self.advanced_open:
            self.advanced_body.grid(row=4, column=0, sticky="ew", pady=(4, 20))
        else:
            self.advanced_body.grid_remove()

    def _make_findings(self) -> None:
        tab = self.findings_tab
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)

        frame = ttk.Frame(tab)
        frame.grid(row=1, column=0, sticky="nsew", pady=PAD)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        self.findings_tree = ttk.Treeview(frame, columns=("type", "found", "rows", "message"), show="headings")
        for col, text, width, stretch in (("type", "Leakage type", 170, False), ("found", "Found", 70, False),
                                          ("rows", "Rows / features", 110, False), ("message", "Details", 600, True)):
            self.findings_tree.heading(col, text=text)
            self.findings_tree.column(col, width=width, stretch=stretch, anchor="w")
        self.findings_tree.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.findings_tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.findings_tree.configure(yscrollcommand=scroll.set)

        self.proxy_frame = ttk.LabelFrame(tab, text=PROXY_TITLE, padding=PAD)
        self.proxy_frame.grid(row=2, column=0, sticky="ew", pady=PAD)

        ttk.Label(tab, textvariable=self.fixes_text, wraplength=900).grid(row=3, column=0, sticky="w", pady=PAD)
        buttons = self.actions["findings"]
        PillButton(self.backs["findings"], "Back to set up", lambda: self.show_step("inputs")).pack(
            side="left", padx=(0, 14))
        self.quantify_button = PillButton(buttons, "Measure the inflation", self._quantify, kind="primary",
                                          height=48, pad=28)
        self.quantify_button.pack(side="right")

    def _make_results(self) -> None:
        tab = self.results_tab
        tab.columnconfigure(0, weight=4)
        tab.columnconfigure(1, weight=1)
        tab.rowconfigure(3, weight=1)

        top = ttk.Frame(tab)
        top.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, PAD))
        self.verdict_label = ttk.Label(top, textvariable=self.verdict_text, style="Head.TLabel", wraplength=1000)
        self.verdict_label.grid(row=0, column=0, sticky="w", padx=PAD)
        ttk.Label(top, textvariable=self.estimand_text, wraplength=1000).grid(row=1, column=0, sticky="w", padx=PAD)
        self.proxy_label = ttk.Label(top, textvariable=self.proxy_text, wraplength=1000)
        self.proxy_label.grid(row=2, column=0, sticky="w", padx=PAD)

        head = ttk.Frame(tab)
        head.grid(row=1, column=0, columnspan=2, sticky="ew")
        items = [("Metric", "metric"), ("Reported (paper)", "reported"),
                 ("Reproduced (predictions file)", "reproduced"),
                 ("Leaky score [95% CI]", "leaky"), ("Corrected score [95% CI]", "corrected"),
                 ("Inflation [95% CI]", "inflation"), ("No-skill score", "chance"),
                 ("Interval", "basis"), ("Inflation, this split only", "single"),
                 ("Corrected, without oversampling", "without_oversampling")]
        for i, (text, key) in enumerate(items):
            ttk.Label(head, text=text + ":").grid(row=i // 2, column=(i % 2) * 2, sticky="w", padx=PAD, pady=1)
            style = "Big.TLabel" if key == "inflation" else "TLabel"
            ttk.Label(head, textvariable=self.headline_vars[key], style=style).grid(
                row=i // 2, column=(i % 2) * 2 + 1, sticky="w", padx=(0, 30), pady=1)

        ttk.Label(tab, text="Which leak caused the inflation (Shapley values)", style="Head.TLabel").grid(
            row=2, column=0, sticky="w", pady=(PAD * 2, 0))
        tables = ttk.Frame(tab)
        tables.grid(row=3, column=0, sticky="nsew")
        tables.columnconfigure(0, weight=1)
        tables.rowconfigure(0, weight=1)
        tables.rowconfigure(2, weight=1)
        self.shares_tree = ttk.Treeview(tables, columns=("leak", "share", "ci", "alone", "loo"), show="headings",
                                        height=5)
        for col, text, width in (("leak", "Leak", 170), ("share", "Shapley share", 100), ("ci", "95% CI", 150),
                                 ("alone", "Fixed alone", 90), ("loo", "Left unfixed", 90)):
            self.shares_tree.heading(col, text=text)
            self.shares_tree.column(col, width=width, anchor="w")
        self.shares_tree.grid(row=0, column=0, sticky="nsew", pady=(2, PAD))
        ttk.Label(tables, text="How pairs of leaks combine (Shapley interactions)", style="Head.TLabel").grid(
            row=1, column=0, sticky="w")
        self.inter_tree = ttk.Treeview(tables, columns=("pair", "value", "meaning"), show="headings", height=4)
        for col, text, width, stretch in (("pair", "Pair", 230, False), ("value", "Interaction", 80, False),
                                          ("meaning", "Meaning", 300, True)):
            self.inter_tree.heading(col, text=text)
            self.inter_tree.column(col, width=width, minwidth=60, anchor="w", stretch=stretch)
        self.inter_tree.grid(row=2, column=0, sticky="nsew", pady=2)

        self.chart_frame = ttk.Frame(tab)
        self.chart_frame.grid(row=2, column=1, rowspan=2, sticky="nsew", padx=(PAD, 0))
        self._make_chart()

        self.summary = tk.Text(tab, height=6, wrap="word", relief="flat", borderwidth=1)
        self.summary.grid(row=4, column=0, columnspan=2, sticky="ew", pady=PAD)
        self.summary.configure(state="disabled")

        PillButton(self.backs["results"], "Back to what we find", lambda: self.show_step("findings")).pack(
            side="left", padx=(0, 14))
        self.export_button = PillButton(self.actions["results"], "Export the report", self._export, kind="primary",
                                        height=48, pad=28)
        self.export_button.pack(side="right")
        buttons = ttk.Frame(tab)       # what goes with the summary stays next to it
        buttons.grid(row=5, column=0, columnspan=2, sticky="ew")
        ttk.Checkbutton(buttons, text="Copy the input files into the report folder",
                        variable=self.copy_inputs).pack(side="right", padx=PAD)
        self.sensitivity_button = ttk.Button(buttons, text="Preprocessing check", command=self._sensitivity)
        self.sensitivity_button.pack(side="right", padx=PAD)
        ttk.Button(buttons, text="Copy summary", command=self._copy_summary).pack(side="right")

    def _make_chart(self) -> None:
        try:
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure
        except ImportError:
            ttk.Label(self.chart_frame, text='Install matplotlib to see the chart:\npip install "leakdeflator[gui]"',
                      foreground="gray").pack(expand=True)
            return
        self.figure = Figure(figsize=(3.6, 2.8), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.chart_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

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
            self.reported_row.grid(row=1, column=0, sticky="w", pady=(14, 0))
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

    def _load_columns(self) -> None:
        path = self.data_path.get().strip()
        if not path:
            return
        self._start("Reading the data file…", lambda cancel, progress: ctl.inspect_table(path),
                    self._columns_loaded, cancellable=False)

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
        self.data_note.set(f"{info.n_rows:,} rows and {len(columns)} columns read")
        self._answers_changed()
        self.status.set(f"Loaded {info.n_rows} rows and {len(columns)} columns. Choose the target column.")

    def _suggest_groups(self) -> None:
        path, target = self.data_path.get().strip(), self.target.get()
        if not path or not target:
            self._error("Choose the data file and the target column first.")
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
        try:
            req = self.request()
            req.validate()
        except InputError as exc:
            self._error(str(exc))
            return

        def work(cancel, progress):
            audit = ctl.build_audit(req)
            findings = audit.detect(batch_col=req.batch_col, date_format=req.date_format)
            return audit, findings

        self._start("Loading files and running the detectors…", work, self._detected, cancellable=False)

    def _detected(self, value) -> None:
        self.audit, findings = value
        self.result = None
        self.reachable.discard("results")
        self.findings_tree.delete(*self.findings_tree.get_children())
        for row in ctl.finding_rows(findings):
            tag = "found" if row[1] == "Yes" else ""
            self.findings_tree.insert("", "end", values=row, tags=(tag,))
        for row in ctl.script_rows(self.audit):
            tag = "found" if row[1] == "Yes" else ""
            self.findings_tree.insert("", "end", values=row, tags=(tag,))
        self.findings_tree.tag_configure("found", foreground="#a33")

        for child in self.proxy_frame.winfo_children():
            child.destroy()
        self.proxy_vars = {}
        side_check = self.audit.estimand == "reviewer_filter"
        self.proxy_frame.configure(text=PROXY_SIDE_TITLE if side_check else PROXY_TITLE)
        flagged = ctl.flagged_columns(self.audit)
        if flagged:
            for i, (name, reason) in enumerate(flagged):
                var = tk.BooleanVar(value=False)
                ttk.Checkbutton(self.proxy_frame, text=f"{name} ({reason})", variable=var,
                                command=self._update_fixes).grid(row=i // 3, column=i % 3, sticky="w", padx=PAD)
                self.proxy_vars[name] = var
        else:
            ttk.Label(self.proxy_frame, text="No feature was flagged.", foreground="gray").grid(
                row=0, column=0, sticky="w")

        for warning in self.audit.warnings:
            self.findings_tree.insert("", "end", values=("Input warning", "", "", warning))
        self._update_fixes()
        self.reachable.add("findings")
        self.show_step("findings")
        self.status.set("Detection finished. Tick the flagged features to drop, then quantify the inflation.")

    def confirmed_proxies(self) -> list[str]:
        return [name for name, var in self.proxy_vars.items() if var.get()]

    def _update_fixes(self) -> None:
        if self.audit is None:
            return
        side_check = self.audit.estimand == "reviewer_filter"
        names = [ctl.label(n) for n in ctl.planned_fixes(self.audit, self.confirmed_proxies())]
        if names:
            text = (f"Leaks to fix and compare ({len(names)}, {2 ** len(names)} combinations): "
                    + ", ".join(names) + ".")
        else:
            text = "No leak to fix. Quantifying will report the score with no inflation."
        if self.confirmed_proxies() and side_check:
            text += (" The ticked features are checked separately with a stand-in model, outside the "
                     "Shapley shares.")
        self.fixes_text.set(text)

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

        self._start("Scoring every combination of fixes…", work, self._quantified, cancellable=True)

    def _quantified(self, result) -> None:
        self.result = result
        text, status = ctl.verdict(result)
        self.verdict_text.set(text)
        self.verdict_label.configure(foreground=VERDICT_COLORS.get(status, ""))
        self.estimand_text.set(ctl.estimand_text(result))
        check = self.audit.proxy_check
        self.proxy_text.set(ctl.proxy_check_text(check) if check is not None else "")
        for widget, shown in ((self.verdict_label, bool(text)), (self.proxy_label, check is not None)):
            widget.grid() if shown else widget.grid_remove()
        self.copy_inputs.set(result.review is not None)
        for key, value in ctl.headline(result).items():
            self.headline_vars[key].set(value)
        self.shares_tree.delete(*self.shares_tree.get_children())
        for row in ctl.share_rows(result):
            self.shares_tree.insert("", "end", values=row)
        if not result.shapley:
            self.shares_tree.insert("", "end", values=("No leak was fixed", "", "", "", ""))
        self.inter_tree.delete(*self.inter_tree.get_children())
        for row in ctl.interaction_rows(result):
            self.inter_tree.insert("", "end", values=row)
        if not result.interactions:
            self.inter_tree.insert("", "end", values=("Needs at least two leaks", "", ""))
        self._draw_chart(result)
        self._set_summary(self._result_summary())
        self.sensitivity_button.configure(state="normal" if result.mode == "retrain" else "disabled")
        self.reachable.add("results")
        self.show_step("results")
        self.status.set("Done. Export the report to save the numbers and a script that reproduces them.")

    def _draw_chart(self, result) -> None:
        if self.figure is None:
            return
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        names, values, lower, upper = ctl.chart_data(result)
        if names:
            colors = ["#c0504d" if v > 0 else "#4f81bd" for v in values]
            ax.barh(names, values, xerr=[lower, upper], color=colors, capsize=4, height=0.55)
            ax.axvline(0, color="#555", linewidth=0.8)
            ax.set_xlabel(f"Share of the {result.metric} inflation")
            ax.set_title("Inflation by leak (95% CI)", fontsize=10)
        else:
            ax.text(0.5, 0.5, "No leak to attribute", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
        ax.tick_params(labelsize=8)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _result_summary(self) -> str:
        """The result's summary, with the stand-in proxy check when it was run."""
        summary = self.result.summary()
        if self.audit.proxy_check is not None:
            summary += "\n\n" + ctl.proxy_check_text(self.audit.proxy_check)
        return summary

    def _set_summary(self, text: str) -> None:
        self.summary.configure(state="normal")
        self.summary.delete("1.0", "end")
        self.summary.insert("1.0", text)
        self.summary.configure(state="disabled")

    def _copy_summary(self) -> None:
        self.clipboard_clear()
        self.clipboard_append(self.summary.get("1.0", "end").strip())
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
        self._set_summary(self._result_summary() + "\n\nPreprocessing check\n" + text)
        self.status.set("Preprocessing check added to the summary.")

    def _export(self) -> None:
        if self.result is None:
            return
        folder = filedialog.askdirectory(title="Choose a folder for the report")
        if folder:
            self.export_to(folder)

    def export_to(self, folder) -> None:
        audit, copy_inputs = self.audit, self.copy_inputs.get()
        self._start("Writing the report…", lambda cancel, progress: audit.export(folder, copy_inputs=copy_inputs),
                    self._exported, cancellable=False)

    def _exported(self, paths) -> None:
        names = "\n".join(f"  {p.name}" for p in paths)
        self.status.set(f"Report saved to {paths[0].parent}" if paths else "Nothing was written.")
        if paths:
            messagebox.showinfo("Report saved", f"Saved in {paths[0].parent}:\n{names}", parent=self)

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
        for button in (self.detect_button, self.quantify_button, self.export_button, self.sensitivity_button,
                       self.suggest_button):
            button.configure(state=state)
        if state == "normal" and (self.result is None or self.result.mode != "retrain"):
            self.sensitivity_button.configure(state="disabled")
        if state == "normal" and self.result is None:
            self.export_button.configure(state="disabled")

    def _cancel(self) -> None:
        if self.cancel_event is not None:
            self.cancel_event.set()
            self.status.set("Cancelling after the current step…")

    def _error(self, text: str) -> None:
        messagebox.showerror("LeakDeflator", text, parent=self)

    def _on_close(self) -> None:
        if self.cancel_event is not None:
            self.cancel_event.set()
        self.destroy()


def run() -> None:
    """Open the LeakDeflator window."""
    enable_dpi_awareness()
    App().mainloop()


if __name__ == "__main__":
    run()
