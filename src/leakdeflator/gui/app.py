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
from leakdeflator.gui.widgets import StepHeader

DATA_TYPES = [("Data files", "*.csv *.tsv *.txt *.data *.dat *.xlsx *.xls *.parquet"), ("All files", "*.*")]
SCRIPT_TYPES = [("Python scripts and notebooks", "*.py *.ipynb"), ("All files", "*.*")]
PAD = 6
EDGE = 24      # space between the window's edge and its content
POLL_MS = 100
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
        self.geometry("1100x740")
        self.minsize(920, 640)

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
        self.status = tk.StringVar(value="Choose a data file to start.")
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

        self._make_status_bar()  # packed first so it keeps its space when the window is short

        top = ttk.Frame(self, padding=(EDGE, 12))
        top.pack(fill="x")
        ttk.Label(top, text="LeakDeflator", style="Head.TLabel").pack(side="left")
        self.header = StepHeader(top, on_select=self.show_step)
        self.header.pack(side="left", expand=True)
        ttk.Separator(self).pack(fill="x")

        # The three pages share one place; only the current step is on screen.
        stack = ttk.Frame(self)
        stack.pack(fill="both", expand=True)
        stack.columnconfigure(0, weight=1)
        stack.rowconfigure(0, weight=1)
        self.pages = {name: ttk.Frame(stack, padding=(EDGE, 16)) for name in ("inputs", "findings", "results")}
        self.inputs_tab, self.findings_tab, self.results_tab = self.pages.values()
        self.reachable = {"inputs"}
        self.step = "inputs"

        self._make_inputs()
        self._make_findings()
        self._make_results()
        self.show_step("inputs")

    def show_step(self, name: str) -> None:
        """Put a step on screen, if its content exists."""
        if name not in self.reachable:
            return
        for other, page in self.pages.items():
            if other != name:
                page.grid_remove()
        self.pages[name].grid(row=0, column=0, sticky="nsew")
        self.step = name
        self.header.set(name, self.reachable)

    def _file_row(self, parent, row, text, var, command):
        ttk.Label(parent, text=text).grid(row=row, column=0, sticky="w", padx=PAD, pady=3)
        entry = ttk.Entry(parent, textvariable=var)
        entry.grid(row=row, column=1, columnspan=2, sticky="ew", padx=PAD, pady=3)
        button = ttk.Button(parent, text="Browse…", command=command)
        button.grid(row=row, column=3, sticky="w", padx=PAD, pady=3)
        return entry, button

    def _make_inputs(self) -> None:
        tab = self.inputs_tab
        tab.columnconfigure(0, weight=1)

        purpose = ttk.LabelFrame(tab, text="What are you auditing?", padding=PAD)
        purpose.grid(row=0, column=0, sticky="ew", pady=(0, PAD))
        ttk.Radiobutton(purpose, text="Audit my own work", value="own", variable=self.review_mode,
                        command=self._review_changed).grid(row=0, column=0, sticky="w", padx=PAD)
        ttk.Radiobutton(purpose, text="Review someone else's files", value="review", variable=self.review_mode,
                        command=self._review_changed).grid(row=0, column=1, sticky="w", padx=(PAD, 24))
        ttk.Label(purpose, text="Reported score").grid(row=0, column=2, sticky="w", padx=PAD)
        self.reported_entry = ttk.Entry(purpose, textvariable=self.reported_text, width=10)
        self.reported_entry.grid(row=0, column=3, sticky="w")
        ttk.Label(purpose, text="Reported metric").grid(row=0, column=4, sticky="w", padx=(18, PAD))
        self.reported_combo = ttk.Combobox(purpose, textvariable=self.reported_metric,
                                           values=ctl.REPORTED_METRIC_CHOICES, state="readonly", width=18)
        self.reported_combo.grid(row=0, column=5, sticky="w")
        ttk.Label(purpose, textvariable=self.estimand_hint, foreground="gray", wraplength=900).grid(
            row=1, column=0, columnspan=6, sticky="w", padx=PAD, pady=(3, 0))

        files = ttk.LabelFrame(tab, text="Files", padding=PAD)
        files.grid(row=1, column=0, sticky="ew", pady=(0, PAD))
        files.columnconfigure(1, weight=1)
        self.data_entry, _ = self._file_row(files, 0, "Data file", self.data_path, self._browse_data)
        self.data_entry.bind("<Return>", lambda _e: self._load_columns())

        ttk.Label(files, text="Train/test split").grid(row=1, column=0, sticky="w", padx=PAD, pady=3)
        split_box = ttk.Frame(files)
        split_box.grid(row=1, column=1, columnspan=3, sticky="ew", padx=PAD)
        split_box.columnconfigure(3, weight=1)
        ttk.Radiobutton(split_box, text="Column in the data file", value="column", variable=self.split_mode,
                        command=self._split_mode_changed).grid(row=0, column=0, sticky="w")
        self.split_combo = ttk.Combobox(split_box, textvariable=self.split_column, state="readonly", width=24)
        self.split_combo.grid(row=0, column=1, sticky="w", padx=(PAD, 18))
        ttk.Radiobutton(split_box, text="Separate split file", value="file", variable=self.split_mode,
                        command=self._split_mode_changed).grid(row=0, column=2, sticky="w")
        self.split_entry = ttk.Entry(split_box, textvariable=self.split_file)
        self.split_entry.grid(row=0, column=3, sticky="ew", padx=PAD)
        self.split_button = ttk.Button(split_box, text="Browse…", command=self._browse_split)
        self.split_button.grid(row=0, column=4, sticky="w")
        ttk.Label(files, text="Split files need 'row_id' and 'split' columns; labels are 'train' and 'test'.",
                  foreground="gray").grid(row=2, column=1, columnspan=3, sticky="w", padx=PAD)

        self._file_row(files, 3, "Predictions file (optional)", self.predictions_path, self._browse_predictions)
        ttk.Label(files, text="With predictions ('row_id', 'prediction', optional 'score'), LeakDeflator scores that "
                              "model without retraining. Leave empty to retrain LeakDeflator's reference model.",
                  foreground="gray", wraplength=760).grid(row=4, column=1, columnspan=3, sticky="w", padx=PAD)

        self._file_row(files, 5, "Script or notebook (optional)", self.script_path, self._browse_script)
        ttk.Label(files, text="The code that produced the result (.py or .ipynb). It is read, never run, for leaks "
                              "that only the code shows, such as a scaler fitted before the split.",
                  foreground="gray", wraplength=760).grid(row=6, column=1, columnspan=3, sticky="w", padx=PAD)

        columns = ttk.LabelFrame(tab, text="Columns", padding=PAD)
        columns.grid(row=2, column=0, sticky="ew", pady=(0, PAD))
        self.role_combos = {}
        roles = [("Target (what the model predicts)", self.target, "target"),
                 ("Group / entity ID (patient, user, …)", self.group_col, "group"),
                 ("Time column", self.time_col, "time"),
                 ("Row ID column", self.id_col, "id"),
                 ("Batch / site column (reported only)", self.batch_col, "batch")]
        for row, (text, var, key) in enumerate(roles):
            ttk.Label(columns, text=text).grid(row=row, column=0, sticky="w", padx=PAD, pady=3)
            combo = ttk.Combobox(columns, textvariable=var, state="readonly", width=32)
            combo.grid(row=row, column=1, sticky="w", padx=PAD, pady=3)
            self.role_combos[key] = combo
        ttk.Label(columns, text="Date format (optional, such as %d/%m/%Y)").grid(row=2, column=2, sticky="w",
                                                                              padx=PAD)
        ttk.Entry(columns, textvariable=self.date_format, width=12).grid(row=2, column=3, sticky="w", padx=PAD)
        self.suggest_button = ttk.Button(columns, text="Suggest group columns", command=self._suggest_groups)
        self.suggest_button.grid(row=1, column=2, sticky="w", padx=PAD)
        self.suggest_label = ttk.Label(columns, text="", foreground="gray")
        self.suggest_label.grid(row=1, column=3, sticky="w", padx=PAD)
        ttk.Label(columns, text="Without a group column, LeakDeflator searches for hidden entity IDs.",
                  foreground="gray").grid(row=5, column=1, columnspan=3, sticky="w", padx=PAD)

        options = ttk.LabelFrame(tab, text="Options", padding=PAD)
        options.grid(row=3, column=0, sticky="ew", pady=(0, PAD))
        self.metric_combo = ttk.Combobox(options, textvariable=self.metric, values=ctl.METRIC_CHOICES,
                                         state="readonly", width=18)
        fields = [("Metric", self.metric_combo),
                  ("Reference model", ttk.Combobox(options, textvariable=self.model, values=ctl.MODEL_CHOICES,
                                                   state="readonly", width=18)),
                  ("Bootstrap samples", ttk.Spinbox(options, from_=0, to=10000, increment=100,
                                                    textvariable=self.n_boot, width=8)),
                  ("Interval method", ttk.Combobox(options, textvariable=self.ci_method,
                                                   values=ctl.CI_METHOD_CHOICES, state="readonly", width=12)),
                  ("Seed repeats", ttk.Spinbox(options, from_=0, to=50, textvariable=self.n_repeats, width=8)),
                  ("Random seed", ttk.Spinbox(options, from_=0, to=2 ** 31 - 1, textvariable=self.seed, width=12))]
        for i, (text, widget) in enumerate(fields):
            ttk.Label(options, text=text).grid(row=i // 3, column=(i % 3) * 2, sticky="w", padx=PAD, pady=3)
            widget.grid(row=i // 3, column=(i % 3) * 2 + 1, sticky="w", padx=(0, 24), pady=3)

        self.detect_button = ttk.Button(tab, text="Detect leaks  →", command=self._detect)
        self.detect_button.grid(row=4, column=0, sticky="e", pady=PAD)
        self._split_mode_changed()
        self.predictions_path.trace_add("write", lambda *_: self._update_hint())
        self._review_changed()

    def _make_findings(self) -> None:
        tab = self.findings_tab
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)
        ttk.Label(tab, text="What the detectors found", style="Head.TLabel").grid(row=0, column=0, sticky="w")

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
        buttons = ttk.Frame(tab)
        buttons.grid(row=4, column=0, sticky="ew")
        ttk.Button(buttons, text="←  Back to inputs",
                   command=lambda: self.show_step("inputs")).pack(side="left")
        self.quantify_button = ttk.Button(buttons, text="Quantify inflation  →", command=self._quantify)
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

        buttons = ttk.Frame(tab)
        buttons.grid(row=5, column=0, columnspan=2, sticky="ew")
        ttk.Button(buttons, text="←  Back to findings",
                   command=lambda: self.show_step("findings")).pack(side="left")
        self.export_button = ttk.Button(buttons, text="Export report…", command=self._export)
        self.export_button.pack(side="right")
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

    def _make_status_bar(self) -> None:
        bar = ttk.Frame(self, padding=(EDGE, 10))
        bar.pack(fill="x", side="bottom")
        ttk.Separator(self).pack(fill="x", side="bottom")
        self.progress_bar = ttk.Progressbar(bar, variable=self.progress, maximum=1.0, length=220)
        self.progress_bar.pack(side="left")
        ttk.Label(bar, textvariable=self.status).pack(side="left", padx=PAD)
        self.cancel_button = ttk.Button(bar, text="Cancel", command=self._cancel, state="disabled")
        self.cancel_button.pack(side="right")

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
        if review:
            self.metric.set("auto")  # a review is scored with the reported metric
        self.metric_combo.configure(state="disabled" if review else "readonly")
        self._update_hint()

    def _update_hint(self) -> None:
        has_predictions = ctl.optional(self.predictions_path.get()) is not None
        self.estimand_hint.set(ctl.estimand_hint(self.review_mode.get() == "review", has_predictions))

    def _split_mode_changed(self) -> None:
        by_column = self.split_mode.get() == "column"
        self.split_combo.configure(state="readonly" if by_column else "disabled")
        self.split_entry.configure(state="disabled" if by_column else "normal")
        self.split_button.configure(state="disabled" if by_column else "normal")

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
