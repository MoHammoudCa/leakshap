"""The second step of the window: what was found, one panel per leak.

Each leak found has its own panel with a plain sentence and a count. The columns that need the user's word are
ticked inside the panel of the leak that flagged them. The checks that found nothing are named in one line,
and a panel on the right says what measuring will do.
"""
import numpy as np
import pandas as pd

from gui_support import import_tkinter

import_tkinter(module_level=True)

from test_gui_app import app, wait  # noqa: E402,F401  (the window fixture and its waiting helper)
from test_gui_controller import _write_case  # noqa: E402

from leakdeflator.gui import controller as ctl  # noqa: E402
from leakdeflator.gui.widgets import CheckBox, Panel, ScrollFrame, pixels  # noqa: E402


def detect(app, path, target="y", group=None):
    app.data_path.set(str(path))
    app._load_columns()
    wait(app)
    app.target.set(target)
    if group:
        app.group_col.set(group)
    app.n_boot.set("0")
    app.n_repeats.set("0")
    app._detect()
    wait(app)
    assert app.errors == []


def text_of(label) -> str:
    return str(label.cget("text"))


def test_the_title_counts_the_leaks_and_each_has_a_panel(app, tmp_path):
    detect(app, _write_case(tmp_path), group="pid")
    head, lead = app.page_titles["findings"]
    assert text_of(head) == "We found 2 leaks"
    assert text_of(lead).startswith("Nothing has been measured yet.")
    assert list(app.finding_cards) == ["group_leakage", "exact_duplicates"]       # the order the fixes are applied

    card = app.finding_cards["group_leakage"]
    assert isinstance(card.panel, Panel)
    assert (card.info.name, card.info.tag, card.info.unit) == ("Group leakage", "Found", "test rows")
    assert card.info.count == f"{app.audit.findings['group_leakage'].n_affected:,}"
    assert card.info.sentence == app.audit.findings["group_leakage"].message
    assert card.boxes == []                                   # nothing to confirm for a leak in the rows


def test_checks_that_found_nothing_are_named_not_listed(app, tmp_path):
    detect(app, _write_case(tmp_path), group="pid")
    assert "Near-duplicates" in app.clean_names and "Group leakage" not in app.clean_names
    assert app.skipped_names == []                            # every check that applies could be run
    assert not app.check_details.winfo_manager()              # what each check said is folded away
    app.details_button.invoke()
    assert app.check_details.winfo_manager()
    said = "\n".join(text_of(w) for w in app.check_details.body.winfo_children())
    assert "No test row is a near copy of a training row." in said
    app.details_button.invoke()
    assert not app.check_details.winfo_manager()


def test_what_happens_next_is_on_the_right(app, tmp_path):
    detect(app, _write_case(tmp_path), group="pid")
    assert app.fixes_head.get() == "2 leaks to fix"
    assert app.fixes_names.get() == "Group leakage and exact duplicates"
    assert "4 combinations" in app.fixes_text.get()
    assert app.quantify_button.cget("kind") == "primary" and app.quantify_button.cget("text") == "Measure the inflation"
    assert isinstance(app.findings_scroll, ScrollFrame)       # a long list of leaks scrolls


def test_a_flagged_column_is_ticked_inside_the_panel_of_its_leak(app, tmp_path):
    detect(app, _write_case(tmp_path, proxy=True), group="pid")
    assert text_of(app.page_titles["findings"][0]) == "We found 2 leaks and 1 column to check"
    card = app.finding_cards["target_proxy"]
    assert (card.info.count, card.info.unit) == ("1", "feature")
    (box,) = card.boxes
    assert isinstance(box, CheckBox) and box.cget("text") == "leaky_flag"
    assert "Would this column be known at the moment of prediction?" in text_of(card.call)
    assert app.fixes_head.get() == "2 leaks to fix" and "Tick a flagged feature" in app.fixes_text.get()

    box.toggle()                                              # the user's call
    assert app.proxy_vars["leaky_flag"].get() is True and app.confirmed_proxies() == ["leaky_flag"]
    assert app.fixes_head.get() == "3 leaks to fix" and "target proxies" in app.fixes_names.get()
    assert "8 combinations" in app.fixes_text.get()


def test_no_leak_is_said_plainly(app, tmp_path):
    rng = np.random.default_rng(5)
    data = pd.DataFrame({"a": rng.normal(size=240), "b": rng.normal(size=240)})
    data["y"] = (data["a"] + data["b"] + 2 * rng.normal(size=240) > 0).astype(int)
    data["split"] = np.where(rng.uniform(size=240) < 0.75, "train", "test")
    data.to_csv(tmp_path / "clean.csv", index=False)
    detect(app, tmp_path / "clean.csv")
    assert text_of(app.page_titles["findings"][0]) == "We found no leak"
    assert app.finding_cards == {} and app.fixes_head.get() == "Nothing to fix"
    assert "Exact duplicates" in app.clean_names
    assert app.header.notes["findings"] == "0 leaks"
    assert str(app.quantify_button.cget("state")) == "normal"   # the score can still be put on record


def test_long_lines_run_on_instead_of_being_cut(app, tmp_path):
    detect(app, _write_case(tmp_path, proxy=True), group="pid")
    app.deiconify()
    app.geometry("1180x800")
    app.update()
    app.update()
    column = app.findings_scroll.body.winfo_width()
    lead = app.page_titles["findings"][1]
    assert 0 < pixels(lead, "wraplength") <= app.findings_tab.winfo_width()
    for card in app.finding_cards.values():
        assert card.panel.winfo_width() <= column
        assert card.panel.winfo_height() > 60                 # the panel grew to hold what is inside it
    assert not app.fixes_list.winfo_manager() or app.fixes_names.get()


def test_a_size_is_read_as_a_number_on_old_and_new_tk():
    """Tk 8.6 gives a label's wraplength back as an object that `int()` refuses; Tk 9 gives text."""
    class Size:
        def __str__(self):
            return "250"

    class Widget:
        def __init__(self, value):
            self.value = value

        def cget(self, option):
            return self.value

    assert pixels(Widget(Size()), "wraplength") == 250
    assert pixels(Widget("250"), "wraplength") == 250 and pixels(Widget(250), "height") == 250


def test_a_second_run_replaces_the_panels(app, tmp_path):
    detect(app, _write_case(tmp_path), group="pid")
    first = app.finding_cards["group_leakage"].panel
    app.show_step("inputs")
    app.group_col.set(ctl.NONE)
    app._detect()
    wait(app)
    assert "group_leakage" not in app.finding_cards and not first.winfo_exists()
    assert "hidden_groups" in app.finding_cards               # without the column, the repeats are found another way
