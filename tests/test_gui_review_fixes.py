"""The seven high-severity fixes from the review of the window (10 December 2026, *Window review fixes plan v1*).

U1  the mouse wheel no longer changes a drop-down or a number box;
U2  a typed or pasted data path is read without pressing Enter;
U3  changing an answer clears the findings and the answer built on the old one;
U10 columns flagged for the user's judgement are "to check", not leaks found;
U16 the answer's title leads with the score once the leaks are fixed;
U17 the warnings that change what the numbers mean sit right under them;
U24 the window fits the screen, and the answer keeps its number at the smallest size.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gui_support import import_tkinter

import_tkinter(module_level=True)

from test_gui_app import app, wait  # noqa: E402,F401  (the window fixture and its waiting helper)
from test_gui_controller import FOUND, _write_case, finding  # noqa: E402
from test_gui_findings import detect, text_of  # noqa: E402

from leakdeflator import Audit  # noqa: E402
from leakdeflator.core.detectors import ColumnDropDetector  # noqa: E402
from leakdeflator.core.evaluate import METRICS  # noqa: E402
from leakdeflator.gui import controller as ctl  # noqa: E402
from leakdeflator.gui import theme  # noqa: E402

PARKINSONS = Path(__file__).resolve().parents[1] / "examples" / "parkinsons"


def measure(app, n_boot="50"):
    app.n_boot.set(n_boot)
    app._quantify()
    wait(app)
    assert app.errors == []


# --------------------------------------------------------------------------------------------- U1. the wheel
WHEEL_WORDS = ("MouseWheel", "Button-4", "Button-5", "TouchpadScroll")


def turn_wheel(widget):
    for sequence in ("<Button-4>", "<Button-5>", "<Button-5>"):
        widget.event_generate(sequence)
    widget.event_generate("<MouseWheel>", delta=-120)
    widget.update()


def test_u1_the_wheel_does_not_change_a_drop_down_or_a_number_box(app, tmp_path):
    app.data_path.set(str(_write_case(tmp_path)))
    app._load_columns()
    wait(app)
    app.target.set("y")
    app.group_col.set("pid")
    for widget in (app.role_combos["target"], app.role_combos["group"], app.n_boot_box, app.seed_box,
                   app.n_repeats_box, app.model_combo):
        turn_wheel(widget)
    assert (app.target.get(), app.group_col.get()) == ("y", "pid")
    assert (app.n_boot.get(), app.seed.get(), app.n_repeats.get(), app.model.get()) == ("2000", "42", "5", "boosting")


def test_u1_no_wheel_binding_is_left_on_drop_downs_and_number_boxes(app):
    for name in ("TCombobox", "TSpinbox"):
        assert not [s for s in app.bind_class(name) if any(word in s for word in WHEEL_WORDS)]


# ------------------------------------------------------------------------------------- U2. a typed path
def test_u2_a_typed_path_is_read_when_the_box_loses_focus(app, tmp_path):
    app.data_path.set(str(_write_case(tmp_path)))
    app.data_entry.event_generate("<FocusOut>")
    wait(app)
    assert "y" in app.role_combos["target"].cget("values")
    assert app.marks[0].done and app.data_note.get().startswith("315 rows")


def test_u2_look_for_leaks_reads_a_path_that_was_not_read(app, tmp_path):
    app.data_path.set(str(_write_case(tmp_path)))
    app.detect_button.invoke()
    wait(app)
    app.update()
    assert "y" in app.role_combos["target"].cget("values")     # the file was read first
    assert app.form_error == ("target", "Choose the target column.")   # and the message is now true
    assert app.step == "inputs"


def test_u2_after_reading_the_file_the_checks_go_on(app, tmp_path):
    app.data_path.set(str(_write_case(tmp_path)))
    app.target.set("y")
    app.n_boot.set("0")
    app.n_repeats.set("0")
    app.detect_button.invoke()
    wait(app)
    app.update()
    wait(app)
    assert app.errors == [] and app.step == "findings"


def test_u2_a_path_with_no_file_gets_a_note_not_a_pop_up(app, tmp_path):
    app.data_path.set(str(tmp_path / "missing.csv"))
    app.data_entry.event_generate("<FocusOut>")
    app.update()
    assert app.errors == [] and app.data_note.get() == "No file at this path."
    assert not app.busy


def test_u2_a_file_that_was_read_is_not_read_again_on_focus_out(app, tmp_path):
    app.data_path.set(str(_write_case(tmp_path)))
    app._load_columns()
    wait(app)
    app.data_entry.event_generate("<FocusOut>")
    assert not app.busy


# ------------------------------------------------------------------------------ U3. old findings are cleared
@pytest.mark.parametrize("change", [
    lambda app: app.target.set("x2"),
    lambda app: app.group_col.set(ctl.NONE),
    lambda app: app.seed.set("7"),
    lambda app: app.time_col.set("x"),
    lambda app: app._toggle_review(),
])
def test_u3_changing_an_answer_clears_the_findings(app, tmp_path, change):
    detect(app, _write_case(tmp_path), group="pid")
    app.show_step("inputs")
    change(app)
    app.update()
    assert app.audit is None and app.result is None and app.reachable == {"inputs"}
    assert app.header.states["findings"] == app.header.states["results"] == "locked"
    assert app.finding_cards == {}
    assert app.status.get() == ctl.CHANGED_STATUS


def test_u3_the_findings_page_cannot_be_reopened_with_old_content(app, tmp_path):
    detect(app, _write_case(tmp_path), group="pid")
    app.show_step("inputs")
    app.target.set("x2")
    app.show_step("findings")
    assert app.step == "inputs"


def test_u3_a_measuring_option_clears_only_the_answer(app, tmp_path):
    detect(app, _write_case(tmp_path), group="pid")
    measure(app)
    audit = app.audit
    app.n_boot.set("60")
    app.update()
    assert app.audit is audit and app.result is None
    assert app.reachable == {"inputs", "findings"} and app.header.states["results"] == "locked"
    assert app.status.get() == ctl.OPTIONS_CHANGED_STATUS


def test_u3_ticking_a_flagged_column_clears_nothing(app, tmp_path):
    detect(app, _write_case(tmp_path, proxy=True), group="pid")
    app.finding_cards["target_proxy"].boxes[0].toggle()
    app.update()
    assert app.audit is not None and "findings" in app.reachable


def test_u3_the_same_answers_again_keep_the_findings(app, tmp_path):
    detect(app, _write_case(tmp_path), group="pid")
    app.target.set("y")                                       # set to what it already is
    app.update()
    assert app.audit is not None and "findings" in app.reachable


def test_u3_a_change_while_the_checks_run_clears_what_comes_back(app, tmp_path):
    app.data_path.set(str(_write_case(tmp_path)))
    app._load_columns()
    wait(app)
    app.target.set("y")
    app.group_col.set("pid")
    app.n_boot.set("0")
    app.n_repeats.set("0")
    app._detect()
    app.target.set("x2")                                      # while the checks run
    wait(app)
    app.update()
    assert app.audit is None and app.reachable == {"inputs"} and app.step == "inputs"
    assert app.status.get() == ctl.CHANGED_STATUS


def test_u3_a_change_while_measuring_drops_the_answer_that_comes_back(app, tmp_path):
    detect(app, _write_case(tmp_path), group="pid")
    app.n_boot.set("50")
    app._quantify()
    app.n_boot.set("60")                                      # while measuring
    wait(app)
    app.update()
    assert app.result is None and "results" not in app.reachable and app.step == "findings"


# ---------------------------------------------------------------------------- U10. checks are not leaks
def test_u10_the_leaks_that_ask_for_a_decision_are_the_column_checks(tmp_path):
    audit = ctl.build_audit(ctl.AuditRequest(data_path=str(_write_case(tmp_path)), target="y",
                                             split_column="split", n_boot=0, n_repeats=0))
    audit.detect()
    asking = {name for name, detector in audit.detectors.items() if isinstance(detector, ColumnDropDetector)}
    assert set(ctl.CHECK_LEAKS) == asking == {"target_proxy", "id_leakage", "missingness_proxy"}


def test_u10_a_flagged_column_is_a_check_not_a_leak_found():
    tags = {card.leak: card.tag for card in ctl.finding_cards(FOUND)}
    assert tags == {"group_leakage": "Found", "target_proxy": "Check", "batch_confounding": "Reported"}
    assert ctl.leak_count(FOUND) == 1 and ctl.check_count(FOUND) == 1


@pytest.mark.parametrize("findings, title, lead", [
    (FOUND, "We found 1 leak and 1 column to check", "decide about the flagged columns"),
    ([finding("group_leakage", True, 9), finding("exact_duplicates", True, 3)], "We found 2 leaks", "Look at them"),
    ([finding("target_proxy", True, 5)], "We found no leak, and 5 columns to check", "look clean"),
    ([finding("target_proxy", True, 2), finding("id_leakage", True, 1)], "We found no leak, and 3 columns to check",
     "look clean"),
    ([finding("exact_duplicates")], "We found no leak", "found nothing"),
])
def test_u10_the_title_counts_leaks_and_checks_apart(findings, title, lead):
    head, line = ctl.findings_title(findings)
    assert head == title and lead in line


def test_u10_with_a_script_the_title_still_says_what_to_check():
    head, _ = ctl.findings_title([finding("target_proxy", True, 1)], in_script=2)
    assert head == "We found no leak in the data, and 1 column to check"


def test_u10_the_window_tags_checks_apart_and_counts_them_in_the_side_bar(app, tmp_path):
    detect(app, _write_case(tmp_path, proxy=True), group="pid")
    assert text_of(app.page_titles["findings"][0]) == "We found 2 leaks and 1 column to check"
    assert app.finding_cards["target_proxy"].info.tag == "Check"
    assert app.finding_cards["group_leakage"].info.tag == "Found"
    assert app.header.notes["findings"] == "2 leaks, 1 to check"


def test_u10_strong_honest_features_are_not_called_a_leak(app, tmp_path):
    from sklearn.datasets import load_breast_cancer

    data = load_breast_cancer(as_frame=True).frame
    rng = np.random.default_rng(0)
    data["split"] = np.where(rng.random(len(data)) < 0.75, "train", "test")
    data.to_csv(tmp_path / "cancer.csv", index=False)
    detect(app, tmp_path / "cancer.csv", target="target")
    head = text_of(app.page_titles["findings"][0])
    assert head.startswith("We found no leak") and "to check" in head


def test_u10_the_check_tag_has_its_own_colour():
    assert (theme.CHECK_FILL, theme.CHECK_TEXT) != (theme.FOUND_FILL, theme.FOUND_TEXT)


# ------------------------------------------------------------------------------ U16. the answer's title
def result(metric="roc_auc", leaky=0.95, corrected=0.83, chance=0.5, shapley=None, estimand="own_work",
           mode="retrain", review=None):
    inflation = METRICS[metric].gain(leaky, corrected)
    return SimpleNamespace(metric=metric, leaky=leaky, corrected=corrected, inflation=inflation, chance=chance,
                           shapley={"group_leakage": inflation} if shapley is None else shapley,
                           estimand=estimand, mode=mode, review=review)


def test_u16_the_title_leads_with_the_score_once_the_leaks_are_fixed():
    assert ctl.answer_title(result()) == ("With the leaks fixed, the score drops to ", "0.830")
    assert ctl.answer_lead(result()) == ("The model looked like ROC AUC 0.950. The leaks made the score look 0.120 "
                                         "better than it is.")


def test_u16_a_fixed_model_no_better_than_chance_is_said_in_words():
    parkinsons = result("r2", leaky=0.996, corrected=-0.786, chance=0.0)
    assert ctl.answer_title(parkinsons) == ("With the leaks fixed, the model is no better than guessing: ", "-0.786")
    barely = result(leaky=0.9, corrected=0.51, chance=0.5)
    assert ctl.answer_title(barely)[0].startswith("With the leaks fixed, the model is no better than guessing")


def test_u16_an_error_metric_rises_instead_of_dropping():
    mae = result("mae", leaky=1.0, corrected=2.0, chance=3.0)
    assert ctl.answer_title(mae) == ("With the leaks fixed, the error rises to ", "2.000")
    assert "made the score look 1.000 better" in ctl.answer_lead(mae)


def test_u16_the_other_titles_are_unchanged():
    assert ctl.answer_title(result(corrected=0.97)) == ("The leaks did not inflate the score", "")
    assert ctl.answer_title(result(shapley={})) == ("Nothing in the data needed fixing", "")
    nan = result()
    nan.inflation = float("nan")
    assert ctl.answer_title(nan) == ("The inflation could not be measured", "")
    assert ctl.answer_lead(result(corrected=0.97)).endswith("With the leaks fixed it scores 0.970.")


def test_u16_predictions_say_which_rows_were_scored():
    lead = ctl.answer_lead(result(estimand="reviewer_filter", mode="predictions", review=object()))
    assert lead.startswith("Their predictions looked like ROC AUC 0.950.")
    assert "test rows that survive the fixes" in lead


# --------------------------------------------------------------------------- U17. warnings under the numbers
@pytest.fixture(scope="module")
def parkinsons_result():
    audit = Audit.from_files(PARKINSONS / "parkinsons_updrs.data", split=PARKINSONS / "random_split.csv",
                             target="motor_UPDRS", group_col="subject#", seed=42)
    audit.detect()
    audit.confirm_proxies(["total_UPDRS"])
    return audit.quantify(n_boot=50, n_repeats=0)


def test_u17_the_warnings_that_change_the_numbers_are_picked_from_the_core(parkinsons_result):
    key, rest = ctl.key_warnings(parkinsons_result.warnings)
    assert any("groups of 'subject#'" in w for w in key)
    assert any("worse than a model with no skill" in w for w in key)
    assert rest == []


def test_u17_each_kind_of_key_warning_is_recognised():
    from leakdeflator.core.audit import emptied_warning

    key, rest = ctl.key_warnings([
        emptied_warning(12, "retrain"),
        "Only 7 test rows are in the smaller class ('1') after the fixes; with fewer than 10, ...",
        "Only 25 test rows are left after the fixes and there is no group column; ...",
        "Over 1% of bootstrap samples could not be scored; the test set may be too small.",
        "Some combinations of fixes left too few test rows to score; their values are missing.",
        "After the fixes, the model is barely better than a model with no skill.",
        "12 rows with a missing target were dropped.",
    ])
    assert len(key) == 6 and rest == ["12 rows with a missing target were dropped."]


def test_u17_the_window_shows_them_under_the_three_numbers(app):
    app.data_path.set(str(PARKINSONS / "parkinsons_updrs.data"))
    app._load_columns()
    wait(app)
    app.split_mode.set("file")
    app._split_mode_changed()
    app.split_file.set(str(PARKINSONS / "random_split.csv"))
    app.target.set("motor_UPDRS")
    app.group_col.set("subject#")
    app.n_repeats.set("0")
    app._detect()
    wait(app)
    app.proxy_vars["total_UPDRS"].set(True)
    measure(app)
    assert app.key_panel is not None and app.key_panel.winfo_manager()
    shown = [text_of(w) for w in app.key_panel.body.winfo_children()]
    assert any("worse than a model with no skill" in s for s in shown)
    assert app.notes_panel is None                            # nothing is left for the bottom of the page
    # the number in the title is the score once the leaks are fixed
    assert text_of(app.answer_number) == ctl.fmt(app.result.corrected)


def test_u17_no_box_when_there_is_nothing_to_warn_about(app, tmp_path):
    detect(app, _write_case(tmp_path), group="pid")
    measure(app)
    if not ctl.key_warnings(app.result.warnings)[0]:
        assert app.key_panel is None


# --------------------------------------------------------------------------------------- U24. the window size
@pytest.mark.parametrize("screen, size", [
    ((1920, 1080), (1180, 800, 980, 680)),
    ((1366, 768), (1180, 668, 980, 668)),
    ((1280, 720), (1180, 620, 980, 620)),
    ((1024, 600), (984, 500, 980, 500)),
])
def test_u24_the_window_fits_the_screen(screen, size):
    assert ctl.initial_size(*screen) == size


def test_u24_the_window_opens_no_larger_than_the_screen(app):
    width, height, _, _ = ctl.initial_size(app.winfo_screenwidth(), app.winfo_screenheight(), theme.SCALE)
    app.deiconify()
    app.update()
    assert app.winfo_width() <= width and app.winfo_height() <= height


def test_u24_the_answer_keeps_its_number_at_the_smallest_size(app, tmp_path):
    detect(app, _write_case(tmp_path), group="pid")
    measure(app)
    app.deiconify()
    app.geometry("980x680")
    for _ in range(3):
        app.update()
    number, body = app.answer_number, app.results_tab
    assert number.winfo_ismapped() and text_of(number)
    assert number.winfo_rootx() + number.winfo_reqwidth() <= body.winfo_rootx() + body.winfo_width()
    head = app.page_titles["results"][0]
    assert head.winfo_rootx() + head.winfo_width() <= body.winfo_rootx() + body.winfo_width()
