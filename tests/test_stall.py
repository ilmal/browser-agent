"""The stall latch classifies steps by the action the model actually chose.

Regression for the example.com stalls (2026-12-07..18, three live runs): the
planner's ``wait h1`` step timed out on the redesigned example.com — the page
no longer has an h1 — so the run fell to the agent fallback, which then
investigated correctly (extract, find_elements, find_text all answered; the
page simply has no heading) and was killed at step 5 with "3 consecutive
steps left the page unchanged". browser-use 0.13's ActionResult carries no
action name, so the old extraction produced a list of ``None``s and every
step — a pure read included — counted as mutating. ``_READ_ACTIONS`` also
named actions that do not exist in 0.13 (``extract_content``, ``switch_tab``).

These tests duck-type the verified 0.13 shapes rather than importing
browser_use (an optional extra): an ActionModel dumps with exactly one
populated key — its name — which is how browser-use's own
``ActionModel.set_index`` reads it.
"""

from __future__ import annotations

from browser_agent.stall import (
    StallLatch,
    chosen_action_names,
    step_mutating,
)


class ChosenAction:
    """Mirrors browser_use ActionModel: one populated field = one action."""

    def __init__(self, name: str, params: dict | None = None) -> None:
        self._dump = {name: params if params is not None else {}}

    def model_dump(self, exclude_unset=False, exclude_none=False, mode="python"):
        return dict(self._dump)


class Output:
    """Mirrors AgentOutput.action (a list of chosen ActionModels)."""

    def __init__(self, *actions: ChosenAction) -> None:
        self.action = list(actions)


class ActionResultStub:
    """Mirrors browser_use 0.13 ActionResult: outcomes only, no name."""

    def __init__(self, error: str | None = None,
                 extracted_content: str | None = None,
                 is_done: bool = False) -> None:
        self.error = error
        self.extracted_content = extracted_content
        self.is_done = is_done


def step_mutates(output: Output) -> bool:
    """Mirror of the on_step_end caller in tasks' agent runner."""
    names = chosen_action_names(output)
    return not names or any(step_mutating(n) for n in names)


def test_action_result_has_no_name_in_browser_use_013():
    """The stub must stay honest: a 0.13 result exposes no name/action."""
    r = ActionResultStub(error="No elements found matching 'h1'")
    assert getattr(r, "name", None) is None
    assert getattr(r, "action", None) is None


def test_chosen_action_names_reads_the_model_output():
    output = Output(ChosenAction("extract", {"goal": "heading"}))
    assert chosen_action_names(output) == ["extract"]


def test_chosen_action_names_multi_action_step():
    output = Output(ChosenAction("click", {"index": 5}), ChosenAction("wait", {"seconds": 2}))
    assert chosen_action_names(output) == ["click", "wait"]


def test_chosen_action_names_unreadable_output_is_empty():
    assert chosen_action_names(None) == []
    assert chosen_action_names(Output()) == []


def test_reads_do_not_count_as_mutating():
    assert not step_mutating("extract")
    assert not step_mutating("find_elements")
    assert not step_mutating("find_text")
    assert not step_mutating("search")
    assert not step_mutating("wait")
    assert not step_mutating("done")


def test_unknown_action_name_fails_safe():
    """A name the sets do not know counts as mutating."""
    assert step_mutating("hover_element")
    assert step_mutating(None)


def test_read_only_investigation_is_not_a_stall():
    """The recorded example.com sequence: four reads, page never changes.

    This is run 26be3b6db646 replayed — the old code killed this run at the
    next step start ("3 consecutive steps left the page unchanged").
    """
    latch = StallLatch()
    fingerprint = "unchanged"
    for output in (
        Output(ChosenAction("extract")),        # → No elements found matching 'h1'
        Output(ChosenAction("find_elements")),  # → Found title 'Example Domain'
        Output(ChosenAction("find_text")),      # → No matches for 'Example Domain'
        Output(ChosenAction("extract")),        # → no h1
    ):
        assert not latch.observe(fingerprint, step_mutates(output))
        assert not latch.should_stop()


def test_click_loop_still_stalls():
    """The loop the latch was written for: repeated clicks, page never changes.

    The first observation only establishes the baseline fingerprint, so the
    fourth consecutive no-change step is the one that trips the limit — which
    is why the live runs raised at step 5 after steps 1-4 went nowhere.
    """
    latch = StallLatch()
    click = Output(ChosenAction("click"))
    assert not latch.observe("unchanged", step_mutates(click))
    assert not latch.observe("unchanged", step_mutates(click))
    assert not latch.observe("unchanged", step_mutates(click))
    assert latch.observe("unchanged", step_mutates(click))
    assert latch.should_stop()


def test_a_page_change_resets_the_counter():
    latch = StallLatch()
    click = Output(ChosenAction("click"))
    latch.observe("a", step_mutates(click))
    latch.observe("a", step_mutates(click))
    assert not latch.observe("b", step_mutates(click))
    assert latch.no_change == 0


def test_a_wait_holds_but_does_not_reset():
    """A wait is not progress, and it is not progress's absence either."""
    latch = StallLatch()
    click = Output(ChosenAction("click"))
    wait = Output(ChosenAction("wait"))
    latch.observe("a", step_mutates(click))
    latch.observe("a", step_mutates(click))
    latch.observe("a", step_mutates(wait))  # held, not reset, not incremented
    assert latch.no_change == 1
    assert not latch.observe("a", step_mutates(click))
    assert latch.observe("a", step_mutates(click))
    assert latch.should_stop()


def test_empty_names_fail_safe_to_mutating():
    """No derivable names means no evidence of a wait — the latch fires."""
    assert step_mutates(Output())
    assert step_mutates(None)


def test_done_is_not_mutating_but_a_click_alongside_it_is():
    output = Output(ChosenAction("done"), ChosenAction("click"))
    assert step_mutates(output)
