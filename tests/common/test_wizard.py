"""Tests for common/wizard.py and the scripted prompter in common/testing.py."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from chronominer.common.options import (
    Kind,
    Option,
    OptionError,
    OptionTable,
    Source,
)
from chronominer.common.testing import KEEP, ScriptedPrompter, ScriptError
from chronominer.common.wizard import (
    BACK,
    DONE,
    Choice,
    Decision,
    Line,
    Nav,
    Part,
    Review,
    ReviewAction,
    State,
    Step,
    StepContext,
    Wizard,
    access_line,
    command_display,
    command_line,
    copy_to_clipboard,
    option_validator,
    quote_word,
    render_review,
)


def _table() -> OptionTable:
    return OptionTable(
        [
            Option("input", "--input", "input path", type=Path),
            Option("output", "--output", "output folder", type=Path, exclusive="where"),
            Option(
                "beside",
                "--beside-input",
                "write beside the input",
                kind=Kind.FLAG,
                default=False,
                exclusive="where",
            ),
            Option(
                "summarize", "--summarize", "summarize", kind=Kind.SWITCH, default=True
            ),
            Option(
                "formats",
                "--formats",
                "output formats",
                kind=Kind.LIST,
                choices=("md", "docx", "sqlite"),
                default=("md", "sqlite"),
            ),
            Option("model", "--model", "model", default="m1"),
            Option(
                "summary_model", "--summary-model", "summary model", fallback="model"
            ),
            Option("workers", "--workers", "workers", type=int, default=4),
        ]
    )


def _ask_input(ctx: StepContext) -> Nav:
    return ctx.text_option(
        "input",
        "Input (file or folder):",
        validate=lambda text: None if text.strip() else "enter a path",
    )


def _ask_output(ctx: StepContext) -> Nav:
    state = ctx.state

    def where() -> Nav:
        current = "folder" if state.value("output") is not None else "beside"
        marker = state.marker("output") if current == "folder" else None
        answer = ctx.prompter.select(
            "Output:",
            [Choice("beside", "Beside the input"), Choice("folder", "A folder")],
            default=current,
            marker=marker,
        )
        if answer is BACK:
            return BACK
        if answer == "beside":
            state.set("beside", True)
        else:
            state.clear("beside")
        return DONE

    def folder() -> Nav | None:
        if state.value("beside"):
            return None
        return ctx.text_option("output", "Output folder:")

    return ctx.sequence([where, folder])


def _summarizing(state: State) -> bool:
    return bool(state.value("summarize"))


STEPS = [
    Step("input", "Input", ask=_ask_input, sets=("input",)),
    Step("output", "Output", ask=_ask_output, sets=("output", "beside")),
    Step(
        "summary",
        "Summary",
        ask=lambda ctx: ctx.select_option(
            "summarize", "Summarize?", [Choice(True, "Yes"), Choice(False, "No")]
        ),
        sets=("summarize",),
    ),
    Step(
        "summary_model",
        "Summary model",
        ask=lambda ctx: ctx.text_option("summary_model", "Summary model:", empty=None),
        sets=("summary_model",),
        applies=_summarizing,
    ),
    Step(
        "formats",
        "Formats",
        ask=lambda ctx: ctx.checkbox_option(
            "formats",
            "Formats:",
            [
                Choice("md", "Markdown"),
                Choice("docx", "Word"),
                Choice("sqlite", "SQLite"),
            ],
        ),
        sets=("formats",),
    ),
]


def _review(state: State) -> Review:
    output = "beside input" if state.value("beside") else str(state.value("output"))
    return Review(
        lines=[
            Line("input", [str(state.value("input"))]),
            Line("output", [state.part("output", output)]),
            Line(
                "model",
                [
                    state.part("model", str(state.value("model"))),
                    state.part("workers", f"workers {state.value('workers')}"),
                ],
            ),
        ]
    )


def _command(state: State) -> list[str]:
    return ["tool", "run", *state.table.to_argv(state.answers)]


def _wizard(
    answers: Sequence[Any],
    *,
    defaults: dict[str, Any] | None = None,
    review: Callable[[State], Review] = _review,
    command: Callable[[State], Sequence[str]] | None = _command,
    extensions: Sequence[Step] = (),
) -> tuple[Wizard, ScriptedPrompter]:
    prompter = ScriptedPrompter(answers)
    wizard = Wizard(
        State(_table(), defaults),
        prompter,
        [*STEPS, *extensions],
        title="Tool",
        task="new run",
        review=review,
        command=command,
    )
    return wizard, prompter


def _headers(prompter: ScriptedPrompter) -> list[str]:
    return [line for line in prompter.lines if line.startswith("Tool | ")]


class TestNavigation:
    def test_a_full_session_runs(self) -> None:
        wizard, prompter = _wizard(
            ["a.pdf", "folder", "out", True, "s1", ["md", "docx"], "run"]
        )
        with prompter:
            outcome = wizard.run()

        assert outcome.action is Decision.RUN
        assert outcome.answers == {
            "input": Path("a.pdf"),
            "output": Path("out"),
            "summary_model": "s1",
            "formats": ("md", "docx"),
        }
        assert outcome.command == (
            "tool",
            "run",
            "--input",
            "a.pdf",
            "--output",
            "out",
            "--formats",
            "md,docx",
            "--summary-model",
            "s1",
        )

    def test_back_inside_a_step_returns_to_its_previous_question(self) -> None:
        wizard, prompter = _wizard(
            ["a.pdf", "folder", BACK, "beside", KEEP, KEEP, KEEP, "quit"]
        )
        with prompter:
            outcome = wizard.run()

        assert outcome.answers["beside"] is True

    def test_back_on_the_first_step_offers_to_quit(self) -> None:
        wizard, prompter = _wizard([BACK, "quit"])
        with prompter:
            outcome = wizard.run()

        assert outcome.action is Decision.QUIT
        assert "? Quit without running?" in prompter.lines

    def test_back_from_the_review_returns_to_the_last_step(self) -> None:
        wizard, prompter = _wizard(
            ["a.pdf", "beside", False, KEEP, BACK, ["docx"], "run"]
        )
        with prompter:
            outcome = wizard.run()

        assert outcome.answers["formats"] == ("docx",)
        assert _headers(prompter)[-1] == "Tool | new run   step 4"

    def test_skipped_step_answers_are_cleared(self) -> None:
        wizard, prompter = _wizard(
            ["a.pdf", "beside", True, "s1", BACK, BACK, False, KEEP, "run"]
        )
        with prompter:
            outcome = wizard.run()

        assert "summary_model" not in outcome.answers
        assert outcome.answers["summarize"] is False

    def test_step_validation(self) -> None:
        bad = Step("x", "X", ask=lambda ctx: DONE, sets=("missing",))
        with pytest.raises(OptionError):
            Wizard(
                State(_table()),
                ScriptedPrompter([]),
                [bad],
                title="T",
                task="t",
                review=_review,
            )
        with pytest.raises(ValueError, match="duplicate"):
            Wizard(
                State(_table()),
                ScriptedPrompter([]),
                [STEPS[0], STEPS[0]],
                title="T",
                task="t",
                review=_review,
            )

    def test_sequence_skips_none_on_back(self) -> None:
        calls: list[str] = []
        script = iter([DONE, BACK, DONE, DONE])

        def first() -> Nav:
            calls.append("first")
            return next(script)

        def skipped() -> None:
            calls.append("skipped")

        def last() -> Nav:
            calls.append("last")
            return next(script)

        assert StepContext.sequence([first, skipped, last]) is DONE
        assert calls == ["first", "skipped", "last", "first", "skipped", "last"]
        assert StepContext.sequence([lambda: BACK]) is BACK


class TestState:
    def test_exclusive_members_clear_each_other(self) -> None:
        state = State(_table(), {"output": Path("o")})
        assert state.from_settings("output")

        state.set("beside", True)
        assert state.answers == {"beside": True}
        assert state.value("output") is None
        assert state.source("output") is Source.FLAG

        state.set("output", Path("o"))
        assert state.answers == {}
        assert state.value("output") == Path("o")
        assert state.from_settings("output")

    def test_unset_member_does_not_clear_the_others(self) -> None:
        state = State(_table(), answers={"output": Path("x")})
        state.set("beside", False)

        assert state.answers == {"output": Path("x")}

    def test_lists_are_stored_as_tuples(self) -> None:
        state = State(_table())
        state.set("formats", ["md", "sqlite"])
        assert state.answers == {}
        state.set("formats", ["docx"])
        assert state.answers == {"formats": ("docx",)}

    def test_unknown_names_are_rejected(self) -> None:
        with pytest.raises(OptionError):
            State(_table()).set("nope", 1)
        with pytest.raises(OptionError):
            State(_table(), answers={"nope": 1})

    def test_option_validator(self) -> None:
        validate = option_validator(_table()["workers"])
        assert validate("3") is None
        assert "--workers" in str(validate("x"))
        assert option_validator(_table()["workers"], empty_ok=True)(" ") is None


class TestMarkers:
    def test_settings_defaults_are_preselected_and_marked(self) -> None:
        wizard, prompter = _wizard(
            ["a.pdf", KEEP, KEEP, KEEP, KEEP, "quit"],
            defaults={"output": Path("o"), "summarize": False, "model": "big"},
        )
        with prompter:
            outcome = wizard.run()

        assert outcome.answers == {"input": Path("a.pdf")}
        assert " > A folder (s)" in prompter.lines
        assert " > No (s)" in prompter.lines
        assert any(
            line.startswith("? Output folder: [o (s)]") for line in prompter.lines
        )
        assert "  model    big (s) | workers 4" in prompter.lines


class TestReview:
    def test_render_review_layout(self) -> None:
        review = Review(
            lines=[
                Line("input", ["C:\\scans\\a.pdf  (1 PDF, 212 pages)"]),
                Line("model", [Part("openai / big", True), "reasoning high"]),
            ],
            notes=["Plan:", "  a.pdf  new"],
            withheld="no API key",
        )
        text = render_review(review, command=["  tool run --input a.pdf"], width=60)

        assert text.split("\n") == [
            "Review" + " " * 26 + "(s) = from settings defaults",
            "  input   C:\\scans\\a.pdf  (1 PDF, 212 pages)",
            "  model   openai / big (s) | reasoning high",
            "",
            "Plan:",
            "  a.pdf  new",
            "",
            "Run unavailable: no API key",
            "",
            "Equivalent command:",
            "  tool run --input a.pdf",
        ]

    def test_access_line_names_each_description_once(self) -> None:
        def unresolved() -> str:
            raise ValueError("no key variable")

        assert access_line([]) is None
        assert access_line([("a", unresolved)]) is None
        partly = access_line([("a", lambda: "API key X"), ("b", unresolved)])
        assert partly == Line("access", ["a: API key X"])
        same = access_line([("a", lambda: "API key X"), ("b", lambda: "API key X")])
        assert same == Line("access", ["API key X"])
        mixed = access_line(
            [
                ("a", lambda: "API key X"),
                ("b", lambda: "API key Y"),
                ("c", lambda: "API key X"),
                ("d", unresolved),
            ]
        )
        assert mixed == Line("access", ["a, c: API key X", "b: API key Y"])

    def test_copy_returns_the_command(self) -> None:
        wizard, prompter = _wizard(["a.pdf", "beside", False, KEEP, "copy"])
        with prompter:
            outcome = wizard.run()

        assert outcome.action is Decision.COPY
        assert outcome.command == (
            "tool",
            "run",
            "--input",
            "a.pdf",
            "--beside-input",
            "--no-summarize",
        )
        assert "Equivalent command:" in prompter.lines

    def test_command_error_is_shown_and_withholds_copy(self) -> None:
        def broken(state: State) -> list[str]:
            raise ValueError("cannot spell the image settings")

        wizard, prompter = _wizard(
            ["a.pdf", "beside", False, KEEP, "copy"], command=broken
        )
        with pytest.raises(ScriptError, match="'copy' is not one of"):
            wizard.run()
        assert (
            "Equivalent command unavailable: cannot spell the image settings"
            in prompter.lines
        )

    def test_a_tool_action_changes_answers_and_returns_to_the_review(self) -> None:
        def with_action(state: State) -> Review:
            actions = []
            if "workers" not in state.answers:
                actions.append(
                    ReviewAction("more", "Use 9 workers", lambda s: s.set("workers", 9))
                )
            return Review(lines=[], actions=actions)

        wizard, prompter = _wizard(
            ["a.pdf", "beside", False, KEEP, "more", "run"], review=with_action
        )
        with prompter:
            outcome = wizard.run()

        assert outcome.answers["workers"] == 9
        assert prompter.lines.count("? Start:") == 2
        assert "   Use 9 workers" in prompter.lines

    def test_reserved_action_keys_are_rejected(self) -> None:
        def clash(state: State) -> Review:
            return Review(lines=[], actions=[ReviewAction("run", "x", lambda s: None)])

        wizard, _ = _wizard(["a.pdf", "beside", False, KEEP], review=clash)
        with pytest.raises(ValueError, match="reserved"):
            wizard.run()

    def test_edit_a_step_and_ask_newly_applicable_steps(self) -> None:
        wizard, prompter = _wizard(
            [
                "a.pdf",
                "beside",
                False,
                KEEP,
                "edit",
                "summary",
                True,
                "s2",
                "run",
            ]
        )
        with prompter:
            outcome = wizard.run()

        assert outcome.answers["summary_model"] == "s2"
        assert "summarize" not in outcome.answers
        assert _headers(prompter)[-2:] == [
            "Tool | new run   step 3",
            "Tool | new run   step 4",
        ]

    def test_back_to_a_step_turned_off_and_on_restores_its_answers(self) -> None:
        wizard, prompter = _wizard(
            ["a.pdf", "beside", True, "s1", BACK, BACK, False, BACK, True]
            + [KEEP, KEEP, "run"]
        )
        with prompter:
            outcome = wizard.run()

        assert outcome.answers["summary_model"] == "s1"
        assert "? Summary model: [s1] s1" in prompter.lines


class TestScriptedPrompter:
    def test_transcript_layout(self) -> None:
        wizard, prompter = _wizard(
            ["a.pdf", "beside", BACK, "beside", KEEP, KEEP, KEEP, "run"],
            defaults={"model": "big"},
        )
        with prompter:
            wizard.run()

        assert prompter.transcript == "\n".join(
            [
                "",
                "Tool | new run   step 1",
                "? Input (file or folder): a.pdf",
                "",
                "Tool | new run   step 2",
                "? Output:",
                " > Beside the input",
                "   A folder",
                "   Back",
                "  answer: Beside the input",
                "",
                "Tool | new run   step 3",
                "? Summarize?",
                " > Yes",
                "   No",
                "   Back",
                "  answer: Back",
                "",
                "Tool | new run   step 2",
                "? Output:",
                " > Beside the input",
                "   A folder",
                "   Back",
                "  answer: Beside the input",
                "",
                "Tool | new run   step 3",
                "? Summarize?",
                " > Yes",
                "   No",
                "   Back",
                "  answer: Yes",
                "",
                "Tool | new run   step 4",
                "? Summary model: [big (s)] big",
                "",
                "Tool | new run   step 5",
                "? Formats:",
                "   [x] Markdown",
                "   [ ] Word",
                "   [x] SQLite",
                "   [ ] Back",
                "  answer: Markdown, SQLite",
                "",
                "Review" + " " * 46 + "(s) = from settings defaults",
                "  input    a.pdf",
                "  output   beside input",
                "  model    big (s) | workers 4",
                "",
                "Equivalent command:",
                "  tool run --input a.pdf --beside-input",
                "? Start:",
                " > Run",
                "   Edit a step",
                "   Copy command and quit",
                "   Quit",
                "   Back",
                "  answer: Run",
                "",
            ]
        )

    def test_an_answer_not_offered_names_the_question(self) -> None:
        prompter = ScriptedPrompter(["z"])
        with pytest.raises(ScriptError, match="'Pick'.*'z'"):
            prompter.select("Pick", [Choice("a", "A")])

    def test_running_out_of_answers_fails(self) -> None:
        with pytest.raises(ScriptError, match="no answer left for 'Name'"):
            ScriptedPrompter([]).text("Name")

    def test_unused_answers_fail(self) -> None:
        with pytest.raises(ScriptError, match="unused"), ScriptedPrompter(["x"]):
            pass

    def test_validator_rejection_fails(self) -> None:
        prompter = ScriptedPrompter(["bad"])
        with pytest.raises(ScriptError, match="rejected: no"):
            prompter.path("Input", validate=lambda text: "no")

    def test_text_back_and_keep(self) -> None:
        prompter = ScriptedPrompter(["<", KEEP, BACK])
        assert prompter.text("A", validate=lambda text: "never") is BACK
        assert prompter.text("B", default="d") == "d"
        assert prompter.text("C") is BACK

    def test_checkbox_checks_values(self) -> None:
        prompter = ScriptedPrompter([["z"], "a", BACK, KEEP])
        choices = [Choice("a", "A"), Choice("b", "B")]
        with pytest.raises(ScriptError, match="'z' is not one of"):
            prompter.checkbox("Pick", choices)
        with pytest.raises(ScriptError, match="expected a list"):
            prompter.checkbox("Pick", choices)
        assert prompter.checkbox("Pick", choices) is BACK
        assert prompter.checkbox("Pick", choices, checked=["b"]) == ["b"]


class TestCommand:
    @pytest.mark.parametrize(
        ("word", "windows", "quoted"),
        [
            ("plain", True, "plain"),
            ("with space", True, "'with space'"),
            ('say "hi"', True, "'say \"hi\"'"),
            ("C:\\dir with space\\", True, "'C:\\dir with space\\'"),
            ("C:\\plain\\path", True, "C:\\plain\\path"),
            ("", True, "''"),
            ("it's", True, "'it''s'"),
            ("it\u2019s", True, "'it\u2019\u2019s'"),
            ("a;b", True, "'a;b'"),
            ("$HOME", True, "'$HOME'"),
            ("back`tick", True, "'back`tick'"),
            ("-x.y", True, "'-x.y'"),
            ("--formats", True, "--formats"),
            ("md,sqlite", True, "md,sqlite"),
            ("plain", False, "plain"),
            ("with space", False, "'with space'"),
            ("it's", False, "'it'\"'\"'s'"),
            ("a\\b", False, "'a\\b'"),
        ],
    )
    def test_quote_word(self, word: str, windows: bool, quoted: str) -> None:
        assert quote_word(word, windows=windows) == quoted

    def test_command_line(self) -> None:
        words = ["tool", "run", "--input", "C:\\a b\\x.pdf"]
        assert command_line(words, windows=True) == "tool run --input 'C:\\a b\\x.pdf'"
        assert command_line(words, windows=False) == (
            "tool run --input 'C:\\a b\\x.pdf'"
        )

    def test_display_keeps_flags_with_their_values(self) -> None:
        words = [
            "tool",
            "run",
            "--input",
            "C:\\scans\\cookbook 1791",
            "--model",
            "gpt-5.6-terra",
            "--beside-input",
            "--reasoning-effort",
            "high",
            "--formats",
            "md,sqlite",
        ]
        lines = command_display(words, width=50, windows=True)

        assert lines == [
            "  tool run --input 'C:\\scans\\cookbook 1791'",
            "    --model gpt-5.6-terra --beside-input",
            "    --reasoning-effort high --formats md,sqlite",
        ]

    @pytest.mark.skipif(shutil.which("pwsh") is None, reason="needs PowerShell 7")
    def test_powershell_passes_the_quoted_words_unchanged(self, tmp_path: Path) -> None:
        words = ["C:\\a b\\x.pdf", "a;b", "$HOME", "back`tick", 'say "hi"']
        words += ["it's", "it\u2019s", "", "--model=-x", "-x.y", "@list", "<tmp>"]
        probe = tmp_path / "argv.py"
        probe.write_text(
            "import json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8"
        )
        script = tmp_path / "paste.ps1"
        line = command_line([sys.executable, str(probe), *words], windows=True)
        script.write_text("& " + line + "\n", encoding="utf-8")
        result = subprocess.run(
            ["pwsh", "-NoProfile", "-NonInteractive", "-File", str(script)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout.strip().splitlines()[-1]) == words


class TestClipboard:
    def test_copy_runs_the_program_with_encoded_text(self) -> None:
        calls: list[tuple[list[str], bytes]] = []

        def runner(argv: Sequence[str], data: bytes) -> None:
            calls.append((list(argv), data))

        assert copy_to_clipboard("tool run", runner=runner, platform="darwin")
        assert copy_to_clipboard("é", runner=runner, platform="win32")
        assert calls == [(["pbcopy"], b"tool run"), (["clip"], "é".encode("utf-16"))]

    def test_copy_never_raises(self) -> None:
        def failing(argv: Sequence[str], data: bytes) -> None:
            raise OSError("no clipboard")

        assert not copy_to_clipboard("x", runner=failing, platform="win32")

    def test_unknown_platform_runs_nothing(self) -> None:
        def unexpected(argv: Sequence[str], data: bytes) -> None:
            raise AssertionError("runner called")

        assert not copy_to_clipboard("x", runner=unexpected, platform="linux")
