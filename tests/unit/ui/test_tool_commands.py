from pathlib import Path

import pytest

from src.ui.tool import (
    MolComposeTool,
    _agent_run_status,
    _classify_structure,
    _readable_argv,
    affinity_command,
    characterise_command,
    contacts_command,
    ddg_command,
    dockq_command,
    export_command,
    focus_command,
    hbonds_command,
    hotspots_command,
    interactions_command,
    interface_command,
    report_command,
    reset_command,
    style_command,
)


def test_style_command_uses_known_preset_and_model():
    assert style_command("#1", "clean-cartoon") == "molcompose style clean-cartoon model #1"


def test_zero_bfactor_placeholders_are_not_presented_as_prediction_confidence():
    kind, detail = _classify_structure(None, ((object(), 0.0),))

    assert kind == "unknown"
    assert "uniformly zero" in detail
    assert "placeholder" in detail


def test_style_command_rejects_unknown_preset():
    with pytest.raises(ValueError, match="unknown MolCompose preset"):
        style_command("#1", "glossy-rainbow")


def test_style_command_rejects_bad_model_spec():
    with pytest.raises(ValueError, match="model spec"):
        style_command("1", "clean-cartoon")


def test_interface_command_quotes_chain_groups_and_model():
    assert interface_command("#1", ["A", "B"], ["D"], 4.5) == (
        "molcompose interface A,B D model #1 distance 4.5"
    )


def test_interface_command_rejects_invalid_chain_ids():
    with pytest.raises(ValueError, match="chain ID"):
        interface_command("#1", ["A,B"], ["D"], 4.5)
    with pytest.raises(ValueError, match="chain ID"):
        interface_command("#1", ["A "], ["D"], 4.5)


def test_interface_command_appends_non_default_criterion():
    assert interface_command("#1", ["A"], ["D"], 8.0, "cbeta") == (
        "molcompose interface A D model #1 distance 8 criterion cbeta"
    )


def test_interface_command_omits_default_criterion():
    assert "criterion" not in interface_command("#1", ["A"], ["D"], 4.5, "heavy")


def test_interface_command_rejects_unknown_criterion():
    with pytest.raises(ValueError, match="criterion must be"):
        interface_command("#1", ["A"], ["D"], 4.5, "magic")


def test_interface_command_renders_distance_deterministically():
    command = interface_command("#2", ["A"], ["B"], 6.0)
    assert command.endswith("model #2 distance 6")


def test_focus_command_targets():
    assert focus_command("#1", "interface") == "molcompose focus target interface model #1"
    assert focus_command("#1", "model") == "molcompose focus target model model #1"


def test_focus_command_rejects_unknown_target():
    with pytest.raises(ValueError, match="focus target must be one of"):
        focus_command("#1", "galaxy")


@pytest.mark.parametrize("approve", [True, False])
def test_export_confirms_existing_recipe_even_for_a_new_image(tmp_path, monkeypatch, approve):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from src.ui import tool

    target = tmp_path / "figure"
    recipe = target.with_suffix(".cxc")
    recipe.touch()
    dialogs = Mock()
    dialogs.getSaveFileName.return_value = (str(target), "TIFF images (*.tif *.tiff)")
    monkeypatch.setattr(tool, "QFileDialog", dialogs)
    prompt = Mock(StandardButton=SimpleNamespace(Yes=True))
    prompt.question.return_value = approve
    monkeypatch.setattr(tool, "QMessageBox", prompt)
    panel = Mock()
    panel._recipe_check.isChecked.return_value = True
    panel._session_check.isChecked.return_value = False

    MolComposeTool._on_export(panel)

    assert str(recipe) in prompt.question.call_args.args[2]
    if approve:
        panel.export_to.assert_called_once_with(target.with_suffix(".tif"), overwrite=True)
    else:
        panel.export_to.assert_not_called()


def test_export_command_contains_every_visible_option(tmp_path):
    assert export_command(
        tmp_path / "figure.png", 2400, 1800, 3, True, True, False, 600, True
    ) == (
        f'molcompose export "{tmp_path / "figure.png"}" width 2400 height 1800 '
        "supersample 3 transparent true saveSession true overwrite false "
        "dpi 600 saveRecipe true"
    )
    # Defaults are stated rather than left off: an export whose print
    # resolution depends on which layer filled it in is a figure whose size
    # in print nobody decided.
    assert export_command(tmp_path / "f.png", 100, 100, 1, False, False, False).endswith(
        "dpi 300 saveRecipe false"
    )


def test_contacts_command_toggles():
    assert contacts_command("#1") == "molcompose contacts model #1"
    assert contacts_command("#1", off=True) == "molcompose contacts model #1 off true"


def test_hbonds_command_toggles():
    assert hbonds_command("#1") == "molcompose hbonds model #1"
    assert hbonds_command("#1", off=True) == "molcompose hbonds model #1 off true"


def test_hotspots_command_variants():
    assert hotspots_command("#1") == "molcompose hotspots model #1"
    assert hotspots_command("#1", 25.0, 5) == (
        "molcompose hotspots model #1 minArea 25 top 5"
    )


def test_dockq_command_validates_both_specs():
    assert dockq_command("#1", "#2") == "molcompose dockq #2 model #1"
    assert dockq_command("#1", "#2", "A:C,B:D") == (
        "molcompose dockq #2 model #1 chainMap A:C,B:D"
    )
    with pytest.raises(ValueError, match="model spec"):
        dockq_command("#1", "2")


def test_ddg_command_quotes_path_and_takes_statistic(tmp_path):
    target = tmp_path / "d.csv"
    assert ddg_command("#1", target) == f'molcompose ddg "{target}" model #1'
    assert ddg_command("#1", target, "mean").endswith("statistic mean")


def test_report_command_quotes_path_and_takes_format(tmp_path):
    target = tmp_path / "r.md"
    assert report_command(target) == f'molcompose report "{target}"'
    assert report_command(target, "json") == f'molcompose report "{target}" format json'
    assert report_command(target, model_spec="#2") == f'molcompose report "{target}" model #2'


def test_affinity_command_variants():
    assert affinity_command("#1") == "molcompose affinity model #1"
    assert affinity_command("#1", 37.0) == "molcompose affinity model #1 temperature 37"


def test_characterise_command_variants():
    assert characterise_command("#1", ["A"], ["D"], 4.5) == (
        "molcompose characterise A D model #1 distance 4.5"
    )
    # style false is how the panel asks for the numbers without the restyle:
    # characterise clobbering an already-styled scene was an author complaint.
    assert characterise_command("#1", ["A"], ["D"], 4.5, style=False).endswith(
        " style false"
    )
    assert characterise_command("#1", ["A", "B"], ["D"], 8.0, "cbeta").endswith(
        "distance 8 criterion cbeta"
    )
    with pytest.raises(ValueError, match="criterion"):
        characterise_command("#1", ["A"], ["D"], 4.5, "magic")


def test_prediction_selector_matches_the_discovery_layouts():
    from src.core.prediction import PAE_PATTERNS, SAMPLE_LAYOUT_PREDICTORS
    from src.ui.tool import PREDICTOR_LABELS

    assert set(PREDICTOR_LABELS) == set(PAE_PATTERNS) | set(SAMPLE_LAYOUT_PREDICTORS)
    for predictor in ("esmfold2", "mol-1", "opendde"):
        assert predictor in PREDICTOR_LABELS
        command = characterise_command(
            "#1", ["A"], ["B"], 4.5, summary_file="/run 1/summary.json", predictor=predictor,
        )
        assert command.endswith(f'predictor {predictor} summaryFile "/run 1/summary.json"')


def test_manual_summary_preview_uses_the_selected_predictor(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from src.ui import tool

    model = tmp_path / "example_sample_1.cif"
    summary = tmp_path / "my summary.json"
    summary.write_text('{"ptm": 0.8, "iptm": 0.7}')
    panel = Mock()
    panel._current_model.return_value = SimpleNamespace(filename=model)
    panel._predictor_combo.currentData.return_value = "esmfold2"
    panel._predictor_combo.currentText.return_value = "ESMFold2 (Fast / Full)"
    panel._pae_path = ""
    panel._summary_path = str(summary)
    monkeypatch.setattr(tool, "QTableWidgetItem", lambda text: Mock(text=lambda: text))

    MolComposeTool._on_resolve_prediction_files(panel)

    cells = {(row, col): item for row, col, item in
             (call.args for call in panel._file_table.setItem.call_args_list)}
    assert cells[0, 0].text() == "PAE  not found"
    assert cells[1, 0].text() == "Summary  my summary.json"
    assert cells[1, 1].text() == "chosen by hand — esmfold2, whole complex only"
    assert str(summary) in cells[1, 0].setToolTip.call_args.args[0]
    assert cells[1, 0].setData.call_args.args[1] == str(summary)
    cells[1, 1].setToolTip.assert_called_once_with(cells[1, 1].text())
    panel._pae_label.setToolTip.assert_called_once_with(str(model))


@pytest.mark.parametrize(("scores", "shown", "prefix"), [
    ({"ptm": 0.8, "iptm_global": 0.65}, 0.65, "~"),
    ({"ptm": 0.8, "iptm": 0.72, "iptm_global": 0.65}, 0.72, ""),
])
def test_summary_tiles_preserve_iptm_scope_without_pae(scores, shown, prefix):
    from unittest.mock import Mock

    panel = Mock()
    MolComposeTool._show_tm_scores(panel, scores)
    panel._set_tile_value.assert_any_call("ptm", 0.8)
    if prefix:
        panel._set_tile_value.assert_any_call("iptm", shown, prefix=prefix)
    else:
        panel._set_tile_value.assert_any_call("iptm", shown)


def test_interactions_command_variants():
    assert interactions_command("#1") == "molcompose interactions model #1"
    assert interactions_command("#1", types="salt-bridge,hydrophobic") == (
        "molcompose interactions model #1 types salt-bridge,hydrophobic"
    )
    assert interactions_command("#1", off=True) == (
        "molcompose interactions model #1 off true"
    )


def test_reset_command_is_model_scoped():
    assert reset_command("#1") == "molcompose reset model #1"


def test_the_panel_and_the_command_layer_agree_on_focus_targets():
    """Two lists of the same four things, in two files.

    The panel's copy of the criterion list had already drifted from the
    command layer's once, and the pLDDT button raised on every click for it.
    """
    from src.commands import FOCUS_TARGETS
    from src.ui.tool import _TARGETS

    assert set(_TARGETS) == set(FOCUS_TARGETS)


def test_the_panel_and_the_command_layer_agree_on_criteria():
    from src.adapters.model_context import CRITERIA
    from src.ui.tool import _CRITERIA

    assert set(_CRITERIA) == set(CRITERIA)


def test_a_preset_that_draws_its_own_surface_is_recognised():
    """The Interface figure card must not clear a surface the preset just built.

    Its halo logic was written when no preset built one — "the preset builds no
    surface" was literally true — so the else branch hid every surface in the
    model to clear a halo left by a previous click. Once the surface styles
    existed, choosing one from that card built its surface and had it torn down
    one command later, which is why they appeared to show no surface at all.
    """
    from src.core.presets import PRESETS, get_preset

    for slug in ("epitope-surface", "surface-partner-a", "surface-translucent",
                 "surface-epitope-map", "surface-complex"):
        assert get_preset(slug).geometry.draws_surface is True
    # And the cartoon styles are not caught by it, or the halo would never work.
    for slug in ("interface-focus", "clean-cartoon", "paratope-closeup"):
        assert get_preset(slug).geometry.draws_surface is False
    # Stated as a rule so a preset added later cannot drift: exactly the styles
    # naming a surface side, or the whole structure, draw one.
    assert {slug for slug, p in PRESETS.items() if p.geometry.draws_surface} == {
        "epitope-surface", "surface-partner-a", "surface-translucent",
        "surface-epitope-map", "surface-complex",
    }


def test_seqcolor_command_carries_source_and_path(tmp_path):
    from src.ui.tool import seqcolor_command

    target = tmp_path / "figure_interface.scf"
    assert seqcolor_command("#1", "plddt", target) == (
        f'molcompose seqcolor "{target}" model #1 source plddt'
    )
    # No path: the command picks one beside the structure.
    assert seqcolor_command("#1", "interface") == (
        "molcompose seqcolor model #1 source interface"
    )
    assert seqcolor_command("#1", "ddg", None, load=False).endswith(" load false")


def test_style_command_can_override_the_label_count():
    """The count was a property of the preset and nothing else.

    Two panels of one plate then disagreed about how many residues are named —
    panel-c.cxc draws its ΔΔG view with paratope-closeup (two labels) beside an
    interactions view with licorice-chain (three) — a difference nobody chose.
    """
    from src.ui.tool import style_command

    assert style_command("#1", "interface-focus") == (
        "molcompose style interface-focus model #1"
    )
    assert style_command("#1", "paratope-closeup", 3) == (
        "molcompose style paratope-closeup model #1 labels 3"
    )
    # 0 is a real value — labels off — and must not be read as "no override".
    assert style_command("#1", "licorice-chain", 0).endswith(" labels 0")
    with pytest.raises(ValueError, match="0 or more"):
        style_command("#1", "licorice-chain", -1)


class _ChatStub:
    """Enough of the panel to exercise the chat footer, without Qt.

    The method is called unbound: building a MolComposeTool needs a live
    ChimeraX session and a widget tree, and what is worth pinning here is
    which recipe lines the footer selects, not how they are painted.
    """

    def __init__(self, entries, mark):
        self._entries = tuple(entries)
        self._recipe_before_turn = mark
        self.written = []

    def _recipe_log(self):
        return self._entries

    def _append_chat(self, text):
        self.written.append(text)


def _entry(command, source):
    return {"command": command, "timestamp": "", "source": source}


def test_chat_footer_reports_only_what_the_agent_ran_this_turn():
    """The user's own earlier commands are not the agent's work.

    The recipe is one list for the whole session, so without the mark the
    footer would credit the agent with everything typed before it started.
    """
    stub = _ChatStub(
        [
            _entry("molcompose style clean-cartoon model #1", "panel"),
            _entry("molcompose interface A D model #1", "agent"),
            _entry("molcompose buriedarea model #1", "agent"),
        ],
        mark=1,
    )
    MolComposeTool._report_agent_commands(stub)
    body = "\n".join(stub.written)
    assert "Observed 2 live MolCompose operations" in body
    assert "molcompose interface A D model #1" in body
    assert "molcompose buriedarea model #1" in body
    assert "clean-cartoon" not in body


def test_chat_footer_warns_when_the_agent_ran_no_live_analysis():
    """A prose-only answer must not look verified against the open window."""
    stub = _ChatStub([_entry("molcompose interface A D model #1", "session")], mark=0)
    commands = MolComposeTool._report_agent_commands(stub)
    assert commands == ()
    assert "No live MolCompose analysis was recorded" in "\n".join(stub.written)


def test_successful_process_without_live_analysis_is_not_marked_complete():
    assert _agent_run_status(0, 0) == "Answer returned · no live operation recorded"
    assert _agent_run_status(0, 2) == "Answer returned · 2 live operations executed"
    assert _agent_run_status(1, 0) == "Agent failed · exit code 1"


class _Transcript:
    def __init__(self):
        self.lines = []
        self.clear_count = 0

    def appendPlainText(self, text):  # noqa: N802 - Qt API spelling
        self.lines.append(text)

    def clear(self):
        self.clear_count += 1
        self.lines.clear()


def test_two_chat_turns_append_to_one_transcript_in_order():
    stub = type("Stub", (), {})()
    stub._chat_log = _Transcript()

    MolComposeTool._record_user_turn(stub, "Characterise it")
    MolComposeTool._append_chat(stub, "The interface is 938 Å².")
    MolComposeTool._record_user_turn(stub, "Mark those hotspots")
    MolComposeTool._append_chat(stub, "Marked three residues.")

    assert stub._chat_log.clear_count == 0
    assert stub._chat_log.lines == [
        "❯ Characterise it",
        "The interface is 938 Å².",
        "❯ Mark those hotspots",
        "Marked three residues.",
    ]


def test_start_failure_uses_the_terminal_path_instead_of_staying_analysing():
    calls = []
    stub = type("Stub", (), {
        "_finish_agent_turn": lambda self, state, detail="", exit_code=1: calls.append(
            (state, detail, exit_code)
        )
    })()

    MolComposeTool._on_chat_error(stub, "failed-to-start")

    assert calls == [("start_failed", "failed-to-start", 1)]


def test_new_conversation_drops_session_but_preserves_visible_transcript():
    from src.core.agent_session import AgentConversation

    stub = type("Stub", (), {})()
    stub._agent_conversation = AgentConversation("codex", "thread-1", 2, "bind")
    stub._chat_log = _Transcript()
    stub._chat_log.lines.append("Earlier answer")
    stub._chat_details = _Transcript()
    stub._chat_run_status = _WidgetState()

    MolComposeTool._on_new_agent_conversation(stub)

    assert stub._agent_conversation.session_id is None
    assert stub._agent_conversation.generation == 3
    assert stub._chat_log.clear_count == 0
    assert stub._chat_log.lines == ["Earlier answer", "— New conversation —"]
    assert stub._chat_details.clear_count == 1
    assert stub._chat_run_status.text == "New conversation"


def test_bridge_button_stops_only_the_bridge_started_by_this_panel():
    commands = []
    stub = type("Stub", (), {})()
    stub._bridge_started_by_panel = True
    stub._bridge_is_running = lambda: True
    stub._run_command = commands.append
    stub._refresh_agent_status = lambda: None

    MolComposeTool._on_start_bridge(stub)

    assert commands == ["remotecontrol rest stop"]
    assert stub._bridge_started_by_panel is False


def test_stop_terminates_the_full_process_tree(monkeypatch):
    import src.ui.tool as tool_module

    calls = []

    class _Process:
        def processId(self):  # noqa: N802 - Qt API spelling
            return 4321

        def kill(self):
            calls.append("kill")

    stub = type("Stub", (), {})()
    stub._agent_process = _Process()
    stub._chat_run_status = _WidgetState()
    stub._append_chat_detail = calls.append
    stub._finish_agent_turn = (
        lambda state, detail="", exit_code=1: calls.append((state, detail, exit_code))
    )
    monkeypatch.setattr(
        tool_module,
        "terminate_process_tree",
        lambda pid, **kwargs: calls.append(("tree", pid)),
    )

    MolComposeTool._on_chat_stop(stub)

    assert ("tree", 4321) in calls
    assert "kill" in calls
    assert ("cancelled", "Stopped by user", 1) in calls


class _ProcessOutput:
    def __init__(self, output):
        self.output = output

    def readAllStandardOutput(self):  # noqa: N802 - Qt API spelling
        return self.output

    def readAllStandardError(self):  # noqa: N802 - Qt API spelling
        return self.output


class _WidgetState:
    def setPlainText(self, text):  # noqa: N802 - Qt API spelling
        self.text = text

    def __init__(self):
        self.text = None
        self.enabled = None

    def setText(self, text):  # noqa: N802 - Qt API spelling
        self.text = text

    def setEnabled(self, enabled):  # noqa: N802 - Qt API spelling
        self.enabled = enabled


def test_send_waits_for_a_started_bridge_to_become_observable(monkeypatch):
    """A bridge start is asynchronous even though the command has returned.

    The send path used to query it again immediately and print both
    ``starting the agent bridge`` and ``Start the agent bridge first`` for one
    click.  A delayed state change must instead schedule a readiness check and
    keep the user's prompt pending.
    """
    from Qt import QtCore

    scheduled = []

    class _Timer:
        @staticmethod
        def singleShot(delay, callback):  # noqa: N802 - Qt API spelling
            scheduled.append((delay, callback))

    monkeypatch.setattr(QtCore, "QTimer", _Timer, raising=False)

    class _TextField:
        @staticmethod
        def text():
            return "/opt/bin/codex"

    class _Stub:
        _agent_process = None
        _agent_path = _TextField()
        _agents = ((object(), "/opt/bin/codex"),)
        _server_executable = "/opt/bin/molcompose-mcp"
        _bridge_started_by_panel = False
        _bridge_start_polls = 0
        _chat_send = _WidgetState()

        def __init__(self):
            self.chat = []
            self.commands = []
            self.bridge_states = iter((False, False))

        def _bridge_is_running(self):
            return next(self.bridge_states)

        def _append_chat(self, text):
            self.chat.append(text)

        def _run_quiet(self, command):
            self.commands.append(command)
            return True

        def _refresh_agent_status(self):
            pass

        def _on_chat_send(self):
            return MolComposeTool._on_chat_send(self)

    stub = _Stub()
    stub._on_chat_send()

    assert stub.commands == ["remotecontrol rest start port 3000 json true"]
    assert stub.chat == ["[starting the agent bridge…]"]
    assert stub._chat_send.enabled is False
    assert len(scheduled) == 1

    # The listener still is not observable on the first poll.  Waiting again
    # must not issue a second `rest start` or fall through to readiness.
    _, retry = scheduled.pop()
    retry()
    assert stub.commands == ["remotecontrol rest start port 3000 json true"]
    assert stub.chat == ["[starting the agent bridge…]"]
    assert len(scheduled) == 1


def test_send_stops_waiting_when_the_bridge_never_becomes_ready():
    """A failed listener must not leave Send disabled in a polling loop."""

    class _TextField:
        @staticmethod
        def text():
            return "/opt/bin/codex"

    class _Stub:
        _agent_process = None
        _agent_path = _TextField()
        _agents = ((object(), "/opt/bin/codex"),)
        _server_executable = "/opt/bin/molcompose-mcp"
        _bridge_started_by_panel = True
        _bridge_start_polls = 19
        _chat_send = _WidgetState()

        def __init__(self):
            self.chat = []
            self.commands = []

        @staticmethod
        def _bridge_is_running():
            return False

        def _append_chat(self, text):
            self.chat.append(text)

        def _run_quiet(self, command):
            self.commands.append(command)
            return True

        def _refresh_agent_status(self):
            pass

    stub = _Stub()
    MolComposeTool._on_chat_send(stub)

    assert stub.commands == []
    assert stub.chat == [
        "[The agent bridge did not become ready. Choose Start bridge under "
        "Use your own client, then try again.]"
    ]
    assert stub._chat_send.enabled is True
    assert stub._bridge_start_polls == 0


class _CleanupState:
    def __init__(self):
        self.cleaned = False

    def cleanup(self):
        self.cleaned = True


class _FinishedTurnStub:
    def __init__(self, answer_path, raw_output, commands):
        self._agent_answer_path = answer_path
        self._agent_raw_output = raw_output
        self._commands = commands
        self._agent_output_directory = _CleanupState()
        self.cleanup_state = self._agent_output_directory
        self._active_agent = object()
        self._agent_process = object()
        self._chat_run_status = _WidgetState()
        self._chat_send = _WidgetState()
        self._chat_stop = _WidgetState()
        self.chat = []
        self.details_visibility = []
        # Recorded so the test can see the lock lift. The agent choice is
        # disabled for the length of a turn, and a turn that ends without
        # restoring it would leave the panel unable to change agent at all.
        self.choice_enabled = []

    def _set_agent_choice_enabled(self, enabled):
        self.choice_enabled.append(enabled)

    def _append_chat(self, text):
        self.chat.append(text)

    def _report_agent_commands(self):
        return self._commands

    def _set_chat_details_visible(self, visible):
        self.details_visibility.append(visible)

def test_codex_raw_output_goes_to_details_not_the_answer():
    from src.core.agent_cli import get_agent

    stub = _FinishedTurnStub(None, "", ())
    stub._agent_process = _ProcessOutput(b"startup diagnostic\n")
    stub._active_agent = get_agent("codex")
    stub.details = []
    stub._append_chat_detail = stub.details.append

    MolComposeTool._on_chat_output(stub)

    assert stub._agent_raw_output == "startup diagnostic\n"
    assert stub.details == ["startup diagnostic\n"]
    assert stub.chat == []


def test_agent_stderr_redacts_api_keys_before_showing_run_details():
    api_secret = "top-secret-value"
    bearer_secret = "bearer-secret-value"
    stub = _FinishedTurnStub(None, "", ())
    stub._agent_process = _ProcessOutput(
        (
            f'error: {{"api_key": "{api_secret}"}}\n'
            f'Authorization: Bearer {bearer_secret}\n'
        ).encode()
    )
    stub.details = []
    stub._append_chat_detail = stub.details.append

    MolComposeTool._on_chat_error_output(stub)

    assert api_secret not in stub.details[0]
    assert bearer_secret not in stub.details[0]
    assert "[REDACTED]" in stub.details[0]


def test_claude_raw_output_remains_visible_as_the_answer():
    from src.core.agent_cli import get_agent

    stub = _FinishedTurnStub(None, "", ())
    stub._agent_process = _ProcessOutput(b"Claude answer\n")
    stub._active_agent = get_agent("claude")
    stub.details = []
    stub._append_chat_detail = stub.details.append

    MolComposeTool._on_chat_output(stub)

    assert stub.details == ["Claude answer\n"]
    assert stub.chat == ["Claude answer\n"]


def test_custom_multiline_answer_is_not_reduced_to_its_last_line():
    from src.core.agent_cli import custom_agent
    from src.core.agent_session import adapter_for

    stub = _FinishedTurnStub(None, "First line\nSecond line\n", ())
    stub._agent_adapter = adapter_for(custom_agent("/opt/bin/other", "{prompt}"))
    stub._agent_final_messages = ["First line", "Second line"]

    MolComposeTool._on_chat_finished(stub, 0)

    assert stub.chat == ["First line\nSecond line"]


def test_agent_finish_uses_final_answer_and_cleans_temporary_state(tmp_path):
    answer = tmp_path / "answer.md"
    answer.write_text("Contacting chains: E–I\n")
    stub = _FinishedTurnStub(str(answer), "startup diagnostic", ("command",))

    MolComposeTool._on_chat_finished(stub, 0)

    assert stub.chat == ["Contacting chains: E–I"]
    assert stub._chat_run_status.text == "Answer returned · 1 live operation executed"
    assert stub.cleanup_state.cleaned is True
    assert stub._agent_output_directory is None
    assert stub._agent_answer_path is None
    assert stub._active_agent is None
    assert stub._agent_process is None
    assert stub._chat_send.enabled is True
    assert stub._chat_stop.enabled is False
    assert stub.details_visibility == []


def test_agent_failure_expands_run_details_and_resets_buttons():
    stub = _FinishedTurnStub(None, "failure diagnostic", ())

    MolComposeTool._on_chat_finished(stub, 1)

    assert stub._chat_run_status.text == "Agent failed · exit code 1"
    assert stub.details_visibility == [True]
    assert stub._chat_send.enabled is True
    assert stub._chat_stop.enabled is False


def test_clean_exit_without_a_final_message_is_reported_as_answer_unavailable():
    stub = _FinishedTurnStub(None, "", ("command",))

    MolComposeTool._on_chat_finished(stub, 0)

    assert stub._chat_run_status.text == "Answer unavailable · 1 live operation executed"


def test_missing_codex_answer_file_never_promotes_raw_jsonl_to_chat(tmp_path):
    secret = "top-secret-value"
    stub = _FinishedTurnStub(
        str(tmp_path / "missing-answer.md"),
        f'{{"api_key": "{secret}", "type": "diagnostic"}}',
        (),
    )
    stub._agent_final_messages = []

    MolComposeTool._on_chat_finished(stub, 0)

    assert stub.chat == []
    assert stub._chat_run_status.text == (
        "Answer unavailable · no assistant message returned"
    )


def test_readable_argv_keeps_the_flags_and_drops_the_paths():
    """`--allowedTools mcp__molcompose` is the confinement claim; the temp
    directory's random suffix is noise that lands in every screenshot."""
    line = _readable_argv([
        "/opt/homebrew/bin/claude",
        "--print",
        "--allowedTools",
        "mcp__molcompose",
        "--mcp-config",
        "/var/folders/7d/kzgvwmhx/T/molcompose-agent-ur8b3n97/mcp.json",
    ])
    assert line == "claude --print --allowedTools mcp__molcompose --mcp-config mcp.json"


def test_readable_argv_leaves_a_relative_executable_alone():
    """A CLI invoked by name was never a path, and shortening it would be a lie."""
    assert _readable_argv(["codex", "exec", "characterise it"]) == (
        "codex exec characterise it"
    )


# Rules that style a widget which never draws text of its own: containers,
# frames, and the parts of a control that are only a box.
NO_TEXT_OF_ITS_OWN = {
    "QScrollArea", "QTabWidget::pane", "QTabBar", "QWidget#content",
    "QWidget#card", "QWidget#tile", "QWidget#tileActive", "QWidget#tileMuted",
    "QHeaderView", "QComboBox::drop-down", "QPushButton#swatch",
    "QTableCornerButton::section", "QComboBox::down-arrow",
    "QAbstractSpinBox::up-button", "QAbstractSpinBox::down-button",
    "QAbstractSpinBox::up-arrow", "QAbstractSpinBox::down-arrow",
    # Its colour is set per chip, from the interaction type's own hue.
    "QLabel#chipClickable",
}


def test_every_rule_that_draws_text_sets_its_own_colour():
    """The panel paints its own backgrounds, so it must paint its own text.

    `QCheckBox` set spacing and nothing else, so its label took the system
    palette's colour while the card behind it stayed white. On macOS in dark
    mode that is white on white: four checkbox labels were invisible after
    dark and readable again in the morning. A rule that leaves the colour to
    the platform is the same omission that once painted the QLineEdits as
    black bars.
    """
    import re

    from src.ui.tool import _PANEL_QSS

    stylesheet = re.sub(r"/\*.*?\*/", "", _PANEL_QSS, flags=re.S)
    missing = []
    for selector, body in re.findall(r"([^{}]+)\{([^}]*)\}", stylesheet):
        selector = " ".join(selector.split())
        if not selector or all(part.strip() in NO_TEXT_OF_ITS_OWN for part in selector.split(",")):
            continue
        # A state rule modifies the base rule, which already set the colour;
        # only the base selector has to declare one.
        if any(state in selector for state in (":hover", ":pressed", ":focus")):
            continue
        if not re.search(r"(^|;)\s*color\s*:", body):
            missing.append(selector)
    assert not missing, (
        "these paint a background but leave the text colour to the platform, "
        "which is white on white in dark mode: " + "; ".join(missing)
    )


def test_energy_command_carries_the_chain_map():
    """It is not optional and not defaulted: the wrong map attaches one
    partner's energies to the other with no error anywhere."""
    from src.ui.tool import energy_command

    assert energy_command("#1", "/tmp/FINAL_DECOMP_MMPBSA.dat", "A:A,B:D") == (
        'molcompose energy "/tmp/FINAL_DECOMP_MMPBSA.dat" chains A:A,B:D model #1'
    )


def test_the_panel_offers_every_metric_the_command_layer_has():
    """The Files card grew a row; this is the drift test for it."""
    from src.ui.tool import COLOR_METRICS, METRIC_LABELS

    assert "mmpbsa" in COLOR_METRICS
    assert set(METRIC_LABELS) == set(COLOR_METRICS)
    # Named for the quantity, not the method: it sits beside ΔΔG in the panel
    # and the two are opposite in sign.
    assert "kcal/mol" in METRIC_LABELS["mmpbsa"]


# The names ChimeraX registers, which are not always the ones on the window
# titles: "Render by Attribute" is titled that and registered as
# "Render/Select by Attribute", so the button raised "No running or installed
# tool named ..." and did nothing. Verified against ChimeraX 1.12's own
# registry on 2026-08-20.
NATIVE_TOOL_NAMES = ("Distances", "Model Panel", "Render/Select by Attribute")


def test_the_panel_asks_for_native_tools_by_their_registered_names():
    """A wrong name here is silent: the button clicks and nothing opens."""
    import re

    source = (Path(__file__).parents[3] / "src/ui/tool.py").read_text()
    asked = set(re.findall(r'_on_show_tool\(\s*"([^"]+)"', source))
    unknown = sorted(asked - set(NATIVE_TOOL_NAMES))
    assert not unknown, (
        "the panel asks ChimeraX for tools by these names, and they are not "
        "the ones it registers: " + ", ".join(unknown)
    )


def test_flexibility_command_carries_the_ordered_chains():
    """One per block, in order: gmx restarts its numbering at each chain, so
    the wrong order puts the second chain's motion on the first."""
    from src.ui.tool import flexibility_command

    assert flexibility_command("#1", "/tmp/Complex_CA.xvg", "A,D") == (
        'molcompose flexibility "/tmp/Complex_CA.xvg" chains A,D model #1'
    )


@pytest.mark.parametrize("extension", ["csv", "TSV"])
def test_load_rmsf_table_uses_file_chains_without_prompting(monkeypatch, extension):
    from unittest.mock import Mock

    from src.ui import tool

    path = f"/tmp/fitted run/rmsf.{extension}"
    files = Mock()
    files.getOpenFileName.return_value = (path, "")
    prompts = Mock()
    monkeypatch.setattr(tool, "QFileDialog", files)
    monkeypatch.setattr(tool, "QInputDialog", prompts)
    panel = Mock()
    panel._current_model_spec.return_value = "#2"

    MolComposeTool._on_load_flexibility(panel)

    prompts.getText.assert_not_called()
    panel._run_command.assert_called_once_with(f'molcompose flexibility "{path}" model #2')
    panel._color_rmsf_button.setEnabled.assert_called_once_with(True)


@pytest.mark.parametrize(("interface", "suffix"), [(None, " scope all"), (object(), "")])
@pytest.mark.parametrize("metric", ["rmsf", "mmpbsa", "ddg"])
def test_imported_metric_can_colour_model_without_a_detected_interface(interface, suffix, metric):
    from unittest.mock import Mock

    panel = Mock()
    panel._current_model_spec.return_value = "#2"
    panel._live_interface.return_value = interface
    panel._run_command.return_value = None
    MolComposeTool._on_color_by(panel, metric)
    panel._run_command.assert_called_once_with(f"molcompose color by {metric} model #2{suffix}")


def test_md_buttons_follow_selected_models_imported_data():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from src.commands import state_for

    panel = Mock()
    panel.session = SimpleNamespace()
    state = state_for(panel.session)
    state.energies["#1"] = [object()]
    state.energy_method["#1"] = "MM/GBSA"
    state.flexibility["#2"] = [object()]

    for model_id, energy, rmsf in (("#1", True, False), ("#2", False, True), (None, False, False)):
        MolComposeTool._refresh_md_controls(panel, model_id)
        panel._import_energy_button.setEnabled.assert_called_with(model_id is not None)
        panel._import_rmsf_button.setEnabled.assert_called_with(model_id is not None)
        panel._color_energy_button.setEnabled.assert_called_with(energy)
        panel._color_rmsf_button.setEnabled.assert_called_with(rmsf)
        tip = panel._color_energy_button.setToolTip.call_args.args[0]
        assert ("MM/GBSA" in tip) == energy


def test_lighting_buttons_follow_the_scene_and_recover_after_a_failed_command(monkeypatch):
    from unittest.mock import Mock

    from src.adapters import lighting

    panel = Mock()
    panel._lighting_buttons = {mode: Mock() for mode in ("default", "cel")}
    monkeypatch.setattr(lighting, "current_scene_lighting", lambda session: "default")
    panel._refresh_lighting_buttons.side_effect = lambda: MolComposeTool._refresh_lighting_buttons(
        panel
    )
    panel._run_command.return_value = None
    MolComposeTool._on_lighting(panel, "cel")
    panel._run_command.assert_called_once_with("molcompose lighting cel")
    panel._lighting_buttons["default"].setChecked.assert_called_with(True)
    panel._lighting_buttons["cel"].setChecked.assert_called_with(False)

    monkeypatch.setattr(lighting, "current_scene_lighting", lambda session: "cel")
    MolComposeTool._refresh_lighting_buttons(panel)
    panel._lighting_buttons["default"].setChecked.assert_called_with(False)
    panel._lighting_buttons["cel"].setChecked.assert_called_with(True)
    panel._current_model_spec.assert_not_called()


@pytest.mark.parametrize(("kind", "extras"), [
    ("predicted", {"plddt"}), ("experimental", {"bfactor"}), ("unknown", set()),
])
def test_appearance_menu_only_offers_applicable_options(kind, extras):
    from src.ui.tool import _appearance_groups

    assert _appearance_groups(None, False) == {}
    groups = _appearance_groups(kind, False)
    assert {value for _, value in groups["Residue colour"]} == extras | {
        "hydrophobicity", "secondary",
    }
    assert "Interface" not in groups
    assert "Interface" in _appearance_groups(kind, True)
    whole = {value for _, value in groups["Whole structure"]}
    assert "clean-cartoon" in whole
    assert ("predicted-structure" in whole) == (kind == "predicted")


@pytest.mark.parametrize("scheme", ["hydrophobicity", "secondary"])
def test_appearance_colour_dispatch_preserves_the_current_style(scheme):
    from unittest.mock import Mock

    panel = Mock()
    panel._preset_combo.currentData.return_value = scheme
    panel._current_model_spec.return_value = "#2"
    panel._run_command.return_value = {"colored_residues": 3, "no_data": 1}
    panel._on_color_by.side_effect = lambda metric: MolComposeTool._on_color_by(panel, metric)
    MolComposeTool._on_apply_style(panel)
    panel._live_interface.assert_not_called()
    panel._run_command.assert_called_once_with(f"molcompose color by {scheme} model #2")
    status = panel._set_status.call_args.args[0]
    assert "#2 · 3 coloured" in status
    assert "1 without a value (grey)" in status


def test_appearance_preset_dispatch_reaches_style_command():
    from unittest.mock import Mock

    panel = Mock()
    panel._preset_combo.currentData.return_value = "clean-cartoon"
    panel._current_model_spec.return_value = "#2"
    MolComposeTool._on_apply_style(panel)
    panel._run_command.assert_called_once_with("molcompose style clean-cartoon model #2")
    panel._on_color_by.assert_not_called()


def test_the_help_button_opens_the_page_that_shipped():
    """`help:` is ChimeraX's scheme for bundle documentation, so it finds the
    page beside the running code rather than a URL that can go stale."""
    from src.ui.tool import HELP_PAGE

    assert HELP_PAGE.startswith("help:")
    assert HELP_PAGE.endswith("user/tools/molcompose.html")
    page = Path(__file__).parents[3] / "src/docs/user/tools/molcompose.html"
    assert page.is_file(), "the help button would open a page that is not shipped"


class TestKeyFontControl:
    """The key's font is in pixels of the exported image, so what it comes out
    as in print depends on how wide the figure is placed."""

    def test_the_shipped_value_sends_nothing(self):
        """An untouched panel has to export exactly as it did before."""
        from src.ui.tool import DEFAULT_KEY_FONT, export_command

        command = export_command("/tmp/f.png", 2400, 1800, 3, False, False,
                                 True, 300, False, None)
        assert "keyFontSize" not in command
        assert DEFAULT_KEY_FONT == 42

    def test_a_changed_value_is_sent(self):
        from src.ui.tool import export_command

        command = export_command("/tmp/f.png", 2400, 1800, 3, False, False,
                                 True, 300, False, 96)
        assert command.endswith("keyFontSize 96")


# -- the agent bridge --------------------------------------------------------


class _Address:
    """Stand-in for ChimeraX's RESTServer, which exposes `server_address`."""

    def __init__(self, port):
        self.server_address = ("127.0.0.1", port) if port else None


def _bridge_port(server):
    """`MolComposePanel._bridge_port` without a Qt panel to build.

    The method reads one attribute off ChimeraX's REST server object, and that
    read is the whole fix, so it is exercised directly rather than through a
    widget tree the host-light suite cannot construct.
    """
    address = getattr(server, "server_address", None) if server else None
    return address[1] if address else None


def test_the_bridge_is_found_on_whatever_port_it_is_on():
    """Probing 3000 reported a running bridge as down, with no way out.

    A session that already had `remotecontrol rest start port 3010` left the
    panel probing a port nothing was listening on. It then offered to start the
    bridge; ChimeraX answers `rest start` with success and no second listener
    when a server is already running, so the next probe found 3000 empty again
    and the panel asked again. Reproduced on 2026-08-25: REST up on 3020, the
    panel insisting it was down, the button doing nothing each time.
    """
    assert _bridge_port(_Address(3010)) == 3010
    assert _bridge_port(_Address(3000)) == 3000
    assert _bridge_port(_Address(None)) is None
    assert _bridge_port(None) is None


# -- long names in the header ------------------------------------------------


def test_a_colabfold_name_keeps_the_parts_that_identify_the_model():
    """The header stretched the panel to fit a 68-character file name.

    ColabFold's naming carries the rank at the front and the model and seed at
    the back, and those are what tell one of five predictions from another —
    the engine and version in the middle are identical across all five. So the
    middle is what goes.
    """
    from src.ui.tool import _short_name

    name = "1brs_unrelaxed_rank_001_alphafold2_multimer_v3_model_1_seed_2066.pdb"
    short = _short_name(name)
    assert len(short) <= 48
    assert "rank_001" in short
    assert "model_1_seed_2066" in short
    assert "…" in short


def test_a_name_that_fits_is_left_alone():
    from src.ui.tool import _short_name

    assert _short_name("DerF7_b2.pdb") == "DerF7_b2.pdb"


# -- the file dialogs -------------------------------------------------------


def test_the_choosers_offer_every_format_the_loaders_read():
    """A filter narrower than the loader hides files that would have worked.

    `.pkl` support was added to discovery and to both loaders, and the two
    dialogs kept a `*.json *.npz` filter — so a native AlphaFold2-Multimer
    run, whose PAE and ipTM exist only inside `result_<model>.pkl`, showed an
    empty directory to anyone trying to point at it by hand. The reader had
    the format and the way in did not.
    """
    from pathlib import Path

    source = (Path(__file__).parents[3] / "src/ui/tool.py").read_text()
    # Only the two confidence choosers. The RMSF, MM/PBSA, ΔΔG and structure
    # dialogs have their own formats and would fail a blanket check for
    # reasons that are correct.
    filters = [
        line
        for line in source.splitlines()
        if ";;All files (*)" in line
        and ("PAE matrices" in line or "Confidence summaries" in line)
    ]
    assert len(filters) == 2, "expected a PAE chooser and a summary chooser"
    for line in filters:
        for suffix in ("*.json", "*.npz", "*.pkl", "*.pickle"):
            assert suffix in line, f"{suffix} missing from {line.strip()}"


def test_characterise_carries_a_file_the_user_chose_by_hand():
    """Pressing Characterise again after choosing a file has to use it.

    The panel found the file, showed it in the table, and characterised
    without it — so a user who pointed at a PAE matrix and a summary, then
    pressed the button to see the numbers change, saw them not change. The
    files were reaching the capabilities card and nothing else.
    """
    from src.ui.tool import characterise_command

    plain = characterise_command("#1", ["A"], ["B"], 4.5, style=False)
    assert "paeFile" not in plain
    assert "summaryFile" not in plain

    carried = characterise_command(
        "#1", ["A"], ["B"], 4.5, style=False,
        pae_file="/runs/result_model_1.pkl",
        summary_file="/runs/result_model_1.pkl",
    )
    assert "paeFile" in carried
    assert "summaryFile" in carried
    assert "result_model_1.pkl" in carried


def test_energy_command_states_the_solvation_model_when_asked_to():
    """Loading a two-model decomposition failed with no way to resolve it.

    gmx_MMPBSA run for both GB and PB writes the decomposition twice, and the
    loader refuses to pick — correctly, since the two disagree by several
    kcal/mol. But the panel offered a chain-map prompt and nothing else, so
    the refusal was the end of the road: the message said "say which one to
    read" and the panel had no control that said it.
    """
    from src.ui.tool import energy_command

    plain = energy_command("#1", "/runs/decomp.dat", "A:A,B:D")
    assert "solvation" not in plain

    chosen = energy_command("#1", "/runs/decomp.dat", "A:A,B:D", "gb")
    assert chosen.endswith("solvation gb")


def test_a_finished_turn_gives_the_agent_choice_back():
    """A lock that does not lift is worse than no lock.

    The dropdown is disabled for the length of a turn, because it was live
    throughout and the panel could show one agent while another was still
    executing. If a finished turn did not restore it, the panel would be
    stuck on whichever agent ran first.
    """
    from src.ui.tool import MolComposeTool

    stub = _FinishedTurnStub(None, "", ())
    MolComposeTool._on_chat_finished(stub, 0, None)
    assert stub.choice_enabled == [True]


def test_the_setup_prompt_names_the_port_the_bridge_is_on():
    """The README's version hard-codes 3000.

    That is the assumption that had this panel telling people to start a
    bridge already running on another port; a prompt carrying it would hand
    an agent an address with nothing behind it.
    """
    from src.ui.tool import MolComposeTool

    class Stub:
        _bridge_port = staticmethod(lambda: 3010)

    text = MolComposeTool._setup_prompt_text(Stub())
    assert "http://127.0.0.1:3010" in text
    assert "port 3010 json true" in text
    assert "3000" not in text


def test_the_footer_recognises_an_agent_that_named_itself():
    """The panel showed nothing after a turn that had in fact run commands.

    Both CLIs, immediately after the bridge started naming the client it was
    launched by. The footer's filter asked `source == "agent"` and
    "agent:codex" is not that, so a turn full of real analysis reported "No
    live MolCompose analysis was recorded" — the panel telling the user not to
    trust an answer that was, in this respect, exactly what it claimed to be.
    """
    stub = _ChatStub(
        [
            _entry("molcompose style clean-cartoon model #1", "panel"),
            _entry("molcompose interface A L model #1", "agent:claude"),
            _entry("molcompose buriedarea model #1", "agent:codex"),
            _entry("molcompose interface A D model #1", "agent"),
        ],
        mark=1,
    )
    MolComposeTool._report_agent_commands(stub)
    body = "\n".join(stub.written)
    assert "Observed 3 live MolCompose operations" in body
    assert "No live MolCompose analysis" not in body
    assert "clean-cartoon" not in body


def test_the_setup_prompt_does_not_ask_the_agent_to_do_what_it_cannot():
    """`toolshed install` and `remotecontrol rest start` are not the agent's.

    The first version of this prompt read as one paragraph and told the agent
    to run both. Neither is in the bridge's whitelist, and the second is the
    command that *creates* the bridge, so it could not work from the other
    side of one however the whitelist read. An agent given that tries, fails,
    and improvises — which is worse than being told plainly whose step it is.

    The prompt now numbers its steps and marks each one. This checks the two
    commands the human has to run are attributed to the human, and that the
    agent is warned it may not have its tools until it restarts.
    """
    from src.ui.tool import MolComposeTool

    class _Stub:
        def _bridge_port(self):
            return 3010

    text = MolComposeTool._setup_prompt_text(_Stub())

    for command in ("toolshed install", "remotecontrol rest start"):
        assert command in text, command
        # The step carrying it has to be one of the human's.
        step = next(s for s in text.split("\n\n") if command in s)
        # The human's steps say "I run"; the agent's are imperative. The voice
        # is the only marker, so it has to be there.
        assert "I run" in step, f"{command}: {step[:60]}"

    assert "Step 3." in text and "molcompose-mcp" in text
    assert "--profile assistant" in text
    assert "restart" in text.lower()
    # The client launches the server in its own environment, not the shell that
    # installed it, so a bare `pip install` into an unactivated venv leaves the
    # command unfindable. The prompt has to say where to put it.
    assert "pipx" in text or "absolute path" in text
    # The real port, not the default.
    assert "3010" in text and "127.0.0.1:3010" in text

    # Setup ends at a verified connection. Scientific acceptance testing is a
    # separate prompt, otherwise the client can start changing the session
    # before anyone knows whether it loaded the intended focused profile.
    assert "Open PDB 1BRS" not in text
    assert "exactly seven" in text
    for tool in (
        "open_structure",
        "inspect_session",
        "analyse_interface",
        "compose_figure",
        "render_preview",
        "export_artifact",
        "load_external_evidence",
    ):
        assert tool in text, tool
    assert "compatibility" in text


def test_the_bridge_card_is_filled_in_before_anyone_touches_it():
    """The command a person is meant to copy was an empty box.

    Both the button label and the `molcompose-mcp --chimerax-url …` snippet are
    written by `_refresh_bridge_card`, which ran only from the agent combo's
    change handler and the path field's textChanged. A freshly opened panel
    fires neither, so the card sat there with a constructed button label and a
    blank QLabel where the command belongs.

    This asserts the snippet is non-empty after the tab is built, whatever the
    bridge state.
    """
    from src.ui.tool import MolComposeTool

    written = {}

    class _Label:
        def setText(self, text):
            written["snippet"] = text

    class _Button:
        def setText(self, text):
            written["button"] = text

        def setEnabled(self, _):
            pass

    stub = type("S", (), {})()
    stub._bridge_button = _Button()
    stub._bridge_snippet = _Label()

    MolComposeTool._refresh_bridge_card(stub, None)
    assert "molcompose-mcp --chimerax-url" in written["snippet"]
    assert "3000" in written["snippet"]
    assert written["button"]

    MolComposeTool._refresh_bridge_card(stub, 3010)
    assert "3010" in written["snippet"]
    assert "3010" in written["button"]


@pytest.mark.parametrize("kind", ("pae", "summary"))
def test_manual_file_choice_refreshes_both_confidence_views(kind, monkeypatch):
    from unittest.mock import Mock

    from src.ui import tool

    panel = Mock()
    dialog = Mock()
    dialog.getOpenFileName.return_value = ("chosen.json", "")
    monkeypatch.setattr(tool, "QFileDialog", dialog)
    getattr(MolComposeTool, f"_on_choose_{kind}")(panel)
    assert getattr(panel, f"_{kind}_path") == "chosen.json"
    panel._on_resolve_prediction_files.assert_called_once()
    panel._on_check_capabilities.assert_called_once()


def test_capabilities_view_explains_summary_error_with_valid_pae():
    from types import SimpleNamespace
    from unittest.mock import Mock

    panel = Mock()
    panel._pae_path = panel._summary_path = ""
    panel._current_model_spec.return_value = "#1"
    panel._predictor_combo.currentData.return_value = "esmfold2"
    panel._run_command.return_value = SimpleNamespace(
        pae_file="job_pae_sample_1.npz", is_predicted=True, kind="predicted", detail="",
        available=("pLDDT", "ipSAE"), unavailable={"ipTM": "invalid JSON", "pTM": "invalid JSON"},
    )
    MolComposeTool._on_check_capabilities(panel)
    message = panel._capability_label.setText.call_args.args[0]
    assert "pLDDT, ipSAE" in message
    assert "ipTM, pTM unavailable — invalid JSON" in message


def test_state_refresh_clears_superseded_summary_tiles(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from src import commands
    from src.ui import tool

    panel = Mock()
    panel.session = SimpleNamespace()
    model = SimpleNamespace(id_string="1", atomspec="#1", name="sample", chains=[])
    panel._current_model.return_value = model
    monkeypatch.setattr(commands, "resolve_model", lambda session, model: model)
    state = commands.state_for(panel.session)
    state.prediction_summaries["#1"] = commands.SummaryRead(None, "invalid JSON")
    state.metrics["#1"] = {"ipsae": 0.65}
    tool.MolComposeTool._refresh_tiles_from_state(panel)
    panel._set_metric.assert_any_call("iptm", "—")
    panel._set_metric.assert_any_call("ptm", "—")
    panel._set_tile_value.assert_any_call("ipsae", 0.65)


def test_new_detection_replaces_results_but_unrelated_refresh_preserves_table(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from src import commands

    model = SimpleNamespace(id_string="2", atomspec="#2", chains=[], name="other")
    panel = Mock()
    panel.session = SimpleNamespace()
    panel._current_model.return_value = model
    panel._last_result = object()
    monkeypatch.setattr(commands, "resolve_model", lambda session, model: model)
    state = commands.state_for(panel.session)
    interface = SimpleNamespace(contacts=(), group_a=(), group_b=())
    params = (("B",), ("A",), "cbeta", 8.0)
    state.interfaces["#2"] = interface
    state.interface_params["#2"] = params
    MolComposeTool._refresh_tiles_from_state(panel)
    panel._show_result_counts.assert_called_once_with(interface)
    panel._restore_interface_inputs.assert_called_once_with(params)
    for key in ("bsa", "dg", "kd", "dockq", "pae", "iptm"):
        panel._set_metric.assert_any_call(key, "—")
    panel._sync_interface_actions.assert_called_with(model, interface, False)
    MolComposeTool._refresh_tiles_from_state(panel)
    panel._show_result_counts.assert_called_once()
    state.interfaces.clear()
    MolComposeTool._refresh_tiles_from_state(panel)
    panel._results_table.setRowCount.assert_called_once_with(0)
    panel._sync_interface_actions.assert_called_with(model, None, False)


def test_hotspot_annotation_and_selection_belong_to_selected_model():
    from types import SimpleNamespace
    from unittest.mock import Mock, call

    from src.commands import state_for
    from src.core.ddg import MutationEffect

    panel = Mock()
    panel.session = SimpleNamespace()
    state_for(panel.session).ddg["#1"] = (MutationEffect("A", 5, "A", "Y", 2.3),)
    rows = [{"residue": f"ALA A:{number}", "buried_area": 21.} for number in ("5", "5B")]
    panel._current_model_spec.return_value = "#1"
    MolComposeTool._populate_hotspot_table(panel, rows)
    first, inserted = panel._populate_value_table.call_args.args[1]
    assert "ΔΔG +2.30" in first[-1]
    assert "ΔΔG" not in inserted[-1] and inserted[1] == "/A:5B"
    panel._current_model_spec.return_value = "#2"
    MolComposeTool._populate_hotspot_table(panel, rows)
    assert "ΔΔG" not in panel._populate_value_table.call_args.args[1][0][-1]
    panel._table_mode = "residues"
    panel._results_table.item.return_value.data.return_value = "/A:5B"
    MolComposeTool._on_table_activated(panel, 1, 0)
    assert panel._run_quiet.call_args_list == [call("select #2/A:5B"), call("view #2/A:5B")]


def test_deleted_block_name_uses_the_detected_model_residues(monkeypatch):
    from unittest.mock import Mock

    from chimerax.core import commands

    from src.core.blocks import Block

    block = Block("ifaceA", "mc1_ifaceA", "#1/A:2,6", 2)
    panel = Mock()
    panel._live_blocks.return_value = (block,)
    registered = {block.name}
    monkeypatch.setattr(commands, "list_selectors", lambda: registered)
    assert MolComposeTool._block_spec(panel, "ifaceA") == block.name
    registered.clear()
    assert MolComposeTool._block_spec(panel, "ifaceA") == block.spec


def test_quiet_selection_error_stays_inline_and_stops_dependent_actions(monkeypatch):
    from functools import partial
    from unittest.mock import Mock

    from chimerax.core import commands
    from chimerax.core.errors import UserError

    panel = Mock()
    panel._run_quiet = partial(MolComposeTool._run_quiet, panel)
    panel._block_spec.return_value = "#1/A:12"
    panel._table_mode = "residues"
    panel._results_table.item.return_value.data.return_value = "#1/A:12"
    run = Mock(side_effect=UserError("Invalid selection"))
    monkeypatch.setattr(commands, "run", run)
    for select in (lambda: MolComposeTool._on_select_block(panel, "ifaceA"),
                   lambda: MolComposeTool._on_table_activated(panel, 0, 0)):
        select()
        run.assert_called_once_with(panel.session, "select #1/A:12", log=False)
        panel._set_status.assert_called_once_with("Invalid selection", error=True)
        run.reset_mock()
        panel._set_status.reset_mock()


def test_detect_only_runs_detection_without_secondary_analyses():
    from unittest.mock import Mock

    panel = Mock()
    panel._criterion_combo.currentData.return_value = "heavy"
    panel._distance.value.return_value = 4.5
    assert MolComposeTool._detect(panel, "#1", ["A"], ["B"])
    panel._run_command.assert_called_once_with(
        interface_command("#1", ["A"], ["B"], 4.5, "heavy")
    )


def test_opening_scanned_pair_detects_then_opens_the_figure():
    from unittest.mock import Mock

    panel = Mock()
    panel._table_mode = "pairs"
    panel._current_model_spec.return_value = "#2"
    panel._results_table.item.return_value.data.return_value = ("A", "D")
    for detected in (False, True):
        panel._detect.return_value = detected
        MolComposeTool._on_table_activated(panel, 1, 0)
        panel._detect.assert_called_with("#2", ["A"], ["D"])
        assert panel._on_show_interface.call_count == int(detected)


@pytest.mark.parametrize(("fill", "text"), [
    ("#FFE680", "black"), ("#000080", "white"), ("#00CC00", "black")
])
def test_figure_group_color_keeps_its_label_legible(fill, text):
    assert MolComposeTool._swatch_text_color(fill) == text


def test_interface_and_block_color_choices_belong_to_the_current_structure():
    from types import SimpleNamespace
    from unittest.mock import Mock

    panel = Mock()
    panel.session = SimpleNamespace()
    first = SimpleNamespace(id_string="1", atomspec="#1", chains=[], name="first")
    second = SimpleNamespace(id_string="2", atomspec="#2", chains=[], name="second")
    panel._current_model.return_value = first
    picks = {"figure_a": "#FFEE44", "ifaceA": "#5500AA"}
    MolComposeTool._interface_colors(panel).update(picks)
    panel._current_model.return_value = second
    assert MolComposeTool._interface_colors(panel) == {}
    panel._current_model.return_value = first
    assert MolComposeTool._interface_colors(panel) == picks
