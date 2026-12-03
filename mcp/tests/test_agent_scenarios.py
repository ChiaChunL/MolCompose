"""Behavioural evaluations for an assistant facing realistic user intents.

These scenarios exercise the public assistant profile through the MCP server,
not the pure decision helpers.  The ChimeraX transport is deterministic so the
suite measures interaction policy without downloading structures or requiring
a running viewer.
"""

import asyncio
from dataclasses import dataclass

import pytest
from molcompose_mcp import server as server_module


def _payload(value=None, *, error=None):
    return {
        "json values": [] if value is None else [value],
        "python values": [],
        "log messages": {},
        "error": error,
    }


def _models(*specs):
    return [
        {"spec": spec, "value": f"model-{spec[1:]}.pdb", "class": "AtomicStructure"}
        for spec in specs
    ]


def _chains(model, *chain_ids):
    return [
        {
            "spec": f"{model}/{chain_id}",
            "value": chain_id,
            "polymer type": "protein",
        }
        for chain_id in chain_ids
    ]


@dataclass
class _Route:
    prefix: str
    response: object


class _ScenarioClient:
    def __init__(self, routes):
        self.routes = routes
        self.commands = []

    def run(self, command):
        self.commands.append(command)
        for route in self.routes:
            if command.startswith(route.prefix):
                if isinstance(route.response, Exception):
                    raise route.response
                return route.response
        return _payload()


@pytest.fixture
def scenario_server(monkeypatch):
    def build(*routes):
        client = _ScenarioClient(list(routes))
        monkeypatch.setattr(
            server_module, "ChimeraXClient", lambda *_args, **_kwargs: client
        )
        monkeypatch.setattr(server_module, "bridge_is_up", lambda *_a, **_k: True)
        monkeypatch.setattr(server_module, "bundle_is_missing", lambda _run: False)
        app = server_module.create_server(
            "http://127.0.0.1:65500", profile="assistant", launch=False
        )
        return app, client

    return build


def _call(app, name, arguments=None):
    return asyncio.run(app.call_tool(name, arguments or {})).structured_content


def test_rmsf_import_uses_table_chain_ids_and_requests_xvg_order(scenario_server):
    app, client = scenario_server(
        _Route("molcompose flexibility", _payload({"B:23": 1.4})),
    )
    table = _call(app, "load_external_evidence", {
        "kind": "flexibility", "path": "/runs/per residue.csv", "model": "#2",
    })
    assert table["status"] == "completed"
    assert 'molcompose flexibility "/runs/per residue.csv" model #2' in client.commands

    xvg = _call(app, "load_external_evidence", {
        "kind": "flexibility", "path": "/runs/per residue.xvg", "model": "#2",
    })
    assert xvg["status"] == "needs_input"
    assert "file order" in xvg["question"]
    assert all("per residue.xvg" not in command for command in client.commands)


def test_two_open_models_require_a_choice_before_composing(scenario_server):
    app, _client = scenario_server(
        _Route("info models", _payload(_models("#1", "#2"))),
        _Route("info chains", _payload([])),
    )

    outcome = _call(app, "compose_figure", {"goal": "whole-complex"})

    assert outcome["status"] == "needs_input"
    assert outcome["choices"] == ["#1", "#2"]


@pytest.mark.parametrize("scheme", ["hydrophobicity", "secondary"])
def test_residue_colour_does_not_apply_a_preset_or_need_an_interface(scenario_server, scheme):
    command = f"molcompose color by {scheme} model #2"
    app, client = scenario_server(
        _Route("info models", _payload(_models("#2"))),
        _Route("info chains", _payload(_chains("#2", "A"))),
        _Route(command, _payload({"residues": 12})),
    )
    result = _call(app, "compose_figure", {"goal": scheme})
    assert result["status"] == "completed"
    assert result["color_scheme"] == scheme
    assert result["result"]["value"] == {"residues": 12}
    assert command in client.commands
    assert not any(
        cmd.startswith(("molcompose blocks", "molcompose style")) for cmd in client.commands
    )


@pytest.mark.parametrize("mode", ["default", "cel"])
def test_lighting_changes_the_scene_without_selecting_or_recolouring_a_model(scenario_server, mode):
    command = f"molcompose lighting {mode}"
    app, client = scenario_server(_Route(command, _payload(mode)))
    result = _call(app, "compose_figure", {"goal": f"{mode}-lighting"})
    assert result["status"] == "completed"
    assert result["lighting"] == mode
    assert result["result"]["value"] == mode
    assert [c for c in client.commands if c != "usage molcompose"
            and not c.startswith("molcompose source")] == [command]


def test_six_chain_complex_returns_contacting_pair_choices(scenario_server):
    pairs = [
        {"chain_a": "A", "chain_b": "D"},
        {"chain_a": "B", "chain_b": "E"},
        {"chain_a": "C", "chain_b": "F"},
    ]
    app, client = scenario_server(
        _Route("info models", _payload(_models("#1"))),
        _Route("info chains", _payload(_chains("#1", "A", "B", "C", "D", "E", "F"))),
        _Route("molcompose interface all", _payload(pairs)),
    )

    outcome = _call(app, "analyse_interface")

    assert outcome["status"] == "needs_input"
    assert outcome["model"] == "#1"
    assert outcome["question"] == "Which contacting chain pair should be analysed?"
    assert outcome["choices"] == ["A:D", "B:E", "C:F"]
    assert sum(command.startswith("molcompose interface all") for command in client.commands) == 1
    assert any(
        command.startswith("molcompose interface all model #1")
        for command in client.commands
    )


def test_hotspot_figure_without_an_interface_points_to_analysis(scenario_server):
    missing = {
        "type": "UserError",
        "message": "Detect an interface first with 'molcompose interface' for model #1",
    }
    app, _client = scenario_server(
        _Route("info models", _payload(_models("#1"))),
        _Route("info chains", _payload(_chains("#1", "A", "D"))),
        _Route("molcompose blocks", _payload(error=missing)),
    )
    visible_tools = {tool.name for tool in asyncio.run(app.list_tools())}

    outcome = _call(app, "compose_figure", {"goal": "hotspot-map"})

    assert "rank_hotspots" not in visible_tools
    assert outcome["status"] == "needs_input"
    assert outcome["choices"] == ["analyse_interface"]
    assert "interface" in outcome["question"].lower()


def test_experimental_structure_names_each_unavailable_confidence_metric(
    scenario_server,
):
    reason = (
        "experimental structure (X-RAY DIFFRACTION): B-factors are "
        "temperature factors, not confidence values"
    )
    unavailable = {
        metric: reason
        for metric in ("pLDDT", "ipLDDT", "pDockQ", "ipSAE", "pDockQ2", "LIS")
    }
    app, _client = scenario_server(
        _Route("info models", _payload(_models("#1"))),
        _Route("info chains", _payload(_chains("#1", "A", "D"))),
        _Route(
            "molcompose capabilities",
            _payload({
                "kind": "experimental",
                "detail": "X-RAY DIFFRACTION",
                "available": ["interface", "buried area"],
                "unavailable": unavailable,
            }),
        ),
        _Route(
            "molcompose blocks",
            _payload(error={"type": "UserError", "message": "Detect an interface first"}),
        ),
    )

    outcome = _call(app, "inspect_session")
    reported = outcome["data"]["capabilities"]["#1"]["capabilities"]["unavailable"]

    assert outcome["status"] == "completed"
    assert set(reported) == {"pLDDT", "ipLDDT", "pDockQ", "ipSAE", "pDockQ2", "LIS"}
    assert all(reported[metric] for metric in reported)


def test_predicted_structure_without_pae_keeps_the_skipped_reason(scenario_server):
    summary = {
        "model": "#1",
        "steps": ["interface", "confidence"],
        "confidence": {"ptm": 0.86, "iptm_global": 0.79},
        "skipped": {
            "interface_scores": (
                "no PAE file found next to prediction.pdb; ipSAE, pDockQ2 and "
                "LIS cannot be computed"
            )
        },
        "interface": {
            "chains_a": ["A"],
            "chains_b": ["D"],
            "criterion": "heavy",
            "cutoff": 4.5,
            "residues_a": 10,
            "residues_b": 9,
            "contact_pairs": 20,
        },
    }
    app, client = scenario_server(
        _Route("info models", _payload(_models("#1"))),
        _Route("info chains", _payload(_chains("#1", "A", "D"))),
        _Route("molcompose characterise", _payload(summary)),
    )

    outcome = _call(app, "analyse_interface", {
        "predictor": "esmfold2",
        "summary_file": "/data/run 1/summary.json",
    })

    assert outcome["status"] == "completed"
    assert outcome["result"]["confidence"] == summary["confidence"]
    assert any(
        command.startswith("molcompose characterise")
        and 'predictor esmfold2 summaryFile "/data/run 1/summary.json"' in command
        for command in client.commands
    )
    assert "PAE" in outcome["result"]["skipped"]["interface_scores"]
    assert outcome["next_steps"] == [
        "compose_figure",
        "load_external_evidence",
        "render_preview",
        "export_artifact",
    ]
    assert all(value is not None for value in outcome.values())
    assert "message" not in outcome
    assert "error" not in outcome
    assert "data" not in outcome
    assert "compatibility" not in outcome


def test_structure_fetch_failure_is_a_recoverable_assistant_outcome(scenario_server):
    app, _client = scenario_server(
        _Route(
            'open "1brs"',
            _payload(error={
                "type": "UserError",
                "message": "PDB fetch failed: network unavailable",
            }),
        )
    )

    outcome = _call(app, "open_structure", {"path_or_id": "1brs"})

    assert outcome["status"] == "failed"
    assert outcome["error"] == "operation_failed"
    assert "network unavailable" in outcome["message"]
    assert outcome["next_action"] == (
        "Resolve the reported issue and retry open_structure."
    )
