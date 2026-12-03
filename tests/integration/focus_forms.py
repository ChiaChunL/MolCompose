"""Check the historical and explicit focus syntaxes with ChimeraX's real command parser."""

from pathlib import Path

from chimerax.core.commands import run
from chimerax.core.errors import UserError
from chimerax.molcompose.commands import recipe_commands


def verify_focus(session):
    root = Path(__file__).resolve().parents[2]
    sample = root / "examples/data/derf7-binder2/inputs/derf7_binder2_template_free_model.cif"
    model, = run(session, f'open "{sample}"')
    spec = model.atomspec
    whole = run(session, f"molcompose focus target model model {spec}")
    assert len(whole) == 1 and whole[0].startswith(f"view {spec} pad ")
    for command in ("molcompose focus model", f"molcompose focus model model {spec}",
                    f'molcompose focus "model" model {spec}'):
        assert run(session, command) == whole, command
        assert recipe_commands(session)[-1] == f"molcompose focus target model model {spec}"

    # Supplying just the model keyword has always focused its detected interface.
    try:
        run(session, f"molcompose focus model {spec}")
    except UserError as error:
        assert "Detect an interface first" in str(error), error
    else:
        raise AssertionError("The model keyword silently changed the default focus target")
    run(session, f"molcompose interface A B model {spec}")
    patch = run(session, f"molcompose focus target interface model {spec}")
    assert patch != whole
    for command in ("molcompose focus", f"molcompose focus model {spec}",
                    f"molcompose focus interface model {spec}"):
        assert run(session, command) == patch, command
    assert run(session, f"molcompose focus model {spec} target model") == whole

    other, = run(session, f'open "{sample}"')
    run(session, f"show {other.atomspec} atoms")
    command = f"molcompose focus model model {other.atomspec}"
    expected = run(session, f"molcompose focus target model model {other.atomspec}")
    assert run(session, command) == expected
    try:
        run(session, f"molcompose focus model {spec} model {other.atomspec}")
    except UserError as error:
        assert "only once" in str(error), error
    else:
        raise AssertionError("Conflicting model arguments were accepted")
    print("MolCompose focus command compatibility checks passed")


verify_focus(session)  # noqa: F821 - ChimeraX supplies the current session
