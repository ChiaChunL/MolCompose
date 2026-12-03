"""Use ChimeraX runscript in a fresh graphics session, including an offscreen context."""

from pathlib import Path

import numpy as np
from chimerax.core.commands import run


def verify_selected_cel(session):
    path = (Path(__file__).resolve().parents[2] / "examples/data/derf7-binder2/inputs"
            / "derf7_binder2_template_free_model.cif")
    models, _ = session.open_command.open_data(str(path))
    session.models.add(models)
    model, = models
    view = session.main_view
    run(session, f"view {model.atomspec}")
    view.highlight_color = (1, 0, 1, 1)

    def pixels():
        return np.asarray(view.image(480, 360).convert("RGB"))

    native = pixels()
    run(session, "molcompose lighting cel")
    cel = pixels()
    assert np.any(cel != native), "Cel did not change the molecule's appearance"
    run(session, f"select {model.atomspec}/A")
    selected = pixels()
    magenta = (255, 0, 255)
    assert np.all(selected == magenta, axis=2).sum() > np.all(cel == magenta, axis=2).sum() + 20

    run(session, "select clear")
    run(session, "molcompose lighting default")
    assert np.array_equal(pixels(), native), "Default did not restore the original image"


verify_selected_cel(session)  # noqa: F821 - ChimeraX runscript supplies the session
