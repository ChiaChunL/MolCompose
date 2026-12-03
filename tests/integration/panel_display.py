"""Run with ChimeraX's runscript in a fresh GUI session with the bundle installed."""

from pathlib import Path

from chimerax.core.commands import run
from chimerax.molcompose.ui.tool import MolComposeTool
from Qt.QtGui import QTextCursor
from Qt.QtWidgets import QApplication


def verify_panel(session):
    example = Path(__file__).resolve().parents[2] / "examples/data/derf7-binder2/inputs"
    model, = run(session, f'open "{example / "derf7_binder2_template_free_model.cif"}"')
    run(session, "ui tool show MolCompose")
    panel, = session.tools.find_by_class(MolComposeTool)
    panel._model_button.value = model
    panel._refresh_chains()
    sequence = panel._seqcolor_combo
    assert sequence.currentData() == "plddt" and sequence.findData("bfactor") < 0

    spec = f"#{model.id_string}"
    run(session, f"molcompose interface A B model {spec}")
    assert sequence.findData("interface") >= 0 and sequence.currentData() == "plddt"
    run(session, f"molcompose style interface-focus model {spec}")
    assert panel._suggested_filename().endswith("_interface-focus.png")
    combo = panel._preset_combo
    combo.setCurrentIndex(combo.findData("hydrophobicity"))
    assert panel._suggested_filename().endswith("_interface-focus.png")
    panel._apply_style_button.click()
    assert panel._suggested_filename().endswith("_hydrophobicity.png")
    assert "283" in panel._status.toPlainText() and not panel._status.property("error")

    panel._width_spin.setValue(1200)
    panel._height_spin.setValue(600)
    assert panel._print_size_combo.currentData() == 0.0
    assert "51 × 25 mm at 600 dpi" == panel._print_size_hint.text()
    panel._dpi_combo.setCurrentIndex(panel._dpi_combo.findData(300))
    assert "102 × 51 mm at 300 dpi" == panel._print_size_hint.text()
    assert "300 dpi" in panel._key_font_hint.text()
    assert panel._key_font_spin.isEnabled()
    panel._print_size_combo.setCurrentIndex(0)
    assert panel._print_size_combo.currentData() == 85.0
    assert panel._width_spin.value() == round(85.0 / 25.4 * 300)

    panel._run_command(f"molcompose color by invalid model {spec}")
    assert panel._status.property("error")
    panel._apply_style_button.click()
    assert not panel._status.property("error")
    assert panel._import_energy_button.text() == "Import residue energies…"
    assert panel._import_rmsf_button.text() == "Import RMSF…"
    assert not panel._color_energy_button.isEnabled() and not panel._color_rmsf_button.isEnabled()
    md_model, = run(session, f'open "{example / "DerF7_b2.pdb"}"')
    panel._model_button.value = md_model
    md = example.parent / "md/results"
    spec = f"#{md_model.id_string}"
    run(session, f'molcompose energy "{md / "decomp-rep1.dat"}" model {spec} '
                 'chains A:A,B:B solvation pb')
    sequence.setCurrentIndex(sequence.findData("mmpbsa"))
    assert sequence.currentText() == "MM/PBSA contribution"
    run(session, f'molcompose flexibility "{md / "rmsf-rep1.xvg"}" model {spec} chains A,B')
    assert sequence.findData("rmsf") >= 0 and sequence.currentData() == "mmpbsa"
    assert panel._color_energy_button.isEnabled() and panel._color_rmsf_button.isEnabled()
    assert "MM/PBSA" in panel._color_energy_button.toolTip()
    panel._color_energy_button.click()
    assert panel._suggested_filename().endswith("_mmpbsa.png")
    panel._color_rmsf_button.click()
    assert panel._suggested_filename().endswith("_rmsf.png")
    panel._model_button.value = model
    assert sequence.findData("rmsf") < 0 and sequence.findData("mmpbsa") < 0
    assert not panel._color_energy_button.isEnabled() and not panel._color_rmsf_button.isEnabled()
    container = panel._tabs.parentWidget()
    minimum, maximum = container.minimumWidth(), container.maximumWidth()
    container.setFixedWidth(240)
    message = "/results/" + "foldinterface_sample_000_" * 12 + ".json"
    panel._set_status(message, error=True)
    QApplication.processEvents()
    status = panel._status
    assert status.toPlainText() == message and status.document().lineCount() > 3
    assert status.verticalScrollBar().maximum() > 0
    assert status.horizontalScrollBar().maximum() == 0
    status.moveCursor(QTextCursor.MoveOperation.End)
    assert status.cursorRect().intersects(status.viewport().rect())
    panel._set_status("")
    container.setMinimumWidth(minimum)
    container.setMaximumWidth(maximum)
    print("MolCompose panel display checks passed")


verify_panel(session)  # noqa: F821 - ChimeraX runscript supplies the current session
