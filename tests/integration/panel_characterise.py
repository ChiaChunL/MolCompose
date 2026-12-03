"""Check the interface buttons and native mouse gestures in a fresh ChimeraX GUI."""

import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
from chimerax.core.commands import run
from chimerax.label.label3d import labels_model
from chimerax.molcompose import commands
from chimerax.molcompose.core.presets import get_preset
from chimerax.molcompose.ui.tool import MolComposeTool
from Qt.QtCore import QEvent, QPointF, Qt
from Qt.QtGui import QMouseEvent
from Qt.QtWidgets import QApplication, QPushButton


def drag_viewport(session, model, modifier):
    """Send the press, held-button move, and release to the native graphics window."""
    view = session.main_view
    window = session.ui.main_window.graphics_window
    start = QPointF(window.width() / 2, window.height() / 2)
    finish = start + QPointF(37, 19)
    button = Qt.MouseButton.LeftButton
    idle = Qt.MouseButton.NoButton
    before = (view.camera.position.inverse() * model.scene_position).matrix.copy()
    for event_type, position, changed, held in (
        (QEvent.Type.MouseButtonPress, start, button, button),
        (QEvent.Type.MouseMove, finish, idle, button),
        (QEvent.Type.MouseButtonRelease, finish, button, idle),
    ):
        global_position = QPointF(window.mapToGlobal(position.toPoint()))
        event = QMouseEvent(event_type, position, global_position, changed, held, modifier)
        QApplication.sendEvent(window, event)
    after = (view.camera.position.inverse() * model.scene_position).matrix
    if modifier == Qt.KeyboardModifier.ShiftModifier:
        assert np.allclose(before[:, :3], after[:, :3]), "Shift-drag rotated the model"
        assert not np.allclose(before[:, 3], after[:, 3]), "Shift-drag did not pan the model"
    else:
        assert not np.allclose(before[:, :3], after[:, :3]), "Left-drag did not rotate the model"


def check_interface_colours(model, interface, slug):
    preset = get_preset(slug)
    for chain, contacts, body, patch_colour in zip(
        ("A", "B"), (interface.group_a, interface.group_b),
        (preset.palette.body_a, preset.palette.body_b), preset.interface_colors(), strict=True,
    ):
        patch_ids = {(key.number, key.insertion_code) for key in contacts}
        residues = [r for r in model.residues if r.chain_id == chain and r.ribbon_display]
        assert 0 < len(patch_ids) < len(residues)
        for residue in residues:
            key = residue.number, residue.insertion_code.strip()
            expected = patch_colour if key in patch_ids else body
            assert bytes(residue.ribbon_color[:3]) == bytes.fromhex(expected.lstrip("#")), (
                chain, key, expected, residue.ribbon_color,
            )


def screen_pixels(session):
    """Read the displayed frame only after a successful draw to the default framebuffer."""
    view = session.main_view
    view.redraw_needed = True
    assert session.update_loop.draw_new_frame(), "ChimeraX did not finish drawing"
    assert not session.update_loop.blocked()
    assert view.render.rendering_to_screen(), "An offscreen render pass is still active"
    view.render.make_current()
    try:
        return view.frame_buffer_rgba()[::2, ::2, :3].copy()
    finally:
        view.render.done_current()


def check_cel_fit(session, model, panel, buttons):
    view = session.main_view
    render = view.render
    original_shader = render._opengl_shader
    # Fit the model before the user has detected or chosen an interface.
    buttons["Fit View"].click()
    assert not panel._status.property("error"), panel._status.toPlainText()
    run(session, "select clear")
    native = screen_pixels(session)
    original_color = view.highlight_color
    view.highlight_color = (1, 0, 1, 1)
    buttons["Cel"].click()
    cel = screen_pixels(session)
    assert np.count_nonzero(np.any(native != cel, axis=2)) > 100

    run(session, f"select {model.atomspec}/A")
    buttons["Fit View"].click()
    with patch.object(render, "_use_shader", wraps=render._use_shader) as activate_shader:
        selected = screen_pixels(session)
    programs = {call.args[0] for call in activate_shader.call_args_list}
    cel_programs = set(view._molcompose_cel.programs)
    assert programs & cel_programs, "The selected structure lost its Cel surface lighting"
    mask_programs = {p for p in programs if p.capabilities & render.SHADER_ALL_WHITE}
    assert mask_programs and mask_programs.isdisjoint(cel_programs)
    assert buttons["Cel"].isChecked()
    assert np.all(model.atoms[model.atoms.residues.chain_ids == "A"].selecteds)
    magenta = (255, 0, 255)
    assert np.all(selected == magenta, axis=2).sum() > np.all(cel == magenta, axis=2).sum() + 20
    for modifier in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier):
        drag_viewport(session, model, modifier)
        moved = screen_pixels(session)
        assert np.count_nonzero(np.any(moved != selected, axis=2)) > 100
        selected = moved

    buttons["Default"].click()
    assert render._opengl_shader == original_shader
    assert np.any(screen_pixels(session) != selected)
    run(session, "select clear")
    view.highlight_color = original_color


def verify_characterise(session):
    default = (Path(__file__).resolve().parents[2] / "examples/data/derf7-binder2/inputs"
               / "derf7_binder2_template_free_model.cif")
    path = Path(os.environ.get("MOLCOMPOSE_TEST_COMPLEX", default))
    models, _ = session.open_command.open_data(str(path))
    session.models.add(models)
    model, = models
    run(session, "ui tool show MolCompose")
    panel, = session.tools.find_by_class(MolComposeTool)
    tabs = panel._tabs
    tabs.setCurrentIndex(next(i for i in range(tabs.count()) if tabs.tabText(i) == "Compose"))
    QApplication.processEvents()
    panel._model_button.value = model
    panel._refresh_chains()
    buttons = {b.text(): b for b in panel._tabs.findChildren(QPushButton)}
    check_cel_fit(session, model, panel, buttons)
    references, _ = session.open_command.open_data(str(path))
    session.models.add(references)
    reference, = references
    reference.display = False
    panel._model_button.value = model
    model.atoms[0].selected = reference.atoms[0].selected = True
    tabs.setCurrentIndex(next(i for i in range(tabs.count()) if tabs.tabText(i) == "Interface"))
    for widget, chain in ((panel._group_a, "A"), (panel._group_b, "B")):
        item, = [widget.item(i) for i in range(widget.count())
                 if widget.item(i).data(Qt.ItemDataRole.UserRole) == chain]
        item.setSelected(True)
    assert np.all(model.atoms[model.atoms.chain_ids == "A"].selected)
    assert reference.atoms[0].selected
    original = model.residues.ribbon_colors.copy()
    state = commands.state_for(session)
    buttons["Detect Only"].click()
    assert model.atoms[0].selected and model.atoms.selected.sum() == 1
    assert reference.atoms[0].selected
    assert state.interfaces[model.atomspec].contacts
    assert np.array_equal(model.residues.ribbon_colors, original)

    buttons["Characterise Interface"].click()
    interface = state.interfaces[model.atomspec]
    assert int(panel._tiles["contacts"].text()) == len(interface.contacts)
    check_interface_colours(model, interface, "interface-focus")
    drag_viewport(session, model, Qt.KeyboardModifier.NoModifier)
    drag_viewport(session, model, Qt.KeyboardModifier.ShiftModifier)

    buttons["Show Interface Figure"].click()
    assert state.interfaces[model.atomspec] is interface
    check_interface_colours(model, interface, "interface-focus")

    chooser = panel._figure_preset_combo
    chooser.setCurrentIndex(chooser.findData("flat-outline"))
    panel._label_override.setChecked(True)
    panel._label_count.setValue(1)
    buttons["Characterise Interface"].click()
    check_interface_colours(model, state.interfaces[model.atomspec], "flat-outline")
    assert sorted(label.object.chain_id for label in labels_model(model).labels()) == ["A", "B"]
    print(f"Interface colouring, rotation and pan verified on {len(interface.contacts)} contacts")


verify_characterise(session)  # noqa: F821 - ChimeraX provides the session
