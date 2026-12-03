"""Run with ChimeraX's runscript in a fresh GUI session with the bundle installed."""

from itertools import combinations
from pathlib import Path

from chimerax.core.commands import run
from chimerax.molcompose.adapters.renderer import INTERACTION_COLORS
from chimerax.molcompose.commands import cmd_interactions, cmd_interface, interface_overlay_groups
from chimerax.molcompose.ui.tool import CUSTOM_KEY, MolComposeTool, _WrappingGrid
from Qt.QtCore import QPoint, QRect, Qt
from Qt.QtGui import QTextCursor
from Qt.QtWidgets import (
    QAbstractButton,
    QApplication,
    QComboBox,
    QDockWidget,
    QLabel,
    QPushButton,
    QSpinBox,
)


def bounds(widget, parent):
    return QRect(widget.mapTo(parent, QPoint()), widget.size())


def populate_agent(panel):
    token = "fixture_0123456789" * 16
    path = "/nonexistent/" + token
    panel._agent_settings_cache = None
    panel._agent_combo.setCurrentIndex(panel._agent_combo.findData(CUSTOM_KEY))
    panel._server_executable = "/nonexistent/molcompose-mcp"
    panel._agent_path.setText(path)
    panel._agent_arguments.setText(f"--fixture={token} {{prompt}}")
    panel._set_agent_setup_visible(True)
    panel._set_setup_prompt_visible(True)
    panel._set_chat_details_visible(True)
    transcript = "\n".join(f"{i}: {token}" for i in range(40))
    panel._append_chat(transcript)
    panel._append_chat_detail(transcript)
    panel._chat_run_status.setPlainText(f"Could not launch {path}")
    panel._recipe_log = lambda: [{"command": f"molcompose report {path}.json", "source": "agent"}]
    panel._report_agent_commands()
    panel._chat_input.insertPlainText(f"Check {token}")


def check_agent_text(panel, page):
    inner = page.widget()
    for field in (panel._agent_path, panel._agent_arguments):
        page.ensureWidgetVisible(field)
        field.setFocus()
        field.selectAll()
        assert field.selectedText() == field.text() and field.isEnabled()
        field.setCursorPosition(len(field.text()))
        QApplication.processEvents()
        assert field.cursorRect().intersects(field.rect())
    assert not panel._chat_input.isReadOnly()
    for field in (panel._agent_status, panel._agent_verified, panel._chat_run_status,
                  panel._chat_log, panel._chat_details, panel._chat_input, panel._setup_prompt):
        x = field.mapTo(inner, QPoint()).x()
        assert 0 <= x < x + field.width() <= inner.width()
        field.selectAll()
        assert field.createMimeDataFromSelection().text() == field.toPlainText()
        field.moveCursor(QTextCursor.MoveOperation.End)
        assert field.cursorRect().intersects(field.viewport().rect())
        assert field.horizontalScrollBar().maximum() == 0
        assert field.verticalScrollBar().maximum() > 0


def verify_layout(session):
    sample = Path(__file__).resolve().parents[2] / "examples/data/derf7-binder2/inputs"
    model, = run(session, f'open "{sample / "derf7_binder2_template_free_model.cif"}"')
    run(session, "ui tool show MolCompose")
    panel, = session.tools.find_by_class(MolComposeTool)
    model.name = "unrelaxed_" + "A" * 50 + "_seed_100_model_938095.cif"
    panel._model_button.value = model
    panel._refresh_chains()
    populate_agent(panel)
    cmd_interface(session, "A", "B", model=model)
    contacts = cmd_interactions(session, model=model)
    assert contacts
    assert any(group.num_pseudobonds for group in interface_overlay_groups(model).values())
    # Model and selection widgets deliver queued notifications in the GUI event loop.
    for _ in range(3):
        QApplication.processEvents()
    panel._set_chips(dict.fromkeys(INTERACTION_COLORS, 123))
    panel._set_tile_value("kd", 1e-9)
    panel._describe_dockq({"dockq_capri": "medium"})
    tabs = panel._tabs
    container = tabs.parentWidget()
    dock = container
    while dock is not None and not isinstance(dock, QDockWidget):
        dock = dock.parentWidget()
    assert dock is not None
    if dock.isFloating():
        dock.setFloating(False)
    panel._on_resolve_prediction_files()
    assert model.name in panel._model_summary.toolTip()
    assert any(model.name in action.text() for action in panel._model_button.menu().actions())
    table = panel._results_table
    panel._populate_interaction_table(contacts)
    for column in range(3):
        item = table.item(0, column)
        assert item.toolTip() == item.text()
    for row, suffix in enumerate(("confidences.json", "summary_confidences.json")):
        path = sample / f"derf7_binder2_template_free_{suffix}"
        assert str(path) in panel._file_table.item(row, 0).toolTip()

    for width in (220, 240, 260, 300, 540, 240):
        dock.window().resizeDocks([dock], [width], Qt.Orientation.Horizontal)
        for index, (_, name) in enumerate(panel.TABS):
            tabs.setCurrentIndex(index)
            for _ in range(3):
                QApplication.processEvents()
            assert dock.width() == container.width() == width
            bar = tabs.tabBar()
            for tab in range(tabs.count()):
                assert bar.rect().contains(bar.tabRect(tab)), (width, name, tab)
            page = tabs.currentWidget()
            inner = page.widget()
            assert inner.width() == page.viewport().width(), (
                width, name, inner.width(), page.viewport().width(), tabs.width()
            )
            assert page.horizontalScrollBar().maximum() == 0
            for kind in (QAbstractButton, QComboBox, QLabel, QSpinBox):
                for control in inner.findChildren(kind):
                    if not control.isVisibleTo(inner):
                        continue
                    if not control.objectName() and not isinstance(control, QComboBox):
                        if not getattr(control, "text", lambda: "")():
                            continue
                    x = control.mapTo(inner, QPoint()).x()
                    assert 0 <= x < x + control.width() <= inner.width(), (
                        width, name, control.objectName(), getattr(control, "text", lambda: "")(),
                        x, control.width(), inner.width()
                    )
            for grid in inner.findChildren(_WrappingGrid):
                cells = [grid.itemAt(i).geometry() for i in range(grid.count())]
                for first, second in combinations(cells, 2):
                    assert not first.intersects(second), (width, name, first, second)
            if name == "Interface":
                override = bounds(panel._label_override, inner)
                count = bounds(panel._label_count, inner)
                unit = bounds(panel._label_unit, inner)
                assert override.left() == bounds(panel._show_figure_button, inner).left()
                assert abs(count.center().y() - unit.center().y()) <= 1
                assert unit.left() > count.right()
                if width == 540:
                    assert count.left() >= override.right() + 6
                    assert abs(override.center().y() - count.center().y()) <= 1
                    panel._label_override.click()
                    assert panel._label_count.isEnabled() and panel._label_unit.isEnabled()
                    panel._label_override.click()
                    assert not panel._label_count.isEnabled()
                elif width <= 260:
                    assert count.left() == override.left() and count.top() > override.bottom()
                assert panel._label_unit.isEnabled() == panel._label_override.isChecked()
                table.horizontalScrollBar().setValue(table.horizontalScrollBar().maximum())
                assert table.columnViewportPosition(2) < table.viewport().width()
                assert table.columnViewportPosition(2) + table.columnWidth(2) > 0, (
                    table.columnCount(), table.columnViewportPosition(2), table.columnWidth(2),
                    table.horizontalScrollBar().maximum(), panel._table_mode
                )
                if width <= 300:
                    assert table.horizontalScrollBar().maximum() > 0
            if name == "Export":
                same_row = panel._print_size_combo.y() == panel._dpi_combo.y()
                assert same_row == (width == 540)
                match, = (b for b in inner.findChildren(QPushButton) if b.text() == "Match window")
                width_spin, height_spin = panel._width_spin, panel._height_spin
                fields_top = bounds(width_spin.parentWidget(), inner).top()
                assert bounds(match, inner).bottom() < fields_top
                if width == 540:
                    assert bounds(width_spin, inner).top() == bounds(height_spin, inner).top()
                    assert abs(width_spin.width() - height_spin.width()) <= 1
                    view_width, view_height = session.main_view.window_size
                    height_spin.setValue(1)
                    match.click()
                    expected_height = round(width_spin.value() * view_height / view_width)
                    assert height_spin.value() == expected_height
            if name == "Agent":
                assert panel._bridge_snippet.wordWrap()
                if width <= 260:
                    check_agent_text(panel, page)
    print("MolCompose four-tab narrow/wide layout checks passed")


verify_layout(session)  # noqa: F821 - ChimeraX runscript supplies the current session
