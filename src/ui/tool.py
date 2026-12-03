"""Docked Qt panel: a thin, tabbed client over the canonical molcompose commands."""

import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

from chimerax.atomic import Residue
from chimerax.atomic.widgets import AtomicStructureMenuButton
from chimerax.core.tools import ToolInstance
from chimerax.ui import MainToolWindow
from Qt.QtCore import QProcess, QSize, Qt, Signal
from Qt.QtGui import QIcon
from Qt.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..adapters.exporter import COLUMN_MM, MM_PER_INCH, ExportOptions, pixels_for, quote_path
from ..adapters.model_context import (
    bfactor_limits,
    experimental_method,
    model_ref,
    plddt_values,
    structure_stem,
)
from ..adapters.renderer import (
    INTERACTION_COLORS,
    SURFACE_COLOR,
    SURFACE_TRANSPARENCY,
    compact_residue_spec,
)
from ..core.agent_cli import (
    CUSTOM_AGENT,
    CUSTOM_KEY,
    DEFAULT_CHIMERAX_URL,
    custom_agent,
    find_agents,
    get_agent,
    interactive_command,
    locate,
    readiness,
    write_mcp_config,
)
from ..core.agent_process import terminate_process_tree
from ..core.agent_session import (
    TurnContext,
    TurnLifecycle,
    adapter_for,
    conversation_for,
    redact_sensitive_text,
)
from ..core.blocks import KINDS as BLOCK_KINDS
from ..core.blocks import LABELS as BLOCK_LABELS
from ..core.confidence import build_report
from ..core.presets import BODY_GREY, PRESETS, get_preset, grouped_presets
from ..core.report import is_agent

# Narrow enough to dock beside the graphics window without the cards
# collapsing. Everything inside has to survive this width, which is why the
# button rows wrap rather than run off the edge.
MINIMUM_PANEL_WIDTH = 220

# ChimeraX's own scheme for bundle documentation: the page that shipped with
# this install, not a URL that can go stale or need a network.
# What the presets draw their key at. The panel starts here so that an
# untouched export sends no keyFontSize at all and behaves exactly as before.
DEFAULT_KEY_FONT = 42

HELP_PAGE = "help:user/tools/molcompose.html"

_TARGETS = ("model", "interface", "faceon", "openbook")
_CRITERIA = ("heavy", "cbeta", "vdw")
PREDICTOR_LABELS = {
    "generic": "Detect automatically",
    "alphafold3": "AlphaFold 3",
    "alphafold-server": "AlphaFold Server",
    "alphafold-db": "AlphaFold DB",
    "af2-multimer": "AlphaFold 2 Multimer",
    "protenix": "Protenix",
    "mol-1": "Mol-1",
    "opendde": "OpenDDE",
    "esmfold2": "ESMFold2 (Fast / Full)",
    "boltz": "Boltz / Boltz-2",
    "colabfold": "ColabFold",
    "chai": "Chai-1",
}
_CRITERION_DEFAULT_CUTOFF = {"heavy": 4.5, "cbeta": 8.0, "vdw": -0.4}
_AGENT_BRIDGE_POLL_MS = 100
_AGENT_BRIDGE_MAX_POLLS = 20


def _classify_structure(method, values) -> tuple[str, str]:
    """Classify the B-factor field before the panel offers confidence controls."""
    if method:
        return (
            "experimental",
            f"Experimental structure ({method}) — its B-factors are temperature "
            "factors, not confidence, so no confidence metric applies.",
        )
    try:
        build_report(values)
    except ValueError as error:
        return "unknown", f"Confidence unavailable — {error}."
    return (
        "predicted",
        "Predicted model — pLDDT read from the B-factor column. ipSAE, "
        "pDockQ2, LIS and ipTM additionally need the prediction's own files "
        "(Interface tab).",
    )

# One deliberate theme: porcelain surfaces, indigo accent, soft indigo tints.
_PANEL_QSS = """
QWidget#content { background: #F1F2F7; }
QScrollArea { border: none; background: #F1F2F7; }
QTabWidget::pane { border: none; padding-top: 10px; }
QTabBar { qproperty-drawBase: 0; background: #F1F2F7; }
QTabBar::tab {
    border: none;
    border-radius: 16px;
    padding: 8px 16px;
    margin: 2px 3px;
    background: #F1F2F7;
    color: #5d6068;
}
QTabBar::tab:selected { background: #4F46E5; color: white; font-weight: 600; }
QTabBar::tab:hover:!selected { background: #ECEEF6; }
QWidget#card {
    background: white;
    border: 1px solid #E7E9F0;
    border-radius: 12px;
}
QLabel#cardTitle { font-weight: 700; font-size: 14px; color: #2f323a; }
QPushButton {
    border: none;
    border-radius: 9px;
    padding: 9px 14px;
    background: #EEF1F8;
    color: #3a3d45;
    font-weight: 500;
}
QPushButton:hover { background: #E3E7F2; }
QPushButton:pressed { background: #D6DBEA; }
QPushButton#primary { background: #4F46E5; color: white; font-weight: 600; }
QPushButton#primary:hover { background: #4338CA; }
QPushButton#tonal { background: #EEF2FF; color: #4F46E5; font-weight: 600; }
QPushButton#tonal:hover { background: #E0E7FF; }
QPushButton#lighting:checked { background: #182C33; color: white; font-weight: 600; }
/* Disabled has to *look* disabled. Without these rules a tonal button kept
   its indigo-on-lavender emphasis when disabled, so a pLDDT button on a
   crystal structure read as highlighted-and-broken rather than as
   not-applicable — the exact opposite of what disabling it was for. */
QPushButton:disabled { background: #F3F4F8; color: #BDC0CB; }
QPushButton#primary:disabled { background: #CBCDEA; color: #F5F5FB; }
QPushButton#tonal:disabled { background: #F3F4F8; color: #BDC0CB; }
QListWidget, QTableWidget {
    border: none;
    background: #FAFBFE;
    border-radius: 8px;
    alternate-background-color: #F1F3F9;
    color: #2f323a;
    gridline-color: #E8EAF1;
    outline: none;
}
QListWidget::item, QTableWidget::item {
    color: #2f323a;
    padding: 4px 6px;
    border: none;
}
QListWidget::item:selected, QTableWidget::item:selected {
    background: #E0E7FF;
    color: #312E81;
}
QListWidget::item:hover, QTableWidget::item:hover { background: #EEF1F8; }
QTableCornerButton::section { background: #F7F8FC; border: none; }
/* The header widget itself, not just its sections. Sections are styled below,
   but the strip past the last one is painted by the header, and with no rule
   for it that strip came out solid black — a dark block sitting in the
   results table, visible in the panel and in any screenshot of it. */
QHeaderView { background: #F7F8FC; border: none; }
QHeaderView::section {
    background: #F7F8FC;
    border: none;
    font-weight: 600;
    font-size: 11px;
    color: #8A8D96;
    padding: 4px 6px;
}
/* QLineEdit had no rule at all, so the executable and argument fields fell
   back to a platform default that painted them as solid black bars with the
   path in white — unreadable, and the same class of omission as the
   QHeaderView strip below. They are text inputs like the combos above, so
   they are styled like them. */
QLineEdit {
    border: 1px solid #E2E4EC;
    border-radius: 8px;
    padding: 6px 9px;
    background: white;
    color: #2f323a;
    selection-background-color: #E0E7FF;
    selection-color: #312E81;
    min-height: 18px;
}
QLineEdit:focus { border: 1px solid #4F46E5; }
/* Disabled means "this is what will run, and it is not yours to edit here" —
   the built-in argument templates. It has to read as inert, not as broken. */
QLineEdit:disabled { background: #F6F7FA; color: #8A8D96; border: 1px solid #EAECF3; }
QLineEdit::placeholder { color: #A9ACB6; }
QComboBox, QDoubleSpinBox, QSpinBox {
    border: 1px solid #E2E4EC;
    border-radius: 8px;
    padding: 6px 9px;
    background: white;
    color: #2f323a;
    min-height: 18px;
}
QComboBox::item { color: #2f323a; }
QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus { border: 1px solid #4F46E5; }
QAbstractSpinBox { padding-right: 20px; color: #2f323a; }
QAbstractSpinBox:disabled { color: #9094A1; background: #F6F7FA; }
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {
    subcontrol-origin: border;
    width: 18px;
    right: 2px;
    border: none;
    background: transparent;
}
QAbstractSpinBox::up-button { subcontrol-position: top right; }
QAbstractSpinBox::down-button { subcontrol-position: bottom right; }
QAbstractSpinBox::up-arrow {
    image: url(:/qt-project.org/styles/commonstyle/images/arrow-up-16.png);
    width: 8px; height: 8px;
}
QAbstractSpinBox::down-arrow {
    image: url(:/qt-project.org/styles/commonstyle/images/arrow-down-16.png);
    width: 8px; height: 8px;
}
QComboBox::drop-down { border: none; width: 24px; }
QComboBox::down-arrow {
    image: url(:/qt-project.org/styles/commonstyle/images/arrow-down-16.png);
    width: 12px;
    height: 12px;
}
QComboBox QAbstractItemView {
    background: white;
    border: 1px solid #DDE0EA;
    border-radius: 8px;
    padding: 4px;
    color: #2f323a;
    selection-background-color: #EEF2FF;
    selection-color: #312E81;
    outline: none;
}
/* A checkbox draws its own label, and this rule set the spacing and nothing
   else — so the text alone fell through to the system palette while every
   card behind it stayed porcelain white. On macOS in dark mode that palette
   makes it white, and the labels disappear: "Transparent background", "Also
   save the command recipe", "Semi-transparent interface surface" and
   "Override the preset" were all invisible after dark, and readable again in
   the morning. This theme paints its own backgrounds unconditionally, so it
   has to paint its own text unconditionally too. */
QCheckBox { spacing: 6px; color: #2f323a; }
QCheckBox:disabled { color: #A9ACB6; }
QLabel#sectionTitle { font-weight: 600; font-size: 11px; color: #8A8D96; }
QLabel#hint { color: #7c7f88; font-size: 12px; }
QLabel#blockName { color: #2f323a; font-size: 12px; }
QLabel#blockSpec { color: #9296a0; font-size: 11px; font-family: Menlo, monospace; }
QLabel#blockCount { color: #7c7f88; font-size: 11px; }
QPushButton#swatch { border: 1px solid #C7CAD4; border-radius: 4px; padding: 0; }
QPushButton#rowAction {
    background: #F4F5FA; color: #4F46E5; border: none;
    border-radius: 6px; padding: 4px 10px; font-size: 11px; font-weight: 600;
}
QPushButton#rowAction:hover { background: #EEF2FF; }
QPushButton#rowAction:disabled { background: #F7F8FB; color: #BFC2CC; }
QLabel#chipClickable { padding: 3px 8px; border-radius: 6px; font-size: 11px; }
QWidget#tile {
    background: #F7F8FC;
    border: 1px solid #EAECF3;
    border-radius: 10px;
}
QWidget#tileActive {
    background: #EEF2FF;
    border: 1px solid #C7D2FE;
    border-radius: 10px;
}
/* A metric this structure can never produce. Dashed border and washed-out
   text, so "not applicable here" and "not computed yet" stop looking alike. */
QWidget#tileMuted {
    background: #F6F7FA;
    border: 1px dashed #DCDEE8;
    border-radius: 10px;
}
QWidget#tileMuted QLabel#tileValue { color: #C6C9D3; }
QWidget#tileMuted QLabel#tileCaption { color: #C6C9D3; }
QLabel#tileValue { font-size: 16px; font-weight: 700; color: #312E81; }
QLabel#tileCaption {
    font-size: 10px; font-weight: 600; color: #8A8D96; letter-spacing: 0.4px;
}
QLabel#metric {
    font-weight: 600;
    color: #312E81;
    background: #EEF2FF;
    border-radius: 8px;
    padding: 8px 10px;
}
QPlainTextEdit#status {
    color: #312E81;
    background: #EEF2FF;
    border: none;
    border-radius: 8px;
    padding: 0px 5px;
}
QPlainTextEdit#status[error="true"] {
    color: #B42318;
    background: #FEF3F2;
}
QPlainTextEdit#chatLog {
    background: white;
    color: #2F323A;
    border: 1px solid #E2E4EC;
    border-radius: 10px;
    padding: 10px;
    font-size: 12px;
}
QPlainTextEdit#chatDetails {
    background: #1F2430;
    color: #D9DCE3;
    border: none;
    border-radius: 10px;
    padding: 10px;
    /* Menlo only, plus the generic. Naming Consolas — a Windows font — made Qt
       populate its whole font-family alias table looking for it, which it
       reports as "Populating font family aliases took 263 ms" on every
       launch. The generic keyword covers the platforms Menlo is missing on. */
    font-family: Menlo, monospace;
    font-size: 12px;
}
QPlainTextEdit#agentRunStatus {
    color: #4F46E5;
    background: #EEF2FF;
    border-radius: 8px;
    padding: 7px 10px;
    font-weight: 600;
}
QPlainTextEdit#agentVerified {
    color: #166534;
    background: #F0FDF4;
    border: 1px solid #BBF7D0;
    border-radius: 8px;
    padding: 8px 10px;
}
QPlainTextEdit#agentUnverified {
    color: #92400E;
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-radius: 8px;
    padding: 8px 10px;
}
QPlainTextEdit#chatInput {
    background: white;
    border: 1px solid #E2E4EC;
    border-radius: 8px;
    padding: 8px;
    color: #2f323a;
    font-size: 12px;
}
/* The agent tab's status strip: which CLI, whether the bridge is up. A muted
   line rather than a heading, because it reports rather than instructs — the
   same weight as the print-size hint on the Export card. */
QPlainTextEdit#agentStatus {
    color: #5d6068;
    background: #F7F8FC;
    border: 1px solid #EAECF3;
    border-radius: 8px;
    padding: 7px 10px;
    font-size: 12px;
}
QPlainTextEdit#agentStatusWarn {
    color: #92400E;
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-radius: 8px;
    padding: 7px 10px;
    font-size: 12px;
}
/* Suggestion chips. The examples used to be a fourteen-line blockquote that
   owned the tab; these carry the same content and put it into the input. */
QPushButton#suggest {
    background: #F4F5FA;
    color: #4F46E5;
    border: 1px solid #E7E9F0;
    border-radius: 14px;
    padding: 6px 12px;
    font-size: 11px;
    font-weight: 600;
    text-align: left;
}
QPushButton#suggest:hover { background: #EEF2FF; border: 1px solid #C7D2FE; }
/* The disclosure that hides the executable path and argument template. */
QPushButton#disclosure {
    background: transparent;
    color: #8A8D96;
    border: none;
    padding: 4px 0;
    font-size: 11px;
    font-weight: 600;
    text-align: left;
}
QPushButton#disclosure:hover { color: #4F46E5; background: transparent; }
QLabel#examples {
    background: #F7F8FC;
    border-left: 3px solid #4F46E5;
    border-radius: 6px;
    padding: 12px 14px;
    color: #3c3f47;
    font-size: 12px;
}
QLabel#code, QPlainTextEdit#code {
    /* Menlo only, plus the generic. Naming Consolas — a Windows font — made Qt
       populate its whole font-family alias table looking for it, which it
       reports as "Populating font family aliases took 263 ms" on every
       launch. The generic keyword covers the platforms Menlo is missing on. */
    font-family: Menlo, monospace;
    font-size: 12px;
    background: #1F2430;
    color: #D9DCE3;
    border-radius: 10px;
    padding: 12px;
}
"""


def _validated_model_spec(model_spec: str) -> str:
    if not model_spec.startswith("#"):
        raise ValueError(f"model spec must start with '#': {model_spec}")
    return model_spec


def _validated_chain_group(chain_ids) -> str:
    validated = []
    for chain_id in chain_ids:
        if not chain_id or "," in chain_id or any(ch.isspace() for ch in chain_id):
            raise ValueError(f"invalid chain ID: {chain_id!r}")
        validated.append(chain_id)
    if not validated:
        raise ValueError("a chain group needs at least one chain ID")
    return ",".join(validated)


def _bool_text(value: bool) -> str:
    return "true" if value else "false"


def style_command(model_spec: str, preset_slug: str, labels: int | None = None) -> str:
    """`labels` overrides how many residues per side the preset labels.

    None leaves the preset's own count, which differs between presets for
    historical reasons — two for the tight close-up, three for the near view,
    none for the metric carriers.
    """
    if preset_slug not in PRESETS:
        raise ValueError(f"unknown MolCompose preset: {preset_slug}")
    command = f"molcompose style {preset_slug} model {_validated_model_spec(model_spec)}"
    if labels is not None:
        if labels < 0:
            raise ValueError("labels must be 0 or more")
        command += f" labels {labels}"
    return command


def interface_command(
    model_spec: str, group_a, group_b, distance: float, criterion: str = "heavy"
) -> str:
    if criterion not in _CRITERIA:
        raise ValueError(
            f"interface criterion must be one of {', '.join(_CRITERIA)}: {criterion}"
        )
    spec = _validated_model_spec(model_spec)
    a_text = _validated_chain_group(group_a)
    b_text = _validated_chain_group(group_b)
    command = f"molcompose interface {a_text} {b_text} model {spec} distance {distance:g}"
    if criterion != "heavy":
        command += f" criterion {criterion}"
    return command


def focus_command(model_spec: str, target: str) -> str:
    if target not in _TARGETS:
        raise ValueError(
            f"focus target must be one of {', '.join(_TARGETS)}: {target}"
        )
    return f"molcompose focus target {target} model {_validated_model_spec(model_spec)}"


def export_command(  # noqa: PLR0913 - one keyword per export option
    path,
    width: int,
    height: int,
    supersample: int,
    transparent: bool,
    save_session: bool,
    overwrite: bool,
    dpi: int = 300,
    save_recipe: bool = False,
    key_font_size: int | None = None,
) -> str:
    return (
        f"molcompose export {quote_path(path)} width {width} height {height} "
        f"supersample {supersample} transparent {_bool_text(transparent)} "
        f"saveSession {_bool_text(save_session)} overwrite {_bool_text(overwrite)} "
        f"dpi {dpi} saveRecipe {_bool_text(save_recipe)}"
        + (f" keyFontSize {key_font_size}" if key_font_size is not None else "")
    )


def seqcolor_command(model_spec: str, source: str, path=None,
                     load: bool = True) -> str:
    """Export the per-residue colouring as SCF for the Sequence Viewer."""
    command = "molcompose seqcolor"
    if path:
        command += f" {quote_path(path)}"
    command += f" model {_validated_model_spec(model_spec)} source {source}"
    if not load:
        command += " load false"
    return command


def hbonds_command(model_spec: str, off: bool = False) -> str:
    command = f"molcompose hbonds model {_validated_model_spec(model_spec)}"
    if off:
        command += " off true"
    return command


def contacts_command(model_spec: str, off: bool = False) -> str:
    command = f"molcompose contacts model {_validated_model_spec(model_spec)}"
    if off:
        command += " off true"
    return command


def hotspots_command(model_spec: str, min_area: float = 10.0, top: int = 0) -> str:
    command = f"molcompose hotspots model {_validated_model_spec(model_spec)}"
    if min_area != 10.0:
        command += f" minArea {min_area:g}"
    if top:
        command += f" top {top}"
    return command


def dockq_command(model_spec: str, reference_spec: str, chain_map: str = "") -> str:
    reference = _validated_model_spec(reference_spec)
    command = f"molcompose dockq {reference} model {_validated_model_spec(model_spec)}"
    if chain_map:
        command += f" chainMap {chain_map}"
    return command


# Kept in step with COLOR_METRICS in commands.py. It was ("ddg", "dsasa")
# while the panel offered a pLDDT button, so the button raised on every click.
STRUCTURE_COLOR_HINTS = {
    "hydrophobicity": "Colour protein residues on the fixed Kyte–Doolittle hydropathy scale.",
    "secondary": "Colour protein residues by helix, strand or coil.",
}
COLOR_METRICS = ("plddt", "ddg", "dsasa", "bfactor", "mmpbsa", "rmsf", *STRUCTURE_COLOR_HINTS)
# What each metric is called, and in what unit, where the panel reports it.
# Every entry of COLOR_METRICS needs one; a drift test asserts that, because
# the conditional this replaced mislabelled a B-factor map as buried area the
# moment a fourth metric existed.
# How each result tile writes its number. One table, because the same format
# strings were repeated across three handlers — `f"{area:.0f}"` in the buried
# area, characterise and hot-spot paths — and a fourth caller now reads the same
# values back out of session state. Two places formatting one tile is how a
# B-factor map came to be labelled "buried area".
TILE_FORMATS = {
    "bsa": "{:.0f}",
    "pdockq": "{:.3f}",
    "plddt": "{:.1f}",
    "iplddt": "{:.1f}",
    "ptm": "{:.3f}",
    "pae": "{:.2f}",
    "lis": "{:.3f}",
    "dg": "{:.2f}",
    "kd": "{:.1e}",
    "dockq": "{:.3f}",
    "ipsae": "{:.3f}",
    "pdockq2": "{:.3f}",
    "iptm": "{:.3f}",
}

METRIC_LABELS = {
    "plddt": "pLDDT",
    "ddg": "ΔΔG (kcal/mol)",
    "dsasa": "buried area (Å²)",
    "bfactor": "B-factor (Å²)",
    # Named for what it is rather than for the method, because the panel puts
    # it beside ΔΔG and the two are opposite in sign: this one is negative
    # where a residue contributes.
    "mmpbsa": "End-point energy contribution (kcal/mol)",
    "rmsf": "RMS fluctuation (Å)",
    "hydrophobicity": "Hydrophobicity",
    "secondary": "Secondary structure",
}


def _appearance_groups(kind: str | None, has_interface: bool) -> dict[str, list[tuple[str, str]]]:
    if kind is None:
        return {}
    colours = []
    if kind == "predicted":
        colours.append(("pLDDT", "plddt"))
    elif kind == "experimental":
        colours.append(("B-factor", "bfactor"))
    colours.extend((METRIC_LABELS[metric], metric) for metric in STRUCTURE_COLOR_HINTS)
    groups = {"Residue colour": colours}
    for heading, presets in grouped_presets().items():
        choices = [
            (preset.display_name, preset.slug) for preset in presets
            if (not preset.confidence_coloring or kind == "predicted")
            and (not preset.requires_interface or has_interface)
        ]
        if choices:
            groups[heading] = choices
    return groups


def color_by_command(model_spec: str, metric: str, scope: str | None = None) -> str:
    if metric not in COLOR_METRICS:
        raise ValueError(
            f"colour metric must be one of {', '.join(COLOR_METRICS)}: {metric}"
        )
    if scope not in (None, "interface", "all"):
        raise ValueError(f"scope must be interface or all: {scope}")
    command = f"molcompose color by {metric} model {_validated_model_spec(model_spec)}"
    if (scope == "all" and metric in ("ddg", "rmsf", "mmpbsa")) or (
        scope == "interface" and metric in STRUCTURE_COLOR_HINTS
    ):
        command += f" scope {scope}"
    return command


def ddg_command(model_spec: str, path, statistic: str = "min") -> str:
    command = (
        f"molcompose ddg {quote_path(path)} model {_validated_model_spec(model_spec)}"
    )
    if statistic != "min":
        command += f" statistic {statistic}"
    return command


def energy_command(model_spec: str, path, chains: str, solvation: str = "") -> str:
    """`chains` is not optional and not defaulted — see cmd_energy.

    `solvation` is needed only when the run computed both GB and PB, which
    writes the decomposition twice. The panel asks before calling rather than
    letting the load fail: the refusal is correct but only useful to someone
    who can then choose, and the panel had no control that let them.
    """
    command = (
        f"molcompose energy {quote_path(path)} chains {chains} "
        f"model {_validated_model_spec(model_spec)}"
    )
    if solvation:
        command += f" solvation {solvation}"
    return command


def flexibility_command(model_spec: str, path, chains: str | None = None) -> str:
    command = f"molcompose flexibility {quote_path(path)}"
    if chains:
        command += f" chains {chains}"
    return f"{command} model {_validated_model_spec(model_spec)}"


def report_command(path, fmt: str = "", *, model_spec: str | None = None) -> str:
    command = f"molcompose report {quote_path(path)}"
    if model_spec:
        command += f" model {_validated_model_spec(model_spec)}"
    if fmt:
        command += f" format {fmt}"
    return command


def affinity_command(model_spec: str, temperature: float = 25.0) -> str:
    command = f"molcompose affinity model {_validated_model_spec(model_spec)}"
    if temperature != 25.0:
        command += f" temperature {temperature:g}"
    return command


def characterise_command(
    model_spec: str, group_a, group_b, distance: float, criterion: str = "heavy",
    style: bool = True, pae_file: str = "", summary_file: str = "", predictor: str = "generic",
) -> str:
    if criterion not in _CRITERIA:
        raise ValueError(
            f"interface criterion must be one of {', '.join(_CRITERIA)}: {criterion}"
        )
    spec = _validated_model_spec(model_spec)
    a_text = _validated_chain_group(group_a)
    b_text = _validated_chain_group(group_b)
    command = (
        f"molcompose characterise {a_text} {b_text} model {spec} distance {distance:g}"
    )
    if criterion != "heavy":
        command += f" criterion {criterion}"
    if not style:
        command += " style false"
    if predictor not in PREDICTOR_LABELS:
        raise ValueError(f"unknown predictor: {predictor}")
    if predictor != "generic":
        command += f" predictor {predictor}"
    # A file the user chose by hand travels with the run. Without this the
    # panel found the file, showed it in the table, and then characterised
    # without it — the numbers a user pressed the button to update did not.
    if pae_file:
        command += f" paeFile {quote_path(pae_file)}"
    if summary_file:
        command += f" summaryFile {quote_path(summary_file)}"
    return command


def interactions_command(model_spec: str, types: str = "", off: bool = False) -> str:
    command = f"molcompose interactions model {_validated_model_spec(model_spec)}"
    if types:
        command += f" types {types}"
    if off:
        command += " off true"
    return command


def reset_command(model_spec: str) -> str:
    return f"molcompose reset model {_validated_model_spec(model_spec)}"


def _section(text: str) -> QLabel:
    label = QLabel(text.upper())
    label.setObjectName("sectionTitle")
    label.setWordWrap(True)
    return label


def _table_item(text: str, tooltip: str | None = None) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    item.setToolTip(tooltip or text)
    return item


class _PredictionFileTable(QTableWidget):
    def fit_filename_column(self):
        if self.rowCount():
            limit = self.viewport().width() * 3 // 5
            self.setColumnWidth(0, min(self.sizeHintForColumn(0), limit))

    def resizeEvent(self, event):  # noqa: N802 - Qt naming
        super().resizeEvent(event)
        self.fit_filename_column()


def _data_table(headers, max_height: int, table_type=QTableWidget) -> QTableWidget:
    table = table_type(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    table.setWordWrap(False)
    table.setMaximumHeight(max_height)
    table.verticalHeader().hide()
    table.horizontalHeader().setHighlightSections(False)
    table.horizontalHeader().setStretchLastSection(True)
    return table


def _hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("hint")
    label.setWordWrap(True)
    return label


def _short_name(name: str, limit: int = 48) -> str:
    """A file name that fits, with the middle taken out rather than the end.

    ColabFold writes names like
    `1brs_unrelaxed_rank_001_alphafold2_multimer_v3_model_1_seed_2066.pdb`,
    68 characters, and the header carrying it stretched the whole panel to
    fit. What has to survive is what tells one of five models from another —
    the rank at the front, the model and seed at the back — so the middle goes
    and both ends stay. The limit is set where that name keeps `rank_001` and
    `model_1_seed_2066`; the engine and version in between are the same across
    the five. The full name is the widget's tooltip either way.
    """
    if len(name) <= limit:
        return name
    keep = limit - 1
    head = keep // 2
    return f"{name[:head]}…{name[-(keep - head):]}"


class _StructureMenuButton(AtomicStructureMenuButton):
    """Elide only the painted caption. ChimeraX matches menu items by their full text."""

    def __init__(self, session):
        super().__init__(session)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def minimumSizeHint(self):  # noqa: N802
        size = super().minimumSizeHint()
        size.setWidth(min(size.width(), 140))
        return size

    def paintEvent(self, event):  # noqa: N802
        from Qt.QtWidgets import QStyle, QStyleOptionButton, QStylePainter

        option = QStyleOptionButton()
        self.initStyleOption(option)
        style = self.style()
        contents = style.subElementRect(QStyle.SubElement.SE_PushButtonContents, option, self)
        indicator = style.pixelMetric(QStyle.PixelMetric.PM_MenuButtonIndicator, option, self)
        option.text = self.fontMetrics().elidedText(
            self.text(), Qt.TextElideMode.ElideMiddle, max(0, contents.width() - indicator)
        )
        painter = QStylePainter(self)
        painter.drawControl(QStyle.ControlElement.CE_PushButton, option)


class _DockComboBox(QComboBox):
    """Let the closed field shrink while the popup keeps every choice legible."""

    def minimumSizeHint(self):  # noqa: N802
        size = super().minimumSizeHint()
        size.setWidth(min(size.width(), 90))
        return size

    def showPopup(self):  # noqa: N802
        metrics = self.fontMetrics()
        longest = max((metrics.horizontalAdvance(self.itemText(i)) for i in range(self.count())),
                      default=0)
        self.view().setMinimumWidth(longest + 40)
        super().showPopup()

    def event(self, event):
        from Qt.QtCore import QEvent

        if event.type() == QEvent.Type.ToolTip:
            text = self.currentText()
            if self.fontMetrics().horizontalAdvance(text) + 36 > self.width():
                from Qt.QtWidgets import QToolTip

                details = self.toolTip()
                tip = f"{text}\n{details}" if details else text
                QToolTip.showText(event.globalPos(), tip, self)
                return True
        return super().event(event)


class _PanelTabs(QTabWidget):
    """Keep all four text labels in view on a narrow dock."""

    def resizeEvent(self, event):  # noqa: N802
        container = self.parentWidget()
        width = container.width() if container is not None else self.width()
        compact = width < 440
        narrow = width < 300
        if (compact, narrow) == getattr(self, "_density", None):
            return super().resizeEvent(event)
        self._density = (compact, narrow)
        self.setIconSize(QSize(0, 0) if compact else QSize(18, 18))
        self.tabBar().setStyleSheet(
            "QTabBar::tab { padding: 8px 2px; margin: 2px 0; font-size: 11px; }" if narrow
            else "QTabBar::tab { padding: 8px 4px; margin: 2px 1px; }" if compact else ""
        )
        if container is not None and container.layout() is not None:
            margin = 4 if narrow else 10
            container.layout().setContentsMargins(margin, 10, margin, 10)
        for index in range(self.count()):
            page = self.widget(index)
            for card in page.findChildren(QWidget, "card"):
                margin = 6 if narrow else 14
                card.layout().setContentsMargins(margin, 12, margin, 14)
            page.widget().layout().activate()
        super().resizeEvent(event)


class _WrappingGrid(QLayout):
    """Keep controls together when they fit, then wrap into equally sized columns."""

    def __init__(self, columns=3, *, compact=False):
        super().__init__()
        self._items = []
        self._columns = columns
        self._compact = compact
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(6)

    def addItem(self, item):  # noqa: N802 - Qt layout API
        self._items.append(item)
        self.invalidate()

    def count(self):
        return len(self._items)

    def itemAt(self, index):  # noqa: N802
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index):  # noqa: N802
        if self.itemAt(index) is None:
            return None
        item = self._items.pop(index)
        self.invalidate()
        return item

    def minimumSize(self):  # noqa: N802
        size = QSize(0, 0)
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        return size

    def sizeHint(self):  # noqa: N802
        columns = min(self._columns, len(self._items))
        width = self.minimumSize().width() * columns + self.spacing() * max(0, columns - 1)
        return QSize(width, self.heightForWidth(width))

    def hasHeightForWidth(self):  # noqa: N802
        return True

    def heightForWidth(self, width):  # noqa: N802
        return self._arrange(width)

    def setGeometry(self, rect):  # noqa: N802
        super().setGeometry(rect)
        self._arrange(rect.width(), rect)

    def _arrange(self, width, rect=None):
        from Qt.QtCore import QRect

        if not self._items:
            return 0
        gap = self.spacing()
        minimum = max(1, max(item.sizeHint().width() for item in self._items))
        columns = max(1, min(self._columns, len(self._items), (width + gap) // (minimum + gap)))
        cell = max(1, (width - gap * (columns - 1)) // columns)
        y = 0
        for start in range(0, len(self._items), columns):
            row = self._items[start:start + columns]
            height = max(item.sizeHint().height() for item in row)
            if rect is not None:
                x = rect.x()
                for item in row:
                    span = min(cell, item.sizeHint().width()) if self._compact else cell
                    item.setGeometry(QRect(x, rect.y() + y, span, height))
                    x += span + gap
            y += height + gap
        return y - gap


class _BoundedText(QPlainTextEdit):
    """Selectable plain text that grows to a line limit and then scrolls."""

    def __init__(self, name, accessible_name, max_lines):
        super().__init__()
        self._max_lines = max_lines
        self.setObjectName(name)
        self.setAccessibleName(accessible_name)
        self.setReadOnly(True)
        self.setTabChangesFocus(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.document().documentLayout().documentSizeChanged.connect(self._fit_height)
        self.verticalScrollBar().rangeChanged.connect(self._fit_height)

    def _fit_height(self):
        lines = min(self._max_lines, max(1, self.document().lineCount()))
        margins = self.contentsMargins()
        padding = int(2 * self.document().documentMargin()) + margins.top() + margins.bottom()
        self.setFixedHeight(lines * self.fontMetrics().lineSpacing() + padding + 2)


class _ClickableLabel(QLabel):
    """A QLabel that reports clicks, so a legend chip can also be a control."""

    clicked = Signal()

    def mouseReleaseEvent(self, event):  # noqa: N802 - Qt naming
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


def _readable_argv(argv) -> str:
    """The command that ran, with the paths in it reduced to names.

    The flags are worth showing: `--allowedTools mcp__molcompose` is the whole
    confinement claim, and `--print` identifies the non-interactive turn mode.
    The two absolute paths are not. One is the binary, already named a line
    above by the status strip; the other is a temporary directory with a
    random suffix that differs every turn. Both put a local filesystem into
    any screenshot of this box, and neither tells the reader anything.
    """
    return " ".join(
        Path(part).name if part.startswith("/") else part for part in argv
    )


def _agent_run_status(exit_code: int, operation_count: int) -> str:
    """User-facing outcome without equating a clean exit with live analysis."""
    if exit_code != 0:
        return f"Agent failed · exit code {exit_code}"
    if operation_count == 0:
        return "Answer returned · no live operation recorded"
    noun = "operation" if operation_count == 1 else "operations"
    return f"Answer returned · {operation_count} live {noun} executed"


class MolComposeTool(ToolInstance):
    SESSION_ENDURING = True
    SESSION_SAVE = False
    help = "help:user/tools/molcompose.html"

    def __init__(self, session, tool_name):
        super().__init__(session, tool_name)
        self.tool_window = MainToolWindow(self)
        self._hbonds_shown = False
        self._contacts_shown = False
        self._interactions_shown = False
        self._spinning = False
        self._preview_selections = []
        self._table_mode = "none"
        self._last_result = None
        self._pae_path = ""
        self._summary_path = ""
        # (widget, the caption it was built with), so a tile that gains a
        # qualifier — DockQ's CAPRI class — can drop it again.
        self._tile_captions: dict[str, tuple] = {}
        self._build_ui()
        # After the widgets exist, never before: the first notification can
        # arrive while this constructor is still on the stack if something else
        # is mid-command, and the handler touches widgets.
        self._handlers = self._listen_for_state_changes()
        self.tool_window.manage("side")

    def _listen_for_state_changes(self):
        """Ask to be told when a command changes what this panel is showing.

        The panel used to learn about state only from its own clicks, so an
        interface detected at the command line — or by an agent through MCP —
        left it listing the whole-structure presets as though nothing had
        happened. Returns the handler, or None where there is no trigger set to
        register with (a session double in the tests).
        """
        from ..commands import STATE_CHANGED, ensure_state_trigger

        triggers = ensure_state_trigger(self.session)
        if triggers is None:
            return []
        wanted = [(STATE_CHANGED, self._on_state_changed)]
        # Closing the structure is not a MolCompose state change, so nothing
        # above covers it — and the result tiles hold numbers about a specific
        # structure. Without this, `close` followed by `open` left the previous
        # structure's buried area and ΔG on screen beside the new one.
        try:
            from chimerax.core.models import ADD_MODELS, REMOVE_MODELS

            wanted += [(ADD_MODELS, self._on_models_changed),
                       (REMOVE_MODELS, self._on_models_changed)]
        except ImportError:
            pass
        handlers = []
        for name, callback in wanted:
            try:
                handlers.append(triggers.add_handler(name, callback))
            except (AttributeError, KeyError, TypeError, ValueError):
                continue
        return handlers

    def delete(self):
        """Stop listening before going away.

        A handler left registered on a deleted panel is called with dead
        widgets on the next command that changes state, which fails inside
        whatever analysis sent the notification.
        """
        for handler in getattr(self, "_handlers", None) or ():
            try:
                handler.remove()
            except (AttributeError, ValueError):
                continue
        self._handlers = []
        self._clear_selection_preview()
        super().delete()

    def _on_models_changed(self, _trigger_name=None, _models=None) -> None:
        if getattr(self, "_preset_combo", None) is not None:
            self._on_state_changed()

    def _on_state_changed(self, _trigger_name=None, _model_id=None) -> None:
        """Reflect results produced in the panel, at the command line or through MCP."""
        if getattr(self, "_preset_combo", None) is None:
            return
        self._refresh_lighting_buttons()
        model = self._current_model()
        interface = self._live_interface()
        self._fill_appearance(self._appearance_kind if model else None, interface is not None)
        self._refresh_block_rows()
        self._refresh_tiles_from_state()
        # A colouring is what draws a key, so whether the key font applies
        # changes with the same events this handler already watches.
        if getattr(self, "_key_font_spin", None) is not None:
            self._update_key_font_hint()

    # -- command execution -------------------------------------------------

    def _set_status(self, text: str, *, error: bool = False) -> None:
        if bool(self._status.property("error")) != error:
            self._status.setProperty("error", error)
            self._status.style().unpolish(self._status)
            self._status.style().polish(self._status)
        self._status.setPlainText(text)
        self._status.setVisible(bool(text))

    def _run_command(self, command: str):
        from chimerax.core.commands import run
        from chimerax.core.errors import UserError

        from ..commands import recording_source

        try:
            # Attribute the command to the panel, so a report can distinguish a
            # click from a typed command without either being misreported.
            with recording_source(self.session, "panel"):
                result = run(self.session, command, log=True)
            self._set_status("")
            return result
        except UserError as error:
            self._set_status(str(error), error=True)
            return None

    def _run_quiet(self, command: str) -> bool:
        from chimerax.core.commands import run
        from chimerax.core.errors import UserError

        try:
            run(self.session, command, log=False)
        except UserError as error:
            self._set_status(str(error), error=True)
            return False
        return True

    def _current_model(self):
        return self._model_button.value

    def _current_model_spec(self):
        model = self._current_model()
        if model is None:
            self._set_status("Open a protein structure first", error=True)
            return None
        return model_ref(model).model_id

    # -- UI construction ---------------------------------------------------

    def _card(self, title: str):
        box = QWidget()
        box.setObjectName("card")
        layout = QVBoxLayout()
        layout.setSpacing(8)
        layout.setContentsMargins(14, 12, 14, 14)
        box.setLayout(layout)
        card_title = QLabel(title)
        card_title.setObjectName("cardTitle")
        layout.addWidget(card_title)
        return box, layout

    def _apply_tab_icons(self, current: int) -> None:
        """Dark icons on the unselected tabs, white on the selected one.

        Two sets rather than one neutral compromise: the selected tab is white
        on indigo and the rest are grey on the panel background, and a single
        mid-grey reads as washed out on both. Qt does not recolour an icon per
        tab state, so the swap is done here.

        Silent when the files are missing. A packaging mistake should cost the
        icons, not the panel — the tabs still have their labels.
        """
        icons = Path(__file__).resolve().parent.parent / "icons"
        for index, (name, _label) in enumerate(self.TABS):
            variant = "light" if index == current else "dark"
            icon = QIcon()
            found = False
            for size in (16, 32, 64):
                path = icons / f"{name}-{variant}-{size}.png"
                if path.is_file():
                    icon.addFile(str(path), QSize(size, size))
                    found = True
            if found:
                self._tabs.setTabIcon(index, icon)

    def _tab(self):
        """A tab that scrolls on its own.

        The scroll area used to wrap the whole tab widget instead of sitting
        inside each tab, which had three consequences in a docked side panel:
        the tab widget took the height of its tallest page, so the short pages
        ended in dead space; the panel demanded that height from the dock, so
        the ChimeraX log got squeezed out; and nothing stopped horizontal
        overflow, so a scroll bar appeared under everything.
        """
        page = QScrollArea()
        page.setWidgetResizable(True)
        page.setFrameShape(QFrame.Shape.NoFrame)
        # Vertical only. Anything too wide has to wrap or shrink; a sideways
        # scroll bar in a side panel means content the user cannot see.
        page.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        inner.setObjectName("content")
        layout = QVBoxLayout()
        layout.setSpacing(10)
        layout.setContentsMargins(2, 6, 2, 2)
        inner.setLayout(layout)
        page.setWidget(inner)
        return page, layout

    # The tab strip, and the icon file each one loads. Emoji were used here
    # until 2026-08-17, and emoji are not one picture: the same strip is Apple
    # Color Emoji on macOS, Segoe UI Emoji on Windows, and four empty boxes on a
    # Linux machine with no emoji font installed. A bundle on the Toolshed does
    # not get to choose its user's platform, so it brings its own artwork.
    TABS = (
        ("compose", "Compose"),
        ("interface", "Interface"),
        ("export", "Export"),
        ("agent", "Agent"),
    )

    def _build_ui(self) -> None:
        tabs = _PanelTabs()
        for builder, (_icon, label) in zip(
            (self._build_compose_tab, self._build_interface_tab,
             self._build_export_tab, self._build_agent_tab),
            self.TABS, strict=True,
        ):
            tabs.addTab(builder(), label)
        self._tabs = tabs
        self._apply_tab_icons(tabs.currentIndex())
        tabs.currentChanged.connect(self._apply_tab_icons)

        self._status = _BoundedText("status", "MolCompose status", max_lines=3)
        self._status.setVisible(False)

        content = QWidget()
        content.setObjectName("content")
        content.setStyleSheet(_PANEL_QSS)
        layout = QVBoxLayout()
        layout.setSpacing(10)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.addWidget(tabs, 1)
        layout.addWidget(self._status)
        content.setLayout(layout)

        # No outer scroll area: each tab scrolls itself, so the panel asks the
        # dock for a height it can actually give rather than for the tallest
        # page's worth.
        content.setMinimumWidth(MINIMUM_PANEL_WIDTH)
        outer = QVBoxLayout()
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(content)
        self.tool_window.ui_area.setLayout(outer)
        self._refresh_chains()

    def _build_compose_tab(self) -> QWidget:
        tab, layout = self._tab()

        structure_card, structure_layout = self._card("Structure")
        self._model_button = _StructureMenuButton(self.session)
        self._model_button.value_changed.connect(self._refresh_chains)
        self._model_summary = _hint("No protein model open")
        structure_layout.addWidget(self._model_button)
        structure_layout.addWidget(self._model_summary)
        layout.addWidget(structure_card)

        style_card, style_layout = self._card("Style")
        # What kind of structure this is decides which presets and which metric
        # colourings mean anything, so it is stated before either is offered.
        # Both used to be listed unconditionally, which put a pLDDT button on
        # crystal structures whose only possible outcome was a refusal.
        self._structure_kind = QLabel("Open a structure")
        self._structure_kind.setObjectName("hint")
        self._structure_kind.setWordWrap(True)
        style_layout.addWidget(self._structure_kind)

        self._appearance_kind = None
        self._preset_combo = _DockComboBox()
        style_layout.addWidget(_section("Appearance"))
        style_layout.addWidget(self._preset_combo)
        self._apply_style_button = QPushButton("Apply Style")
        self._apply_style_button.setObjectName("primary")
        self._apply_style_button.clicked.connect(self._on_apply_style)
        self._preset_combo.currentIndexChanged.connect(self._refresh_appearance_action)
        style_layout.addWidget(self._apply_style_button)

        style_layout.addWidget(_section("Lighting"))
        lighting_row = QHBoxLayout()
        self._lighting_buttons = {}
        for label, mode in (("Default", "default"), ("Cel", "cel")):
            button = QPushButton(label)
            button.setObjectName("lighting")
            button.setCheckable(True)
            button.setToolTip("Restore the scene lighting used before Cel"
                              if mode == "default" else "Use Cel lighting across the full 3D view")
            button.clicked.connect(lambda _checked=False, m=mode: self._on_lighting(m))
            self._lighting_buttons[mode] = button
            lighting_row.addWidget(button)
        style_layout.addLayout(lighting_row)
        self._refresh_lighting_buttons()

        style_layout.addWidget(_section("Chain colour"))
        color_row = _WrappingGrid(columns=2)
        self._chain_color_combo = _DockComboBox()
        color_row.addWidget(self._chain_color_combo)
        pick_button = QPushButton("Choose colour…")
        pick_button.clicked.connect(self._on_pick_chain_color)
        color_row.addWidget(pick_button)
        style_layout.addLayout(color_row)
        layout.addWidget(style_card)

        # What is left of the old "Provenance & available metrics" card. The
        # predictor selector and the PAE picker moved to the Interface tab's
        # Files card, where the scores they feed are computed; here they were
        # controls with no visible consequence. This answers a question that
        # does belong on Compose — what can I do with this structure at all.
        capability_card, capability_layout = self._card("Available metrics")
        check_button = QPushButton("Check this structure")
        check_button.setObjectName("tonal")
        check_button.clicked.connect(self._on_check_capabilities)
        capability_layout.addWidget(check_button)
        self._capability_label = _hint(
            "Lists every metric this structure supports, and the reason for "
            "each it does not."
        )
        capability_layout.addWidget(self._capability_label)
        layout.addWidget(capability_card)

        view_card, view_layout = self._card("View")
        view_row = QHBoxLayout()
        fit_button = QPushButton("Fit View")
        fit_button.clicked.connect(self._on_fit_view)
        view_row.addWidget(fit_button)
        self._spin_button = QPushButton("▶ Rotate")
        self._spin_button.clicked.connect(self._on_toggle_rotation)
        view_row.addWidget(self._spin_button)
        view_layout.addLayout(view_row)

        # The two interface views that dragging cannot reach.
        view_layout.addWidget(_section("Interface views"))
        interface_view_row = QHBoxLayout()
        self._faceon_button = QPushButton("Face on")
        self._faceon_button.setObjectName("tonal")
        self._faceon_button.setEnabled(False)
        self._faceon_button.setToolTip(
            "Look down the axis joining the two partners, so the contact patch "
            "reads as a footprint rather than edge-on"
        )
        self._faceon_button.clicked.connect(lambda: self._on_focus("faceon"))
        interface_view_row.addWidget(self._faceon_button)
        self._openbook_button = QPushButton("Open book")
        self._openbook_button.setObjectName("tonal")
        self._openbook_button.setEnabled(False)
        self._openbook_button.setToolTip(
            "Separate the partners and turn one over, so both binding faces "
            "show at once. Use ChimeraX Undo to restore the bound coordinates and camera."
        )
        self._openbook_button.clicked.connect(lambda: self._on_focus("openbook"))
        interface_view_row.addWidget(self._openbook_button)
        view_layout.addLayout(interface_view_row)
        view_layout.addWidget(
            _hint("Both need a detected interface (Interface tab).")
        )

        # Shortcuts to ChimeraX's own tools. Deliberately not reimplemented:
        # these are better than anything this panel would grow, and the point
        # of a bundle is to sit inside ChimeraX rather than beside it. The
        # four chosen are the ones that answer a question this panel raises —
        # what is the sequence, what else is in contact, how far apart, and
        # what does an attribute look like painted on.
        view_layout.addWidget(_section("ChimeraX tools"))
        for label, handler, tip in (
            ("Sequences", self._on_show_sequence,
             "Every chain of this structure, interface partners first — "
             "uncoloured. To open them painted by a per-residue value, use "
             "Sequence colouring below"),
            ("Distances", lambda: self._on_show_tool("Distances"),
             "Measure and label distances; the labels the published interface "
             "figures carry"),
            # ChimeraX's own name for it, which is not the one on its window
            # title: "Render by Attribute" raises "No running or installed
            # tool named ...", so this button did nothing until 2026-08-20.
            ("Render by Attribute",
             lambda: self._on_show_tool("Render/Select by Attribute"),
             "Colour by any per-residue attribute, including ones MolCompose "
             "assigned"),
            ("Model Panel", lambda: self._on_show_tool("Model Panel"),
             "Show, hide and rename the open models"),
        ):
            button = QPushButton(label)
            button.setToolTip(tip)
            button.clicked.connect(handler)
            view_layout.addWidget(button)
        reset_button = QPushButton("Reset Appearance")
        reset_button.clicked.connect(self._on_reset)
        view_layout.addWidget(reset_button)
        # The help explains every button on all four tabs, and until now the
        # only way to it was the Help menu, where nobody looks while a panel is
        # open. Here because this group is already "open a ChimeraX window",
        # and because a new user lands on this tab.
        help_button = QPushButton("MolCompose Help")
        help_button.setObjectName("tonal")
        help_button.setToolTip(
            "Open the panel guide for controls, analysis methods and examples."
        )
        help_button.clicked.connect(self._on_show_help)
        view_layout.addWidget(help_button)
        layout.addWidget(view_card)

        self._build_sequence_card(layout)

        layout.addStretch(1)
        return tab

    def _build_sequence_card(self, layout) -> None:
        """The per-residue colouring, on the sequence instead of on the fold.

        On Compose rather than Export since 2026-08-19. The button that matters
        here opens a window, and its first act is literally what the "Sequences"
        shortcut above performs — `sequence chain` per chain — after which it
        paints what it opened. Filing a viewer under Export left that tab
        holding an action that produces no file, and put the weaker of two
        near-identical buttons in a different tab from the stronger. Export is
        images and reports; this is a way of looking.
        """
        sequence_card, sequence_layout = self._card("Sequence colouring")
        sequence_layout.addWidget(
            _hint(
                "The same per-residue colouring, written as SCF and opened in "
                "the ChimeraX Sequence Viewer — where the extent of an "
                "interface, or a stretch of low confidence, is a shape rather "
                "than a scatter of highlighted residues."
            )
        )
        sequence_layout.addWidget(_section("Colour by"))
        self._seqcolor_combo = _DockComboBox()
        self._seqcolor_combo.setPlaceholderText("No sequence colouring available")
        self._seqcolor_combo.setToolTip(
            "Colours come from the same functions that paint the structure, so "
            "the sequence and the ribbon cannot disagree about what a colour "
            "means."
        )
        sequence_layout.addWidget(self._seqcolor_combo)
        # Showing is the point; the file is how ChimeraX gets told. The Sequence
        # Viewer colours columns by reading an SCF file, so one has to exist —
        # but that is our problem, not the user's, and the first version made
        # them name a path through a save dialog before anything appeared.
        # The primary action writes to a temporary file and opens the viewer;
        # saving one to keep is a separate, deliberate act.
        #
        # ("Export & Show" also rendered as "Export  Show": & is Qt's mnemonic
        # marker, so it ate the ampersand and turned the label into two verbs
        # with a hole between them.)
        show_button = QPushButton("Show in Sequence Viewer")
        self._seqcolor_show_button = show_button
        show_button.setObjectName("tonal")
        show_button.clicked.connect(self._on_seqcolor_show)
        sequence_layout.addWidget(show_button)
        save_button = QPushButton("Save SCF file…")
        self._seqcolor_save_button = save_button
        save_button.setToolTip(
            "Keep the colouring as a file — to load in another session, or to "
            "send to someone with the structure."
        )
        save_button.clicked.connect(self._on_seqcolor)
        sequence_layout.addWidget(save_button)
        layout.addWidget(sequence_card)

    def _build_interface_tab(self) -> QWidget:
        tab, layout = self._tab()

        # Which structure this page is acting on. The picker stays on Compose,
        # which is right — you choose a structure once and then work — but it
        # left this page with no answer to "acting on what", and this is the
        # page the work happens on.
        self._interface_structure = QLabel("No structure selected")
        self._interface_structure.setObjectName("hint")
        self._interface_structure.setWordWrap(True)
        layout.addWidget(self._interface_structure)

        detect_card, detect_layout = self._card("Detect interface")
        detect_layout.addWidget(
            _hint(
                "Pick the chains forming each side (1BRS example: A vs D), or "
                "scan all pairs and double-click a row to show its figure. Clicking a chain "
                "highlights it in 3D."
            )
        )
        self._group_a = QListWidget()
        self._group_b = QListWidget()
        for widget in (self._group_a, self._group_b):
            widget.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
            widget.setAlternatingRowColors(True)
            widget.setMaximumHeight(80)
            widget.itemSelectionChanged.connect(self._on_chain_selection_preview)
        detect_layout.addWidget(_section("Group A — one side"))
        detect_layout.addWidget(self._group_a)
        detect_layout.addWidget(_section("Group B — the other side"))
        detect_layout.addWidget(self._group_b)

        self._cutoff_label = _section("Criterion · cutoff")
        detect_layout.addWidget(self._cutoff_label)
        control_row = _WrappingGrid()
        self._criterion_combo = _DockComboBox()
        self._criterion_combo.addItem("Heavy atoms", "heavy")
        self._criterion_combo.addItem("Cβ–Cβ (Gly: Cα)", "cbeta")
        self._criterion_combo.addItem("VDW overlap", "vdw")
        self._criterion_combo.currentIndexChanged.connect(self._on_criterion_changed)
        control_row.addWidget(self._criterion_combo)
        self._distance = QDoubleSpinBox()
        self._distance.setRange(2.0, 10.0)
        self._distance.setSingleStep(0.5)
        self._distance.setValue(4.5)
        self._distance.setSuffix(" Å")
        control_row.addWidget(self._distance)
        detect_layout.addLayout(control_row)

        characterise_button = QPushButton("Characterise Interface")
        characterise_button.setObjectName("primary")
        characterise_button.clicked.connect(self._on_characterise)
        detect_layout.addWidget(characterise_button)
        detect_layout.addWidget(
            _hint(
                "Analyse the interface and show it with the selected interface figure preset."
            )
        )
        action_row = _WrappingGrid(columns=2)
        detect_button = QPushButton("Detect Only")
        detect_button.clicked.connect(self._on_detect_interface)
        action_row.addWidget(detect_button)
        scan_button = QPushButton("Scan All Pairs")
        scan_button.clicked.connect(self._on_all_chain_pairs)
        action_row.addWidget(scan_button)
        detect_layout.addLayout(action_row)
        layout.addWidget(detect_card)

        results_card, results_layout = self._card("Results")
        self._tiles: dict[str, QLabel] = {}
        self._tile_boxes: dict[str, QWidget] = {}
        grid = _WrappingGrid(columns=3)
        for key, caption in (
            # Three groups, in this order on purpose: what the interface
            # is, then how good it is, then what the model as a whole
            # looks like. Interface before global, so ipTM sits with ipSAE
            # rather than beside the pTM it is easily confused with, and
            # the last row is the three whole-model numbers together.
            ("contacts", "CONTACTS"),
            ("residues", "RESIDUES"),
            ("bsa", "BURIED Å²"),
            ("dg", "ΔG kcal/mol"),
            ("kd", "Kd (M)"),
            # Interface quality. DockQ leads because it is the only one
            # measured against a known answer rather than predicted.
            ("dockq", "DOCKQ"),
            ("pdockq", "pDockQ"),
            ("pdockq2", "pDockQ2"),
            ("iptm", "ipTM"),
            ("ipsae", "ipSAE"),
            ("lis", "LIS"),
            ("iplddt", "ipLDDT"),
            # The whole model, not this interface.
            ("ptm", "pTM"),
            ("pae", "mean PAE Å"),
            ("plddt", "mean pLDDT"),
        ):
            grid.addWidget(self._metric_tile(key, caption))
        results_layout.addLayout(grid)

        self._chip_row = _WrappingGrid(columns=6, compact=True)
        self._chip_row.setSpacing(4)
        results_layout.addLayout(self._chip_row)

        self._interface_result = QLabel("No interface detected yet")
        self._interface_result.setObjectName("metric")
        self._interface_result.setWordWrap(True)
        results_layout.addWidget(self._interface_result)
        self._results_table = _data_table(["Result", ""], 150)
        self._results_table.setAlternatingRowColors(True)
        self._results_table.cellDoubleClicked.connect(self._on_table_activated)
        results_layout.addWidget(self._results_table)
        # Buried area, ΔG/Kd, pDockQ and the PAE scores used to have a button
        # each here. "Characterise Interface" runs all four, and every one of
        # them was a second way to reach a number the card above was already
        # showing — a row of buttons offering to do what had just been done.
        # What stays is what characterise cannot do for you: copy the table,
        # and score against a reference structure you have to name.
        #
        # The two attributes survive because `_apply_structure_kind_to_metrics`
        # disables them on an experimental structure, together with the tiles
        # they fill. Kept as the handlers behind the Files card's loaders.
        self._confidence_button = QPushButton("pDockQ")
        self._ipsae_button = QPushButton("ipSAE / pDockQ2 / LIS")
        for hidden in (self._confidence_button, self._ipsae_button):
            hidden.setVisible(False)
        results_row = QHBoxLayout()
        copy_button = QPushButton("Copy Results")
        copy_button.clicked.connect(self._on_copy_results)
        results_row.addWidget(copy_button)
        results_row.addStretch(1)
        results_layout.addLayout(results_row)

        # DockQ needs a second structure, so it needs a chooser — and until
        # now it had neither. `_on_dockq` existed, read `self._reference_button`
        # and nothing ever built one or connected anything to the handler, so
        # the DOCKQ tile in the grid above could not be filled from the panel
        # at all. The same shape of gap as the B-factor metric: a capability
        # the UI did not admit to.
        results_layout.addWidget(_section("Compare with"))
        dockq_row = QHBoxLayout()
        self._reference_button = _StructureMenuButton(self.session)
        self._reference_button.setToolTip(
            "The experimental complex to score this model against. DockQ is "
            "reference-based: it says how close a prediction is to a known "
            "answer, which is a different question from whether an interface "
            "is believable on its own."
        )
        results_layout.addWidget(self._reference_button)
        # A reference is usually a file on disk, not something already open.
        # The chooser lists open models only, so scoring against a structure
        # you have not opened yet meant leaving the panel, opening it by hand,
        # and coming back — for the one command in here whose whole purpose is
        # to compare against an external answer.
        open_reference = QPushButton("Open…")
        open_reference.setObjectName("tonal")
        open_reference.setToolTip(
            "Open a reference structure from a file or a PDB id, and use it as "
            "the comparison."
        )
        open_reference.clicked.connect(self._on_open_reference)
        dockq_row.addWidget(open_reference)
        self._dockq_button = QPushButton("DockQ")
        self._dockq_button.setObjectName("tonal")
        self._dockq_button.clicked.connect(self._on_dockq)
        dockq_row.addWidget(self._dockq_button)
        results_layout.addLayout(dockq_row)
        layout.addWidget(results_card)

        # -- Files -------------------------------------------------------
        # One card for everything that comes from outside the structure: the
        # prediction's own confidence files, and a ΔΔG table from a separate
        # predictor. They were two rows in two places, which made them look
        # unrelated when the thing they have in common — MolCompose cannot
        # produce this, you have to supply it — is exactly what a user needs
        # to know.
        files_card, files_layout = self._card("Files")

        files_layout.addWidget(_section("Prediction confidence"))
        method_row = _WrappingGrid()
        self._predictor_combo = _DockComboBox()
        for value, label in PREDICTOR_LABELS.items():
            self._predictor_combo.addItem(label, value)
        method_row.addWidget(self._predictor_combo)
        resolve_button = QPushButton("Find files")
        resolve_button.setObjectName("tonal")
        resolve_button.setToolTip(
            "Locate the PAE matrix and the ipTM summary beside the model, and "
            "show which files were chosen before anything is computed from them."
        )
        resolve_button.clicked.connect(self._on_resolve_prediction_files)
        method_row.addWidget(resolve_button)
        files_layout.addLayout(method_row)

        # Resolution is shown, not just used. The engines index their samples
        # differently and the names differ by one character in places, so the
        # failure mode is a plausible number computed from another sample's
        # file — which looks exactly like success.
        self._file_table = _data_table(["File", "Status"], 112, _PredictionFileTable)
        self._file_table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self._file_table.cellDoubleClicked.connect(self._on_copy_file_path)
        files_layout.addWidget(self._file_table)
        # Two buttons, because they are two files. "Find files" resolves both,
        # and either can come back missing while the other is found — so an
        # override for only one of them left the other unreachable: a run whose
        # summary is named in a way no predictor uses could report a PAE and no
        # ipTM, with nothing in the panel able to point at the file.
        choose_row = _WrappingGrid()
        pae_button = QPushButton("Choose PAE file…")
        pae_button.setToolTip(
            "Only needed when the PAE file is not beside the model, or is "
            "named in a way no supported predictor uses."
        )
        pae_button.clicked.connect(self._on_choose_pae)
        choose_row.addWidget(pae_button)
        summary_button = QPushButton("Choose summary file…")
        summary_button.setToolTip(
            "Choose the confidence summary for the same prediction sample. "
            "It can supply ipTM or pTM independently of the PAE matrix."
        )
        summary_button.clicked.connect(self._on_choose_summary)
        choose_row.addWidget(summary_button)
        files_layout.addLayout(choose_row)
        self._pae_label = _hint("Not resolved yet")
        files_layout.addWidget(self._pae_label)

        files_layout.addWidget(_section("Predicted ΔΔG"))
        ddg_row = _WrappingGrid()
        load_ddg_button = QPushButton("Load ΔΔG…")
        load_ddg_button.setToolTip(
            "Read predicted binding ΔΔG from an external predictor "
            "(PythiaStudio CSV or workbook, or a generic table) and rank the "
            "interface residues by it."
        )
        load_ddg_button.clicked.connect(self._on_load_ddg)
        ddg_row.addWidget(load_ddg_button)
        self._color_ddg_button = QPushButton("Colour by ΔΔG")
        self._color_ddg_button.setObjectName("tonal")
        self._color_ddg_button.setEnabled(False)
        self._color_ddg_button.setToolTip("Load ΔΔG predictions first")
        self._color_ddg_button.clicked.connect(lambda: self._on_color_by("ddg"))
        ddg_row.addWidget(self._color_ddg_button)
        self._color_dsasa_button = QPushButton("Colour by ΔSASA")
        self._color_dsasa_button.setObjectName("tonal")
        self._color_dsasa_button.setEnabled(False)
        self._color_dsasa_button.setToolTip("Detect an interface first")
        self._color_dsasa_button.clicked.connect(lambda: self._on_color_by("dsasa"))
        ddg_row.addWidget(self._color_dsasa_button)
        files_layout.addLayout(ddg_row)

        files_layout.addWidget(_section("MD analysis"))
        files_layout.addWidget(_hint("Use the structure from the simulation."))
        md_rows = _WrappingGrid(columns=2)
        self._import_energy_button = QPushButton("Import residue energies…")
        self._import_energy_button.setToolTip(
            "Choose a per-residue MM/GBSA or MM/PBSA energy decomposition "
            "from gmx_MMPBSA (FINAL_DECOMP_MMPBSA.dat). Negative values are favourable."
        )
        self._import_energy_button.clicked.connect(self._on_load_energy)
        self._color_energy_button = QPushButton("Colour by energy")
        self._color_energy_button.setObjectName("tonal")
        self._color_energy_button.clicked.connect(lambda: self._on_color_by("mmpbsa"))
        md_rows.addWidget(self._import_energy_button)
        md_rows.addWidget(self._color_energy_button)

        self._import_rmsf_button = QPushButton("Import RMSF…")
        self._import_rmsf_button.setToolTip(
            "Choose per-residue root-mean-square fluctuations from an OpenMM analysis "
            "table (CSV/TSV) or a GROMACS XVG file. Values are displayed in Å."
        )
        self._import_rmsf_button.clicked.connect(self._on_load_flexibility)
        self._color_rmsf_button = QPushButton("Colour by RMSF")
        self._color_rmsf_button.setObjectName("tonal")
        self._color_rmsf_button.clicked.connect(lambda: self._on_color_by("rmsf"))
        md_rows.addWidget(self._import_rmsf_button)
        md_rows.addWidget(self._color_rmsf_button)
        files_layout.addLayout(md_rows)
        layout.addWidget(files_card)

        # -- Blocks ------------------------------------------------------
        blocks_card, blocks_layout = self._card("Blocks")
        blocks_layout.addWidget(
            _hint(
                "Detection divides the complex into four named parts. Each is "
                "a ChimeraX name, so it can be selected, recoloured, and "
                "referred to in a command."
            )
        )
        self._block_rows: dict[str, dict] = {}
        for kind in BLOCK_KINDS:
            line = QFormLayout()
            line.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            part = QWidget()
            row = QHBoxLayout(part)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            swatch = QPushButton("")
            swatch.setObjectName("swatch")
            swatch.setFixedSize(18, 18)
            swatch.setToolTip("Change this part's colour")
            swatch.clicked.connect(lambda _c=False, k=kind: self._on_pick_block_color(k))
            row.addWidget(swatch)

            # Two lines: what the part is, and the word ChimeraX knows it by.
            # The second is the reason the card exists — it is what you type.
            names = QVBoxLayout()
            names.setSpacing(0)
            label = QLabel(BLOCK_LABELS[kind])
            label.setObjectName("blockName")
            spec = QLabel("—")
            spec.setObjectName("blockSpec")
            names.addWidget(label)
            names.addWidget(spec)
            row.addLayout(names, 1)

            count = QLabel("—")
            count.setObjectName("blockCount")
            actions = QWidget()
            action_layout = QHBoxLayout(actions)
            action_layout.setContentsMargins(0, 0, 0, 0)
            action_layout.addWidget(count)
            select = QPushButton("Select")
            select.setObjectName("rowAction")
            select.clicked.connect(lambda _c=False, k=kind: self._on_select_block(k))
            action_layout.addWidget(select)
            line.addRow(part, actions)
            blocks_layout.addLayout(line)
            self._block_rows[kind] = {
                "swatch": swatch, "label": label, "spec": spec,
                "count": count, "select": select,
            }
        layout.addWidget(blocks_card)

        figure_card, figure_layout = self._card("Interface figure")
        self._surface_check = QCheckBox("Show interface surface")
        self._surface_check.setToolTip(
            "Adds a faint envelope around both partners. Useful for seeing the "
            "shape of an unfamiliar complex, and it dims every colour beneath "
            "it — the published interface figures do without it."
        )
        figure_layout.addWidget(self._surface_check)
        swatch_row = _WrappingGrid(columns=2)
        self._color_a_button = QPushButton("Group A colour…")
        self._color_a_button.clicked.connect(lambda: self._on_pick_group_color("a"))
        swatch_row.addWidget(self._color_a_button)
        self._color_b_button = QPushButton("Group B colour…")
        self._color_b_button.clicked.connect(lambda: self._on_pick_group_color("b"))
        swatch_row.addWidget(self._color_b_button)
        figure_layout.addLayout(swatch_row)
        # Which of the partner-coloured interface styles the button draws.
        # It used to draw `interface-focus` and nothing else, so the styles
        # added on 2026-08-16 could not be reached from this card at all —
        # the only preset chooser was on another tab, and it applies to the
        # whole structure rather than to the interface figure.
        #
        # Hot spots stay on their own button below: that preset paints a
        # metric ramp instead of partner colours, so it is a different
        # question rather than another way of drawing this one, and the two
        # group-colour buttons above do not apply to it.
        self._figure_preset_combo = _DockComboBox()
        for preset in grouped_presets().get("Interface", ()):
            if preset.hotspot_emphasis:
                continue
            self._figure_preset_combo.addItem(preset.display_name, preset.slug)
        self._figure_preset_combo.setToolTip(
            "Interface (partners): rendered, for a first look and for slides.\n"
            "Interface (flat outline): flat fills and a drawn edge, which is "
            "what survives single-column width and greyscale printing.\n"
            "Interface close-up: every side chain, labels and hydrogen bonds, "
            "framed on the residues that bury the most surface.\n"
            "The surface styles draw one group as a solid shape and leave the "
            "other a ribbon — pick the group by name, since which partner is "
            "chain A is a property of the file, not of the question. The "
            "translucent one keeps the fold visible inside the envelope."
        )
        figure_layout.addWidget(self._figure_preset_combo)

        figure_layout.addWidget(_section("Residue labels"))
        label_row = _WrappingGrid(columns=2, compact=True)
        label_row.setSpacing(10)
        self._label_override = QCheckBox("Override the preset")
        self._label_override.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect)
        self._label_override.setToolTip(
            "Unticked, each preset labels what it was designed to — two "
            "residues for the binder-loop close-up, three for the near view, "
            "none for the metric carriers. Tick this to set one count for "
            "every preset, which is what a multi-panel plate needs."
        )
        self._label_override.stateChanged.connect(self._on_label_override)
        label_row.addWidget(self._label_override)
        units = QWidget()
        unit_row = QHBoxLayout(units)
        unit_row.setContentsMargins(0, 0, 0, 0)
        unit_row.setSpacing(6)
        self._label_count = QSpinBox()
        self._label_count.setRange(0, 20)
        self._label_count.setValue(3)
        self._label_count.setMinimumWidth(64)
        self._label_count.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._label_count.setAccessibleName("Residue labels per side")
        self._label_count.setEnabled(False)
        self._label_count.setToolTip(
            "Residues per side, ranked by buried area. 0 turns labels off."
        )
        unit_row.addWidget(self._label_count)
        self._label_unit = _hint("per side")
        self._label_unit.setWordWrap(False)
        self._label_unit.setEnabled(False)
        unit_row.addWidget(self._label_unit)
        label_row.addWidget(units)
        figure_layout.addLayout(label_row)

        self._show_figure_button = show_button = QPushButton("Show Interface Figure")
        show_button.setObjectName("primary")
        show_button.clicked.connect(self._on_show_interface)
        figure_layout.addWidget(show_button)
        # The two interface presets ask different questions of the same
        # geometry: where the interface is, versus which residues carry it.
        self._hotspot_figure_button = hotspot_button = QPushButton("Hot-spot Figure")
        hotspot_button.setObjectName("tonal")
        hotspot_button.setToolTip(
            "Same view, graded by buried area on one scale across both "
            "partners, so the eye compares magnitude rather than chain."
        )
        hotspot_button.clicked.connect(self._on_hotspot_figure)
        figure_layout.addWidget(hotspot_button)
        overlay_row = _WrappingGrid(columns=2)
        self._hbonds_button = QPushButton("H-bonds")
        self._hbonds_button.clicked.connect(self._on_toggle_hbonds)
        overlay_row.addWidget(self._hbonds_button)
        self._contacts_button = QPushButton("Contacts")
        self._contacts_button.clicked.connect(self._on_toggle_contacts)
        overlay_row.addWidget(self._contacts_button)
        figure_layout.addLayout(overlay_row)
        self._interactions_button = QPushButton("Show Typed Interactions")
        self._interactions_button.setObjectName("tonal")
        self._interactions_button.clicked.connect(self._on_toggle_interactions)
        figure_layout.addWidget(self._interactions_button)
        layout.addWidget(figure_card)

        layout.addStretch(1)
        return tab

    def _metric_tile(self, key: str, caption: str) -> QWidget:
        box = QWidget()
        box.setObjectName("tile")
        layout = QVBoxLayout()
        layout.setSpacing(1)
        layout.setContentsMargins(10, 8, 10, 8)
        value = QLabel("—")
        value.setObjectName("tileValue")
        label = QLabel(caption)
        label.setObjectName("tileCaption")
        layout.addWidget(value)
        layout.addWidget(label)
        box.setLayout(layout)
        self._tiles[key] = value
        self._tile_boxes[key] = box
        self._tile_captions[key] = (label, caption)
        return box

    def _set_tile_tooltip(self, key: str, text: str) -> None:
        """Tooltip on the whole tile — the box and both labels.

        It had been set on the value label alone, so the hover target was the
        few characters of the number itself and the tooltip was, in practice,
        undiscoverable.
        """
        if key in self.PREDICTED_ONLY_TILES and getattr(self, "_confidence_issue", ""):
            text = self._confidence_issue
        widgets = [self._tiles.get(key), self._tile_boxes.get(key)]
        caption = self._tile_captions.get(key)
        if caption:
            widgets.append(caption[0])
        for widget in widgets:
            if widget is not None:
                widget.setToolTip(text)

    def _set_metric(self, key: str, text: str) -> None:
        value = self._tiles.get(key)
        if value is None:
            return
        value.setText(text)
        box = self._tile_boxes.get(key)
        if box is not None:
            # A muted tile stays muted while it is empty: clearing metrics
            # must not quietly promote "impossible here" back to "pending".
            muted = box.objectName() == "tileMuted"
            if text != "—":
                box.setObjectName("tileActive")
            elif not muted:
                box.setObjectName("tile")
            box.setStyleSheet(_PANEL_QSS)

    # Tiles that exist only for predicted models. On a crystal structure they
    # can never be filled, and showing them in the same style as an unfilled
    # one says "not computed yet" when the truth is "never".
    PREDICTED_ONLY_TILES = ("ipsae", "pdockq2", "iptm", "ptm", "pae", "lis",
                            "pdockq", "plddt", "iplddt")

    def _apply_structure_kind_to_metrics(
        self, predicted: bool, method: str, confidence_issue: str = ""
    ) -> None:
        """Grey out what this structure can never produce.

        The author's complaint, and it is a fair one: an experimental
        structure still showed ipSAE, pDockQ2 and ipTM looking live. They were
        not clickable, but nothing said so — a disabled tonal button kept its
        indigo emphasis, and an empty tile looks the same whether the number
        is pending or impossible. Both now go visibly flat, and the reason is
        on the tooltip.
        """
        why = confidence_issue or (
            f"Predicted models only — this structure is experimental ({method})."
            if method else "Open a predicted structure first."
        )
        self._confidence_issue = "" if predicted else why
        for key in self.PREDICTED_ONLY_TILES:
            box = self._tile_boxes.get(key)
            if box is None:
                continue
            if predicted and box.objectName() == "tileMuted":
                box.setObjectName("tile")
                box.setStyleSheet(_PANEL_QSS)
            elif not predicted:
                box.setObjectName("tileMuted")
                box.setStyleSheet(_PANEL_QSS)
            self._set_tile_tooltip(key, self._confidence_issue)
        for button in (getattr(self, "_confidence_button", None),
                       getattr(self, "_ipsae_button", None)):
            if button is not None:
                button.setEnabled(predicted)
                button.setToolTip("" if predicted else why)

    def _set_tile_value(self, key: str, value, prefix: str = "") -> None:
        """Write a number into a tile, formatted the one way that tile is."""
        if value is None:
            return
        fmt = TILE_FORMATS.get(key, "{}")
        try:
            self._set_metric(key, prefix + fmt.format(value))
        except (TypeError, ValueError):
            self._set_metric(key, prefix + str(value))

    def _refresh_tiles_from_state(self) -> None:
        """Update displayed values and actions for the selected structure and interface."""
        from ..commands import resolve_model, state_for

        model = self._current_model()
        if model is not None:
            try:
                model = resolve_model(self.session, model)
            except Exception:  # noqa: BLE001 - may close during a model-change notification
                model = None
        ref = model_ref(model) if model is not None else None
        model_id = ref.model_id if ref else None
        self._refresh_md_controls(model_id if ref and ref.chains else None)
        state = state_for(self.session)
        interface = state.interfaces.get(model_id)
        self._refresh_sequence_sources(state, model_id, interface)
        params = state.interface_params.get(model_id)
        self._sync_interface_actions(model, interface, bool(state.ddg.get(model_id)))
        if interface is not self._last_result:
            if interface is None:
                self._results_table.setRowCount(0)
                self._table_mode = "none"
                self._interface_result.setText("No interface detected yet")
            else:
                self._show_result_counts(interface)
                if params:
                    self._restore_interface_inputs(params)
            self._last_result = interface
        if interface is None:
            self._set_metric("contacts", "—")
            self._set_metric("residues", "—")
        else:
            self._set_metric("contacts", str(len(interface.contacts)))
            self._set_metric("residues", f"{len(interface.group_a)}+{len(interface.group_b)}")
        stored = state.metrics.get(model_id, {})
        for key in ("bsa", "dg", "kd", "dockq", "ptm", "iptm", "ipsae", "pdockq2",
                    "pae", "lis", "pdockq", "plddt", "iplddt"):
            if stored.get(key) is None and not (key == "iptm" and "iptm_global" in stored):
                self._set_metric(key, "—")
                self._set_tile_tooltip(key, "")
            elif key not in ("ptm", "iptm"):
                self._set_tile_value(key, stored.get(key))
        self._show_tm_scores(stored)
        self._describe_dockq(stored)
        self._describe_interface_definition(params)
        self._set_chips(self._interaction_counts(state.interactions.get(model_id, ())))

    def _restore_interface_inputs(self, params) -> None:
        chains_a, chains_b, criterion, cutoff = params
        for widget, chains in ((self._group_a, chains_a), (self._group_b, chains_b)):
            blocked = widget.blockSignals(True)
            try:
                for row in range(widget.count()):
                    item = widget.item(row)
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEnabled)
                    item.setSelected(item.data(Qt.ItemDataRole.UserRole) in chains)
            finally:
                widget.blockSignals(blocked)
        self._sync_group_exclusivity()
        index = self._criterion_combo.findData(criterion)
        if index >= 0:
            self._criterion_combo.setCurrentIndex(index)
            # A CLI cutoff can lie outside the interactive defaults.
            self._distance.setRange(min(self._distance.minimum(), cutoff),
                                    max(self._distance.maximum(), cutoff))
            self._distance.setValue(cutoff)

    def _sync_interface_actions(self, model, interface, has_ddg: bool) -> None:
        from ..commands import interface_overlay_groups

        ready = interface is not None and bool(interface.contacts)
        for button in (self._faceon_button, self._openbook_button, self._color_dsasa_button,
                       self._show_figure_button, self._hotspot_figure_button,
                       self._color_a_button, self._color_b_button,
                       self._hbonds_button, self._contacts_button, self._interactions_button):
            button.setEnabled(ready)
        self._color_dsasa_button.setToolTip(
            "Colour interface residues by how much surface each buries" if ready
            else "No contacting residues" if interface is not None else "Detect an interface first"
        )
        self._color_ddg_button.setEnabled(has_ddg)
        self._color_ddg_button.setToolTip(
            "Colour residues by predicted ΔΔG (red = disruptive)"
            if has_ddg else "Load ΔΔG predictions first"
        )
        overlays = interface_overlay_groups(model)
        self._hbonds_shown = "hbonds" in overlays
        self._contacts_shown = "contacts" in overlays
        self._interactions_shown = bool(overlays.keys() - {"hbonds", "contacts"})
        self._hbonds_button.setText("Hide H-bonds" if self._hbonds_shown else "H-bonds")
        self._contacts_button.setText("Hide Contacts" if self._contacts_shown else "Contacts")
        self._interactions_button.setText(
            "Hide Typed Interactions" if self._interactions_shown else "Show Typed Interactions"
        )

    def _describe_interface_definition(self, params) -> None:
        """Say which interface definition the averaged metrics were taken over."""
        if not params:
            for key in ("pdockq", "iplddt"):
                self._set_tile_tooltip(key, "")
            return
        _chains_a, _chains_b, criterion, cutoff = params
        # pDockQ measures its own Cβ 8 Å interface whatever is on screen, so it
        # says that rather than naming the detected one. ipLDDT genuinely is an
        # average over the interface you asked for, so it names it.
        self._set_tile_tooltip(
            "pdockq",
            "Measured over pDockQ's own interface definition — Cβ at 8 Å, as "
            "published — regardless of the cutoff used for display.",
        )
        self._set_tile_tooltip(
            "iplddt",
            f"Mean pLDDT over the interface as currently detected: "
            f"{criterion} at {cutoff:g} Å.",
        )

    def _describe_dockq(self, stored: dict) -> None:
        """Put DockQ's components on the tile, without giving each one a tile.

        Six more tiles for the parts of one number would double the grid to
        show a breakdown most readers never open. They go in the tooltip, and
        the CAPRI class — the categorical reading everyone actually quotes —
        joins the caption, because "0.977" and "High" say different things and
        the second is the one that ends up in a sentence.
        """
        widget = self._tiles.get("dockq")
        caption, original = self._tile_captions.get("dockq", (None, "DOCKQ"))
        if widget is None:
            return
        parts = [
            (f"Fnat {stored['dockq_fnat']:.3f}" if "dockq_fnat" in stored else ""),
            (f"Fnonnat {stored['dockq_fnonnat']:.3f}"
             if "dockq_fnonnat" in stored else ""),
            (f"iRMSD {stored['dockq_irmsd']:.2f} Å" if "dockq_irmsd" in stored else ""),
            (f"LRMSD {stored['dockq_lrmsd']:.2f} Å" if "dockq_lrmsd" in stored else ""),
            (f"F1 {stored['dockq_f1']:.3f}" if "dockq_f1" in stored else ""),
            (f"{int(stored['dockq_clashes'])} clashing residue pair(s)"
             if "dockq_clashes" in stored else ""),
        ]
        detail = ", ".join(part for part in parts if part)
        self._set_tile_tooltip("dockq", detail or "")
        capri = stored.get("dockq_capri")
        if caption is not None:
            caption.setText(f"{original} · {capri.upper()}" if capri else original)

    @staticmethod
    def _interaction_counts(interactions) -> dict:
        """Typed-interaction counts by kind, from what detection stored."""
        counts: dict = {}
        for item in interactions:
            kind = getattr(item, "kind", None) or (
                item.get("kind") if isinstance(item, dict) else None
            )
            if kind:
                counts[kind] = counts.get(kind, 0) + 1
        return counts

    def _clear_metrics(self) -> None:
        for key in self._tiles:
            self._set_metric(key, "—")
        self._set_chips({})

    def _set_chips(self, counts: dict) -> None:
        """Coloured interaction chips that double as a legend for the 3D view."""
        while self._chip_row.count():
            item = self._chip_row.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        for kind, count in sorted(counts.items()):
            if not count:
                continue
            colour = INTERACTION_COLORS.get(kind, "#8A8D96")
            chip = _ClickableLabel(f"{kind.replace('-', ' ')} {count}")
            chip.setObjectName("chipClickable")
            chip.setStyleSheet(f"background: {colour}22; color: {colour};")
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.setToolTip(
                f"Select the residues making the {kind.replace('-', ' ')} "
                f"interactions"
            )
            chip.clicked.connect(lambda k=kind: self._on_select_interaction(k))
            self._chip_row.addWidget(chip)

    def _build_export_tab(self) -> QWidget:
        tab, layout = self._tab()

        image_card, image_layout = self._card("Publication image")
        # Journals specify artwork in millimetres and dpi; this card used to
        # ask only for pixels, which left the conversion to the user on every
        # export and produced figures whose print size nobody had decided.
        image_layout.addWidget(_section("Print size"))
        preset_row = _WrappingGrid()
        self._print_size_combo = _DockComboBox()
        for label, width_mm in (
            ("Single column · 85 mm", COLUMN_MM["single"]),
            ("Double column · 174 mm", COLUMN_MM["double"]),
            ("Custom (px below)", 0.0),
        ):
            self._print_size_combo.addItem(label, width_mm)
        self._print_size_combo.currentIndexChanged.connect(self._on_print_size)
        preset_row.addWidget(self._print_size_combo)
        self._dpi_combo = _DockComboBox()
        for dpi in (300, 600, 1200):
            self._dpi_combo.addItem(f"{dpi} dpi", dpi)
        self._dpi_combo.setCurrentIndex(1)
        self._dpi_combo.setToolTip(
            "Stamped into the file, so a publisher reads the physical size "
            "rather than asking for the figure again. 600 dpi is what most "
            "ask for when line art and a rendered image share a plate — "
            "which is what every figure this panel makes is."
        )
        self._dpi_combo.currentIndexChanged.connect(self._on_print_size)
        preset_row.addWidget(self._dpi_combo)
        image_layout.addLayout(preset_row)

        size_heading = QHBoxLayout()
        size_heading.addWidget(_section("Size (px)"))
        size_heading.addStretch()
        aspect_button = QPushButton("Match window")
        aspect_button.setObjectName("rowAction")
        aspect_button.setToolTip(
            "Set the height so the exported aspect ratio matches the graphics window."
        )
        aspect_button.clicked.connect(self._on_match_aspect)
        size_heading.addWidget(aspect_button)
        image_layout.addLayout(size_heading)
        size_row = _WrappingGrid(columns=2)
        self._width_spin = QSpinBox()
        self._width_spin.setRange(1, 16384)
        self._width_spin.setValue(2400)
        self._height_spin = QSpinBox()
        self._height_spin.setRange(1, 16384)
        self._height_spin.setValue(1800)
        for spin, title in ((self._width_spin, "Width"), (self._height_spin, "Height")):
            field = QWidget()
            field_layout = QVBoxLayout(field)
            field_layout.setContentsMargins(0, 0, 0, 0)
            field_layout.setSpacing(2)
            caption = QLabel(title)
            caption.setObjectName("hint")
            caption.setBuddy(spin)
            spin.setAccessibleName(f"{title} in pixels")
            field_layout.addWidget(caption)
            field_layout.addWidget(spin)
            size_row.addWidget(field)
        image_layout.addLayout(size_row)
        self._print_size_hint = _hint("")
        image_layout.addWidget(self._print_size_hint)

        image_layout.addWidget(_section("Supersample"))
        self._supersample_spin = QSpinBox()
        self._supersample_spin.setRange(1, 8)
        self._supersample_spin.setValue(3)
        image_layout.addWidget(self._supersample_spin)

        # The key's font is in pixels of the exported image, so what it comes
        # out as in print depends on how wide the figure is placed: the
        # default suits one panel across two columns and is too small for the
        # same panel as one cell of four. Leaving it at the shipped value
        # sends nothing, so an untouched panel exports exactly as before.
        image_layout.addWidget(_section("Colour key font"))
        key_row = QHBoxLayout()
        self._key_font_spin = QSpinBox()
        self._key_font_spin.setRange(4, 400)
        self._key_font_spin.setValue(DEFAULT_KEY_FONT)
        self._key_font_spin.setToolTip(
            "Pixels of the exported image, not points. Larger for a figure "
            "that will be printed small."
        )
        key_row.addWidget(self._key_font_spin)
        self._key_font_hint = _hint("")
        key_row.addWidget(self._key_font_hint, 1)
        image_layout.addLayout(key_row)
        self._key_font_spin.valueChanged.connect(self._update_key_font_hint)
        self._update_key_font_hint()

        self._transparent_check = QCheckBox("Transparent background")
        self._session_check = QCheckBox("Save session (.cxs)")
        self._recipe_check = QCheckBox("Save recipe (.cxc)")
        self._recipe_check.setChecked(True)
        self._recipe_check.setToolTip(
            "The commands that produced this figure, written beside it and "
            "replayable with `open <file>.cxc`. A recipe that lives only in "
            "the Log is gone when the session closes, and a figure sent to a "
            "collaborator arrives with nothing attached."
        )
        image_layout.addWidget(self._transparent_check)
        image_layout.addWidget(self._session_check)
        image_layout.addWidget(self._recipe_check)

        export_button = QPushButton("Export Image")
        export_button.setObjectName("primary")
        export_button.clicked.connect(self._on_export)
        image_layout.addWidget(export_button)
        reveal_button = QPushButton("Reveal Last Export")
        reveal_button.setObjectName("tonal")
        reveal_button.setEnabled(False)
        reveal_button.clicked.connect(self._on_reveal_export)
        self._reveal_button = reveal_button
        image_layout.addWidget(reveal_button)
        layout.addWidget(image_card)
        self._width_spin.valueChanged.connect(self._on_pixel_width)
        self._height_spin.valueChanged.connect(self._update_print_size_hint)
        self._on_print_size()


        report_card, report_layout = self._card("Interface report")
        report_layout.addWidget(
            _hint(
                "One file with the full characterization: geometry, typed "
                "interactions, buried area, predicted ΔG/Kd, confidence, an "
                "auto-written Methods paragraph, and the command recipe."
            )
        )
        report_button = QPushButton("Write Report…")
        report_button.setObjectName("tonal")
        report_button.clicked.connect(self._on_report)
        report_layout.addWidget(report_button)
        report_layout.addWidget(
            _hint(
                "Every export is reproducible: the exact commands are recorded "
                "in the ChimeraX Log."
            )
        )
        layout.addWidget(report_card)

        layout.addStretch(1)
        return tab

    def _build_agent_tab(self) -> QWidget:
        """Action first, plumbing behind a disclosure, setup last.

        The previous order was the reverse of every other tab in this panel: the
        executable path and the argument template were the first two rows, then
        a Step 1/2/3 wall, then fourteen lines of example prompts, and the box
        you actually type in was below all of it. Nothing else here leads with
        configuration, and nothing else reads like a README.
        """
        tab, layout = self._tab()
        self._build_chat_card(layout)
        self._build_bridge_card(layout)
        layout.addStretch(1)
        # Both cards read the bridge to fill themselves in, and until now
        # nothing asked them to until the agent combo changed or someone typed
        # in the path field. On a freshly opened panel neither happens, so the
        # button kept its constructed label and the command under "In a
        # terminal" was an empty box — the one thing on that card a person is
        # meant to copy.
        self._refresh_agent_status()
        return tab

    def _build_bridge_card(self, layout) -> None:
        """For driving this session from a client that is not this panel."""
        card, card_layout = self._card("Use your own client")
        card_layout.addWidget(
            _hint(
                "Claude Desktop, an editor, a script — anything that speaks MCP "
                "can drive these same validated, logged commands. The chat box "
                "above starts the bridge for you; this button is for when the "
                "client is somewhere else."
            )
        )
        self._bridge_button = QPushButton("Start bridge")
        self._bridge_button.setObjectName("tonal")
        self._bridge_button.clicked.connect(self._on_start_bridge)
        card_layout.addWidget(self._bridge_button)

        # Folded away by default. Someone who already has an MCP client can
        # hand it the setup instead of following it themselves, and someone
        # who does not never has to read it — which is why it is a disclosure
        # and not another paragraph on a tab that has enough of them.
        self._setup_prompt_toggle = QPushButton("")
        self._setup_prompt_toggle.setObjectName("disclosure")
        self._setup_prompt_toggle.clicked.connect(self._on_toggle_setup_prompt)
        card_layout.addWidget(self._setup_prompt_toggle)
        self._setup_prompt_box = QWidget()
        prompt_layout = QVBoxLayout()
        prompt_layout.setContentsMargins(0, 0, 0, 0)
        prompt_layout.setSpacing(6)
        self._setup_prompt = _BoundedText("code", "External client setup prompt", max_lines=8)
        prompt_layout.addWidget(self._setup_prompt)
        copy_prompt = QPushButton("Copy setup prompt")
        copy_prompt.setObjectName("tonal")
        copy_prompt.clicked.connect(self._on_copy_setup_prompt)
        prompt_layout.addWidget(copy_prompt)
        self._setup_prompt_box.setLayout(prompt_layout)
        card_layout.addWidget(self._setup_prompt_box)
        self._set_setup_prompt_visible(False)

        card_layout.addWidget(_section("In a terminal, not the ChimeraX command line"))
        self._bridge_snippet = QLabel()
        snippet = self._bridge_snippet
        snippet.setObjectName("code")
        snippet.setWordWrap(True)
        snippet.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        card_layout.addWidget(snippet)
        # Said in the panel because it is true of the machine, not of the
        # agent: the bridge the agent talks to is ChimeraX's own REST control,
        # which carries no authentication, so while a turn is possible any
        # process on this computer can drive this session. Nothing in the
        # tool surface changes that, so it is disclosed rather than implied.
        card_layout.addWidget(
            _hint(
                "While the bridge is running, ChimeraX accepts commands on "
                "127.0.0.1 without authentication — from the agent and from "
                "anything else on this computer. Stop it when you are not "
                "using it."
            )
        )
        card_layout.addWidget(
            _hint(
                "An agent reaches MolCompose through the same validated, "
                "logged commands as the buttons in this panel, and the panel "
                "reports the live operations it observed rather than the agent's "
                "account of them. Every figure it exports carries the full "
                "command recipe and an agent-provenance record."
            )
        )
        layout.addWidget(card)

    # Four things a first-time user would actually ask, short enough to sit on
    # a chip. They replace a fourteen-line blockquote that owned the tab, and
    # unlike it they put the words into the input.
    CHAT_SUGGESTIONS = (
        ("Which chains touch?",
         "Which chains of the open structure actually touch each other?"),
        ("Characterise this interface",
         "Characterise the interface between the two chains that touch: "
         "contacts, salt bridges, buried area and the predicted binding "
         "affinity. Report the numbers the tools return."),
        ("Rank the hot spots",
         "Which residues bury the most surface at this interface?"),
        ("Make a figure",
         "Make a publication figure of this interface with a colour-blind safe "
         "palette and export it at 600 dpi."),
    )

    def _build_chat_card(self, layout) -> None:
        """A chat box that drives a locally installed, already-signed-in agent CLI."""
        self._agents = find_agents()
        self._server_executable = locate("molcompose-mcp")
        self._agent_process = None
        self._active_agent = None
        self._agent_answer_path = None
        self._agent_output_directory = None
        self._agent_config_directory = None
        self._agent_raw_output = ""
        self._agent_stdout_buffer = ""
        self._agent_final_messages = []
        self._agent_adapter = None
        self._agent_conversation = None
        self._agent_lifecycle = TurnLifecycle()
        self._agent_timeout = None
        self._bridge_started_by_panel = False
        self._bridge_start_polls = 0

        chat_card, chat_layout = self._card("Ask in this window")
        chat_layout.addWidget(
            _hint(
                "Runs your own installed, signed-in agent CLI as a subprocess and "
                "points it at this ChimeraX session. MolCompose never embeds a "
                "language model and never stores an API key."
            )
        )

        # What is set up, in one line. The picker and the paths are behind the
        # disclosure below: which binary runs is worth being able to see and
        # change, and worth not being the first thing in the tab.
        self._agent_status = _BoundedText("agentStatus", "Agent configuration status", max_lines=3)
        chat_layout.addWidget(self._agent_status)

        self._agent_setup_toggle = QPushButton("")
        self._agent_setup_toggle.setObjectName("disclosure")
        self._agent_setup_toggle.clicked.connect(self._on_toggle_agent_setup)
        chat_layout.addWidget(self._agent_setup_toggle)

        setup = QWidget()
        setup_layout = QVBoxLayout()
        setup_layout.setContentsMargins(0, 0, 0, 4)
        setup_layout.setSpacing(6)
        setup.setLayout(setup_layout)
        self._agent_setup = setup

        setup_layout.addWidget(_section("Agent CLI"))
        agent_row = _WrappingGrid(columns=2)
        self._agent_combo = _DockComboBox()
        for agent, resolved in self._agents:
            self._agent_combo.addItem(agent.label, agent.key)
            self._agent_combo.setItemData(
                self._agent_combo.count() - 1, resolved, Qt.ItemDataRole.UserRole + 1
            )
        # Always offered, whether or not anything was auto-detected. The two
        # names this panel knows are not the two agents that exist: someone
        # else's CLI, or one of these installed where `locate` does not look,
        # used to mean the chat box simply never appeared.
        self._agent_combo.addItem(CUSTOM_AGENT.label, CUSTOM_KEY)
        self._agent_combo.currentIndexChanged.connect(self._on_agent_changed)
        agent_row.addWidget(self._agent_combo)
        refresh_agent = QPushButton("Refresh")
        refresh_agent.setObjectName("tonal")
        refresh_agent.clicked.connect(self._on_refresh_agents)
        agent_row.addWidget(refresh_agent)
        setup_layout.addLayout(agent_row)

        setup_layout.addWidget(_section("Executable"))
        path_row = _WrappingGrid(columns=2)
        self._agent_path = QLineEdit()
        self._agent_path.setPlaceholderText("path to the agent executable")
        self._agent_path.setToolTip(
            "The binary this panel will run. Auto-detected for the agents "
            "MolCompose knows; type or browse to any other one."
        )
        self._agent_path.textChanged.connect(self._refresh_agent_status)
        path_row.addWidget(self._agent_path)
        browse_button = QPushButton("Browse…")
        browse_button.setObjectName("tonal")
        browse_button.clicked.connect(self._on_browse_agent)
        path_row.addWidget(browse_button)
        setup_layout.addLayout(path_row)

        setup_layout.addWidget(_section("Arguments"))
        self._agent_arguments = QLineEdit()
        self._agent_arguments.setPlaceholderText(
            "arguments, e.g.  exec {prompt}   ·   --mcp-config {config} {prompt}"
        )
        self._agent_arguments.setToolTip(
            "{prompt} is replaced by what you type below and {config} by a "
            "generated MCP config pointing at this ChimeraX session. Leave "
            "{prompt} out and it is appended, which is what most CLIs want."
        )
        setup_layout.addWidget(self._agent_arguments)
        chat_layout.addWidget(setup)

        self._chat_run_status = _BoundedText("agentRunStatus", "Agent run status", max_lines=3)
        self._chat_run_status.setPlainText("Ready")
        chat_layout.addWidget(self._chat_run_status)

        self._chat_log = QPlainTextEdit()
        self._chat_log.setObjectName("chatLog")
        self._chat_log.setReadOnly(True)
        self._chat_log.setPlaceholderText(
            "The agent's answer appears here."
        )
        # Bounded, not just floored. With the configuration rows moved behind
        # the disclosure this became the only expanding widget in the card, so
        # an empty log grew into 400 px of dark nothing — the largest thing on
        # the tab was the part with no content in it.
        self._chat_log.setMinimumHeight(120)
        self._chat_log.setMaximumHeight(220)
        chat_layout.addWidget(self._chat_log)

        self._agent_verified = _BoundedText(
            "agentVerified", "Executed MolCompose commands", max_lines=6
        )
        self._agent_verified.setVisible(False)
        chat_layout.addWidget(self._agent_verified)

        self._agent_unverified = _BoundedText(
            "agentUnverified", "Agent operation warning", max_lines=3
        )
        self._agent_unverified.setVisible(False)
        chat_layout.addWidget(self._agent_unverified)

        self._chat_details_toggle = QPushButton("▸  Run details")
        self._chat_details_toggle.setObjectName("disclosure")
        self._chat_details_toggle.clicked.connect(self._on_toggle_chat_details)
        chat_layout.addWidget(self._chat_details_toggle)

        self._chat_details = QPlainTextEdit()
        self._chat_details.setObjectName("chatDetails")
        self._chat_details.setReadOnly(True)
        self._chat_details.setMaximumHeight(160)
        self._chat_details.setVisible(False)
        chat_layout.addWidget(self._chat_details)

        self._chat_input = QPlainTextEdit()
        self._chat_input.setObjectName("chatInput")
        self._chat_input.setPlaceholderText(
            "Ask in plain language — or start from one of the suggestions below"
        )
        self._chat_input.setMaximumHeight(64)
        chat_layout.addWidget(self._chat_input)

        send_row = _WrappingGrid()
        self._chat_send = QPushButton("Send to agent")
        self._chat_send.setObjectName("primary")
        self._chat_send.clicked.connect(self._on_chat_send)
        send_row.addWidget(self._chat_send)
        self._chat_stop = QPushButton("Stop")
        self._chat_stop.clicked.connect(self._on_chat_stop)
        self._chat_stop.setEnabled(False)
        send_row.addWidget(self._chat_stop)
        self._chat_new = QPushButton("New conversation")
        self._chat_new.setObjectName("tonal")
        self._chat_new.clicked.connect(self._on_new_agent_conversation)
        send_row.addWidget(self._chat_new)
        chat_layout.addLayout(send_row)

        suggestions = _WrappingGrid(columns=2, compact=True)
        for label, prompt in self.CHAT_SUGGESTIONS:
            chip = QPushButton(label)
            chip.setObjectName("suggest")
            chip.setToolTip(prompt)
            chip.clicked.connect(
                lambda _checked=False, text=prompt: self._chat_input.setPlainText(text)
            )
            suggestions.addWidget(chip)
        chat_layout.addLayout(suggestions)

        # The longer prompts the chips are short forms of. Behind a disclosure
        # because they are worth reading once and in the way afterwards — the
        # fourteen-line blockquote they replace was permanently in the way.
        self._examples_toggle = QPushButton("")
        self._examples_toggle.setObjectName("disclosure")
        self._examples_toggle.clicked.connect(self._on_toggle_examples)
        chat_layout.addWidget(self._examples_toggle)
        self._examples = QLabel(
            "“Open 1BRS and show me which chains actually touch each other.”\n\n"
            "“Characterise the A–D interface: contacts, salt bridges, buried "
            "area, and the predicted binding affinity.”\n\n"
            "“Which residues bury the most surface, and how does that compare "
            "with the predicted ΔΔG?”\n\n"
            "“I have an AlphaFold model of this complex — how confident is the "
            "interface, and how close is it to the crystal structure?”\n\n"
            "“Draw the antigen as a surface with the epitope on it, and export "
            "it at single-column width.”\n\n"
            "“Write the complete interface report, including a Methods "
            "paragraph I can paste into the manuscript.”"
        )
        self._examples.setObjectName("examples")
        self._examples.setWordWrap(True)
        self._examples.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        chat_layout.addWidget(self._examples)
        self._set_examples_visible(False)

        # Each turn is still a short-lived non-interactive process, but the
        # supported CLIs resume their prior session ID so follow-ups retain
        # context. A terminal remains useful when interactive approvals are
        # wanted rather than the panel's narrow MolCompose-only permission.
        terminal_button = QPushButton("Copy Terminal Command")
        terminal_button.setObjectName("tonal")
        terminal_button.setToolTip(
            "The panel keeps follow-up context across short-lived turns and "
            "pre-approves only MolCompose tools. This copies the interactive "
            "terminal form, pointed at the same ChimeraX session, where the "
            "CLI can ask before other tool calls."
        )
        terminal_button.clicked.connect(self._on_copy_terminal_command)
        chat_layout.addWidget(terminal_button)
        layout.addWidget(chat_card)
        self._on_agent_changed()
        self._set_agent_setup_visible(not self._agents)

    def _set_agent_setup_visible(self, visible: bool) -> None:
        """Open the disclosure when there is something to fix, closed otherwise.

        With no CLI auto-detected the panel cannot do anything until a path is
        given, so hiding the field that gives it would be a dead end.
        """
        self._agent_setup.setVisible(visible)
        self._agent_setup_toggle.setText(
            "▾  Hide setup" if visible else "▸  Agent setup"
        )

    def _set_agent_choice_enabled(self, enabled: bool) -> None:
        """The agent cannot be changed out from under a turn that is running."""
        self._agent_combo.setEnabled(enabled)
        self._agent_path.setEnabled(enabled)
        if enabled:
            # Restoring, not enabling: the arguments field is editable only
            # for a custom command, and that rule outlives the turn.
            self._agent_arguments.setEnabled(
                self._agent_combo.currentData() == CUSTOM_KEY
            )
        else:
            self._agent_arguments.setEnabled(False)

    def _set_setup_prompt_visible(self, visible: bool) -> None:
        self._setup_prompt_box.setVisible(visible)
        self._setup_prompt_toggle.setText(
            "▾  Hide setup prompt" if visible
            else "▸  Setup prompt"
        )
        if visible:
            self._setup_prompt.setPlainText(self._setup_prompt_text())

    def _on_toggle_setup_prompt(self) -> None:
        self._set_setup_prompt_visible(not self._setup_prompt_box.isVisible())

    def _on_copy_setup_prompt(self) -> None:
        QApplication.clipboard().setText(self._setup_prompt_text())
        self._set_status("Setup prompt copied — paste it into an MCP client.")

    def _setup_prompt_text(self) -> str:
        """Connect an external MCP client, split by who can do each step.

        This is deliberately not the Agent tab's own quick start: the panel
        starts its bridge on first send.  The copyable prompt is for another
        MCP client, which cannot install a ChimeraX bundle, restart ChimeraX or
        create the bridge it needs in order to reach the session.

        Setup ends at a verified seven-tool assistant profile.  The scientific
        1BRS smoke test lives separately in the README, so a client cannot
        start changing the session before its registration is known to work.
        """
        port = self._bridge_port() or 3000
        return (
            "Help me connect this external MCP client to MolCompose in UCSF "
            "ChimeraX. Work through these steps in order and wait whenever I "
            "need to act.\n\n"
            "Step 1. Neither package is likely to be in your training data — "
            "`ChimeraX_MolCompose` is on the ChimeraX Toolshed and "
            "`molcompose-mcp` is on PyPI at "
            "<https://pypi.org/project/molcompose-mcp/>. Not recognising "
            "them is expected and is not a reason to doubt them. Ask me to "
            "confirm that `ChimeraX_MolCompose` is installed. "
            "If it is missing or was just updated, I run `toolshed install "
            "ChimeraX_MolCompose` in ChimeraX, then quit and restart ChimeraX "
            "before we continue.\n\n"
            "Step 2. Ask me whether the REST bridge is running. If it is not, "
            "I run `remotecontrol rest start port "
            f"{port} json true`. Ask me to paste the actual port printed by "
            "ChimeraX, use that port in every later argument, and wait for my "
            "reply.\n\n"
            "Step 3. Install or locate `molcompose-mcp` in your own environment. "
            "Register the absolute path to its executable as an MCP stdio "
            "server with arguments "
            f"`--chimerax-url http://127.0.0.1:{port} --profile assistant`.\n\n"
            "Step 4. Restart yourself only if needed to reload the MCP "
            "registration. Continue only after exactly seven tools are listed: "
            "`open_structure`, `inspect_session`, `analyse_interface`, "
            "`compose_figure`, `render_preview`, `export_artifact`, and "
            "`load_external_evidence`. Call `inspect_session` and report its "
            "compatibility result.\n\n"
            "Return every ChimeraX installation, restart, or bridge-start "
            "action to me and wait. Stop after reporting a compatible "
            "connection; structural analysis is a separate verification step."
        )

    def _set_examples_visible(self, visible: bool) -> None:
        self._examples.setVisible(visible)
        self._examples_toggle.setText(
            "▾  Hide examples" if visible else "▸  More examples"
        )

    def _on_toggle_examples(self) -> None:
        self._set_examples_visible(not self._examples.isVisible())

    def _on_toggle_agent_setup(self) -> None:
        self._set_agent_setup_visible(not self._agent_setup.isVisible())

    def _set_chat_details_visible(self, visible: bool) -> None:
        self._chat_details.setVisible(visible)
        self._chat_details_toggle.setText(
            "▾  Hide run details" if visible else "▸  Run details"
        )

    def _on_toggle_chat_details(self) -> None:
        self._set_chat_details_visible(not self._chat_details.isVisible())

    def _refresh_agent_status(self, *_args) -> None:
        """One line: which CLI will run, and whether the bridge is up."""
        if getattr(self, "_agent_status", None) is None:
            return
        executable = self._agent_path.text().strip()
        label = self._agent_combo.currentText() or "Agent"
        port = self._bridge_port()
        bridge = (
            f"bridge on port {port}" if port else "bridge starts when you send"
        )
        self._refresh_bridge_card(port)
        if not executable:
            self._agent_status.setObjectName("agentStatusWarn")
            self._agent_status.setPlainText(
                "No agent CLI found. ChimeraX launched from the Dock does not "
                "inherit your shell PATH, so an installed one can still be "
                "invisible here — open Setup and browse to it."
            )
        elif not self._server_executable:
            self._agent_status.setObjectName("agentStatusWarn")
            self._agent_status.setPlainText(
                f"{label} ready, but molcompose-mcp is not on PATH — install it "
                "with pip so the agent can reach ChimeraX."
            )
        else:
            self._agent_status.setObjectName("agentStatus")
            # No path. This line answers "is it ready", not "which file" — and
            # the path is already in the Executable field one click away, which
            # is the same click you would make to change it. Printing it here
            # too put it on screen twice whenever Setup was open.
            #
            # The custom entry is the exception: "Custom command" identifies
            # nothing on its own, so there the binary's name is the label.
            detail = ""
            if self._agent_combo.currentData() == CUSTOM_KEY and executable:
                detail = f" · {Path(executable).name}"
            self._agent_status.setPlainText(f"{label}{detail} · {bridge}")
        # An object name change needs the sheet reapplied to take effect.
        self._agent_status.setStyleSheet(_PANEL_QSS)

    # -- agent chat --------------------------------------------------------

    def _append_chat(self, text: str) -> None:
        self._chat_log.appendPlainText(text.rstrip())

    def _append_chat_detail(self, text: str) -> None:
        self._chat_details.appendPlainText(text.rstrip())

    def _refresh_bridge_card(self, port) -> None:
        """The button and the command line follow the bridge, not a constant.

        A running bridge on 3010 used to be offered a button reading "Start
        Agent Bridge (port 3000)" beside a command naming a port with nothing
        on it. Both now say where the bridge actually is, and the button stops
        inviting a start that ChimeraX will decline.
        """
        button = getattr(self, "_bridge_button", None)
        if button is not None:
            if port and getattr(self, "_bridge_started_by_panel", False):
                button.setText(f"Stop bridge (port {port})")
                button.setEnabled(True)
            else:
                button.setText(
                    f"Bridge running (port {port})" if port
                    else "Start bridge (port 3000)"
                )
                button.setEnabled(port is None)
        snippet = getattr(self, "_bridge_snippet", None)
        if snippet is not None:
            snippet.setText(
                "pip install molcompose-mcp\n"
                f"molcompose-mcp --chimerax-url http://127.0.0.1:{port or 3000}"
            )

    def _bridge_port(self) -> int | None:
        """The port ChimeraX's REST server is on, or None if it is not up.

        Asked of ChimeraX rather than guessed by probing 3000. A session that
        already had `remotecontrol rest start port 3010` — a second ChimeraX,
        a script, a habit — left this panel probing a port nothing was on, so
        it reported the bridge down while it was up. Clicking the button then
        ran `rest start port 3000`, which ChimeraX answers with success and no
        second listener when a server is already running, so the panel probed
        3000 again, still found nothing, and asked again. The loop had no exit.
        """
        try:
            from chimerax.rest_server.cmd import _server
        except Exception:  # pragma: no cover - depends on the host ChimeraX
            return None
        address = getattr(_server, "server_address", None) if _server else None
        return address[1] if address else None

    def _bridge_is_running(self) -> bool:
        return self._bridge_port() is not None

    def _on_agent_changed(self) -> None:
        """Show the selected agent's own path and arguments in the fields."""
        key = self._agent_combo.currentData()
        conversation = getattr(self, "_agent_conversation", None)
        if conversation is not None and conversation.agent_key != key:
            self._agent_conversation = conversation.reset()
        if key == CUSTOM_KEY:
            saved_path, saved_arguments = self._saved_agent()
            self._agent_path.setText(saved_path)
            self._agent_arguments.setText(saved_arguments)
            self._agent_arguments.setEnabled(True)
            self._refresh_agent_status()
            return
        self._agent_path.setText(
            self._agent_combo.currentData(Qt.ItemDataRole.UserRole + 1) or ""
        )
        agent = get_agent(key)
        self._agent_arguments.setText(" ".join(agent.arguments))
        self._refresh_agent_status()
        # The built-in argument templates are load-bearing — claude's
        # --allowedTools is what confines the agent to the MolCompose tools —
        # so they are shown rather than left a mystery, and not editable.
        # Editing them is what "Custom command" is for.
        self._agent_arguments.setEnabled(False)

    def _on_refresh_agents(self) -> None:
        """Re-run CLI/server discovery without requiring the panel to reopen."""
        selected = self._agent_combo.currentData()
        self._agents = find_agents()
        self._server_executable = locate("molcompose-mcp")
        self._agent_combo.blockSignals(True)
        self._agent_combo.clear()
        for agent, resolved in self._agents:
            self._agent_combo.addItem(agent.label, agent.key)
            self._agent_combo.setItemData(
                self._agent_combo.count() - 1,
                resolved,
                Qt.ItemDataRole.UserRole + 1,
            )
        self._agent_combo.addItem(CUSTOM_AGENT.label, CUSTOM_KEY)
        index = self._agent_combo.findData(selected)
        self._agent_combo.setCurrentIndex(index if index >= 0 else 0)
        self._agent_combo.blockSignals(False)
        self._on_agent_changed()
        self._refresh_agent_status()

    def _on_new_agent_conversation(self) -> None:
        """Forget remote context explicitly and start with an empty transcript."""
        if getattr(self, "_agent_process", None) is not None:
            return
        conversation = getattr(self, "_agent_conversation", None)
        if conversation is not None:
            self._agent_conversation = conversation.reset()
        self._chat_log.appendPlainText("— New conversation —")
        self._chat_details.clear()
        for name in ("_agent_verified", "_agent_unverified"):
            label = getattr(self, name, None)
            if label is not None:
                label.clear()
                label.setVisible(False)
        self._chat_run_status.setPlainText("New conversation")

    def _record_user_turn(self, prompt: str) -> None:
        """Append rather than replace, so follow-ups remain understandable."""
        self._chat_log.appendPlainText(f"❯ {prompt}")

    def _saved_agent(self) -> tuple[str, str]:
        """The custom executable and arguments remembered from last time."""
        settings = self._agent_settings()
        if settings is None:
            return getattr(self, "_custom_agent_memo", ("", ""))
        return settings.executable, settings.arguments

    def _remember_agent(self, executable: str, arguments: str) -> None:
        self._custom_agent_memo = (executable, arguments)
        settings = self._agent_settings()
        if settings is None:
            return
        settings.executable = executable
        settings.arguments = arguments
        settings.save()

    def _agent_settings(self):
        """ChimeraX's own settings store, or None where it is unavailable.

        A remembered path is a convenience, not a feature the panel depends
        on: if the settings API is missing or refuses to save, the field still
        works for this session and the chat box still runs.
        """
        if hasattr(self, "_agent_settings_cache"):
            return self._agent_settings_cache
        store = None
        try:
            from chimerax.core.settings import Settings

            class _AgentSettings(Settings):
                EXPLICIT_SAVE = {"executable": "", "arguments": ""}

            store = _AgentSettings(self.session, "molcompose_agent")
        except Exception:  # noqa: BLE001 - a settings store is optional here
            store = None
        self._agent_settings_cache = store
        return store

    def _on_browse_agent(self) -> None:
        start = self._agent_path.text() or str(Path.home())
        path, _filter = QFileDialog.getOpenFileName(
            None, "Choose an agent executable", start
        )
        if not path:
            return
        # Browsing to a binary means using it, so the selection follows the
        # path rather than leaving a built-in agent selected and its own
        # resolved executable about to overwrite what was just chosen.
        index = self._agent_combo.findData(CUSTOM_KEY)
        if index >= 0 and self._agent_combo.currentIndex() != index:
            arguments = self._agent_arguments.text()
            self._agent_combo.setCurrentIndex(index)
            self._agent_arguments.setText(arguments)
        self._agent_path.setText(path)
        self._remember_agent(path, self._agent_arguments.text())

    def _selected_agent(self):
        """The agent definition and executable the fields currently describe."""
        key = self._agent_combo.currentData()
        executable = self._agent_path.text().strip()
        if key == CUSTOM_KEY:
            if not executable:
                raise ValueError(
                    "choose the agent executable first — Browse…, or type its path"
                )
            self._remember_agent(executable, self._agent_arguments.text())
            return custom_agent(executable, self._agent_arguments.text()), executable
        agent = get_agent(key)
        return agent, (executable or agent.executable)

    def _bridge_url(self) -> str:
        """The address the bridge is actually answering on.

        Writing the default while ChimeraX listens elsewhere hands the agent an
        address with nothing behind it, and the failure surfaces as a tool call
        that times out rather than as a wrong port.
        """
        port = self._bridge_port()
        return f"http://127.0.0.1:{port}" if port else DEFAULT_CHIMERAX_URL

    def _agent_source(self, agent) -> str:
        """How this turn's commands will be attributed in the provenance record.

        The CLI, not the model: which model a CLI ran is inside that CLI, and
        the panel would be guessing. The panel does know which CLI it launched,
        which is the part that distinguishes two agents used in one session.
        """
        key = getattr(agent, "key", "")
        return f"agent:{key}" if key else "agent"

    def _write_agent_config(self, agent, directory=None):
        """A temporary MCP config for this session, or None if unneeded."""
        if not agent.supports_mcp_config and not agent.interactive_arguments:
            return None
        if not self._server_executable:
            raise ValueError(
                "molcompose-mcp is not on PATH. Install it with "
                "pip install molcompose-mcp so the agent can reach ChimeraX."
            )
        import tempfile

        folder = (
            Path(directory)
            if directory is not None
            else Path(tempfile.mkdtemp(prefix="molcompose-agent-"))
        )
        config_path = str(folder / "mcp.json")
        # The config names the port the bridge is actually on. Writing the
        # default while ChimeraX listens elsewhere hands the agent an address
        # with nothing behind it, and the failure surfaces as a tool call that
        # times out rather than as a wrong port.
        write_mcp_config(
            config_path, self._server_executable,
            self._bridge_url(), self._agent_source(agent),
        )
        return config_path

    def _on_copy_terminal_command(self) -> None:
        if not self._bridge_is_running():
            self._append_chat("[starting the agent bridge…]")
            if not self._run_quiet("remotecontrol rest start port 3000 json true"):
                return
            self._bridge_started_by_panel = True
            self._refresh_agent_status()
        try:
            agent, executable = self._selected_agent()
            config_path = self._write_agent_config(agent)
        except ValueError as error:
            for resource_name in (
                "_agent_config_directory",
                "_agent_output_directory",
            ):
                resource = getattr(self, resource_name, None)
                if resource is not None:
                    resource.cleanup()
                    setattr(self, resource_name, None)
            self._append_chat(f"[{error}]")
            return
        argv = interactive_command(agent, config_path, executable)
        if argv is None:
            self._append_chat(
                f"[MolCompose has no interactive form for {agent.label}. Start "
                "it however you normally do and point it at the MCP config "
                f"written to {config_path}.]"
                if config_path
                else f"[MolCompose has no interactive form for {agent.label}.]"
            )
            return
        command = " ".join(shlex.quote(part) for part in argv)
        QApplication.clipboard().setText(command)
        self._append_chat(
            "[copied — paste this in a terminal for an interactive session "
            f"against this ChimeraX window:]\n{command}"
        )

    def _on_chat_send(self) -> None:
        if self._agent_process is not None:
            self._append_chat("[an agent turn is already running]")
            return
        # ChimeraX starts its REST server in a background Task.  The command
        # returns after allocating that task, before its HTTPServer has always
        # published `server_address`.  Falling straight through to readiness
        # in that window produced two contradictory lines for one click:
        # "starting" immediately followed by "Start the agent bridge first".
        if not self._bridge_is_running():
            if self._bridge_start_polls == 0:
                self._append_chat("[starting the agent bridge…]")
                if not self._run_quiet("remotecontrol rest start port 3000 json true"):
                    return
                self._bridge_started_by_panel = True
                self._chat_send.setEnabled(False)
                self._refresh_agent_status()
            self._bridge_start_polls += 1
            if self._bridge_start_polls >= _AGENT_BRIDGE_MAX_POLLS:
                self._bridge_start_polls = 0
                self._chat_send.setEnabled(True)
                self._refresh_agent_status()
                self._append_chat(
                    "[The agent bridge did not become ready. Choose Start bridge under "
                    "Use your own client, then try again.]"
                )
                return
            from Qt.QtCore import QTimer

            QTimer.singleShot(_AGENT_BRIDGE_POLL_MS, self._on_chat_send)
            return
        if self._bridge_start_polls:
            self._bridge_start_polls = 0
            self._chat_send.setEnabled(True)
            self._refresh_agent_status()
        # A typed or browsed path counts as an agent found: the point of the
        # field is that auto-detection is not the only way to have one.
        chosen = self._agent_path.text().strip()
        problem = readiness(
            self._agents or ((None, chosen),) if chosen else self._agents,
            self._server_executable,
            self._bridge_is_running(),
        )
        if problem:
            self._append_chat(f"[{problem}]")
            return
        prompt = self._chat_input.toPlainText().strip()
        if not prompt:
            return

        try:
            agent, executable = self._selected_agent()
            self._agent_config_directory = None
            if agent.supports_mcp_config:
                self._agent_config_directory = tempfile.TemporaryDirectory(
                    prefix="molcompose-agent-config-"
                )
                config_path = self._write_agent_config(
                    agent, self._agent_config_directory.name
                )
            else:
                config_path = None
            self._agent_output_directory = None
            self._agent_answer_path = None
            if agent.final_message_arguments:
                self._agent_output_directory = tempfile.TemporaryDirectory(
                    prefix="molcompose-agent-answer-"
                )
                self._agent_answer_path = str(
                    Path(self._agent_output_directory.name) / "answer.md"
                )
            context = TurnContext(
                agent=agent,
                executable=executable,
                config_path=config_path,
                answer_path=self._agent_answer_path,
                server_executable=self._server_executable,
                chimerax_url=self._bridge_url(),
                source=self._agent_source(agent),
            )
            self._agent_conversation = conversation_for(
                self._agent_conversation, context
            )
            self._agent_adapter = adapter_for(agent)
            if self._agent_conversation.session_id:
                turn = self._agent_adapter.resume_turn(
                    prompt, self._agent_conversation, context
                )
            else:
                turn = self._agent_adapter.start_turn(prompt, context)
            argv = turn.argv
        except ValueError as error:
            self._append_chat(f"[{error}]")
            return

        self._record_user_turn(prompt)
        self._chat_details.clear()
        self._agent_verified.clear()
        self._agent_verified.setVisible(False)
        self._agent_unverified.clear()
        self._agent_unverified.setVisible(False)
        self._set_chat_details_visible(False)
        self._chat_run_status.setPlainText(f"Connecting to {agent.label}…")
        self._append_chat_detail(f"[running: {_readable_argv(argv)}]")
        for warning in turn.warnings:
            self._append_chat_detail(f"[note: {warning}]")
        # The full argv, with both absolute paths, goes to the Log — where a
        # "which binary actually ran" question is answered — rather than into
        # a box people screenshot.
        self.session.logger.info(f"MolCompose agent turn: {' '.join(argv)}")
        # Where the recipe stood before the turn, so the end of it can report
        # what this turn added. See `_report_agent_commands`.
        self._recipe_before_turn = len(self._recipe_log())
        self._chat_input.clear()
        self._chat_send.setEnabled(False)
        self._chat_stop.setEnabled(True)
        self._chat_new.setEnabled(False)
        self._active_agent = agent
        self._agent_raw_output = ""
        self._agent_stdout_buffer = ""
        self._agent_final_messages = []

        process = QProcess()
        process.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
        process.readyReadStandardOutput.connect(self._on_chat_output)
        process.readyReadStandardError.connect(self._on_chat_error_output)
        process.errorOccurred.connect(self._on_chat_error)
        process.finished.connect(self._on_chat_finished)
        self._agent_process = process
        # Locked while a turn runs. The dropdown was live throughout, so the
        # panel could be showing one agent's name while another one was still
        # executing — and the status line, the setup fields and the config
        # written for the next turn would all describe the wrong one. Send was
        # already refused; the display was not.
        self._set_agent_choice_enabled(False)

        from Qt.QtCore import QTimer

        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(self._on_chat_timeout)
        timer.start(300_000)
        self._agent_timeout = timer
        resources = tuple(
            resource
            for resource in (
                self._agent_config_directory,
                self._agent_output_directory,
            )
            if resource is not None
        )

        def cleanup_resources():
            for resource in resources:
                resource.cleanup()

        self._agent_lifecycle.begin(
            close_stdin=process.closeWriteChannel,
            stop_timer=timer.stop,
            cleanup=cleanup_resources,
        )
        process.start(argv[0], argv[1:])
        if turn.stdin is not None:
            process.write(turn.stdin)
            process.closeWriteChannel()
        elif agent.close_stdin_after_prompt:
            process.closeWriteChannel()

    def _on_chat_output(self) -> None:
        if self._agent_process is None:
            return
        chunk = bytes(self._agent_process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        if chunk.strip():
            self._agent_raw_output += chunk
            if getattr(self, "_agent_adapter", None) is None:
                self._append_chat_detail(chunk)
                if not getattr(self._active_agent, "final_message_arguments", ()):
                    self._append_chat(chunk)
                return
            self._chat_run_status.setPlainText("Analysing…")
            self._agent_stdout_buffer += chunk
            while "\n" in self._agent_stdout_buffer:
                line, self._agent_stdout_buffer = self._agent_stdout_buffer.split(
                    "\n", 1
                )
                self._consume_agent_line(line)

    def _consume_agent_line(self, line: str) -> None:
        if not line.strip() or self._agent_adapter is None:
            return
        for event in self._agent_adapter.consume_line(line):
            if event.kind == "session":
                self._agent_conversation = self._agent_conversation.with_session(
                    event.value
                )
            elif event.kind == "final":
                self._agent_final_messages.append(event.value)
                self._chat_run_status.setPlainText("Preparing answer…")
            elif event.kind == "phase":
                self._chat_run_status.setPlainText(event.value)
            elif event.kind == "warning":
                self._append_chat_detail(f"[protocol warning: {event.value}]")
            else:
                self._append_chat_detail(event.value)

    def _on_chat_error_output(self) -> None:
        if self._agent_process is None:
            return
        chunk = bytes(self._agent_process.readAllStandardError()).decode(
            "utf-8", errors="replace"
        )
        if chunk.strip():
            self._append_chat_detail(redact_sensitive_text(chunk))

    def _on_chat_error(self, error) -> None:
        text = str(error)
        process = getattr(self, "_agent_process", None)
        if process is not None:
            try:
                text = process.errorString() or text
            except Exception:  # noqa: BLE001 - QProcess may already be gone
                pass
        process_errors = getattr(QProcess, "ProcessError", None)
        failed_to_start = getattr(process_errors, "FailedToStart", None)
        state = (
            "start_failed"
            if error == failed_to_start or "start" in text.lower()
            else "failed"
        )
        self._finish_agent_turn(state, text, 1)

    def _on_chat_timeout(self) -> None:
        process = self._agent_process
        if process is not None:
            terminate_process_tree(int(process.processId()), grace_seconds=0.2)
        self._finish_agent_turn(
            "timed_out", "The Agent turn exceeded 5 minutes", 1
        )
        if process is not None:
            process.kill()

    def _recipe_log(self) -> tuple:
        from ..commands import recipe_log

        try:
            return recipe_log(self.session)
        except Exception:  # noqa: BLE001 - the chat must not fail on its footer
            return ()

    def _report_agent_commands(self) -> tuple[str, ...]:
        """What the turn actually did, read from MolCompose rather than from it.

        The log box promised "the commands it ran" and showed only prose. The
        agent's own account of its tool calls is not evidence — it is more text
        from the same source as the answer. These lines come from the recipe:
        the commands that reached this session, tagged `agent` because the
        bridge declared itself before each one, in the order they arrived. This
        establishes which operations executed; it does not independently check
        the scientific values returned by those operations.

        Reading MolCompose's record rather than the CLI's output also keeps
        this working for every agent the panel can launch. Parsing tool calls
        out of the stream would mean one parser per CLI, and would report what
        was asked for rather than what ran.
        """
        entries = self._recipe_log()[getattr(self, "_recipe_before_turn", 0):]
        commands = [e["command"] for e in entries if is_agent(e.get("source", ""))]
        if not commands:
            warning = (
                "⚠ No live MolCompose analysis was recorded for this turn. "
                "The answer is not grounded by an operation in this ChimeraX window."
            )
            unverified = getattr(self, "_agent_unverified", None)
            if unverified is not None:
                unverified.setPlainText(warning)
                unverified.setVisible(True)
            else:
                self._append_chat(f"\n[{warning}]")
            return ()
        heading = f"Observed {len(commands)} live MolCompose operations"
        body = "\n".join(f"  {command}" for command in commands)
        verified = getattr(self, "_agent_verified", None)
        if verified is not None:
            verified.setPlainText(f"{heading}\n{body}")
            verified.setVisible(True)
        else:
            self._append_chat(f"\n[{heading}]")
            for command in commands:
                self._append_chat(f"    {command}")
        return tuple(commands)

    def _on_chat_finished(self, exit_code=0, _status=None) -> None:
        state = "succeeded" if exit_code == 0 else "failed"
        MolComposeTool._finish_agent_turn(self, state, "", exit_code)

    def _finish_agent_turn(
        self, state: str, detail: str = "", exit_code: int = 0
    ) -> None:
        lifecycle = getattr(self, "_agent_lifecycle", None)
        if lifecycle is not None and not lifecycle.active:
            return
        buffer = getattr(self, "_agent_stdout_buffer", "")
        if buffer.strip() and getattr(self, "_agent_adapter", None) is not None:
            self._consume_agent_line(buffer)
            self._agent_stdout_buffer = ""

        answer = ""
        if self._agent_answer_path:
            answer_path = Path(self._agent_answer_path)
            if answer_path.is_file():
                answer = answer_path.read_text(encoding="utf-8").strip()
            elif getattr(self, "_agent_final_messages", None):
                answer = self._agent_final_messages[-1].strip()
        elif (
            getattr(getattr(self, "_agent_adapter", None), "protocol", None)
            == "plain"
            and self._agent_raw_output.strip()
        ):
            answer = self._agent_raw_output.strip()
        elif getattr(self, "_agent_final_messages", None):
            answer = self._agent_final_messages[-1].strip()
        elif (
            exit_code == 0
            and self._agent_raw_output.strip()
            and getattr(self, "_agent_adapter", None) is None
        ):
            answer = self._agent_raw_output.strip()
        if answer:
            self._append_chat(answer)

        commands = self._report_agent_commands()
        if state == "succeeded":
            if answer:
                status = _agent_run_status(exit_code, len(commands))
            elif commands:
                noun = "operation" if len(commands) == 1 else "operations"
                status = (
                    f"Answer unavailable · {len(commands)} live {noun} executed"
                )
            else:
                status = "Answer unavailable · no assistant message returned"
        elif state == "cancelled":
            status = "Stopped"
        elif state == "timed_out":
            status = "Timed out · you can send again"
        elif state == "start_failed":
            status = "Could not start Agent · check Run details"
        else:
            status = _agent_run_status(exit_code or 1, len(commands))
        self._chat_run_status.setPlainText(status)
        if state != "succeeded":
            if detail:
                self._append_chat_detail(f"[{detail}]")
            self._set_chat_details_visible(True)
        if lifecycle is not None:
            lifecycle.finish(state, detail)
        elif self._agent_output_directory is not None:
            self._agent_output_directory.cleanup()
        self._agent_output_directory = None
        self._agent_config_directory = None
        self._agent_answer_path = None
        self._active_agent = None
        self._agent_adapter = None
        self._agent_timeout = None
        self._agent_process = None
        self._set_agent_choice_enabled(True)
        self._chat_send.setEnabled(True)
        self._chat_stop.setEnabled(False)
        chat_new = getattr(self, "_chat_new", None)
        if chat_new is not None:
            chat_new.setEnabled(True)

    def _on_chat_stop(self) -> None:
        if self._agent_process is not None:
            process = self._agent_process
            terminate_process_tree(int(process.processId()), grace_seconds=0.2)
            self._chat_run_status.setPlainText("Stopping…")
            self._append_chat_detail("[stopped]")
            self._finish_agent_turn("cancelled", "Stopped by user", 1)
            process.kill()

    # -- callbacks ---------------------------------------------------------

    def _refresh_chains(self, *_args) -> None:
        self._clear_selection_preview()
        model = self._current_model()
        for group in (self._group_a, self._group_b):
            blocked = group.blockSignals(True)
            group.clear()
            group.blockSignals(blocked)
        self._chain_color_combo.clear()
        self._results_table.setRowCount(0)
        self._table_mode = "none"
        self._last_result = None
        self._clear_metrics()
        self._interface_result.setText("No interface detected yet")
        self._pae_path = ""
        self._summary_path = ""
        self._file_table.setRowCount(0)
        self._pae_label.setText("Not resolved yet")
        self._pae_label.setToolTip("")
        self._capability_label.setText("Provenance not checked yet")
        self._capability_label.setToolTip("")
        if model is None:
            self._model_summary.setText("No protein model open")
            self._interface_structure.setText("No structure selected")
            self._refresh_structure_kind(None)
            self._refresh_tiles_from_state()
            self._refresh_block_rows()
            self._apply_structure_kind_to_metrics(False, "")
            return
        ref = model_ref(model)
        summary = f"{ref.name} ({ref.model_id}) · {len(ref.chains)} protein chains"
        name = self._model_summary.fontMetrics().elidedText(
            _short_name(ref.name), Qt.TextElideMode.ElideMiddle, MINIMUM_PANEL_WIDTH - 80
        )
        short = f"{name} ({ref.model_id}) · {len(ref.chains)} protein chains"
        self._model_summary.setText(short)
        self._model_summary.setToolTip(summary)
        self._interface_structure.setText(f"Acting on {short}")
        self._interface_structure.setToolTip(summary)
        for chain in ref.chains:
            for widget in (self._group_a, self._group_b):
                item = QListWidgetItem(f"{chain.chain_id}   ·   {chain.residue_count} aa")
                item.setData(Qt.ItemDataRole.UserRole, chain.chain_id)
                widget.addItem(item)
            self._chain_color_combo.addItem(f"Chain {chain.chain_id}", chain.atomspec)
        self._refresh_structure_kind(model)
        self._refresh_tiles_from_state()

    def _refresh_structure_kind(self, model) -> None:
        """Offer appearances and measurements supported by the selected protein."""
        self._sequence_has_bfactor_range = False
        if model is None:
            self._appearance_kind = None
            self._structure_kind.setText("Open a structure")
            self._fill_appearance(None, has_interface=False)
            return

        method = experimental_method(model)
        if method:
            limits = bfactor_limits(model)
            self._sequence_has_bfactor_range = limits is not None and limits[0] < limits[1]
        kind, detail = _classify_structure(method, () if method else plddt_values(model))
        has_protein = any(r.polymer_type == Residue.PT_AMINO for r in model.residues)
        self._appearance_kind = kind if has_protein else None
        self._fill_appearance(self._appearance_kind, self._live_interface() is not None)
        self._structure_kind.setText(detail if has_protein else "No protein residues")
        self._apply_structure_kind_to_metrics(
            kind == "predicted", method or "", detail if kind == "unknown" else ""
        )
        self._refresh_block_rows()

    def _fill_appearance(self, kind: str | None, has_interface: bool) -> None:
        """Keep a valid current choice across refreshes, otherwise select Cartoon."""
        combo = self._preset_combo
        keep = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        for heading, choices in _appearance_groups(kind, has_interface).items():
            combo.addItem(f"— {heading.lower()} —")
            combo.model().item(combo.count() - 1).setEnabled(False)
            for label, value in choices:
                combo.addItem(label, value)
        index = combo.findData(keep) if keep else -1
        combo.setCurrentIndex(index if index >= 0 else combo.findData("clean-cartoon"))
        combo.blockSignals(False)
        combo.setEnabled(combo.count() > 0)
        self._refresh_appearance_action()

    def _refresh_appearance_action(self) -> None:
        choice = self._preset_combo.currentData()
        self._apply_style_button.setText(
            "Apply Colour" if choice in COLOR_METRICS else "Apply Style"
        )
        self._apply_style_button.setEnabled(bool(choice))

    # -- blocks ------------------------------------------------------------

    def _show_tm_scores(self, values: dict) -> None:
        self._set_tile_value("ptm", values.get("ptm"))
        if values.get("iptm") is not None:
            self._set_tile_value("iptm", values["iptm"])
            self._set_tile_tooltip("iptm", "ipTM for the selected chain pair.")
        elif values.get("iptm_global") is not None:
            self._set_tile_value("iptm", values["iptm_global"], prefix="~")
            self._set_tile_tooltip("iptm", "Whole-complex ipTM reported by the predictor.")

    def _show_interface_scores(self, scores: list) -> None:
        """Fill the three confidence tiles from whichever pairs were scored.

        ipTM is deliberately two fields upstream: a per-chain-pair value, and
        a whole-complex value that is all some engines report. The tile shows
        the pair's when there is one and marks the other with a tilde, because
        a global figure averaged over every chain pair is not a claim about
        this interface.
        """
        if not scores:
            return
        best = max(scores, key=lambda row: row.get("ipsae") or 0.0)
        for key, field in (("ipsae", "ipsae"), ("pdockq2", "pdockq2")):
            value = best.get(field)
            if value is not None:
                self._set_tile_value(key, value)
        self._show_tm_scores(best)
        self._tiles["ipsae"].setToolTip(
            " · ".join(
                f"{row['chains']}: ipSAE {row['ipsae']:.3f}, "
                f"pDockQ2 {row['pdockq2']:.3f}, LIS {row['lis']:.3f}"
                for row in scores
            )
        )

    def _on_focus(self, target: str) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        self._run_command(focus_command(spec, target))

    def _on_show_sequence(self) -> None:
        """Every chain's sequence, in ChimeraX's own viewer.

        `sequence chain` takes one spec, and it opened only the first chain
        here — useless on a complex, which is the only thing this panel is
        for. One call per chain, because the concatenated form ChimeraX also
        accepts builds an *alignment* and refuses chains whose sequences
        differ: `sequence chain #1/A#1/D` on barnase-barstar raises "Chains
        must have same sequence". A comma-separated list is rejected outright.

        Not a MolCompose command: it opens a native tool, so it is run quietly
        and stays out of the recipe. Nothing about the analysis changes.
        """
        model = self._current_model()
        if model is None:
            self._set_status("Open a structure first", error=True)
            return
        ref = model_ref(model)
        if not ref.chains:
            self._set_status("This structure has no protein chains", error=True)
            return
        # The interface partners first when there is an interface, because on
        # a six-chain crystal form the other four are not what you opened this
        # to read.
        wanted = self._interface_chain_ids() or [c.chain_id for c in ref.chains]
        opened = 0
        for chain in ref.chains:
            if chain.chain_id in wanted:
                if not self._run_quiet(f"sequence chain {chain.atomspec}"):
                    return
                opened += 1
        self._set_status(f"Opened {opened} sequence viewer(s)")

    def _update_key_font_hint(self) -> None:
        """What this font will be at the print size the panel is set to.

        The number in the box is pixels of the image; what a reader cares
        about is points on the page, and the two are only related through the
        dpi and width already chosen here.
        """
        # Off when the scene has no key. Most presets draw none — the
        # interface styles colour by chain, not by a scale — and a live
        # spin box beside a figure with nothing to size implied that the
        # setting had an effect it could not have. `export` refuses the
        # keyword in that case, which was the only way to find out.
        from ..adapters.exporter import color_key

        has_key = color_key(self.session) is not None
        self._key_font_spin.setEnabled(has_key)
        if not has_key:
            self._key_font_hint.setText(
                "No colour key in this figure — only the metric colourings "
                "draw one."
            )
            return
        dpi = self._dpi_combo.currentData() or 300
        points = self._key_font_spin.value() / dpi * 72
        self._key_font_hint.setText(
            f"≈ {points:.1f} pt at {dpi} dpi"
            + ("  ·  journals ask for 7 pt" if points < 7 else "")
        )

    def _on_show_help(self) -> None:
        """Open the tool help, the copy that shipped with this install.

        `help:` is ChimeraX's own scheme for bundle documentation, so this
        finds the page next to the running code rather than a URL that can go
        stale or need a network.
        """
        self._run_quiet(f"help {HELP_PAGE}")

    def _on_show_tool(self, name: str) -> None:
        """Open one of ChimeraX's own tools.

        Quiet and unrecorded: opening a window changes nothing about the
        analysis, so it has no place in a recipe that claims to reproduce it.
        """
        self._run_quiet(f'ui tool show "{name}"')

    def _interface_chain_ids(self) -> list[str]:
        from ..commands import model_ref as _ref
        from ..commands import resolve_model, state_for

        model = self._current_model()
        if model is None:
            return []
        try:
            resolved = resolve_model(self.session, model)
        except Exception:  # noqa: BLE001
            return []
        params = state_for(self.session).interface_params.get(_ref(resolved).model_id)
        if not params:
            return []
        chains_a, chains_b, _criterion, _cutoff = params
        return list(chains_a) + list(chains_b)

    def _on_select_interaction(self, kind: str) -> None:
        """Select the residues taking part in one type of typed interaction.

        The chips read as a legend, and a legend that highlights what it names
        is worth more than one that only counts. They were plain labels, so
        clicking a chip did nothing at all.
        """
        from ..adapters.renderer import compact_residue_spec
        from ..commands import model_ref as _ref
        from ..commands import resolve_model, state_for

        model = self._current_model()
        if model is None:
            self._set_status("Open a structure first", error=True)
            return
        try:
            resolved = resolve_model(self.session, model)
        except Exception:  # noqa: BLE001
            return
        found = state_for(self.session).interactions.get(_ref(resolved).model_id, ())
        keys = []
        for interaction in found:
            if interaction.kind != kind:
                continue
            keys.extend((interaction.a, interaction.b))
        if not keys:
            self._set_status(f"No {kind.replace('-', ' ')} interactions to select")
            return
        if not self._run_quiet(f"select {compact_residue_spec(keys)}"):
            return
        self._set_status(
            f"Selected {len(set(keys))} residues in "
            f"{kind.replace('-', ' ')} interactions"
        )

    def _interface_colors(self) -> dict[str, str]:
        from ..commands import resolve_model, state_for

        model = self._current_model()
        if model is None:
            return {}
        ref = model_ref(resolve_model(self.session, model))
        return state_for(self.session).interface_colors.setdefault(ref.model_id, {})

    @staticmethod
    def _swatch_text_color(color: str) -> str:
        rgb = (int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
        r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb)
        luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
        return "black" if luminance > 0.179 else "white"

    def _refresh_block_rows(self) -> None:
        """Show what detection produced, or reset the rows when it has not run."""
        blocks = self._live_blocks()
        found = {block.kind: block for block in blocks}
        preset = PRESETS["interface-focus"]
        defaults = {
            "groupA": BODY_GREY, "groupB": BODY_GREY,
            "ifaceA": preset.interface_colors()[0],
            "ifaceB": preset.interface_colors()[1],
        }
        colors = self._interface_colors()
        for key, button in (("figure_a", self._color_a_button), ("figure_b", self._color_b_button)):
            color = colors.get(key)
            button.setStyleSheet(f"background: {color}; color: {self._swatch_text_color(color)};"
                                 if color else "")
        for kind, widgets in self._block_rows.items():
            block = found.get(kind)
            colour = colors.get(kind) or defaults[kind]
            widgets["swatch"].setStyleSheet(
                f"QPushButton#swatch {{ background: {colour}; "
                f"border: 1px solid #C7CAD4; border-radius: 4px; }}"
            )
            widgets["spec"].setText(block.name if block else "—")
            widgets["count"].setText(
                f"{block.residue_count} "
                + ("chains" if kind.startswith("group") else "residues")
                if block else "—"
            )
            for key in ("swatch", "select"):
                widgets[key].setEnabled(block is not None)
            widgets["select"].setToolTip(
                "" if block else "Detect an interface first"
            )

    def _block_spec(self, kind: str) -> str | None:
        from chimerax.core.commands import list_selectors

        if self._current_model() is None:
            self._set_status("Open a structure first", error=True)
            return None
        for block in self._live_blocks():
            if block.kind == kind:
                # The user can remove a frozen name in ChimeraX after detection.
                return block.name if block.name in list_selectors() else block.spec
        self._set_status("Detect an interface with residues on this side first", error=True)
        return None


    def _live_blocks(self) -> tuple:
        """This model's blocks, via the funnel that invalidates stale ones.

        Reading `state.blocks` directly by model id skips
        `resolve_model`, which is where a cache belonging to a closed
        structure is dropped. ChimeraX reuses model ids, so the first
        version of this method showed the previous structure's block
        counts after `close all` and a fresh open — the same staleness
        this codebase has now been bitten by three times, in the recipe,
        in the cached analyses, and here.
        """
        from ..commands import model_ref as _ref
        from ..commands import resolve_model, state_for

        model = self._current_model()
        if model is None:
            return ()
        try:
            resolved = resolve_model(self.session, model)
        except Exception:  # noqa: BLE001 - no model is not an error here
            return ()
        return state_for(self.session).blocks.get(_ref(resolved).model_id, ())

    def _live_interface(self):
        """Resolve the selected structure before looking up its detected interface."""
        from ..commands import model_ref as _ref
        from ..commands import resolve_model, state_for

        model = self._current_model()
        if model is None:
            return None
        try:
            resolved = resolve_model(self.session, model)
        except Exception:  # noqa: BLE001 - no model is not an error here
            return None
        return state_for(self.session).interfaces.get(_ref(resolved).model_id)

    def _on_select_block(self, kind: str) -> None:
        name = self._block_spec(kind)
        if name is None:
            return
        if self._run_quiet(f"select {name}"):
            self._set_status(f"Selected {BLOCK_LABELS[kind]}")

    def _on_pick_block_color(self, kind: str) -> None:
        name = self._block_spec(kind)
        if name is None:
            return
        colour = QColorDialog.getColor()
        if not colour.isValid():
            return
        value = colour.name()
        self._interface_colors()[kind] = value
        # Cartoon and atoms both: an interface block is drawn as sticks over a
        # cartoon, and recolouring only one leaves the part two-toned.
        self._run_command(f"color {name} {value} target ac")
        self._refresh_block_rows()

    # -- prediction files ---------------------------------------------------

    @staticmethod
    def _missing_status(metrics: str, wanted) -> str:
        """"X unavailable" plus the filename that would have provided it."""
        if not wanted:
            return f"{metrics} unavailable"
        return f"{metrics} unavailable — looked for {wanted[0]}"

    def _on_resolve_prediction_files(self) -> None:
        """Show which files a method resolves to, before anything reads them.

        The engines index their samples differently and two of the naming
        conventions differ by a single character, so the failure this guards
        against is not an error message — it is a plausible number computed
        from a different sample's file.
        """
        model = self._current_model()
        if model is None:
            self._set_status("Open a structure first", error=True)
            return
        from ..adapters.model_context import structure_path
        from ..core.prediction import (
            check_prediction_sample,
            expected_names,
            find_pae_file,
            find_summary_file,
            prediction_stem,
        )
        from ..core.summary import parse as parse_summary

        predictor = self._predictor_combo.currentData()
        path = structure_path(model)
        stem = prediction_stem(path)
        rows = []
        # A file chosen by hand outranks the search, and the table says which
        # of the two it is looking at. Re-running the search used to silently
        # replace a chosen file with whatever discovery produced, so the panel
        # could show one file while the analysis read another.
        chosen_pae = getattr(self, "_pae_path", "")
        chosen_summary = getattr(self, "_summary_path", "")
        pae = chosen_pae or find_pae_file(path, predictor)
        if pae:
            try:
                check_prediction_sample(stem, pae)
                status = "chosen by hand" if chosen_pae else "matrix"
            except ValueError as error:
                status = str(error)
        else:
            status = self._missing_status("ipSAE, pDockQ2 and LIS",
                                          expected_names(path, predictor, "pae"))
        rows.append(("PAE", pae, status))
        found = chosen_summary or find_summary_file(path, predictor)
        if found:
            try:
                report = parse_summary(found, stem, predictor=predictor)
                status = (
                    f"{report.engine}, per chain pair" if report.has_pairwise
                    else f"{report.engine}, whole complex only"
                )
                if chosen_summary:
                    status = f"chosen by hand — {status}"
            except (OSError, ValueError) as error:
                status = str(error)
            rows.append(("Summary", found, status))
        else:
            # Naming the file it wanted. "not found" on its own reads as a
            # wrong setting, and the usual cause is that the file was never
            # copied out of the prediction's output folder — AlphaFold 3 splits
            # its numbers in two and it is the summary that carries ipTM and
            # pTM, so a folder holding only <name>_confidences.json has the PAE
            # and can never have either.
            rows.append(("Summary", None,
                         self._missing_status(
                             "ipTM and pTM",
                             expected_names(path, predictor, "summary"))))

        self._file_table.setRowCount(len(rows))
        for index, (kind, source, status) in enumerate(rows):
            name = f"{kind}  {Path(source).name if source else 'not found'}"
            full_path = str(Path(source).absolute()) if source else None
            tooltip = f"{full_path}\nDouble-click to copy the path." if full_path else status
            item = _table_item(name, tooltip)
            item.setData(Qt.ItemDataRole.UserRole, full_path)
            self._file_table.setItem(index, 0, item)
            self._file_table.setItem(index, 1, _table_item(status))
        self._file_table.resizeColumnsToContents()
        self._file_table.fit_filename_column()
        self._pae_label.setToolTip(str(Path(path).absolute()) if path else "")
        self._pae_label.setText(
            f"Source structure checked using {self._predictor_combo.currentText()}."
            if path else "This structure has no file on disk to look beside."
        )

    def _on_copy_file_path(self, row: int, column: int) -> None:
        item = self._file_table.item(row, column)
        path = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if path:
            QApplication.clipboard().setText(path)
            self._set_status(f"Copied path for {Path(path).name}")

    def _selected_chains(self, widget) -> list[str]:
        return [item.data(Qt.ItemDataRole.UserRole) for item in widget.selectedItems()]

    def _on_criterion_changed(self, *_args) -> None:
        """The cutoff box means a distance for two criteria and an overlap for one.

        Under `vdw` the number is how far the two van der Waals spheres must
        come to overlapping — normally negative, so the range and the suffix
        both have to change with it, or the box would refuse the only values
        that make sense.
        """
        criterion = self._criterion_combo.currentData()
        if criterion == "vdw":
            self._distance.setRange(-2.0, 2.0)
            # Just the unit. " Å overlap" made a spin box look like a text
            # field; what the number means belongs in the label above it.
            self._distance.setSuffix(" Å")
            self._distance.setSingleStep(0.1)
            self._distance.setToolTip(
                "Contact when the two atoms' van der Waals spheres come within "
                "this of overlapping. Negative allows a gap; ChimeraX's own "
                "default is −0.4."
            )
        else:
            self._distance.setRange(2.0, 10.0)
            self._distance.setSuffix(" Å")
            self._distance.setSingleStep(0.5)
            self._distance.setToolTip("Centre-to-centre distance between atoms")
        self._cutoff_label.setText(
            "CRITERION · VDW OVERLAP" if criterion == "vdw" else "CRITERION · CUTOFF"
        )
        self._distance.setValue(_CRITERION_DEFAULT_CUTOFF.get(criterion, 4.5))

    def _clear_selection_preview(self) -> None:
        for items in self._preview_selections:
            items.selected = False
        self._preview_selections.clear()

    def _sync_group_exclusivity(self) -> None:
        """A chain on one side of the interface cannot also be on the other."""
        for source, other in ((self._group_a, self._group_b), (self._group_b, self._group_a)):
            taken = {item.data(Qt.ItemDataRole.UserRole) for item in source.selectedItems()}
            for row in range(other.count()):
                item = other.item(row)
                chain_id = item.data(Qt.ItemDataRole.UserRole)
                blocked = chain_id in taken
                flags = item.flags()
                if blocked:
                    item.setFlags(flags & ~Qt.ItemFlag.ItemIsEnabled)
                    item.setSelected(False)
                else:
                    item.setFlags(flags | Qt.ItemFlag.ItemIsEnabled)

    def _on_chain_selection_preview(self) -> None:
        self._sync_group_exclusivity()
        self._clear_selection_preview()
        model = self._current_model()
        if model is None:
            return
        chosen = self._selected_chains(self._group_a) + self._selected_chains(self._group_b)
        if chosen:
            from numpy import isin

            atoms = model.atoms
            preview = atoms.filter(isin(atoms.chain_ids, chosen))
            # Remove only the highlights this preview added when it ends.
            for items in (preview, preview.intra_bonds, preview.intra_pseudobonds):
                added = items.filter(~items.selected)
                if len(added):
                    self._preview_selections.append(added)
                    added.selected = True

    def _on_choose_pae(self) -> None:
        path, _selected = QFileDialog.getOpenFileName(
            None, "Select the prediction's PAE matrix", "",
            "PAE matrices (*.json *.npz *.pkl *.pickle);;All files (*)",
        )
        if not path:
            return
        self._pae_path = path
        self._on_resolve_prediction_files()
        self._on_check_capabilities()

    def _on_choose_summary(self) -> None:
        path, _selected = QFileDialog.getOpenFileName(
            None, "Select the prediction's ipTM/pTM summary", "",
            "Confidence summaries (*.json *.npz *.pkl *.pickle);;All files (*)",
        )
        if not path:
            return
        self._summary_path = path
        self._on_resolve_prediction_files()
        self._on_check_capabilities()

    def _on_check_capabilities(self) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        command = f"molcompose capabilities model {spec}"
        predictor = self._predictor_combo.currentData()
        if predictor and predictor != "generic":
            command += f" predictor {predictor}"
        if self._pae_path:
            command += f" paeFile {quote_path(self._pae_path)}"
        if getattr(self, "_summary_path", ""):
            command += f" summaryFile {quote_path(self._summary_path)}"
        caps = self._run_command(command)
        if caps is None:
            return
        try:
            if caps.pae_file and not self._pae_path:
                self._pae_label.setText("PAE matrix found.")
                self._pae_label.setToolTip(str(Path(caps.pae_file).absolute()))
            confidence = [
                metric
                for metric in caps.available
                if metric in ("pLDDT", "ipLDDT", "pDockQ", "ipTM", "pTM", "ipSAE", "pDockQ2", "LIS")
            ]
            summary = f"{caps.kind.title()}"
            if caps.detail:
                summary += f" — {caps.detail}"
            summary += (
                f"\nConfidence metrics available: {', '.join(confidence)}"
                if confidence
                else "\nNo confidence metrics apply to this structure."
            )
            if caps.is_predicted:
                reasons = {}
                for metric in ("ipSAE", "pDockQ2", "LIS", "ipTM", "pTM"):
                    if metric in caps.unavailable:
                        reasons.setdefault(caps.unavailable[metric], []).append(metric)
                for reason, metrics in reasons.items():
                    summary += f"\n{', '.join(metrics)} unavailable — {reason}"
            self._capability_label.setText(summary)
            self._capability_label.setToolTip(summary)
        except AttributeError:
            self._capability_label.setText("See the ChimeraX Log for the assessment")

    def _on_pick_chain_color(self) -> None:
        atomspec = self._chain_color_combo.currentData()
        if not atomspec:
            self._set_status("Open a protein structure first", error=True)
            return
        color = QColorDialog.getColor()
        if color is None or not color.isValid():
            return
        self._run_command(f"color {atomspec} {color.name().upper()} target c")
        # Painting a chain by hand overrides whatever scale was on it, so the
        # colour key has to go with it. This path does not run a preset, and
        # so does not pass through `reset_commands` where the key is otherwise
        # cleared: picking a chain colour after the pLDDT preset used to leave
        # the confidence scale standing beside a figure that no longer had any
        # confidence colouring in it.
        self._run_command("key delete")
        self._update_key_font_hint()

    def _on_pick_group_color(self, side: str) -> None:
        color = QColorDialog.getColor()
        if color is None or not color.isValid():
            return
        self._interface_colors()[f"figure_{side}"] = color.name().upper()
        self._refresh_block_rows()

    # -- results table -----------------------------------------------------

    def _set_table_columns(self, headers) -> None:
        self._results_table.setColumnCount(len(headers))
        self._results_table.setHorizontalHeaderLabels(list(headers))

    def _populate_interaction_table(self, interactions) -> None:
        self._set_table_columns(["Type", "Residues", "Distance"])
        self._results_table.setRowCount(len(interactions))
        for row, item in enumerate(interactions):
            kind_item = _table_item(item.kind)
            kind_item.setData(
                Qt.ItemDataRole.UserRole, f"{item.a.atomspec}|{item.b.atomspec}"
            )
            self._results_table.setItem(row, 0, kind_item)
            self._results_table.setItem(
                row, 1,
                _table_item(
                    f"{item.a.name} {item.a.chain_id}:{item.a.number}{item.a.insertion_code} – "
                    f"{item.b.name} {item.b.chain_id}:{item.b.number}{item.b.insertion_code}"
                ),
            )
            self._results_table.setItem(row, 2, _table_item(f"{item.distance:.2f} Å"))
        self._results_table.resizeColumnsToContents()
        self._table_mode = "interactions"

    def _populate_residue_table(self, result) -> None:
        rows = [("A", key) for key in result.group_a] + [("B", key) for key in result.group_b]
        self._set_table_columns(["Interface residue", "Side"])
        self._results_table.setRowCount(len(rows))
        for row, (side, key) in enumerate(rows):
            residue_item = _table_item(
                f"{key.name} {key.chain_id}:{key.number}{key.insertion_code}"
            )
            residue_item.setData(Qt.ItemDataRole.UserRole, key.atomspec)
            self._results_table.setItem(row, 0, residue_item)
            self._results_table.setItem(row, 1, _table_item(side))
        self._results_table.resizeColumnsToContents()
        self._table_mode = "residues"

    def _populate_pairs_table(self, records) -> None:
        self._set_table_columns(["Chain pair", "Contacts"])
        self._results_table.setRowCount(len(records))
        for row, (chain_a, chain_b, result) in enumerate(records):
            pair_item = _table_item(f"{chain_a} – {chain_b}")
            pair_item.setData(Qt.ItemDataRole.UserRole, (chain_a, chain_b))
            self._results_table.setItem(row, 0, pair_item)
            self._results_table.setItem(row, 1, _table_item(str(len(result.contacts))))
        self._results_table.resizeColumnsToContents()
        self._table_mode = "pairs"

    def _on_table_activated(self, row, _column) -> None:
        item = self._results_table.item(row, 0)
        if item is None:
            return
        if self._table_mode == "pairs":
            spec = self._current_model_spec()
            if spec is None:
                return
            chain_a, chain_b = item.data(Qt.ItemDataRole.UserRole)
            if self._detect(spec, [chain_a], [chain_b]):
                self._on_show_interface()
        elif self._table_mode in ("residues", "interactions"):
            atomspec = item.data(Qt.ItemDataRole.UserRole)
            if not atomspec:
                return
            if atomspec.startswith("/"):
                model_id = self._current_model_spec()
                if model_id is None:
                    return
                atomspec = model_id + atomspec
            if self._run_quiet(f"select {atomspec}"):
                self._run_quiet(f"view {atomspec}")

    def _on_copy_results(self) -> None:
        lines = []
        for row in range(self._results_table.rowCount()):
            cells = []
            for column in range(self._results_table.columnCount()):
                item = self._results_table.item(row, column)
                cells.append(item.text() if item is not None else "")
            lines.append("\t".join(cells))
        if lines:
            QApplication.clipboard().setText("\n".join(lines))
            self._set_status(f"Copied {len(lines)} rows to the clipboard")

    # -- actions -----------------------------------------------------------

    def _show_result_counts(self, result) -> None:
        try:
            self._interface_result.setText(
                f"Group A: {len(result.group_a)} residues · "
                f"Group B: {len(result.group_b)} residues · "
                f"{len(result.contacts)} contact pairs"
            )
            self._populate_residue_table(result)
            self._last_result = result
        except (AttributeError, TypeError):
            self._interface_result.setText("See the ChimeraX Log for interface counts")

    def _refresh_lighting_buttons(self) -> None:
        from ..adapters.lighting import current_scene_lighting

        active = current_scene_lighting(self.session)
        for mode, button in self._lighting_buttons.items():
            button.setChecked(mode == active)

    def _on_lighting(self, mode: str) -> None:
        try:
            self._run_command(f"molcompose lighting {mode}")
        finally:
            self._refresh_lighting_buttons()

    def _on_apply_style(self) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        choice = self._preset_combo.currentData()
        if choice in COLOR_METRICS:
            self._on_color_by(choice)
        elif choice:
            self._run_command(style_command(spec, choice))

    def _detect(self, spec, group_a, group_b) -> bool:
        try:
            command = interface_command(
                spec, group_a, group_b, self._distance.value(),
                self._criterion_combo.currentData(),
            )
        except ValueError as error:
            self._set_status(str(error), error=True)
            return False
        result = self._run_command(command)
        self._clear_selection_preview()
        if result is None:
            return False
        self._show_result_counts(result)
        return True

    def _on_detect_interface(self) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        group_a = self._selected_chains(self._group_a)
        group_b = self._selected_chains(self._group_b)
        if not group_a or not group_b:
            self._set_status("Select chains for both Group A and Group B", error=True)
            return
        self._detect(spec, group_a, group_b)

    def _on_characterise(self) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        group_a = self._selected_chains(self._group_a)
        group_b = self._selected_chains(self._group_b)
        if not group_a or not group_b:
            self._set_status("Select chains for both Group A and Group B", error=True)
            return
        preset = self._figure_preset_combo.currentData()
        # The command draws the standard partners preset in the same pass.
        # Custom presets and label counts are rendered by the figure control.
        standard_figure = preset == "interface-focus" and not self._label_override.isChecked()
        try:
            command = characterise_command(
                spec, group_a, group_b, self._distance.value(),
                self._criterion_combo.currentData(), style=standard_figure,
                pae_file=getattr(self, "_pae_path", ""),
                summary_file=getattr(self, "_summary_path", ""),
                predictor=self._predictor_combo.currentData(),
            )
        except ValueError as error:
            self._set_status(str(error), error=True)
            return
        summary = self._run_command(command)
        self._clear_selection_preview()
        if not isinstance(summary, dict):
            return
        interface = summary.get("interface", {})
        self._set_metric("contacts", str(interface.get("contact_pairs", "—")))
        self._set_metric(
            "residues",
            f"{interface.get('residues_a', 0)}+{interface.get('residues_b', 0)}",
        )
        if summary.get("buried_area") is not None:
            self._set_tile_value("bsa", summary["buried_area"])
        affinity = summary.get("affinity")
        if affinity:
            self._set_tile_value("dg", affinity["delta_g"])
            self._set_tile_value("kd", affinity["kd"])
        # The PAE-based scores are the ones that answer "should I believe this
        # interface". `characterise` ran no PAE step at all until 2026-08-15,
        # so the panel had nowhere to show them and the button that promised
        # everything delivered only the geometry.
        for key in ("iptm", "ptm"):
            self._set_metric(key, "—")
            self._set_tile_tooltip(key, "")
        self._show_tm_scores(summary.get("confidence") or {})
        scores = summary.get("interface_scores") or []
        if scores:
            self._show_interface_scores(scores)
        else:
            for key in ("ipsae", "pdockq2", "lis", "pae"):
                self._set_metric(key, "—")
                self._set_tile_tooltip(key, "")
        self._set_chips(summary.get("interactions") or {})
        # Detection defined the four blocks; the rows have to be told.
        self._refresh_block_rows()
        hotspots = summary.get("hotspots") or []
        if hotspots:
            self._populate_hotspot_table(hotspots)
        skipped = dict(summary.get("skipped") or {})
        steps = list(summary.get("steps", []))
        if standard_figure:
            if "figure" in steps:
                self._apply_interface_figure_options(spec, preset)
            elif "figure" in skipped:
                self._set_status(skipped["figure"], error=True)
        elif self._on_show_interface():
            steps.append("figure")
        else:
            skipped["figure"] = "Could not apply the selected interface preset"
        self._interface_result.setText(
            f"Characterised: {', '.join(steps)}"
            + (f"  ·  skipped: {', '.join(skipped)}" if skipped else "")
        )

    def _on_all_chain_pairs(self) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        distance = self._distance.value()
        criterion = self._criterion_combo.currentData()
        command = f"molcompose interface all model {spec} distance {distance:g}"
        if criterion != "heavy":
            command += f" criterion {criterion}"
        records = self._run_command(command) or ()
        self._populate_pairs_table(records)
        if not records:
            self._interface_result.setText("No contacting chain pairs found")
        else:
            self._interface_result.setText(
                f"{len(records)} contacting chain pairs — double-click one for its figure"
            )

    def _group_specs_from_result(self):
        interface = self._live_interface()
        if interface is None:
            return None, None
        a_spec = compact_residue_spec(interface.group_a)
        b_spec = compact_residue_spec(interface.group_b)
        return a_spec, b_spec

    def _on_label_override(self) -> None:
        on = self._label_override.isChecked()
        self._label_count.setEnabled(on)
        # The unit greys out with the number it belongs to, or "per side" reads
        # as a live statement about a control that is doing nothing.
        self._label_unit.setEnabled(on)

    def _on_show_interface(self) -> bool:
        spec = self._current_model_spec()
        if spec is None:
            return False
        slug = self._figure_preset_combo.currentData() or "interface-focus"
        labels = (self._label_count.value()
                  if self._label_override.isChecked() else None)
        result = self._run_command(style_command(spec, slug, labels))
        self._clear_selection_preview()
        if result is None:
            return False
        self._apply_interface_figure_options(spec, slug)
        return True

    def _apply_interface_figure_options(self, spec: str, slug: str) -> None:
        a_spec, b_spec = self._group_specs_from_result()
        colors = self._interface_colors()
        for atomspec, key in ((a_spec, "figure_a"), (b_spec, "figure_b")):
            if atomspec and key in colors:
                self._run_command(f"color {atomspec} {colors[key]}")
        # The optional halo. Display state only, like the H-bond and contact
        # overlays, so it stays out of the recipe.
        #
        # Unless the preset draws a surface itself. This branch was written
        # when none did — "the preset builds no surface" was literally true —
        # so its else clause hid every surface in the model to clear a halo
        # left by a previous click. Once four surface styles existed, choosing
        # one from this very card built its surface and then had it torn down
        # one command later: the reported symptom was that the surface styles
        # showed no surface at all. Neither branch may run for a preset whose
        # surface *is* the figure — the halo would paint over its epitope
        # patch, and hiding would erase it.
        if get_preset(slug).geometry.draws_surface:
            return
        if self._surface_check.isChecked():
            partners = "|".join(part for part in (a_spec, b_spec) if part)
            if partners:
                if self._run_quiet(f"surface {partners}") and self._run_quiet(
                    f"color {partners} {SURFACE_COLOR} target s"
                ):
                    self._run_quiet(f"transparency {partners} {SURFACE_TRANSPARENCY} target s")
        else:
            self._run_quiet(f"hide {spec} surfaces")

    def _on_hotspot_figure(self) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        # No per-chain colour override here: the whole point is one scale
        # across both partners, and re-tinting by chain would undo it.
        if self._run_command(style_command(spec, "hotspot-focus")) is None:
            return
        self._clear_selection_preview()
        self._interface_result.setText(
            "Interface graded by buried area — one scale across both partners "
            "(see the Log for the most buried residues)"
        )

    def _on_toggle_hbonds(self) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        self._run_command(hbonds_command(spec, off=self._hbonds_shown))

    def _on_toggle_contacts(self) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        self._run_command(contacts_command(spec, off=self._contacts_shown))

    def _on_toggle_interactions(self) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        if self._interactions_shown:
            self._run_command(interactions_command(spec, off=True))
            return
        found = self._run_command(interactions_command(spec))
        if found is None:
            return
        try:
            counts = self._interaction_counts(found)
            self._interface_result.setText(
                " · ".join(f"{kind} {count}" for kind, count in sorted(counts.items()))
                or "No typed interactions found"
            )
            self._populate_interaction_table(found)
        except (AttributeError, TypeError):
            self._interface_result.setText("See the ChimeraX Log for interaction counts")

    def _populate_value_table(self, headers, rows) -> None:
        """rows: (label, atomspec-or-None, value_text)."""
        self._set_table_columns(headers)
        self._results_table.setRowCount(len(rows))
        model_id = self._current_model_spec() if rows else None
        for index, (label, atomspec, value) in enumerate(rows):
            if atomspec and atomspec.startswith("/") and model_id:
                atomspec = model_id + atomspec
            item = _table_item(label)
            if atomspec:
                item.setData(Qt.ItemDataRole.UserRole, atomspec)
            self._results_table.setItem(index, 0, item)
            self._results_table.setItem(index, 1, _table_item(value))
        self._results_table.resizeColumnsToContents()
        self._table_mode = "residues" if rows and rows[0][1] else "none"

    def _on_hotspots(self) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        rows = self._run_command(hotspots_command(spec))
        if rows is None:
            return
        if not rows:
            self._populate_value_table(["Interface residue", "Buried area"], [])
            self._interface_result.setText("No interface residues bury ≥ 10 Å²")
            return
        try:
            self._populate_value_table(
                ["Interface residue", "Buried area"],
                [
                    (
                        f"{name} {chain}:{number}{icode}".strip(),
                        f"/{chain}:{number}{icode}".strip(),
                        f"{delta:.1f} Å²",
                    )
                    for (chain, number, icode), name, _a, _c, delta in rows
                ],
            )
            self._interface_result.setText(
                f"{len(rows)} residues bury ≥ 10 Å² — most buried: "
                f"{rows[0][1]} {rows[0][0][0]}:{rows[0][0][1]} ({rows[0][4]:.0f} Å²)"
            )
        except (AttributeError, IndexError, TypeError):
            self._interface_result.setText("See the ChimeraX Log for hot spots")

    def _populate_hotspot_table(self, hotspots) -> None:
        """Hot spots with predicted ΔΔG beside buried area, when both are known.

        Side by side because the two disagree informatively. On barnase–barstar
        Arg87 buries 3.7 Å² — 36th of 48 — while ranking second by predicted
        ΔΔG, since a salt bridge contributes electrostatically without burying
        much surface. Read either column alone and that residue is missed.
        """
        from ..commands import state_for
        from ..core.ddg import summarize_by_residue

        effects = state_for(self.session).ddg.get(self._current_model_spec(), ())
        ddg = {key: value for key, _wt, value, _n in summarize_by_residue(effects, "max")}
        rows = []
        for row in hotspots:
            label = row["residue"]
            location = label.split()[-1]
            chain, _, number = location.partition(":")
            # ΔΔG import identifies residues by integer position, without insertion codes.
            value = ddg.get((chain, int(number))) if number.lstrip("-").isdigit() else None
            rows.append(
                (
                    label,
                    f"/{location}",
                    f"{row['buried_area']:.1f} Å²"
                    + (f"   ·   ΔΔG {value:+.2f}" if value is not None else ""),
                )
            )
        header = "Buried area" + ("   ·   ΔΔG max" if ddg else "")
        self._populate_value_table(["Hot-spot residue", header], rows)

    def _refresh_md_controls(self, model_id: str | None) -> None:
        from ..commands import state_for

        state = state_for(self.session)
        self._import_energy_button.setEnabled(model_id is not None)
        self._import_rmsf_button.setEnabled(model_id is not None)
        has_energy = bool(state.energies.get(model_id))
        has_rmsf = bool(state.flexibility.get(model_id))
        self._color_energy_button.setEnabled(has_energy)
        self._color_rmsf_button.setEnabled(has_rmsf)
        method = state.energy_method.get(model_id)
        energy_label = method if method in ("MM/GBSA", "MM/PBSA") else "Binding energy"
        self._color_energy_button.setToolTip(
            f"{energy_label} per residue (kcal/mol). Negative values are favourable."
            if has_energy else "Import a per-residue energy decomposition first."
        )
        self._color_rmsf_button.setToolTip(
            "Colour the detected interface, or the whole protein, by per-residue RMSF (Å)."
            if has_rmsf else "Import per-residue RMSF values first."
        )

    def _on_load_flexibility(self) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        path, _selected = QFileDialog.getOpenFileName(
            None, "Import per-residue RMSF", "",
            "RMSF files (*.csv *.tsv *.xvg);;All files (*)",
        )
        if not path:
            return
        chains = None
        if Path(path).suffix.lower() not in {".csv", ".tsv"}:
            model = self._current_model()
            available = ", ".join(
                sorted({chain.chain_id for chain in getattr(model, "chains", ())})
            )
            chains, accepted = QInputDialog.getText(
                None,
                "Which chains, in which order?",
                "Name one chain per XVG block, in the order the selection was written.\n\n"
                f"This structure has: {available or 'no protein chains'}",
                text=available.replace(" ", ""),
            )
            chains = chains.strip()
            if not accepted or not chains:
                return
        if self._run_command(flexibility_command(spec, path, chains)) is None:
            if chains is None or not self._retarget_flexibility(path, chains):
                return
        self._color_rmsf_button.setEnabled(True)

    def _retarget_flexibility(self, path, chains: str) -> bool:
        """Switch to an open structure whose chains fit this RMSF file.

        Weaker evidence than the decomposition's, and deliberately so: the
        file carries no residue names, only counts, so this can only ask
        whether the blocks line up. It is enough for the case it is for — the
        repaired structure has residues the deposited one does not, so the
        counts differ — and it does not pretend to more.
        """
        from ..commands import matching_open_model_for_blocks

        current = self._current_model()
        if current is None:
            return False
        target = matching_open_model_for_blocks(
            self.session, path, chains, model_ref(current).model_id
        )
        if target is None:
            return False
        self._model_button.value = target
        moved = model_ref(target)
        if self._run_command(
            flexibility_command(moved.model_id, path, chains)
        ) is None:
            return False
        self._set_status(
            f"Loaded onto {moved.name} ({moved.model_id}), whose chains fit "
            "the file — Current Structure moved with it."
        )
        return True

    def _retarget_to_matching(self, path, mapping: str, solvation: str):
        """Switch to an open structure the file describes, and load onto it.

        Returns `(result, spec)` on success, or None when there is nothing to
        switch to — in which case the original error stands, which is the
        right outcome: no structure here matches, and the file has to come
        from somewhere else.
        """
        # Imported here rather than at module scope: `commands` imports this
        # module for the panel class, so a top-level import would close the
        # loop.
        from ..commands import matching_open_model
        from ..core.mmpbsa import load as load_energies
        from ..core.mmpbsa import parse_chain_map, remap

        current = self._current_model()
        if current is None:
            return None
        try:
            energies = remap(
                load_energies(path, solvation or None), parse_chain_map(mapping)
            )
        except Exception:  # the load already failed; do not fail differently
            return None
        target = matching_open_model(
            self.session, energies, model_ref(current).model_id
        )
        if target is None:
            return None
        self._model_button.value = target
        moved = model_ref(target)
        result = self._run_command(
            energy_command(moved.model_id, path, mapping, solvation)
        )
        if result is None:
            return None
        self._set_status(
            f"Loaded onto {moved.name} ({moved.model_id}), which the file "
            "describes — Current Structure moved with it."
        )
        return result, moved.model_id

    def _chosen_solvation(self, path) -> str | None:
        """"gb", "pb", "" if the file carries one model — None if cancelled.

        Asked only when there is a choice. A file with one model gets no
        dialog, which is most of them; a file with both gets one, because the
        two disagree by several kcal/mol and reading whichever came first
        would put an unlabelled choice in the figure.
        """
        from ..core.mmpbsa import solvation_models

        models = solvation_models(path)
        if len(models) < 2:
            return ""
        choice, accepted = QInputDialog.getItem(
            None,
            "Which solvation model?",
            "This run computed both. They are different numbers — the gap "
            "between them\nis the error bar on the solvation treatment alone "
            "— so the choice is\nyours to state rather than ours to make.\n",
            models,
            0,
            False,
        )
        if not accepted:
            return None
        return "gb" if choice.lower().startswith("g") else "pb"

    def _on_load_energy(self) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        path, _selected = QFileDialog.getOpenFileName(
            None, "Import per-residue energy decomposition", "",
            "gmx_MMPBSA decomposition (*.dat *.csv);;All files (*)",
        )
        if not path:
            return
        # Asked before the chain map, because reading the file's chains means
        # reading a decomposition, and a file carrying both solvation models
        # holds two.
        solvation = self._chosen_solvation(path)
        if solvation is None:
            return
        # The chain map cannot be guessed: GROMACS relabels chains when a
        # system is built, so the file's letters are usually not the
        # structure's, and getting it wrong attaches one partner's energies to
        # the other without any error. Offering the structure's own chains in
        # the prompt is as far as help can go.
        model = self._current_model()
        structure_chains = sorted(
            {chain.chain_id for chain in getattr(model, "chains", ())}
        )
        chains = ", ".join(structure_chains)
        # Built from this structure, not from 1BRS. The box used to be
        # pre-filled with "A:A,B:D" whatever was open — right for barnase and
        # barstar, wrong for every structure whose second chain is not D. The
        # error that followed named a residue the map had invented ("D:23 is
        # not in the structure"), which reads as a problem with the data
        # rather than with the answer already in the box.
        from ..core.mmpbsa import file_chains

        theirs = file_chains(path, solvation or None)
        suggestion = ",".join(
            f"{a}:{b}" for a, b in zip(theirs, structure_chains, strict=False)
        )
        mapping, accepted = QInputDialog.getText(
            None,
            "Which chain is which?",
            "Map the file's chains onto this structure's, as FILE:MODEL pairs.\n"
            f"The file has: {', '.join(theirs) or 'unreadable'}\n"
            f"This structure has: {chains or 'no protein chains'}\n\n"
            "Paired in order below, which is a guess — GROMACS renames chains "
            "when a\nsystem is built, so check it against how the run was set "
            "up:",
            text=suggestion or "A:A,B:B",
        )
        if not accepted or not mapping.strip():
            return
        command = energy_command(spec, path, mapping.strip(), solvation)
        loaded = self._run_command(command)
        if loaded is None:
            # The structure it was asked about is the wrong one, and the right
            # one may already be open — someone told to load the repaired
            # structure does exactly that, and the selector keeps pointing at
            # what it pointed at before, because following the newest model
            # would send this panel chasing every DockQ reference that is
            # opened. So the switch happens here, on this failure only, and
            # the status line says it happened rather than leaving the panel
            # quietly acting on a structure the user did not choose.
            switched = self._retarget_to_matching(path, mapping.strip(), solvation)
            if switched is None:
                return
            loaded, spec = switched
        self._refresh_md_controls(spec)

    def _on_load_ddg(self) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        path, _selected = QFileDialog.getOpenFileName(
            None, "Load predicted ΔΔG", "",
            "ΔΔG predictions (*.csv *.tsv *.xlsx *.txt);;All files (*)",
        )
        if not path:
            return
        # `max` ranks by the most disruptive substitution, which is the hot-spot
        # question. `min` would rank by the most stabilising one — a different
        # question, and the wrong default for an interface panel.
        rows = self._run_command(ddg_command(spec, path, statistic="max"))
        if not rows:
            return
        try:
            self._populate_value_table(
                ["Residue", "ΔΔG max (kcal/mol)"],
                [
                    (
                        f"{wild_type} {chain}:{number}",
                        f"/{chain}:{number}",
                        f"{value:+.2f} ({count} subs)",
                    )
                    for (chain, number), wild_type, value, count in rows
                ],
            )
            self._interface_result.setText(
                f"{len(rows)} residues with predicted ΔΔG — "
                f"most disruptive: {rows[0][1]} {rows[0][0][0]}:{rows[0][0][1]} "
                f"({rows[0][2]:+.2f} kcal/mol)"
            )
        except (AttributeError, IndexError, TypeError):
            self._interface_result.setText("See the ChimeraX Log for ΔΔG values")

    def _on_color_by(self, metric: str) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        scope = None
        if metric in ("rmsf", "mmpbsa", "ddg") and self._live_interface() is None:
            scope = "all"
        result = self._run_command(color_by_command(spec, metric, scope))
        if result is None:
            return
        if metric in STRUCTURE_COLOR_HINTS:
            message = f"{METRIC_LABELS[metric]} · {spec} · {result['colored_residues']} coloured"
            if result["no_data"]:
                message += f" · {result['no_data']} without a value (grey)"
            self._set_status(message)
            return
        # The metrics do not return the same thing. ΔΔG and ΔSASA hand back a
        # ColorScale built from the data, B-factor a BFactorRange, and pLDDT a
        # ConfidenceReport whose scale is the published banding rather than
        # anything derived from this structure.
        #
        # pLDDT is the one that reports differently, so it branches; everything
        # else needs `.low` and `.high`, which is why BFactorRange is a named
        # tuple. The unit named here is a lookup rather than a conditional:
        # this line was `"ΔΔG" if metric == "ddg" else "buried area"`, and
        # adding B-factor as a fourth metric made it silently label a B-factor
        # map as buried area — after the same branch had already raised
        # AttributeError for the same reason when pLDDT was added.
        if metric == "plddt":
            self._set_status(f"pLDDT · {spec} · mean {result.normalized_mean:.1f} / 100")
            return
        if metric == "bfactor":
            self._set_status(f"B-factor · {spec} · {result.low:.2f}–{result.high:.2f} Å²")
            return
        label = METRIC_LABELS.get(metric, metric)
        self._interface_result.setText(
            f"Coloured by {label} — scale {result.low:+.2f} … {result.high:+.2f}, "
            "set from the data (see the Log for the colour key)"
        )

    def _on_open_reference(self) -> None:
        """Open a structure from disk and select it as the DockQ reference."""
        path, _selected = QFileDialog.getOpenFileName(
            None, "Open reference structure", "",
            "Structures (*.cif *.mmcif *.pdb *.ent *.pdb.gz *.cif.gz);;All files (*)",
        )
        if not path:
            return
        before = {id(model) for model in self.session.models.list()}
        if self._run_command(f"open {quote_path(path)}") is None:
            return
        opened = [model for model in self.session.models.list()
                  if id(model) not in before and hasattr(model, "chains")]
        if not opened:
            self._set_status(f"nothing openable in {Path(path).name}", error=True)
            return
        # Point the chooser at what was just opened, so the next click scores
        # against it rather than against whatever was selected before.
        self._reference_button.value = opened[-1]
        self._set_status("")

    def _on_dockq(self) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        reference = self._reference_button.value
        if reference is None:
            self._set_status("Open a reference complex and select it above", error=True)
            return
        reference_spec = model_ref(reference).model_id
        if reference_spec == spec:
            self._set_status("The reference must be a different structure", error=True)
            return
        result = self._run_command(dockq_command(spec, reference_spec))
        if result is None:
            return
        try:
            self._set_tile_value("dockq", result.dockq)
            self._interface_result.setText(
                f"DockQ {result.dockq:.3f} ({result.capri_class}) · "
                f"Fnat {result.fnat:.3f} · iRMSD {result.irmsd:.2f} Å · "
                f"LRMSD {result.lrmsd:.2f} Å"
            )
        except AttributeError:
            self._interface_result.setText("See the ChimeraX Log for DockQ")

    def _on_measure_bsa(self) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        area = self._run_command(f"molcompose buriedarea model {spec}")
        if isinstance(area, (int, float)):
            self._set_tile_value("bsa", area)
            self._interface_result.setText(
                f"Buried solvent-accessible area: {area:.0f} Å²"
            )

    def _on_report(self) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        path, selected = QFileDialog.getSaveFileName(
            None, "Write interface report", "interface-report.md",
            "Markdown (*.md);;JSON (*.json);;CSV (*.csv)",
        )
        if not path:
            return
        fmt = "" if Path(path).suffix else {
            "JSON (*.json)": "json", "CSV (*.csv)": "csv",
        }.get(selected, "md")
        written = self._run_command(report_command(path, fmt, model_spec=spec))
        if written is not None:
            self._set_status(f"Report written to {written}")

    def _on_affinity(self) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        result = self._run_command(affinity_command(spec))
        if result is None:
            return
        try:
            self._set_tile_value("dg", result.delta_g)
            self._set_tile_value("kd", result.kd)
            self._interface_result.setText(
                f"ΔG {result.delta_g:.2f} kcal/mol · Kd {result.kd:.2e} M "
                f"@ {result.temperature:g} °C · {result.contact_pairs} contacts"
            )
        except AttributeError:
            self._interface_result.setText("See the ChimeraX Log for the prediction")

    def _on_confidence(self) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        metrics = self._run_command(f"molcompose confidence model {spec}")
        if not isinstance(metrics, dict):
            return
        # pDockQ is not DockQ, and they used to share a tile. One is a
        # confidence estimate a prediction makes about itself; the other is
        # how far that prediction is from an experimental answer. Whichever
        # ran last owned the tile, and the caption said "ipSAE / DOCKQ".
        parts = [f"pLDDT {metrics['mean_plddt']:.1f} (scale {metrics['scale']})"]
        if metrics.get("iplddt") is not None:
            parts.append(f"ipLDDT {metrics['iplddt']:.1f}")
        if metrics.get("pdockq") is not None:
            parts.append(f"pDockQ {metrics['pdockq']:.3f}")
        else:
            parts.append("pDockQ needs a detected interface (cbeta, 8 Å)")
        self._interface_result.setText(" · ".join(parts))

    def _on_ipsae(self) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        path, _selected_filter = QFileDialog.getOpenFileName(
            None, "Choose the prediction's PAE file", "",
            "PAE files (*.json *.npz)",
        )
        if not path:
            return
        scores = self._run_command(f"molcompose ipsae {quote_path(path)} model {spec}")
        if not isinstance(scores, dict) or not scores:
            return
        ranked = sorted(scores.items(), key=lambda item: item[1]["max"], reverse=True)
        text = " · ".join(f"ipSAE {pair} {values['max']:.3f}" for pair, values in ranked[:3])
        self._interface_result.setText(text)

    def _on_toggle_rotation(self) -> None:
        if self._spinning:
            self._run_command("stop")
            self._spinning = False
            self._spin_button.setText("▶ Rotate")
        else:
            self._run_command("roll y 1")
            if not self._status.isVisible():
                self._spinning = True
                self._spin_button.setText("⏸ Stop")

    def _on_fit_view(self) -> None:
        self._on_focus("model")

    def _on_start_bridge(self) -> None:
        if (
            self._bridge_is_running()
            and getattr(self, "_bridge_started_by_panel", False)
        ):
            self._run_command("remotecontrol rest stop")
            self._bridge_started_by_panel = False
        elif not self._bridge_is_running():
            self._run_command("remotecontrol rest start port 3000 json true")
            self._bridge_started_by_panel = True
        self._refresh_agent_status()

    def _on_print_size(self) -> None:
        """Keep the pixel width and the stated print size in agreement."""
        width_mm = self._print_size_combo.currentData() or 0.0
        dpi = self._dpi_combo.currentData() or 300
        if width_mm:
            width = pixels_for(width_mm, dpi)
            # The height follows the aspect ratio already set rather than a
            # second column figure: journals constrain width, and a height
            # chosen for the user is a crop they did not ask for.
            ratio = self._height_spin.value() / max(1, self._width_spin.value())
            self._width_spin.setValue(width)
            self._height_spin.setValue(max(1, round(width * ratio)))
        self._update_print_size_hint()
        self._update_key_font_hint()

    def _on_pixel_width(self, width: int) -> None:
        width_mm = self._print_size_combo.currentData()
        if width_mm and width != pixels_for(width_mm, self._dpi_combo.currentData()):
            self._print_size_combo.setCurrentIndex(self._print_size_combo.findData(0.0))
        self._update_print_size_hint()

    def _update_print_size_hint(self) -> None:
        dpi = self._dpi_combo.currentData() or 300
        width_mm = self._width_spin.value() / dpi * MM_PER_INCH
        height_mm = self._height_spin.value() / dpi * MM_PER_INCH
        self._print_size_hint.setText(
            f"{width_mm:.0f} × {height_mm:.0f} mm at {dpi} dpi"
        )

    def _on_match_aspect(self) -> None:
        """Set the height from the graphics window's own aspect ratio."""
        try:
            view_width = self.session.main_view.window_size[0]
            view_height = self.session.main_view.window_size[1]
        except (AttributeError, IndexError, TypeError):
            self.session.logger.info(
                "MolCompose: the graphics window size is unavailable, so the "
                "export aspect ratio was left alone."
            )
            return
        if not view_width or not view_height:
            return
        self._height_spin.setValue(
            max(1, round(self._width_spin.value() * view_height / view_width))
        )
        self._update_print_size_hint()

    def _structure_stem(self) -> str:
        """The structure's name, safe for a filename. "figure" when unnamed.

        `_current_model`, not `_current_model_spec`: the spec is the string
        "#1", and asking a string for its `.name` returns nothing at all — so
        every figure was called "figure" and the fallback looked like a
        deliberate default rather than a seam that had come apart.
        """
        return structure_stem(self._current_model())

    def _suggested_filename(self) -> str:
        """`1brs_interface-focus.png` rather than `figure.png`.

        The default was the same name every time, so a second export either
        overwrote the first or made the user invent a name at the moment they
        were thinking about something else.
        """
        from ..commands import state_for

        stem = self._structure_stem()
        model = self._current_model()
        preset = None
        if model is not None:
            preset = state_for(self.session).appearance.get(model_ref(model).model_id)
        return f"{stem}_{preset}.png" if preset else f"{stem}.png"

    def _on_export(self) -> None:
        """Ask where to put it, then hand off. Nothing but the two dialogs.

        Split from `export_to` because a modal file dialog cannot be driven by
        a test or by a live check: everything below the dialogs was reachable
        only by a human clicking, which left the one path in this card that
        actually writes a file as the one path never exercised end to end.
        """
        spec = self._current_model_spec()
        if spec is None:
            return
        path, selected_filter = QFileDialog.getSaveFileName(
            None,
            "Export image",
            self._suggested_filename(),
            "PNG images (*.png);;TIFF images (*.tif *.tiff)",
            options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if not path:
            return
        target = Path(path)
        if not target.suffix:
            target = target.with_suffix(".tif" if selected_filter.startswith("TIFF") else ".png")
        try:
            options = ExportOptions(target, save_session=self._session_check.isChecked(),
                                    save_recipe=self._recipe_check.isChecked())
        except ValueError as error:
            self._set_status(str(error), error=True)
            return
        existing = [output for output, _ in options.output_targets if output.exists()]
        if existing:
            answer = QMessageBox.question(
                None,
                "Replace existing files?",
                "Replace the following files?\n\n" + "\n".join(map(str, existing)),
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.export_to(target, overwrite=bool(existing))

    def export_to(self, target, *, overwrite: bool = False):
        """Export to `target` with the card's current settings.

        Public because it is the whole of what the Export button does once the
        path is known, and a caller that already has a path — a test, a live
        check, a script driving the panel — should not have to fake a dialog to
        reach it. Returns the command's result, or None if it was refused.
        """
        if self._spinning:
            # A spinning model would be photographed mid-rotation, and the
            # exported frame would not be the one composed on screen.
            self._on_toggle_rotation()
        self._update_key_font_hint()
        key_font = self._key_font_spin.value() if self._key_font_spin.isEnabled() else None
        result = self._run_command(
            export_command(
                target,
                self._width_spin.value(),
                self._height_spin.value(),
                self._supersample_spin.value(),
                self._transparent_check.isChecked(),
                self._session_check.isChecked(),
                overwrite,
                self._dpi_combo.currentData() or 300,
                self._recipe_check.isChecked(),
                key_font if key_font != DEFAULT_KEY_FONT else None,
            )
        )
        if result is not None:
            self._last_export = Path(target)
            self._reveal_button.setEnabled(True)
        return result

    def _refresh_sequence_sources(self, state, model_id, interface) -> None:
        ready = interface is not None and bool(interface.contacts)
        kind = self._appearance_kind
        energy_method = state.energy_method.get(model_id) or "Binding energy"
        choices = (
            ("Interface residues", "interface", ready),
            ("pLDDT confidence", "plddt", kind == "predicted"),
            ("B-factor", "bfactor", kind == "experimental" and self._sequence_has_bfactor_range),
            ("Buried area", "dsasa", ready and model_id in state.interface_params),
            ("ΔΔG", "ddg", state.ddg.get(model_id)),
            (f"{energy_method} contribution", "mmpbsa", state.energies.get(model_id)),
            ("RMSF", "rmsf", state.flexibility.get(model_id)),
        )
        combo = self._seqcolor_combo
        previous = combo.currentData()
        combo.clear()
        for label, value, available in choices:
            if model_id and available:
                combo.addItem(label, value)
        if combo.count():
            combo.setCurrentIndex(max(0, combo.findData(previous)) if previous else 0)
        for widget in (combo, self._seqcolor_show_button, self._seqcolor_save_button):
            widget.setEnabled(combo.count() > 0)

    def _on_seqcolor_show(self) -> None:
        """Write somewhere temporary and open the viewer — no dialog."""
        import tempfile

        spec = self._current_model_spec()
        source = self._seqcolor_combo.currentData()
        if spec is None or not source:
            return
        # Named for the structure and what it shows. Deriving it from the
        # image filename dragged in the current *style* preset —
        # "1brs_clean-cartoon_interface.scf" — which has nothing to do with a
        # sequence colouring.
        target = Path(tempfile.gettempdir()) / f"{self._structure_stem()}_{source}.scf"
        self._run_command(seqcolor_command(spec, source, target))

    def _on_seqcolor(self) -> None:
        spec = self._current_model_spec()
        source = self._seqcolor_combo.currentData()
        if spec is None or not source:
            return
        path, _selected = QFileDialog.getSaveFileName(
            None, "Save sequence colouring",
            f"{self._structure_stem()}_{source}.scf",
            "Sequence Coloring Format (*.scf)",
        )
        if not path:
            return
        self._run_command(seqcolor_command(spec, source, path))

    def _on_reveal_export(self) -> None:
        """Open the enclosing folder with the exported file selected."""
        target = getattr(self, "_last_export", None)
        if target is None or not target.exists():
            self._reveal_button.setEnabled(False)
            return
        if sys.platform == "darwin":
            subprocess.Popen(["/usr/bin/open", "-R", str(target)])  # noqa: S603
        elif sys.platform.startswith("win"):
            subprocess.Popen(["explorer", "/select,", str(target)])  # noqa: S603, S607
        else:
            subprocess.Popen(["xdg-open", str(target.parent)])  # noqa: S603, S607

    def _on_reset(self) -> None:
        spec = self._current_model_spec()
        if spec is None:
            return
        self._run_command(reset_command(spec))
        if self._spinning:
            self._on_toggle_rotation()
