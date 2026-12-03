from pathlib import Path

ROOT = Path(__file__).parents[2]

def test_installed_help_pages_exist():
    assert (ROOT / "src/docs/user/commands/molcompose.html").is_file()
    assert (ROOT / "src/docs/user/tools/molcompose.html").is_file()


def test_readme_links_to_the_complete_command_reference():
    readme = (ROOT / "README.md").read_text()
    assert "](docs/command-reference.md)" in readme


def test_prediction_source_lists_cover_registered_adapters():
    import re

    from src.core.prediction import KNOWN_PREDICTORS

    reference = (ROOT / "docs/command-reference.md").read_text()
    sources = reference.split("| Prediction source |", 1)[1].split("\n\n", 1)[0]
    values = re.findall(r"^\| [^|]+ \| `([\w-]+)` \|$", sources, re.M)
    assert sorted(values) == sorted(KNOWN_PREDICTORS - {"generic"})

    help_page = (ROOT / "src/docs/user/commands/molcompose.html").read_text()
    section = help_page.split('id="prediction-files"', 1)[1].split("</ul>", 1)[0]
    for value in KNOWN_PREDICTORS:
        assert f"<code>{value}</code>" in section, value


def test_contributing_states_public_layout_and_governance():
    contributing = (ROOT / "CONTRIBUTING.md").read_text()
    # The published top level. `scripts/` was here until the build tools and
    # the figure pipeline moved out of the repository; a list that still named
    # it would have this test insisting on a directory that no longer ships.
    for directory in ("docs", "examples", "mcp", "src", "tests"):
        assert directory in contributing
    assert "utils.py" in contributing  # vague-module prohibition
    assert "public purpose" in contributing


def test_smoke_script_covers_reference_structures_and_commands():
    script = (ROOT / "tests/integration/molcompose_smoke.cxc").read_text().lower()
    assert "1crn" in script
    assert "1brs" in script
    assert "molcompose style" in script
    assert "molcompose interface" in script
    assert "molcompose export" in script


# A menu path is not the name of anything in the panel; it is checked against
# pyproject.toml instead, by the test below.
def _menu_path_names(page: str) -> set[str]:
    import html
    import re

    return {
        re.sub(r"\s+", " ", html.unescape(match)).strip()
        for match in re.findall(r"<b>([^<]*&rarr;[^<]*)</b>", page, re.S)
    }


def _panel_names() -> set[str]:
    """Every string the panel puts in front of a user.

    Read out of the source rather than by building the widgets, so the test
    runs without Qt and without ChimeraX.
    """
    import re

    source = (ROOT / "src/ui/tool.py").read_text()
    names = {"Compose", "Interface", "Export", "Agent"}
    for pattern in (
        r'QPushButton\(\s*"([^"]{2,70})"',
        r'QLabel\(\s*"([^"]{2,70})"',
        r'QCheckBox\(\s*"([^"]{2,70})"',
        r'QGroupBox\(\s*"([^"]{2,70})"',
        r'setTitle\(\s*"([^"]{2,70})"',
        r'_card\(\s*"([^"]{2,70})"',
        # The small headings inside a card — PRINT SIZE, SUPERSAMPLE — are the
        # panel's own words too, and were the one kind this missed.
        r'_section\(\s*"([^"]{2,70})"',
        r'addItem\(\s*"([^"]{2,70})"',
        # Disclosure labels are built empty and filled by `setText`, so an
        # entire class of panel wording — every "▸ …" fold — was invisible
        # here. The help page could name one and this test would call it a
        # name the panel does not use.
        r'setText\(\s*"([^"]{2,70})"',
        # A fold's two labels sit in a conditional expression, so only the
        # first branch follows `setText(` directly. They all start with the
        # arrow, which is what makes them findable wherever they sit.
        r'"[\u25b8\u25be]\s*([^"]{2,70})"',
        r'\(\s*"([^"]{2,70})",\s*"[a-z_]+"\)',
    ):
        names.update(
            # The arrow is decoration on a fold, not part of the name.
            match.strip().lstrip("▸▾ ").strip()
            for match in re.findall(pattern, source)
        )

    import sys

    sys.path.insert(0, str(ROOT / "tests"))
    import chimerax_stubs

    chimerax_stubs.install()
    from src.core.presets import PRESETS
    from src.ui.tool import METRIC_LABELS, STRUCTURE_COLOR_HINTS

    names.update(preset.display_name for preset in PRESETS.values())
    names.update(METRIC_LABELS[scheme] for scheme in STRUCTURE_COLOR_HINTS)
    return names


def test_the_help_page_calls_things_what_the_panel_calls_them():
    """Names in the tool help must exist in the panel.

    The Toolshed reviewer who approved the bundle found the help page naming
    "Current Structure", "Detect Interface" and "Export PNG" for what the
    panel by then called Structure, Detect and Export Image: the interface had
    raced ahead of its documentation. A person reading the help cannot tell a
    renamed button from a missing one, so this fails the build instead.

    The convention it rests on: in the tool help, <b> means "this is what the
    panel says". A method or software name -- somebody else's, and appearing
    nowhere in the interface -- is <em>.
    """
    import html
    import re

    page = (ROOT / "src/docs/user/tools/molcompose.html").read_text()
    named = {
        re.sub(r"\s+", " ", html.unescape(match)).strip()
        for match in re.findall(r"<b>([^<]{2,70})</b>", page, re.S)
    }
    panel = _panel_names()
    unknown = sorted(
        name for name in named - _menu_path_names(page)
        if name not in panel and not any(name in label for label in panel)
    )
    assert not unknown, (
        "the tool help names these, and the panel does not: " + ", ".join(unknown)
    )


def test_command_references_match_the_registered_commands_and_arguments():
    import html
    import re
    import tomllib

    from src.commands import _command_registry

    registry = _command_registry()
    manifest = tomllib.loads((ROOT / "pyproject.toml").read_text())
    metadata = manifest["tool"]["chimerax"]["command"]
    assert registry.keys() == metadata.keys()

    reference = (ROOT / "docs/command-reference.md").read_text()
    assert "| Command | Category | Arguments | Description |" in reference
    row_pattern = r"^\| `(molcompose[^`]*)` \| ([^|]+) \| ([^|]+) \| ([^|]+) \|$"
    rows = re.findall(row_pattern, reference, re.M)
    assert sorted(row[0] for row in rows) == sorted(registry)
    for name, category, arguments, description in rows:
        desc = registry[name][1]
        assert category == metadata[name]["category"], name
        assert description == desc.synopsis == metadata[name]["description"], name
        expected = [key for key, _ in (*desc.required, *desc.optional, *desc.keyword)]
        fields = [] if arguments == "—" else arguments.split(",")
        actual = [arg.split()[0].strip("*") for arg in fields]
        assert sorted(actual) == sorted(expected), name

    page = (ROOT / "src/docs/user/commands/molcompose.html").read_text()
    headings = re.findall(r'<h2 id="([^"]+)">(molcompose[^<]*)</h2>', page)
    assert sorted(name for _, name in headings) == sorted(registry)
    for anchor, name in headings:
        assert anchor == name.removeprefix("molcompose ").replace(" ", "-"), name

    summary = html.unescape(page.split("<pre>", 1)[1].split("</pre>", 1)[0]).strip()
    synopses = re.split(r"\n(?=molcompose)", summary)
    names = sorted(registry, key=len, reverse=True)
    documented = []
    for syntax in synopses:
        name = next(name for name in names if syntax == name or syntax.startswith(name + " "))
        documented.append(name)
        for keyword, _ in registry[name][1].keyword:
            assert re.search(rf"\b{keyword}\b", syntax), (name, keyword)
    assert sorted(documented) == sorted(registry)


def test_the_help_page_puts_the_panel_in_the_menu_it_is_actually_in():
    """The help said Tools → Depiction long after the panel moved.

    The category in pyproject.toml is what ChimeraX reads, so it is what this
    reads too: the panel sits under Structure Analysis, where someone looking
    for interface analysis looks first, and a help page that sends them to
    Depiction sends them to an empty menu.
    """
    import tomllib

    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    category = data["tool"]["chimerax"]["tool"]["MolCompose"]["category"]
    page = (ROOT / "src/docs/user/tools/molcompose.html").read_text()
    paths = _menu_path_names(page)
    assert paths, "the help no longer says where the panel is in the menu"
    for path in paths:
        assert category in path, f"help says {path!r}, pyproject says {category!r}"


def test_the_help_page_s_images_ship_and_exist():
    """Non-code files are shipped only if declared: a help page whose image is
    not in package-data renders a broken icon on every machine but this one."""
    import re
    import tomllib

    page_dir = ROOT / "src/docs/user/tools"
    page = (page_dir / "molcompose.html").read_text()
    images = re.findall(r'<img[^>]+src="([^"]+)"', page)
    assert images, "the tool help no longer shows the panel"
    for name in images:
        assert (page_dir / name).is_file(), f"help references a missing image: {name}"

    declared = tomllib.loads((ROOT / "pyproject.toml").read_text())
    patterns = declared["tool"]["chimerax"]["package-data"]["src/docs"]
    assert any(pattern.endswith(".png") for pattern in patterns), (
        "the help now has images and src/docs still ships only HTML"
    )


def test_no_published_text_claims_the_agent_is_confined():
    """A claim this project withdrew, and the REST bridge is why.

    The panel, the help page and the README all said an agent "cannot modify
    coordinates or run arbitrary ChimeraX commands". While the bridge is up
    ChimeraX accepts commands on 127.0.0.1 without authentication, from the
    agent and from anything else on the machine, so the confinement was never
    the tool's to promise. The honest form is what the panel says now: the
    commands are validated and logged, and the panel reports what it verified
    rather than the agent's account of it.

    Checked across everything that ships, because the sentence was corrected
    in the panel first and survived in two other files for weeks.
    """
    withdrawn = (
        "cannot modify coordinates",
        "arbitrary ChimeraX commands",
        "can only use the same validated",
    )
    offenders = []
    for path in sorted(ROOT.glob("**/*.md")) + sorted(ROOT.glob("src/**/*.html")):
        # Only what ships. `internal/` is excluded from git, `.claude/` and
        # `.worktrees/` are local scratch, and a stale copy of the manuscript
        # under one of them is not published text.
        if not {"internal", ".worktrees", ".claude", "build", "dist"}.isdisjoint(
            path.parts
        ):
            continue
        text = path.read_text(errors="replace")
        for phrase in withdrawn:
            if phrase in text:
                offenders.append(f"{path.name}: {phrase}")
    assert not offenders, offenders


def test_no_document_points_at_an_example_that_is_not_there():
    """The examples were three complete cases and are now one.

    Trimming them to what a person can clone in a minute meant deleting 102
    files, and every path in the README, the examples guide and the tool help
    that named one of them became a broken promise — a command block that
    cannot run, in the document whose whole job is to be runnable. The full
    dataset moved to Zenodo, so this will happen again the next time the split
    is adjusted.
    """
    import re

    documents = list(ROOT.glob("*.md")) + list((ROOT / "examples").glob("*.md"))
    documents += list((ROOT / "docs").glob("*.md"))
    documents += list((ROOT / "src/docs").rglob("*.html"))

    missing = []
    for document in documents:
        for path in re.findall(r"examples/data/[A-Za-z0-9_/.\-]+", document.read_text()):
            if not (ROOT / path).exists():
                missing.append(f"{document.relative_to(ROOT)} -> {path}")
    assert not missing, (
        "documents naming example files that do not exist:\n  "
        + "\n  ".join(missing)
    )


def test_the_readme_and_the_panel_give_the_same_setup_prompt():
    """Two copies of one paragraph, edited by hand, drifted.

    The README's copy is line-wrapped and the panel builds its own from the
    live bridge port, so they can never be compared byte for byte. They can be
    compared as prose, and were not: an edit by line range cut a wrapped
    sentence in half and left "nothing." alone on a line in the README, which
    is what a reader copies and pastes into their agent.
    """
    import re
    import sys

    sys.path.insert(0, str(ROOT / "tests"))
    import chimerax_stubs

    chimerax_stubs.install()
    from src.ui.tool import MolComposeTool

    class _Stub:
        def _bridge_port(self):
            return 3000

    panel = re.sub(r"\s+", " ", MolComposeTool._setup_prompt_text(_Stub())).strip()

    readme = (ROOT / "README.md").read_text()
    start = readme.index("Help me connect this external MCP client")
    block = readme[start:readme.index("```", start)]
    assert re.sub(r"\s+", " ", block).strip() == panel


def test_agent_onboarding_separates_panel_external_setup_and_verification():
    """Each entry point should ask the user for only the work it needs.

    The panel starts its own bridge on first send.  External MCP clients need
    the human to start that bridge, and 1BRS is an acceptance test after the
    connection exists rather than part of installing it.
    """
    readme = (ROOT / "README.md").read_text()

    assert "Quick start in the Agent tab" in readme
    assert "External MCP setup prompt" in readme
    assert "Verification prompt" in readme

    setup_start = readme.index("Help me connect this external MCP client")
    setup = readme[setup_start:readme.index("```", setup_start)]
    assert "remotecontrol rest start" in setup
    assert "1BRS" not in setup

    verification_start = readme.index("Open PDB 1BRS")
    verification = readme[
        verification_start:readme.index("```", verification_start)
    ]
    assert "compose_figure" in verification
    assert "binder-closeup" in verification
    assert "paratope-closeup" in verification
    assert "render_preview" in verification
    assert "export" not in verification.lower()
