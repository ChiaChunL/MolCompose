"""Per-residue fluctuations from MD trajectories, in Ångström.

Read, never produced, like the MM/PBSA decomposition beside it. What it adds is
the one thing every other metric here is blind to: all of them describe a
single conformation, and this describes how much that conformation moves.

The file is Grace's `.xvg` — comment lines beginning `#`, formatting commands
beginning `@`, then two columns. The first is not a residue number and not a
running index either: `gmx rmsf -res` restarts its numbering at each chain, so
a two-chain selection reads 1..110 then 1..89. Taken as one sequence, the
second chain's fluctuations land on the first chain's opening residues — a
figure that is entirely plausible and entirely wrong. `blocks` splits on the
restart and the caller names one chain per block.

CSV and TSV exports from trajectory analysis can give the structure's chain,
residue number and insertion code directly. Their RMSF column names the unit.
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

# The unit gmx writes. Ångström is what every other length in this tool is in,
# and a B-factor column is Å² by convention, so the values are converted once
# on the way in rather than in each place that draws them.
NM_TO_ANGSTROM = 10.0


@dataclass(frozen=True)
class Fluctuation:
    """One residue's RMS fluctuation, in Ångström."""

    index: int
    rmsf: float


class FluctuationError(ValueError):
    """The RMSF data cannot be read or mapped to the structure."""


def parse(text: str) -> tuple[Fluctuation, ...]:
    """Fluctuations in Å, indexed as the file indexes them.

    The y-axis label is checked rather than assumed: `gmx` writes RMSD, radius
    of gyration and half a dozen other quantities into files of exactly this
    shape, and a fluctuation scale painted from an RMSD curve would look
    entirely plausible and mean nothing.
    """
    unit = None
    is_residue_axis = None
    values = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("@"):
            lowered = stripped.lower()
            if "yaxis" in lowered and "label" in lowered:
                unit = "nm" if "(nm)" in lowered else lowered.split("label", 1)[1]
            if "xaxis" in lowered and "label" in lowered:
                is_residue_axis = "residue" in lowered or "atom" in lowered
            continue
        parts = stripped.split()
        if len(parts) < 2:
            continue
        try:
            values.append(Fluctuation(int(float(parts[0])), float(parts[1])))
        except ValueError:
            continue
    if not values:
        raise FluctuationError("no two-column data rows in the .xvg file")
    if is_residue_axis is False:
        raise FluctuationError(
            "this .xvg is indexed by something other than residue or atom; "
            "run 'gmx rmsf -res' so there is one value per residue"
        )
    if unit is None or "nm" not in str(unit):
        raise FluctuationError(
            f"expected an RMS fluctuation in nm and the y axis says {unit!r}; "
            "gmx writes RMSD and other curves in this same format, and one of "
            "those painted as fluctuation would look plausible and mean nothing"
        )
    return tuple(
        Fluctuation(value.index, value.rmsf * NM_TO_ANGSTROM) for value in values
    )


def load(path) -> tuple[Fluctuation, ...]:
    return parse(Path(path).read_text())


def _column(headers, aliases, label, *, optional=False):
    matches = [index for index, name in enumerate(headers) if name in aliases]
    if len(matches) > 1:
        raise FluctuationError(f"ambiguous RMSF table: multiple {label} columns")
    if matches:
        return matches[0]
    if optional:
        return None
    raise FluctuationError(f"RMSF table needs a {label} column")


def load_table(path) -> dict[tuple[str, int, str], float]:
    """Read a CSV/TSV keyed by chain, structure residue number and insertion code.

    A residue_index is often zero-based or global across chains. Only columns
    identifying a structure residue number are accepted here.
    """
    path = Path(path)
    delimiters = {".csv": ",", ".tsv": "\t"}
    if path.suffix.lower() not in delimiters:
        raise FluctuationError("expected an RMSF table with a .csv or .tsv extension")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=delimiters[path.suffix.lower()], strict=True)
        try:
            return _read_table(reader)
        except (csv.Error, UnicodeDecodeError) as error:
            raise FluctuationError(
                f"invalid RMSF table near line {reader.line_num}: {error}"
            ) from error


def _read_table(reader) -> dict[tuple[str, int, str], float]:
    headers = [
        re.sub(r"[\s_()\[\]]+", "", field.lower().replace("å", "a").replace("ö", "o"))
        for field in next(reader, ())
    ]
    chain = _column(headers, ("chain", "chainid"), "chain")
    number = _column(headers, ("residuenumber", "resseq", "position"), "structure residue number")
    insertion = _column(headers, ("insertioncode", "icode"), "insertion code", optional=True)
    value = _column(
        headers, ("rmsfa", "rmsfangstrom", "rmsfangstroms", "rmsfnm"),
        "unit-labelled RMSF (rmsf_A or rmsf_nm)",
    )
    factor = NM_TO_ANGSTROM if headers[value] == "rmsfnm" else 1.0
    placed = {}
    for row in reader:
        if not row or (len(row) == 1 and not row[0].strip()):
            continue
        line = reader.line_num
        if len(row) != len(headers):
            raise FluctuationError(
                f"RMSF table line {line} has {len(row)} fields; expected {len(headers)}"
            )
        chain_id = row[chain].strip()
        if chain_id in ("", ".", "?"):
            raise FluctuationError(f"RMSF table line {line} has no chain ID")
        residue = row[number].strip()
        if not re.fullmatch(r"[+-]?[0-9]+", residue):
            raise FluctuationError(f"invalid structure residue number {residue!r} on line {line}")
        code = row[insertion].strip() if insertion is not None else ""
        if code in (".", "?"):
            code = ""
        if len(code) > 1:
            raise FluctuationError(f"invalid insertion code {code!r} on line {line}")
        key = (chain_id, int(residue), code)
        if key in placed:
            raise FluctuationError(
                f"duplicate RMSF for residue {chain_id}:{residue}{code} on line {line}"
            )
        try:
            rmsf = float(row[value]) * factor
        except ValueError as error:
            raise FluctuationError(f"invalid RMSF value {row[value]!r} on line {line}") from error
        if not math.isfinite(rmsf) or rmsf < 0:
            raise FluctuationError(f"RMSF on line {line} must be finite and nonnegative")
        placed[key] = rmsf
    if not placed:
        raise FluctuationError("RMSF table contains no residue rows")
    return placed


def blocks(values: tuple[Fluctuation, ...]) -> tuple[tuple[Fluctuation, ...], ...]:
    """Split where the index restarts — one block per chain.

    `gmx rmsf -res` numbers residues within each chain, so a two-chain
    selection comes out 1..110 then 1..89 rather than 1..199. Read as one
    sequence, barstar's fluctuations land on barnase's first 89 residues: a
    figure that is entirely plausible and entirely wrong, which is why this
    splits rather than concatenating.
    """
    found: list[list[Fluctuation]] = []
    for value in values:
        if not found or value.index <= found[-1][-1].index:
            found.append([value])
        else:
            found[-1].append(value)
    return tuple(tuple(block) for block in found)


def by_residue(
    values: tuple[Fluctuation, ...],
    chain_residues: tuple[tuple[str, tuple[int, ...]], ...],
) -> dict[tuple[str, int], float]:
    """Keyed by (chain, residue number), against the structure's own chains.

    `chain_residues` is an ordered `(chain_id, residue_numbers)` per block, in
    the order the selection was written — the caller states it, the way the
    MM/PBSA chain map is stated, because nothing in the file says which chain
    is which. Every block has to match its chain's length: a file whose blocks
    do not line up is refused rather than trimmed, since a fluctuation on the
    wrong residue is worse than no fluctuation.
    """
    keyed_chains = tuple(
        (chain, tuple((chain, number) for number in numbers)) for chain, numbers in chain_residues
    )
    return place_blocks(values, keyed_chains)


_ResidueKey = TypeVar("_ResidueKey")


def place_blocks(
    values: tuple[Fluctuation, ...],
    chain_residues: tuple[tuple[str, tuple[_ResidueKey, ...]], ...],
) -> dict[_ResidueKey, float]:
    """Assign each XVG block to the full structure residue keys supplied for its chain."""
    found = blocks(values)
    if len(found) != len(chain_residues):
        raise FluctuationError(
            f"the file holds {len(found)} chain(s) and {len(chain_residues)} "
            "were named; `gmx rmsf -res` restarts its numbering per chain, so "
            "name one chain per block, in the order the selection was written"
        )
    placed = {}
    for block, (chain_id, keys) in zip(found, chain_residues, strict=True):
        if len(block) != len(keys):
            raise FluctuationError(
                f"chain {chain_id} has {len(keys)} residues and its block "
                f"of the file has {len(block)}. Usually this means MD repaired "
                "the structure before it ran and the file is being loaded onto "
                "the deposited one instead: load it onto the structure the "
                "simulation used. If that is not it, the chains were named in "
                "another order."
            )
        for value, key in zip(block, keys, strict=True):
            placed[key] = value.rmsf
    return placed
