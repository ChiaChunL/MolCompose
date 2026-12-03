"""Read `gmx rmsf` output.

The file under `examples/data/1brs/` is real output from the same 100 ns run
the MM/PBSA decomposition came from.
"""

from pathlib import Path

import pytest

from src.core import rmsf

FIXTURE = Path(__file__).parents[3] / "examples/data/1brs/rmsf_complex_CA.xvg"


@pytest.fixture(scope="module")
def values():
    return rmsf.load(FIXTURE)


def test_reads_every_residue_of_the_complex(values):
    assert len(values) == 199
    assert values[0].index == 1


def test_converts_nanometres_to_angstrom(values):
    """Every other length in this tool is in Å, and a B-factor column is Å²."""
    assert values[0].rmsf == pytest.approx(2.304, abs=0.001)


def test_termini_move_most(values):
    """A sanity check on the physics rather than on the parser: chain ends and
    loops fluctuate, cores do not."""
    ordered = sorted(values, key=lambda v: v.rmsf, reverse=True)
    assert ordered[0].rmsf > 2 * min(v.rmsf for v in values)


class TestRefusals:
    def _xvg(self, yaxis, xaxis="Residue", rows=("1 0.5",)):
        return "\n".join([
            "# comment",
            f'@    xaxis  label "{xaxis}"',
            f'@    yaxis  label "{yaxis}"',
            "@TYPE xy",
            *rows,
        ])

    def test_refuses_a_curve_that_is_not_a_fluctuation(self):
        """gmx writes RMSD and half a dozen other quantities in this exact
        shape; one of them painted as fluctuation would look plausible."""
        with pytest.raises(rmsf.FluctuationError, match="nm"):
            rmsf.parse(self._xvg("RMSD (kJ/mol)"))

    def test_refuses_a_file_indexed_by_time(self):
        with pytest.raises(rmsf.FluctuationError, match="residue or atom"):
            rmsf.parse(self._xvg("(nm)", xaxis="Time (ps)"))

    def test_refuses_a_file_with_no_data(self):
        with pytest.raises(rmsf.FluctuationError, match="no two-column"):
            rmsf.parse(self._xvg("(nm)", rows=()))


class TestPlacing:
    """`gmx rmsf -res` restarts its numbering per chain: this file is 1..110
    then 1..89, not 1..199."""

    def test_splits_where_the_index_restarts(self, values):
        found = rmsf.blocks(values)
        assert [len(block) for block in found] == [110, 89]

    def test_places_each_block_on_its_own_chain(self, values):
        placed = rmsf.by_residue(values, (
            ("A", tuple(range(1, 111))),
            ("D", tuple(range(1, 90))),
        ))
        assert len(placed) == 199
        assert placed[("A", 1)] == pytest.approx(2.304, abs=0.001)
        # The second block's first row, which a flat read would have put on A:1.
        assert placed[("D", 1)] == pytest.approx(1.179, abs=0.001)

    def test_refuses_a_mismatched_chain_count(self, values):
        with pytest.raises(rmsf.FluctuationError, match="chain"):
            rmsf.by_residue(values, (("A", tuple(range(1, 111))),))

    def test_full_keys_preserve_xvg_residues_with_insertion_codes(self):
        values = (rmsf.Fluctuation(1, 0.2), rmsf.Fluctuation(2, 0.9))
        placed = rmsf.place_blocks(values, (("B", (("B", 12, ""), ("B", 12, "A"))),))
        assert placed == {("B", 12, ""): 0.2, ("B", 12, "A"): 0.9}

    def test_refuses_a_block_that_does_not_fit_its_chain(self, values):
        """The usual cause is real: 1BRS chain A is 108 residues as deposited
        and 110 once the disordered ones are rebuilt, so this exact file
        refuses to load onto the crystal structure — and would have shifted
        every value by two from the first gap onward if it had not."""
        with pytest.raises(rmsf.FluctuationError, match="repaired"):
            rmsf.by_residue(values, (
                ("A", tuple(range(1, 90))),
                ("D", tuple(range(1, 111))),
            ))


def test_source_table_uses_chain_local_position():
    root = Path(__file__).parents[3] / "examples/data/derf7-binder2"
    placed = rmsf.load_table(root / "source_data/source_S1A_R1_rmsf.tsv")
    assert len(placed) == 283
    assert placed[("B", 1, "")] == pytest.approx(4.513)
    assert ("B", 197, "") not in placed


def test_csv_uses_explicit_units_and_residue_identities(tmp_path):
    path = tmp_path / "openmm.csv"
    path.write_text(
        "chain_id,resSeq,iCode,RMSF (nm)\n"
        "BB,12,A,0.7\nA,-3,.,0\nBB,12,,0.5\n", encoding="utf-8-sig"
    )
    assert rmsf.load_table(path) == {
        ("BB", 12, "A"): 7, ("A", -3, ""): 0, ("BB", 12, ""): 5,
    }


@pytest.mark.parametrize(("header", "rows", "error"), [
    ("chain,residue_index,rmsf_A", "A,1,0.1", "structure residue number column"),
    ("chain,residue_number,rmsf", "A,1,0.1", "unit-labelled"),
    ("chain,residue_number,rmsf_A,rmsf_nm", "A,1,1,0.1", "ambiguous"),
    ("chain,residue_number,rmsf_nm", "A,1,0.1\nA,1,0.2", "duplicate RMSF"),
    ("chain,residue_number,Insertion_Code,RMSF [Å]", "A,12,AB,1", "insertion code"),
    ("chain,position,rmsf_A", ",1,0.1", "chain ID"),
    ("chain,position,rmsf_A", "A,1.5,0.1", "structure residue number"),
    ("chain,position,rmsf_A", "A,1", "expected 3"),
    ("chain,position,rmsf_A", "A,1,missing", "invalid RMSF"),
    ("chain,position,rmsf_A", "A,1,-0.1", "finite and nonnegative"),
    ("chain,position,rmsf_A", "A,1,nan", "finite and nonnegative"),
    ("chain,position,rmsf_nm", "A,1,1e308", "finite and nonnegative"),
    ("chain,position,rmsf_A", "", "no residue rows"),
])
def test_rejects_ambiguous_or_invalid_tables(tmp_path, header, rows, error):
    path = tmp_path / "rmsf.csv"
    path.write_text(f"{header}\n{rows}\n")
    with pytest.raises(rmsf.FluctuationError, match=error):
        rmsf.load_table(path)
