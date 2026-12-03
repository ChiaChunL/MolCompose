# MolCompose command reference

MolCompose provides 27 commands for analysing protein interfaces and preparing figures in ChimeraX.
For detailed syntax and examples in ChimeraX, enter `help molcompose`.
The panel’s **MolCompose Help** button opens the guide to the four tabs.

Required positional arguments are **bold**. The target for `focus` and the paths for
`ipsae` and `seqcolor` are optional positional arguments. Keywords take a name and a
value, such as `model #1`. The `energy` command requires the `chains` keyword.
For `flexibility`, `chains` is required with XVG files and optional with CSV or TSV.

| Command | Category | Arguments | Description |
|---|---|---|---|
| `molcompose` | Structure Analysis | — | List the MolCompose commands |
| `molcompose affinity` | Structure Analysis | model *model-spec*, temperature *float* | Predict binding free energy and Kd (PRODIGY IC-NIS) |
| `molcompose blocks` | Structure Analysis | model *model-spec* | List the named selections created by interface detection |
| `molcompose buriedarea` | Structure Analysis | model *model-spec* | Buried surface area of the detected interface |
| `molcompose capabilities` | Structure Analysis | model *model-spec*, predictor *string*, paeFile *string*, summaryFile *string* | Report which analyses this structure supports |
| `molcompose characterise` | Structure Analysis | **group_a**, **group_b**, model *model-spec*, distance *float*, criterion *string*, style *bool*, predictor *string*, paeFile *string*, summaryFile *string* | Run the full interface characterisation in one call |
| `molcompose color by` | Depiction | **metric**, model *model-spec*, statistic *string*, scope *string* | Colour residues by a per-residue metric |
| `molcompose confidence` | Structure Analysis | model *model-spec* | Report pLDDT, ipLDDT, and pDockQ for a predicted model |
| `molcompose contacts` | Structure Analysis | model *model-spec*, off *bool* | Show close contacts across the detected interface |
| `molcompose ddg` | Structure Analysis | **path**, interfaceOnly *bool*, model *model-spec*, format *string*, statistic *string*, top *int* | Load predicted mutation effects (ΔΔG) from a predictor |
| `molcompose dockq` | Structure Analysis | **reference**, model *model-spec*, chainMap *string* | DockQ and CAPRI components against a reference complex |
| `molcompose energy` | Structure Analysis | **path**, chains *string*, model *model-spec*, top *int*, solvation *string* | Import per-residue MM/GBSA or MM/PBSA binding energies |
| `molcompose export` | Depiction | **path**, width *int*, height *int*, supersample *int*, transparent *bool*, saveSession *bool*, overwrite *bool*, dpi *int*, saveRecipe *bool*, keyFontSize *int* | Export a publication image, with print resolution, and optionally the session and command recipe |
| `molcompose flexibility` | Structure Analysis | **path**, chains *string*, model *model-spec* | Import precomputed per-residue RMSF from a table or XVG file |
| `molcompose focus` | Depiction | target *string*, model *model-spec* | Frame the model or interface, including face-on and open-book views |
| `molcompose focus model` | Depiction | structure *model-spec*, model *model-spec*, target *string* | Frame the whole model and support older focus recipes |
| `molcompose hbonds` | Structure Analysis | model *model-spec*, off *bool* | Show hydrogen bonds across the detected interface |
| `molcompose hotspots` | Structure Analysis | metric *string*, model *model-spec*, minArea *float*, top *int* | Rank interface residues by buried area or imported binding energy |
| `molcompose interactions` | Structure Analysis | model *model-spec*, types *string*, off *bool*, saltBridge *float*, hydrophobic *float*, piStacking *float*, cationPi *float* | Detect typed non-covalent interactions across the interface |
| `molcompose interface` | Structure Analysis | **group_a**, **group_b**, model *model-spec*, distance *float*, criterion *string* | Detect an interface between two protein chain groups |
| `molcompose interface all` | Structure Analysis | model *model-spec*, distance *float*, criterion *string* | Detect every contacting protein chain pair |
| `molcompose ipsae` | Structure Analysis | path *string*, model *model-spec*, paeCutoff *float*, predictor *string*, summaryFile *string* | ipSAE interface scores from a prediction PAE file |
| `molcompose lighting` | Depiction | **mode** | Apply Cel lighting or restore the previous scene lighting |
| `molcompose report` | Structure Analysis | **path**, model *model-spec*, format *string* | Write a complete interface characterization report |
| `molcompose reset` | Depiction | model *model-spec* | Reset a model to the MolCompose neutral baseline |
| `molcompose seqcolor` | Structure Analysis | path *string*, model *model-spec*, source *string*, statistic *string*, load *bool* | Export the per-residue colouring as SCF for the Sequence Viewer |
| `molcompose source` | Structure Analysis | **name** | Set the source label for the next recorded command |
| `molcompose style` | Depiction | **preset**, model *model-spec*, labels *int*, rankBy *string*, references *string*, align *string*, partner *string* | Apply a versioned MolCompose visual preset |

## Reading the table

Commands that accept `model` use the only open protein structure by default.
When several are open, specify one, for example `model #2`. Run
`molcompose interface A B` to select an interface between chains A and B.
Use `molcompose characterise A B` for a full analysis and the default
`interface-focus` figure. Add `style false` to skip the figure preset. The
panel's **Characterise Interface** button uses the preset selected under
**Interface figure**, initially **Interface (partners)**.

To fit an entire structure, use `molcompose focus target model model #1`. The
Compose tab’s **Fit View** button applies this to the selected structure.
Older recipes using `molcompose focus model model #1` also frame the whole
structure. The shorter `molcompose focus model #1` frames its detected interface.

For a figure showing the two binding faces side by side, use
`molcompose focus openbook` after detecting an interface. This moves the
partner atoms. To restore their bound coordinates and the previous camera
view in one step, run ChimeraX `undo` immediately after the open-book command.

## Prediction confidence files

Open the exported structure in ChimeraX. Under **Interface → Files**, choose
**Detect automatically** (`generic`) or select the prediction source, then
click **Find files**. The same sources are available through the `predictor`
keyword on `capabilities`, `characterise` and `ipsae`.

| Prediction source | `predictor` value |
|---|---|
| Mol-1 | `mol-1` |
| OpenDDE | `opendde` |
| ESMFold2 Fast or Full (FoldInterface export) | `esmfold2` |
| Protenix | `protenix` |
| AlphaFold 3 | `alphafold3` |
| AlphaFold Server | `alphafold-server` |
| AlphaFold DB | `alphafold-db` |
| AlphaFold 2 Multimer | `af2-multimer` |
| Boltz / Boltz-2 | `boltz` |
| Chai-1 | `chai` |
| ColabFold | `colabfold` |

For example, run `molcompose capabilities model #1 predictor mol-1` to see
which metrics the open sample supports. If its protein chains are A and B,
run `molcompose characterise A B model #1 predictor mol-1`. For Mol-1 and
OpenDDE native outputs and FoldInterface exports, pair the following files.

| Structure | Confidence file beside the structure | Values read |
|---|---|---|
| `<job>_sample_N.cif` | Coordinates alone | Residue pLDDT when the prediction stores confidence in the B-factor column |
| Same sample | `<job>_summary_confidence_sample_N.json` | pTM, whole-complex ipTM and chain-pair ipTM when provided |
| Same sample, native Mol-1 or OpenDDE | `<job>_full_data_sample_N.json` | Token PAE from `token_pair_pae` |
| Same sample, FoldInterface archive | `<job>_pae_sample_N.npz` | PAE from the `pae` array |

Keep each seed in its own prediction directory. MolCompose matches the job and
sample number. When the matching PAE is absent, characterisation still reads the
summary. A protein interface needs one PAE row and column per amino-acid residue
for ipSAE, pDockQ2 and LIS. To use a renamed file, specify `paeFile` or
`summaryFile` explicitly. If the structure and the chosen file identify different
sample numbers, MolCompose reports the mismatch. It also checks an embedded
`sample_index` when present. For files without identifying information, use
the original prediction directory to verify the pairing.

## Importing per-residue RMSF

If you already have per-residue RMSF from an OpenMM trajectory, import those
values directly. Open the structure used for the simulation, then choose
**Interface → Files → MD analysis → Import RMSF…** and **Colour by RMSF**.
For a CSV or TSV table, supply one row per residue. Use the chain
ID and residue number from that structure. Include `insertion_code` for
residues such as 42A. Name the value column `rmsf_A` for ångströms or
`rmsf_nm` for nanometres. MolCompose displays the values in ångströms.

```csv
chain,residue_number,insertion_code,rmsf_nm
A,42,,0.18
A,42,A,0.23
B,1,,0.09
```

```text
molcompose flexibility "per_residue.csv" model #1
molcompose color by rmsf model #1 scope all
```

The table may cover a subset of residues. Optional `chains A,B` imports only
those chains. An unmatched residue in the selected rows stops the import and
identifies the mismatch. For GROMACS XVG files, supply one chain per block
in file order, for example `molcompose flexibility rmsf.xvg chains A,D`.
The darkest RMSF colour starts at the 98th percentile of the residues being
coloured. Higher values share that colour and retain their measured RMSF.

The same **MD analysis** section accepts per-residue MM/GBSA or MM/PBSA
contributions from a gmx_MMPBSA decomposition file. Use **Import residue
energies…** and map the file's chain IDs to the simulation structure.

## Colouring by hydrophobicity or secondary structure

Open a protein structure. Under **Compose → Style → Appearance**, choose
**Hydrophobicity** or **Secondary structure** and click **Apply Colour**.
Both use the full protein by default. They colour
atoms, ribbons and molecular surfaces in the current view.

```text
molcompose color by hydrophobicity model #1
molcompose color by secondary model #1
```

Hydrophobicity uses the individual amino acid's **Kyte–Doolittle** value.
The fixed scale runs from teal (−4.5, arginine) through near-white (0) to
brown (+4.5, isoleucine). Protein residues without a tabulated value appear
grey. The same residue type has the same colour in every model.
[Kyte–Doolittle values](https://web.expasy.org/protscale/pscale/Hphob.Doolittle.html)

Secondary structure uses the model's ChimeraX assignments. The three colours
denote helix (rose), β-strand (gold) and coil (pale blue). ChimeraX uses
DSSP when the structure lacks assignments. To colour only a detected
interface, append `scope interface` to either command.

## Cel lighting

In **Compose → Style → Lighting**, choose **Cel** for four bands of light
and dark ink outlines. The lighting applies to the whole view, including
ribbons and molecular surfaces, and works with any residue palette. For
example, apply a cartoon or a surface style, then run:

```text
molcompose color by hydrophobicity model #1
molcompose lighting cel
```

Choose **Default** or run `molcompose lighting default` to restore the
lighting used before Cel. Switching publication presets while Cel is on
updates the shading that Default restores.
Make further ChimeraX lighting adjustments after switching to Default.
To reopen a session with Cel active on another computer, install MolCompose
0.1.4 or later there.
