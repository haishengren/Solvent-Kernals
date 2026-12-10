# Inputs for the optional reference calculations

A normal build and the CTest suite do not need external scientific files. For the published water models in 3D-RISM you need a bulk susceptibility in addition to the site parameters; for the independent SMD surface-term check you need the reference Fortran routine. Neither the XVV files nor the Fortran source and descriptor PDF are included in this repository.

Run each block from the repository root. The directory names below match the existing validation tools. Applications may keep their inputs elsewhere and pass the chosen XVV path to `load_amber_xvv`.

## TIP3P and SPC bulk susceptibilities

These Amber-format files describe two different water models at 298 K. Pair each file with the like-named `rism_solvent_parameters` preset. The files come from [gmx_MMPBSA's pinned data directory](https://github.com/Valdes-Tresanco-MS/gmx_MMPBSA/tree/b49998a55b8bdbe7ba72310893af240d647a86be/GMXMMPBSA/data/xvv_files); see the [upstream GPL-3.0 notice](https://github.com/Valdes-Tresanco-MS/gmx_MMPBSA/blob/b49998a55b8bdbe7ba72310893af240d647a86be/LICENSE.txt).

```sh
rism='下载的参考文献/rism'
mkdir -p "$rism"
base=https://raw.githubusercontent.com/Valdes-Tresanco-MS/gmx_MMPBSA/b49998a55b8bdbe7ba72310893af240d647a86be/GMXMMPBSA/data/xvv_files
curl -fL "$base/tip3p.xvv" -o "$rism/tip3p.xvv"
curl -fL "$base/spc.xvv" -o "$rism/spc.xvv"
```

With the CPU preset and its examples built, run `python3 tools/verify_rism_models.py` to check the two imports and compare the numerical backends. The [validation guide](validation.md) also shows how to run the TIP3P direct-transform versus FFT comparison.

## NWChem reference for the SMD surface term

This check compares only the cavity, dispersion and solvent-structure (CDS) contribution. It needs GNU Fortran and the CPU example `libsolvent_smd_crosscheck`. The fixed revision of [NWChem's solvation source](https://github.com/nwchemgit/nwchem/tree/be3ca06d848c13a75d231afc7b1392a92f0e02bf/src/solvation) supplies the reference implementation:

```sh
smd='下载的参考文献/smd'
mkdir -p "$smd"
base=https://raw.githubusercontent.com/nwchemgit/nwchem/be3ca06d848c13a75d231afc7b1392a92f0e02bf/src/solvation
curl -fL "$base/mnsol.F" -o "$smd/mnsol.F"
bash tools/run_smd_reference_crosscheck.sh
```

Only if regenerating the intrinsic radius tables, also download `cosmo_def_radii.F` from the same revision with `curl -fL "$base/cosmo_def_radii.F" -o "$smd/cosmo_def_radii.F"`. See [SMD parameters](smd_parameters.md) for the generator and radius conventions.

## Minnesota solvent descriptors

The [University of Minnesota Solvent Descriptor Database (PDF)](https://comp.chem.umn.edu/solvation/mnsddb.pdf) by Winget, Dolney, Giesen, Cramer and Truhlar is the source for the 179 built-in records. The table in this release uses the revision with the water correction dated January 6, 2026. The [publisher's index](https://comp.chem.umn.edu/solvation/) lists it separately from the experimental solvation free-energy database. The generated [C++ table](../src/smd_database.hpp) is sufficient to run the library.

To audit the table, extract the PDF with Poppler's layout-preserving text conversion. This checks the input text against the version recorded in the header without rewriting it:

```sh
smd='下载的参考文献/smd'
mkdir -p "$smd"
curl -fL https://comp.chem.umn.edu/solvation/mnsddb.pdf -o "$smd/mnsddb.pdf"
pdftotext -layout "$smd/mnsddb.pdf" "$smd/mnsddb.txt"
python3 tools/verify_smd_database.py
```

A later upstream revision or a change to the PDF text extraction can change the recorded text digest. Compare the editions before regenerating the table.
