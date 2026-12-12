# Science notes and provenance

## Geometry labels
- **measured**: experimental structure; `source` is mandatory.
- **calculated**: from a computation; `source` is mandatory.
- **illustrative**: drawn for looks only. Validation warns; never present as accurate.

## Values that MUST be verified before publishing
The author entered these from recall. Check each at the named source.

| Item | Value in code | Where to verify |
|---|---|---|
| H2O r(OH), angle | 0.958 A, 104.5 deg | NIST CCCBDB experimental geometries (https://cccbdb.nist.gov) |
| CO2 r(CO), angle | 1.162 A, 180 deg | CCCBDB |
| CH4 r(CH), angle | 1.087 A, 109.47 deg | CCCBDB (angle follows from tetrahedral symmetry) |
| O2 r(OO) | 1.208 A | CCCBDB / NIST WebBook |
| H2 r(HH) | 0.741 A | CCCBDB / NIST WebBook |
| alpha-Ga cell | a=4.5192 b=7.6586 c=4.5258 A, Cmce, 8f y=0.1549 z=0.0810 | ICSD / COD, Bradley 1935, Sharma & Donohue 1962 |
| Ga melting point | 29.7646 C | NIST / CRC Handbook |
| Atomic masses | IUPAC conventional | IUPAC CIAAW |
| Covalent radii | Cordero et al. 2008 | Dalton Trans. 2008, 2832 |

Unit tests only prove internal consistency (for example the gallium lattice built from the
stored numbers reproduces the known pattern of one short Ga-Ga contact, ~2.48 A, then shells
near 2.70, 2.73 and 2.79 A). They do not prove the numbers match the literature.

## What the visuals are not
- Ball-and-stick models are not electron density, orbitals or molecular dynamics.
- Rotation, breathing vibration and gallium "thermal wobble" and melting are scripted
  motion for illustration. The gallium scene says so on screen.
- Atom colours (CPK-style) and sphere sizes (0.55 x covalent radius) are drawing choices.

## Known simplifications
- The reaction balancer handles neutral species only (no charges or states).
- Valence checks cover H, C, N, O only; other elements are not valence-checked.
- Only H, C, N, O and Ga are in the element table; add rows in `core/atoms.py` as needed.
