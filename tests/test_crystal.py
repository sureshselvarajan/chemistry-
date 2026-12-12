import numpy as np
import pytest

from chemistry_studio.science import crystal_data as cd

GA = cd.ALPHA_GALLIUM


def test_eight_atoms_per_cell_all_distinct():
    sites = cd.fractional_sites(GA)
    assert sites.shape == (8, 3)
    for i in range(8):
        for j in range(i + 1, 8):
            diff = (sites[i] - sites[j] + 0.5) % 1.0 - 0.5
            assert np.abs(diff).max() > 1e-6


def test_nearest_neighbour_is_ga2_dimer_distance():
    # alpha-Ga has one short Ga-Ga contact (the Ga2 'dimer'), reported as roughly
    # 2.44-2.49 A depending on the refinement; with the stored parameters it is ~2.48 A.
    assert 2.40 <= cd.nearest_neighbour_distance(GA) <= 2.50


def test_next_neighbour_shells_match_known_pattern():
    # known alpha-Ga environment: 1 short contact, then shells near 2.70, 2.73, 2.79 A
    frac = cd.fractional_sites(GA)
    cell = np.array([GA.a, GA.b, GA.c])
    shifts = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
    ds = sorted(float(np.linalg.norm((frac[1] + s - frac[0]) * cell)) for s in shifts)
    ds += sorted(float(np.linalg.norm((q + s - frac[0]) * cell)) for q in frac[2:] for s in shifts)
    near = sorted(d for d in ds if 2.0 < d < 3.0)
    assert any(abs(d - 2.70) < 0.05 for d in near)
    assert any(abs(d - 2.73) < 0.05 for d in near)
    assert any(abs(d - 2.79) < 0.05 for d in near)


def test_cell_volume_and_density_sanity():
    vol = cd.cell_volume(GA)
    density = 8 * 69.723 / (vol * 0.602214)  # g/cm3 (u*A^-3 -> g/cm3 factor 1/0.602214)
    assert density == pytest.approx(5.9, abs=0.1)  # alpha-Ga is about 5.9 g/cm3


def test_supercell_count():
    assert cd.supercell_positions(GA, 3, 2, 3).shape == (144, 3)
    with pytest.raises(ValueError):
        cd.supercell_positions(GA, 0, 1, 1)


def test_dimer_grouping_keeps_pairs_together():
    sites = cd.dimer_grouped_sites(GA)
    cell = np.array([GA.a, GA.b, GA.c])
    assert sites.shape == (8, 3)
    for k in range(4):
        d = np.linalg.norm((sites[2 * k] - sites[2 * k + 1]) * cell)
        assert 2.40 <= d <= 2.50


def test_every_atom_in_supercell_has_one_short_partner():
    pos = cd.supercell_positions(GA, 3, 2, 3)
    d = np.linalg.norm(pos[:, None] - pos[None], axis=2)
    short = ((d > 1e-6) & (d < 2.6)).sum(axis=1)
    assert (short == 1).all()
