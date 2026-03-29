import torch

from egsmole.dataset.MODataprep import DataHolder, DataHolderOnlineStats


def _make_dh(seed: int, n_oc: int, n_vi: int, n_atom: int) -> DataHolder:
    g = torch.Generator().manual_seed(seed)
    t1 = torch.randn(n_oc, n_vi, generator=g)
    t2 = torch.randn(n_oc, n_oc, n_vi, n_vi, generator=g)
    t2_mp2 = torch.randn(n_oc, n_oc, n_vi, n_vi, generator=g)

    # Keep localized tensors distinct but same shapes
    t1_loc = torch.randn(n_oc, n_vi, generator=g)
    t2_loc = torch.randn(n_oc, n_oc, n_vi, n_vi, generator=g)
    t2_mp2_loc = torch.randn(n_oc, n_oc, n_vi, n_vi, generator=g)

    atom_positions = torch.randn(n_atom, 3, generator=g)
    n_core_electrons = torch.tensor(int(seed % 5), dtype=torch.int32)

    return DataHolder(
        n_core_electrons=n_core_electrons,
        atom_positions=atom_positions,
        t1_ccsd_canonical=t1,
        t2_ccsd_canonical=t2,
        t2_mp2_canonical=t2_mp2,
        t1_ccsd_localized=t1_loc,
        t2_ccsd_localized=t2_loc,
        t2_mp2_localized=t2_mp2_loc,
    )


def _assert_stats_close(a: dict, b: dict, atol=1e-6, rtol=1e-5):
    assert set(a.keys()) == set(b.keys())
    for k in a.keys():
        am, av, amm, al = a[k]
        bm, bv, bmm, bl = b[k]
        assert torch.allclose(am, bm, atol=atol, rtol=rtol), f"mean mismatch for {k}"
        assert torch.allclose(av, bv, atol=atol, rtol=rtol), f"var mismatch for {k}"
        assert torch.allclose(amm, bmm, atol=atol, rtol=rtol), f"max_min mismatch for {k}"
        assert torch.allclose(al, bl, atol=atol, rtol=rtol), f"lap_var mismatch for {k}"


def test_stats_bundle_merge_matches_single_pass(tmp_path):
    dhs = [
        _make_dh(0, 2, 3, 4),
        _make_dh(1, 3, 2, 5),
        _make_dh(2, 2, 2, 3),
        _make_dh(3, 4, 1, 6),
    ]

    full = DataHolderOnlineStats(dtype=torch.float32, compute_localized=True)
    for dh in dhs:
        full.update(dh)

    left = DataHolderOnlineStats(dtype=torch.float32, compute_localized=True)
    for dh in dhs[:2]:
        left.update(dh)

    right = DataHolderOnlineStats(dtype=torch.float32, compute_localized=True)
    for dh in dhs[2:]:
        right.update(dh)

    # round-trip serialize, then merge
    p_left = tmp_path / "left.pt"
    p_right = tmp_path / "right.pt"
    left.save(str(p_left))
    right.save(str(p_right))

    left2 = DataHolderOnlineStats.load(str(p_left))
    right2 = DataHolderOnlineStats.load(str(p_right))

    merged = DataHolderOnlineStats(dtype=torch.float32, compute_localized=True)
    merged.merge_inplace(left2).merge_inplace(right2)

    _assert_stats_close(full.finalize(), merged.finalize())
