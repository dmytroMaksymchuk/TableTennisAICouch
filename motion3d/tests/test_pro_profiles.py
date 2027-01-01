"""Built-in reference profiles (references/profiles/) and the restricted TT4D loader (eval/pros/tt4d_load.py)."""

import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

from motion3d import strokes as ST
from motion3d.references import PROFILE_DIR, load_clip_ref, profile_refs

ROOT = Path(__file__).resolve().parents[1]


def test_profiles_load_with_sources():
    refs = {r.id: r for r in profile_refs()}
    if not refs:
        pytest.skip("no built-in profiles generated")
    for r in refs.values():
        for typ, ms in r.stats.items():
            for k, st in ms.items():
                assert k in ST.METRIC_INFO, k
                assert np.isfinite(st.mean) and st.source
    if "pro:tt4d" in refs:
        r = refs["pro:tt4d"]
        assert r.kind == "profile" and r.licence
        m = r.motion["forehand"]
        assert m.shape == (len(ST.stroke_t_rel()), 25, 3)
        # ghost convention: hips at the origin at contact, floor near y = 0, right-handed forehand on the -x side
        ci = int(round(0.7 * 60))
        hip = 0.5 * (m[ci, 9] + m[ci, 10])
        assert abs(hip[0]) < 1e-6 and abs(hip[2]) < 1e-6 and 0.6 < hip[1] < 1.1
        assert m[ci, 23, 0] < 0  # r_hand_mid to the right of the hips
    if "lit:national" in refs:
        assert refs["lit:national"].kind == "literature"


def test_profile_loader_accepts_ranges(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"id": "pro:x", "label": "X", "kind": "profile", "source": "s", "n_strokes": {"forehand": 3},
                             "stats": {"forehand": {"contact_height": {"mean": 1.0, "sd": None, "n": 3, "range": [0.9, 1.1], "source": "paper"}}}}))
    r = load_clip_ref(p)
    st = r.stats["forehand"]["contact_height"]
    assert r.kind == "profile" and st.range == (0.9, 1.1) and st.sd is None and st.source == "paper"
    assert PROFILE_DIR.name == "profiles"


class _Evil:
    def __reduce__(self):
        import os
        return (os.system, ("echo pwned",))


def test_tt4d_loader_blocks_foreign_globals(tmp_path):
    sys.path.insert(0, str(ROOT / "eval" / "pros"))
    try:
        from tt4d_load import SafeUnpickler, load_tt4d, scan_globals
    finally:
        sys.path.pop(0)
    bad = tmp_path / "bad.pkl"
    bad.write_bytes(pickle.dumps(_Evil()))
    assert any("system" in g for g in scan_globals(bad))
    with pytest.raises(pickle.UnpicklingError):
        load_tt4d(bad)
    with pytest.raises(pickle.UnpicklingError):
        SafeUnpickler(io.BytesIO(pickle.dumps(_Evil()))).load()
    # plain numpy arrays still load
    arr = SafeUnpickler(io.BytesIO(pickle.dumps(np.arange(3.0)))).load()
    assert arr.tolist() == [0.0, 1.0, 2.0]
