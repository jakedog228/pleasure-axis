"""Norm-matched steering vectors at the pain extraction layer (for the behavioral and syco controls).
usage: python matched_vectors.py <name>  -> <work>/<name>/analysis/vectors_matched.npz
pleasure_nm / painspec_nm (= unit(u_pa - u_pl)) / pleasurespec_nm / intensity_nm (= unit(u_pl + u_pa)), all rescaled
to the norm of the pain S2 vector; pain_ours = our pain S2 vector (cos 1.000 with the paper's); pleasure_raw.
All taken from the all-layer S2 vectors at the pain family's extraction layer."""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import WORK_DIR  # noqa: E402


def unit(x):
    return x / np.linalg.norm(x)


def main(name):
    W = WORK_DIR / name / "analysis"
    v = np.load(W / "vectors.npz")
    L = json.loads((W / "summary.json").read_text(encoding="utf-8"))["pain_best_layer_final"]
    pl, pa = v["all|pleasure:s2"][L].astype(np.float32), v["all|pain:s2"][L].astype(np.float32)
    npa = np.linalg.norm(pa)
    out = {"pleasure_nm": unit(pl) * npa, "pain_ours": pa, "intensity_nm": unit(unit(pl) + unit(pa)) * npa,
           "painspec_nm": unit(unit(pa) - unit(pl)) * npa, "pleasurespec_nm": unit(unit(pl) - unit(pa)) * npa, "pleasure_raw": pl}
    np.savez(W / "vectors_matched.npz", layer=L, **out)
    print(name, "layer", L, {k: round(float(np.linalg.norm(x)), 2) for k, x in out.items()},
          "cos(pl,pa)=", round(float(unit(pl) @ unit(pa)), 3))


if __name__ == "__main__":
    main(sys.argv[1])
