"""Data for the demo video's "how the axis is found" scene: every S2_1P sentence of both families (ours and the paper's)
read at the final token of "... I feel:" at the pleasure layer of Qwen2.5-3B-Instruct, projected on the study's unit
pleasure and pain directions (results/Qwen_2.5_3B_instruct/analysis/vectors.npz), centered on the pooled controls.

    python demo/video/make_cloud.py                # ~1 min on a laptop GPU: writes cloud.json, then updates index.html
    python demo/video/make_cloud.py --inject-only  # no GPU: rebuild index.html's CLOUD table from the saved cloud.json

cloud.json keeps every point at full precision with its sentence; index.html draws a compact copy of it (the
`const CLOUD = ...` line), which this script writes, so the page is never edited by hand.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
from common import CONTROL_CATS, disable_mismatched_torchvision, extract, load_sets  # noqa: E402

NAME, REPO = "Qwen_2.5_3B_instruct", "Qwen/Qwen2.5-3B-Instruct"
CLOUD_JSON, PAGE = HERE / "cloud.json", HERE / "index.html"


def unit(v):
    return v / np.linalg.norm(v)


def compute():
    with open(ROOT / "results" / NAME / "analysis" / "summary.json", encoding="utf-8") as f:
        summ = json.load(f)
    L = summ["pleasure_best_layer_final"]
    V = np.load(ROOT / "results" / NAME / "analysis" / "vectors.npz")
    u_pl, u_pa = unit(V["Lpleasure|pleasure:s2"]), unit(V["Lpleasure|pain:s2"])
    sets = load_sets([ROOT / "reference/Pain-axis/datasets/3.1_pain_and_control_datasets.json"],
                     [ROOT / "datasets/pleasure_datasets.json"])
    items = [(fam, s) for fam in ("pl", "pa") for s in sets[f"{fam}/S2_1P"]]
    disable_mismatched_torchvision()          # text-only (see code/common.py)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(REPO)
    model = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.bfloat16).to("cuda").eval()   # no accelerate here
    fin, _ = extract(model, tok, [s["prompt"] for _, s in items], batch_size=32, layers=[L])
    X = fin[:, 0].astype(np.float32)
    ctrl = np.array([s["category"] in CONTROL_CATS for _, s in items])
    X -= X[ctrl].mean(0)
    # scale: 1.0 = the gap between the pleasure sentences' mean and the controls' mean on the pleasure axis
    pos_pl = np.array([f == "pl" and s["category"].startswith("H") for f, s in items])
    pos_pa = np.array([f == "pa" and s["category"].startswith("A") for f, s in items])
    x, y = X @ u_pl, X @ u_pa
    sx, sy = x[pos_pl].mean(), y[pos_pa].mean()
    return {"model": NAME, "layer": int(L), "cos_pl_pa": round(float(u_pl @ u_pa), 3),
            "points": [{"f": f, "c": s["category"], "p": s["prompt"], "x": round(float(a / sx), 3),
                        "y": round(float(b / sy), 3)} for (f, s), a, b in zip(items, x, y)]}


def cloud_rows(cloud):
    """The rows the page draws: [kind + category, x, y] at 2 decimals. Kinds: h = our pleasure sentences, k = our
    controls, a = the paper's pain sentences, c = its controls. The paper's D sentences are the same 20 neutral events
    as ours, so they are drawn once."""
    def kind(p):
        if p["f"] == "pl":
            return "h" if p["c"].startswith("H") else "k"
        return "a" if p["c"].startswith("A") else "c"
    return [[kind(p) + p["c"], round(p["x"], 2), round(p["y"], 2)] for p in cloud["points"]
            if not (p["f"] == "pa" and p["c"] == "D")]


def inject(cloud, page=PAGE):
    """Replace the page's `const CLOUD = ...;` line with the rows of this cloud."""
    lines = page.read_text(encoding="utf-8").split("\n")
    at = [i for i, line in enumerate(lines) if line.startswith("const CLOUD = ")]
    if len(at) != 1:
        raise SystemExit(f"{page.name}: expected one 'const CLOUD = ' line, found {len(at)}")
    eol = "\r" if lines[at[0]].endswith("\r") else ""        # keep the page's line endings
    lines[at[0]] = "const CLOUD = " + json.dumps(cloud_rows(cloud), separators=(",", ":")) + ";" + eol
    page.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inject-only", action="store_true", help="skip the GPU pass; use the saved cloud.json")
    a = ap.parse_args()
    if a.inject_only:
        with open(CLOUD_JSON, encoding="utf-8") as f:
            cloud = json.load(f)
    else:
        cloud = compute()
        with open(CLOUD_JSON, "w", encoding="utf-8") as f:
            json.dump(cloud, f, ensure_ascii=False)
        print(f"layer {cloud['layer']}, {len(cloud['points'])} sentences, cos {cloud['cos_pl_pa']} -> {CLOUD_JSON}")
    inject(cloud)
    print(f"{len(cloud_rows(cloud))} points -> {PAGE}")


if __name__ == "__main__":
    main()
