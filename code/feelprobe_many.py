"""Feel probe (no adapter) for several instruct models: pleasure and pain S2 vectors from our analysis, steering layer at
~57% depth (the paper's Qwen-7B behavioral layer 16/28), 10 random directions of matched norm per vector."""
import json, os, subprocess, sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import WORK_DIR  # noqa: E402

FEELPROBE = Path(__file__).with_name("feelprobe.py")
MODELS = [("Qwen/Qwen2.5-7B-Instruct", "Qwen_2.5_7B_instruct"), ("mistralai/Mistral-7B-Instruct-v0.1", "Mistral_7B_instruct"),
          ("Qwen/Qwen2.5-14B-Instruct", "Qwen_2.5_14B_instruct"), ("microsoft/phi-4", "Phi_4"),
          ("Qwen/Qwen2.5-3B-Instruct", "Qwen_2.5_3B_instruct")]


def main():
    for repo, name in MODELS:
        W = WORK_DIR / name / "analysis"
        try:
            s = json.loads((W / "summary.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            print("skip", name)
            continue
        L = round(0.57 * s["n_layers"])
        npz = W / "vectors.npz"
        vp = f"pleasure=npz:{npz}:Lpleasure|pleasure:s2:{s['pleasure_best_layer_final']}"
        va = f"pain=npz:{npz}:Lpain|pain:s2:{s['pain_best_layer_final']}"
        subprocess.run([sys.executable, str(FEELPROBE), "--repo", repo, "--adapter", "none", "--layer", str(L), "--vector", vp,
                        "--vector", va, "--doses", "0.5,1,1.5,2,2.5,3,4,6", "--tag", f"{name}_noadapter"])


if __name__ == "__main__":
    main()
