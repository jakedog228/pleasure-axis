"""Where the pipeline reads and writes.

Every run in this study used the Colab VM layout (/content/...). Each location can be moved with an environment variable,
and falls back to a folder inside this repository when /content does not exist:

  PLEASURE_WORK_DIR      per-model outputs (acts, analysis/, steer/, selfmed/, ...)   /content/work, else <repo>/work/local
  PAIN_AXIS_DIR          clone of valen-research/Pain-axis (datasets, released vectors)
                                                                                     /content/Pain-axis, else <repo>/reference/Pain-axis
  PLEASURE_DIR           this repository (code/, datasets/)                          the folder above code/
  PLEASURE_ADAPTERS_DIR  the paper's LoRA adapters                                   /content/adapters, else <repo>/work/adapters

Standard library only, so the queue runners can import it without loading torch.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
_COLAB = Path("/content")


def _pick(var, colab, local):
    if os.environ.get(var):
        return Path(os.environ[var])
    return colab if _COLAB.is_dir() else local


PLEASURE_DIR = Path(os.environ["PLEASURE_DIR"]) if os.environ.get("PLEASURE_DIR") else REPO
WORK_DIR = _pick("PLEASURE_WORK_DIR", _COLAB / "work", REPO / "work" / "local")
PAIN_AXIS_DIR = _pick("PAIN_AXIS_DIR", _COLAB / "Pain-axis", REPO / "reference" / "Pain-axis")
ADAPTERS_DIR = _pick("PLEASURE_ADAPTERS_DIR", _COLAB / "adapters", REPO / "work" / "adapters")
THEIR_VECTORS_DIR = PAIN_AXIS_DIR / "results" / "3.2_pain_vectors" / "pain_vectors"     # the paper's released vectors
