"""Detached driver on the Colab VM: for each model, prefetch weights, extract (GPU, subprocess), analyze (CPU,
background subprocess, overlaps the next model's extraction), delete weights.

usage (from a cell): subprocess.Popen("nohup python /content/pleasure/code/run_batch.py <queue.json> > /content/work/batch.out 2>&1 &", shell=True)
queue.json: [{"repo": "...", "name": "...", "their": "<their result folder name or null>", "batch": 32}, ...]
Status: WORK_DIR/batch_status.json; per-model logs in WORK_DIR/<name>/ (WORK_DIR: see paths.py).
"""
import json, os, shutil, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from paths import THEIR_VECTORS_DIR as THEIRS, WORK_DIR as WORK  # noqa: E402

HF_HUB = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"


def status(**kw):
    p = WORK / "batch_status.json"
    s = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    s.update(kw, t=time.strftime("%H:%M:%S"))
    p.write_text(json.dumps(s, indent=1), encoding="utf-8")


def analyze_chain(name, their, env):
    """analyze.py, then geometry2.py if it succeeded; both logged to <work>/<name>/analyze.out. Returns the exit code."""
    steps = [[sys.executable, str(CODE / "analyze.py"), name] + (["--their-vectors", their] if their else []),
             [sys.executable, str(CODE / "geometry2.py"), name]]
    with open(WORK / name / "analyze.out", "w", encoding="utf-8") as log:
        for cmd in steps:
            rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                return rc
    return 0


def prefetch(repo):
    from huggingface_hub import snapshot_download
    try:
        snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "tokenizer*"])
    except Exception as e:  # noqa
        print("prefetch failed", repo, e, flush=True)


def main():
    queue = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    WORK.mkdir(exist_ok=True)
    analyses = []
    pool = ThreadPoolExecutor()          # CPU analyses run in the background, overlapping the next model's extraction
    pf = None
    for i, m in enumerate(queue):
        name = m["name"]
        if (WORK / name / "analysis" / "ANALYSIS_DONE").exists():
            print("skip (done)", name, flush=True)
            continue
        if pf is not None:
            pf.join()
        else:
            prefetch(m["repo"])
        nxt = next((q for q in queue[i + 1:] if not (WORK / q["name"] / "analysis" / "ANALYSIS_DONE").exists()), None)
        pf = threading.Thread(target=prefetch, args=(nxt["repo"],)) if nxt else None
        if pf:
            pf.start()
        status(current=name, stage="extract", index=i, n=len(queue))
        if not (WORK / name / "EXTRACT_DONE").exists():
            r = subprocess.run([sys.executable, str(CODE / "extract.py"), m["repo"], name, "--batch", str(m.get("batch", 32))])
            if r.returncode != 0:
                status(**{f"failed_{name}": "extract"})
                continue
        their = str(THEIRS / m["their"]) if m.get("their") and (THEIRS / m["their"]).exists() else ""
        env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
        analyses.append((name, pool.submit(analyze_chain, name, their, env)))
        if m.get("delete_weights", True):
            d = HF_HUB / ("models--" + m["repo"].replace("/", "--"))
            shutil.rmtree(d, ignore_errors=True)
    status(stage="waiting for analyses")
    for name, fut in analyses:
        status(**{f"analysis_{name}": fut.result()})
    pool.shutdown()
    status(stage="ALL DONE")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
