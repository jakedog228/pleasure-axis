"""Sequential GPU job queue on the Colab VM: runs <work>/jobs/*.sh one at a time in name order.
State per job: <job>.running, then <job>.done (exit code inside); output in <job>.log. Add a job = drop a .sh file.

start once: nohup python /content/pleasure/code/jobq.py > /content/work/jobq.out 2>&1 &
"""
import subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import WORK_DIR  # noqa: E402

J = WORK_DIR / "jobs"


def main():
    J.mkdir(parents=True, exist_ok=True)
    (J / "QUEUE_ALIVE").write_text(time.strftime("%H:%M:%S"))
    while True:
        todo = [p for p in sorted(J.glob("*.sh")) if not p.with_suffix(".done").exists()]
        if not todo:
            (J / "QUEUE_ALIVE").write_text(time.strftime("%H:%M:%S") + " idle")
            time.sleep(10)
            continue
        p = todo[0]
        p.with_suffix(".running").write_text(time.strftime("%H:%M:%S"))
        (J / "QUEUE_ALIVE").write_text(time.strftime("%H:%M:%S") + " running " + p.name)
        t0 = time.time()
        with open(p.with_suffix(".log"), "w", encoding="utf-8") as log:
            rc = subprocess.run(["bash", str(p)], stdout=log, stderr=subprocess.STDOUT).returncode
        p.with_suffix(".done").write_text(f"rc={rc} secs={time.time() - t0:.0f} end={time.strftime('%H:%M:%S')}")
        p.with_suffix(".running").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
