"""Save the result of every finished step. After a crash, the next run carries on instead of starting over.

    python 5.checkpoint_resume.py 4     # crash while doing step 4
    python 5.checkpoint_resume.py       # run again: it resumes
"""
import json
import sys
from pathlib import Path

CHECKPOINT = Path("checkpoint.json")
STEPS = ["fetch invoice list", "download PDF for #101", "download PDF for #102", "download PDF for #103", "zip everything"]
CRASH_AT = int(sys.argv[1]) if len(sys.argv) > 1 else None     # pretend the machine dies on this step (1 to 5)


def do(step):
    return f"done: {step}"


done = json.loads(CHECKPOINT.read_text()) if CHECKPOINT.exists() else {}
print(f"starting with {len(done)} step(s) already finished")

for number, step in enumerate(STEPS, start=1):
    if step in done:
        print(f"  {number}. {step:<24} skipped (already done)")
        continue
    if number == CRASH_AT:
        raise SystemExit(f"  {number}. {step:<24} *** CRASH ***")
    done[step] = do(step)
    CHECKPOINT.write_text(json.dumps(done))              # save AFTER each step, so at most one step is lost
    print(f"  {number}. {step:<24} {done[step]}")

CHECKPOINT.unlink()
print("all steps finished, checkpoint removed")
