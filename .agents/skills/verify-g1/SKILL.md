---
name: verify-g1
description: Run the G1 repository's runtime integrity checks, including private-data guards, notebook cleanliness, synthetic assignments, and label-journal recovery.
---

# Verify G1

Use this skill when asked to verify G1's runtime integrity or execute the full synthetic dry-run. From the repository root, run:

```bash
.venv/bin/python .agents/skills/verify-g1/scripts/verify_g1.py
```

The script proves five checks:

1. `.venv/bin/pytest -v` succeeds without warnings, and `.venv/bin/ruff check .` succeeds.
2. The four required private paths are ignored, and no private paths or `.pt`/`.npy`/`.npz` artifacts are tracked or staged.
3. Every notebook outside Git and local tool environments parses, has empty outputs, and has null execution counts.
4. Synthetic prompt lint checks reject an ASCII real-bank name and Devanagari `जियो`, accept `confirm` without matching cartoon word `con`, then run `src/assign_batches.py` and verify pilot counts `112/112/96` and main counts `570/570/564`.
5. The label CLI entry point runs with injected keystrokes: it writes a label, undoes it, quits, resumes from the same journal, and finishes all 112 pilot tasks for A1.

The dry-run owns `/tmp/g1-verify` only after confirming that path does not already exist. It removes the directory in a `finally` block. If the path exists before the run, stop and preserve it. The dry-run writes only synthetic data inside that temporary directory.

The script prints each command's output and exits nonzero on any failed invariant. Keep it aligned with the prompt schema and assignment counts in `src/schema.py` and `src/assign_batches.py`.
