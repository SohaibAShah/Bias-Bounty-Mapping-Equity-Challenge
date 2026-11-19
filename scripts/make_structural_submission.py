"""Write structural-model submissions: the mean anchored at the public-board level, spread shrunk by b.

    p = MEAN + b * (s - mean(s)),  clipped to [0, 1]

s = src/structural.py expected gap (package data only). b < 1 shrinks toward the mean because the
priors' scale is uncertain; shrinkage never loses to the constant while b < 2 cov(s, y) / var(s).

  python scripts/make_structural_submission.py 0.5 0.25
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.structural import PARAMS, load, predict  # noqa: E402

MEAN = 0.0633  # public-board mean implied by earlier submissions

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

if __name__ == "__main__":
    bs = [float(b) for b in sys.argv[1:]] or [0.5]
    sample = pd.read_csv(ROOT / "data/raw/SampleSubmission.csv", dtype={"GEOID": str})
    s = predict(load())
    assert list(s["GEOID"]) == list(sample["GEOID"])
    raw = s["coverage_gap_score"].to_numpy()
    for b in bs:
        p = np.clip(MEAN + b * (raw - raw.mean()), 0, 1)
        assert np.isfinite(p).all() and len(p) == len(sample) and sample["GEOID"].is_unique
        out = ROOT / f"submissions/sub_structural_b{b:g}_2col.csv"
        pd.DataFrame({"GEOID": sample["GEOID"], "coverage_gap_score": p}).to_csv(out, index=False)
        meta = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), b=b, mean_anchor=MEAN, params=PARAMS,
                    script_sha256=sha(__file__), model_sha256=sha(ROOT / "src/structural.py"),
                    pred_mean=float(p.mean()), pred_std=float(p.std()), pred_min=float(p.min()),
                    pred_max=float(p.max()), file_sha256=sha(out))
        Path(str(out) + ".json").write_text(json.dumps(meta, indent=2))
        print(f"{out.name}: mean {p.mean():.4f} std {p.std():.4f} min {p.min():.4f} max {p.max():.4f}")
