"""Hand-made faults: apply one edit at a time to a copy of the code, run the tests, list the misses.

Usage: python scripts/mutants.py [--only SUBSTRING]
Each fault replaces one exact string of one source file. The work happens in a temporary copy of
the repository, so the working tree is never touched.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# fmt: off
FAULTS = [
    ("labels.py", 'max(item["labels"])', 'min(item["labels"])', "any malignant finding no longer wins"),
    ("labels.py", '== "MALIGNANT"', '== "BENIGN"', "label polarity flipped"),
    ("labels.py", '"train" if "train" in name else "test"', '"test" if "train" in name else "train"', "split swapped"),
    ("labels.py", "if len(variants) != 1 or pid not in uid_of:", "if pid not in uid_of:", "ambiguous CMMD patients kept"),
    ("labels.py", 'pid.split("-")[0] not in cohorts', 'pid.split("-")[0] in cohorts', "wrong CMMD cohort kept"),
    ("labels.py", "for name in sorted(by_dataset)]", "for name in sorted(by_dataset, reverse=True)]", "dataset order reversed"),
    ("labels.py", "< limits.get(record.dataset, 0):", "<= limits.get(record.dataset, 0):", "one record too many per dataset"),
    ("preprocess.py", "int(limit * lines.shape[0])", "0", "edge trimming disabled"),
    ("preprocess.py", "line.mean() > 0.95", "line.mean() > 0.2", "dim lines trimmed as film borders"),
    ("preprocess.py", "enumerate(flags[:3])", "enumerate(flags[:0])", "dark outer line blocks the trim"),
    ("preprocess.py", "xs.mean() > (mask.shape[1] - 1) / 2", "xs.mean() < (mask.shape[1] - 1) / 2", "orientation inverted"),
    ("preprocess.py", "* inside\n", "\n", "pixels outside the breast kept"),
    ("preprocess.py", "ndimage.sum(foreground, labels, range(1, count + 1))", "ndimage.minimum(foreground, labels, range(1, count + 1))", "largest region not chosen"),
    ("dicom.py", "pixels = float(pixels.max()) - pixels", "pixels = pixels", "MONOCHROME1 not inverted"),
    ("dicom.py", "pixels = pixels * slope + intercept", "pixels = pixels * slope", "rescale intercept ignored"),
    ("stats.py", "abs(y[inside].mean() - prob[inside].mean())", "(y[inside].mean() - prob[inside].mean())", "signed calibration error"),
    ("stats.py", "np.mean((prob - y) ** 2)", "np.mean((prob - y) ** 1)", "Brier score not squared"),
    ("stats.py", "(1.0 - level) / 2.0 * 100.0", "(1.0 - level) * 100.0", "interval too wide"),
    ("stats.py", "if len(np.unique(y)) < 2:", "if len(np.unique(y)) < 1:", "one-class AUC not refused"),
    ("stats.py", "rng.integers(0, len(self.groups), len(self.groups))", "rng.integers(0, len(self.groups) - 1, len(self.groups))", "last patient never resampled"),
    ("adapt.py", "std[std < 1e-6] = 1.0", "pass", "constant column divides by zero"),
    ("adapt.py", "_power(cov_source, -0.5) @ _power(cov_target, 0.5)", "_power(cov_source, 0.5) @ _power(cov_target, -0.5)", "CORAL exponents swapped"),
    ("adapt.py", "return (x - mean) @ components.T", "return x @ components.T", "PCA not centred"),
    ("protocols.py", "return GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(y, y, groups)", "return __import__('sklearn.model_selection', fromlist=['KFold']).KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(y)", "folds split patients"),
    ("protocols.py", "xt = standardize(xt, *fit_standardizer(xt))", "xt = standardize(xt, *fit_standardizer(xs))", "target standardised with source statistics"),
    ("protocols.py", "permuted = np.random.default_rng(seed).permutation([label_of[p] for p in patients])", "permuted = np.array([label_of[p] for p in patients])", "labels not shuffled"),
    ("protocols.py", "return f @ t[1] - f @ t[0]", "return f @ t[0] - f @ t[1]", "zero-shot polarity flipped"),
    ("protocols.py", "label = (data.site[rows] == sites[1]).astype(int)", "label = (data.site[rows] == sites[0]).astype(int)", "site probe labels swapped"),
    ("protocols.py", "CS[int(np.argmax(mean_auc))]", "CS[int(np.argmin(mean_auc))]", "worst regularisation picked"),
    ("protocols.py", "groups = data.patient[rows] if by_patient else np.arange(len(rows))", "groups = data.patient[rows]", "leak control no longer splits patients"),
    ("evaluate.py", '"gap_raw": ("within", "cross_raw")', '"gap_raw": ("cross_raw", "within")', "gap sign flipped"),
    ("evaluate.py", 'labels["shuffled"] = shuffled.y[idx]', 'labels["shuffled"] = y', "shuffled control scored on true labels"),
    ("evaluate.py", "pooled_prob[idx]", "pooled_prob[: len(idx)]", "pooled probabilities of the wrong rows"),
    ("evaluate.py", 'record.label > target["label"]', 'record.label < target["label"]', "copy with the lower label wins"),
    ("evaluate.py", ' or record.patient != target["patient"]', "", "labels merged across patients"),
    ("evaluate.py", "if len(by_suffix) != len(manifest):", "if False:", "series with a shared UID suffix accepted"),
    ("fetch.py", 'if row["hash"] in first:', "if False:", "identical images kept"),
    ("fetch.py", 'meta["laterality"] != record.side', "False", "CMMD side filter removed"),
    ("fetch.py", "todo = [r for r in records if r.series_uid not in done]", "todo = list(records)", "resume downloads everything again"),
    ("fetch.py", "time.time() > deadline", "time.time() < deadline", "time budget inverted"),
    ("tcia.py", "exc.code < 500 and exc.code != 429", "exc.code < 400", "client errors retried"),
    ("tcia.py", 'names = sorted(n for n in archive.namelist() if n.lower().endswith(".dcm"))', 'names = [n for n in archive.namelist()[::-1] if n.lower().endswith(".dcm")]', "files out of order"),
    ("tcia.py", 'n.lower().endswith(".dcm")', 'n.endswith(".dcm")', "upper-case extension skipped"),
    ("embed.py", "np.repeat(canvases.astype(np.float32)[:, None] / 255.0, 3, axis=1)", "np.repeat(canvases.astype(np.float32)[:, None], 3, axis=1)", "pixels not scaled to 0..1"),
    ("embed.py", "padded[: canvas.shape[0], : canvas.shape[1]] = canvas", "padded[-canvas.shape[0] :, -canvas.shape[1] :] = canvas", "image padded to the wrong corner"),
    ("embed.py", "todo = [i for i in ids if i not in features]", "todo = list(ids)", "features recomputed every time"),
    ("report.py", 'if entry["lo"] > GAP_THRESHOLD:', 'if entry["lo"] >= GAP_THRESHOLD:', "gap threshold boundary included"),
    ("report.py", "CONTROL_BAND + 1e-9", "CONTROL_BAND", "control band without rounding tolerance"),
    ("embed.py", "return np.stack([features[i] for i in ids]).astype(np.float32)", "return np.stack([features[i] for i in sorted(ids)]).astype(np.float32)", "features returned out of order"),
    ("cli.py", "chosen = first_per_dataset(records, {\"cbis\": args.cbis, \"cmmd\": args.cmmd})", "chosen = first_per_dataset(records, {\"cbis\": args.cmmd, \"cmmd\": args.cbis})", "dataset limits swapped"),
]
# fmt: on


def run_tests(work: Path) -> bool:
    env = {**os.environ, "PYTHONPATH": str(work / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "tests"],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def imported_from(work: Path) -> str:
    env = {**os.environ, "PYTHONPATH": str(work / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    code = "import mammoshift; print(mammoshift.__file__)"
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=work, env=env, capture_output=True, text=True
    )
    return out.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="mutants-") as tmp:
        work = Path(tmp)
        for name in ("src", "tests", "pyproject.toml"):
            source = ROOT / name
            if source.is_dir():
                shutil.copytree(source, work / name, ignore=shutil.ignore_patterns("__pycache__"))
            else:
                shutil.copy(source, work / name)
        if not imported_from(work).startswith(str(work)):
            print("the copy is not the code under test:", imported_from(work))
            return 2
        if not run_tests(work):
            print("the tests fail without any fault")
            return 2
        survived = []
        chosen = [f for f in FAULTS if args.only in f[3] or args.only in f[0]]
        for number, (name, old, new, label) in enumerate(chosen, start=1):
            path = work / "src" / "mammoshift" / name
            original = path.read_text()
            if original.count(old) != 1:
                print(
                    f"{number:2d} SKIPPED {name}: pattern found {original.count(old)} times: {label}"
                )
                survived.append(label)
                continue
            try:
                path.write_text(original.replace(old, new))
                caught = not run_tests(work)
            finally:
                path.write_text(original)
            print(f"{number:2d} {'caught  ' if caught else 'SURVIVED'} {name}: {label}", flush=True)
            if not caught:
                survived.append(label)
    print(f"{len(chosen) - len(survived)} of {len(chosen)} faults caught")
    return 1 if survived else 0


if __name__ == "__main__":
    sys.exit(main())
