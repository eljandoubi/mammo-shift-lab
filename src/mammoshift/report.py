"""Markdown tables from results.json, written between markers of the README."""

from __future__ import annotations

import json
from pathlib import Path

SITE_NAMES = {"cbis": "CBIS-DDSM", "cmmd": "CMMD"}
ROWS = (
    ("within", "Same collection, patient-grouped 5-fold"),
    ("within_image_folds", "Control: same collection, folds that split patients (a leak)"),
    ("cross_raw", "Other collection, raw features"),
    ("cross_zscore", "Other collection, each collection standardised on its own"),
    ("cross_coral", "Other collection, standardised + CORAL"),
    ("pooled", "Both collections pooled, patient-grouped 5-fold"),
    ("shuffled", "Control: patient labels shuffled, same collection"),
    ("zero_shot", "Zero-shot prompts (BiomedCLIP only)"),
)
DIFFS = (
    ("gap_raw", "Same collection minus other collection (raw)"),
    ("gap_zscore", "Same collection minus other collection (standardised)"),
    ("gap_coral", "Same collection minus other collection (CORAL)"),
    ("gain_zscore", "Standardised minus raw, other collection"),
    ("gain_coral", "CORAL minus raw, other collection"),
    ("pooled_minus_within", "Pooled minus same collection"),
    ("leak_image_folds", "Image folds minus patient folds (size of the leak)"),
)
ENCODER_NAMES = {"dinov2": "DINOv2 base", "biomedclip": "BiomedCLIP"}
GAP_THRESHOLD = 0.03
PROBE_SUPPORT, PROBE_REFUTE = 0.95, 0.90
CONTROL_BAND = 0.05


def verdict_gap(entry: dict) -> str:
    """H1: the same-collection minus other-collection difference against the 0.03 threshold."""
    if entry["lo"] > GAP_THRESHOLD:
        return "supported"
    if entry["hi"] < GAP_THRESHOLD:
        return "refuted"
    return "inconclusive"


def verdict_alignment(entry: dict) -> str:
    """H3: the aligned minus raw difference against 0."""
    if entry["lo"] > 0:
        return "supported"
    if entry["hi"] < 0:
        return "worse than raw"
    return "not shown"


def verdict_probe(entry: dict) -> str:
    """H2: the point estimate of the collection probe against 0.95 and 0.90."""
    if entry["est"] > PROBE_SUPPORT:
        return "supported"
    if entry["est"] < PROBE_REFUTE:
        return "refuted"
    return "inconclusive"


def verdict_control(entry: dict) -> str:
    return "ok" if abs(entry["est"] - 0.5) <= CONTROL_BAND + 1e-9 else "FAILED"


def fmt(entry: dict, digits: int = 3) -> str:
    return f"{entry['est']:.{digits}f} [{entry['lo']:.{digits}f}, {entry['hi']:.{digits}f}]"


def data_table(results: dict) -> str:
    first = next(iter(results.values()))["data"]
    lines = ["| Collection | Images | Patients | Malignant images |", "|---|---|---|---|"]
    for site, info in first.items():
        lines.append(
            f"| {SITE_NAMES[site]} | {info['images']} | {info['patients']} | "
            f"{info['malignant_images']} ({100 * info['base_rate']:.0f}%) |"
        )
    return "\n".join(lines)


def auc_table(result: dict) -> str:
    sites = list(result["targets"])
    head = "| Training and test | " + " | ".join(f"Test on {SITE_NAMES[s]}" for s in sites) + " |"
    lines = [head, "|---|" + "---|" * len(sites)]
    for key, label in ROWS:
        cells = [
            fmt(result["targets"][s]["auc"][key]) if key in result["targets"][s]["auc"] else "n/a"
            for s in sites
        ]
        if all(c == "n/a" for c in cells):
            continue
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def diff_table(result: dict) -> str:
    sites = list(result["targets"])
    head = "| AUC difference | " + " | ".join(f"Test on {SITE_NAMES[s]}" for s in sites) + " |"
    lines = [head, "|---|" + "---|" * len(sites)]
    for key, label in DIFFS:
        cells = [fmt(result["targets"][s]["diff"][key]) for s in sites]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def calibration_table(result: dict) -> str:
    sites = list(result["targets"])
    lines = [
        "| Test collection | Training | Brier | ECE | Mean predicted | Base rate |",
        "|---|---|---|---|---|---|",
    ]
    for s in sites:
        base = result["data"][s]["base_rate"]
        for key, label in (("within", "same collection"), ("cross_raw", "other collection, raw")):
            c = result["targets"][s]["calibration"][key]
            lines.append(
                f"| {SITE_NAMES[s]} | {label} | {c['brier']:.3f} | {c['ece']:.3f} | "
                f"{c['mean_probability']:.2f} | {base:.2f} |"
            )
    return "\n".join(lines)


def probe_table(results: dict) -> str:
    lines = ["| Encoder | Linear probe AUC |", "|---|---|"]
    for name, result in results.items():
        lines.append(f"| {ENCODER_NAMES.get(name, name)} | {fmt(result['site_probe'])} |")
    return "\n".join(lines)


def verdict_table(results: dict) -> str:
    """One row per encoder and direction, with the rule of each question applied mechanically."""
    lines = [
        "| Encoder | Trained on, tested on | H1 gap (raw) | H3 standardised | H3 CORAL | "
        "Shuffled control | Collection probe (H2) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, result in results.items():
        sites = list(result["targets"])
        for target in sites:
            source = next(s for s in sites if s != target)
            entry = result["targets"][target]
            gap, z, coral = (entry["diff"][k] for k in ("gap_raw", "gain_zscore", "gain_coral"))
            direction = f"{SITE_NAMES[source]} to {SITE_NAMES[target]}"
            lines.append(
                f"| {ENCODER_NAMES.get(name, name)} | {direction} | "
                f"{verdict_gap(gap)} ({fmt(gap)}) | {verdict_alignment(z)} ({fmt(z)}) | "
                f"{verdict_alignment(coral)} ({fmt(coral)}) | "
                f"{verdict_control(entry['auc']['shuffled'])} ({fmt(entry['auc']['shuffled'])}) | "
                f"{verdict_probe(result['site_probe'])} ({fmt(result['site_probe'])}) |"
            )
    return "\n".join(lines)


def render(results: dict) -> str:
    parts = [
        "### Verdicts against the thresholds fixed in advance\n",
        verdict_table(results),
        "",
        "### Data used\n",
        data_table(results),
        "",
    ]
    for name, result in results.items():
        title = ENCODER_NAMES.get(name, name)
        parts += [
            f"### {title}: AUC with 95% patient-bootstrap intervals\n",
            auc_table(result),
            "",
            f"Paired differences ({title}):\n",
            diff_table(result),
            "",
            f"Calibration ({title}):\n",
            calibration_table(result),
            "",
        ]
    parts += ["### Can the encoder tell the collections apart?\n", probe_table(results), ""]
    return "\n".join(parts)


def update_readme(readme: Path, text: str) -> None:
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    content = Path(readme).read_text()
    if start not in content or end not in content:
        raise ValueError("the README has no results markers")
    head, rest = content.split(start, 1)
    _, tail = rest.split(end, 1)
    Path(readme).write_text(f"{head}{start}\n\n{text}\n{end}{tail}")


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text())
