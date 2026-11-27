"""Command line: build the manifest, fetch images, embed them, evaluate, write the report."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from pathlib import Path

import numpy as np

from mammoshift import fetch as fetch_mod
from mammoshift import report as report_mod
from mammoshift.labels import (
    balanced_order,
    first_per_dataset,
    read_cbis,
    read_cmmd,
    read_manifest,
    write_manifest,
)
from mammoshift.tcia import download_labels, list_series


def cmd_manifest(args: argparse.Namespace) -> None:
    work = Path(args.work)
    labels = work / "labels"
    download_labels(labels)
    series = list_series("CMMD", cache=work / "cmmd_series.json")
    records = read_cbis(labels) + read_cmmd(labels / "CMMD_clinicaldata_revision.xlsx", series)
    ordered = balanced_order(records, args.seed)
    write_manifest(ordered, work / "manifest.csv")
    for name in ("cbis", "cmmd"):
        group = [r for r in ordered if r.dataset == name]
        print(name, len(group), "records,", sum(r.label for r in group), "malignant")


def cmd_fetch(args: argparse.Namespace) -> None:
    work = Path(args.work)
    records = read_manifest(work / "manifest.csv")
    chosen = first_per_dataset(records, {"cbis": args.cbis, "cmmd": args.cmmd})
    stats = fetch_mod.run_fetch(chosen, work, workers=args.workers, minutes=args.minutes)
    print(json.dumps(stats))


def cmd_consolidate(args: argparse.Namespace) -> None:
    print(json.dumps(fetch_mod.consolidate(Path(args.work))))


def environment() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch
        import transformers

        info.update(torch=torch.__version__, transformers=transformers.__version__)
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def cmd_embed(args: argparse.Namespace) -> None:
    from mammoshift.embed import ENCODERS, embed_missing, load_features, save_features

    work = Path(args.work)
    ids = [row["id"] for row in fetch_mod.read_index(work)]
    meta = {"environment": environment(), "models": {}}
    for name in args.models:
        encoder = ENCODERS[name]()
        path = work / f"features_{name}.npz"
        features = embed_missing(
            work, ids, encoder, load_features(path), batch_size=args.batch_size
        )
        save_features(path, features)
        meta["models"][name] = {
            "repo": encoder.repo,
            "dim": len(next(iter(features.values()))),
            "images": len(features),
        }
        if hasattr(encoder, "text"):
            np.save(work / f"text_{name}.npy", encoder.text().astype(np.float32))
        del encoder
    (work / "embed_meta.json").write_text(json.dumps(meta, indent=1))


def cmd_evaluate(args: argparse.Namespace) -> None:
    from mammoshift.embed import aligned, load_features
    from mammoshift.evaluate import evaluate_encoder, merge_duplicate_labels

    work, out = Path(args.work), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = fetch_mod.read_index(work)
    merged = 0
    if (work / "dropped.json").exists() and (work / "manifest.csv").exists():
        rows, merged = merge_duplicate_labels(
            rows,
            json.loads((work / "dropped.json").read_text()),
            read_manifest(work / "manifest.csv"),
        )
    ids = [row["id"] for row in rows]
    results = {}
    for name in args.models:
        x = aligned(load_features(work / f"features_{name}.npz"), ids)
        text_path = work / f"text_{name}.npy"
        text = np.load(text_path) if text_path.exists() else None
        results[name] = evaluate_encoder(rows, x, text, n_boot=args.boot, seed=args.seed)
        results[name]["settings"]["duplicate_label_merges"] = merged
    (out / "results.json").write_text(json.dumps(results, indent=1))
    for name in ("index.csv", "dropped.json", "embed_meta.json"):
        if (work / name).exists() and out.resolve() != work.resolve():
            shutil.copy(work / name, out / name)


def cmd_report(args: argparse.Namespace) -> None:
    results = report_mod.load(Path(args.results))
    text = report_mod.render(results)
    if args.readme:
        report_mod.update_readme(Path(args.readme), text)
    else:
        print(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mammoshift")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("manifest", help="download the label files and write manifest.csv")
    p.add_argument("--work", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_manifest)

    p = sub.add_parser("fetch", help="download series and store canvases (resumable)")
    p.add_argument("--work", required=True)
    p.add_argument("--cbis", type=int, default=10**9)
    p.add_argument("--cmmd", type=int, default=10**9)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--minutes", type=float, default=None)
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("consolidate", help="write index.csv, dropping identical images")
    p.add_argument("--work", required=True)
    p.set_defaults(func=cmd_consolidate)

    p = sub.add_parser("embed", help="encoder features for every canvas")
    p.add_argument("--work", required=True)
    p.add_argument("--models", nargs="+", default=["dinov2", "biomedclip"])
    p.add_argument("--batch-size", type=int, default=16)
    p.set_defaults(func=cmd_embed)

    p = sub.add_parser("evaluate", help="run every protocol and write results.json")
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--models", nargs="+", default=["dinov2", "biomedclip"])
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("report", help="render the tables, into the README if given")
    p.add_argument("--results", required=True)
    p.add_argument("--readme")
    p.set_defaults(func=cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
