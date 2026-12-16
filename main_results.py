"""Coordinate saved-result visualization and statistics."""

import logging
from utils.logging_config import configure_logging

import argparse, csv, json
from pathlib import Path
import numpy as np
from visualization.results_loader import load_hfa, load_feature, NETWORKS, SUBNETWORKS
from statistical_analysis.cluster_permutation_test import cluster_test
from visualization.hfa_plot import plot_hfa
from visualization.fft_plot import plot_fft
from visualization.irasa_plot import plot_irasa
from visualization.morlet_plot import plot_morlet


def run(args, progress=None):
    """Coordinate saved-result visualization and statistics."""
    counts = dict(saved=0, missing=0, tests=0, skipped_tests=0)

    def report(message, done=None, total=None):
        if done is None:
            print(message, flush=True)
            logging.getLogger(__name__).log(
                (
                    logging.WARNING
                    if "skipped" in message.lower() or message.startswith("Missing:")
                    else logging.INFO
                ),
                "%s",
                message,
            )
        if progress:
            progress(message, done, total)

    import re

    root = Path(args.data_dir.strip().strip('"')).expanduser().resolve()
    network_sets = []
    if not getattr(args, "subnetworks_only", False):
        network_sets.append(("Main_Networks", NETWORKS))
    if args.subnetworks or getattr(args, "subnetworks_only", False):
        network_sets.append(("Subnetworks", SUBNETWORKS))
    print("Data directory:", root, flush=True)
    print("Requested subjects:", args.subject or "all", flush=True)
    print("HFA configuration:", args.prefix, flush=True)
    if not root.is_dir():
        raise ValueError(f"Data directory does not exist: {root}")
    candidates = []
    for p in root.iterdir():
        match = re.fullmatch(r"(Calgary|CPMC|WashU)\s*(\d+)", p.name, re.IGNORECASE)
        if p.is_dir() and match:
            candidates.append((p, match.group(2)))
    folders = sorted(
        p
        for p, number in candidates
        if not args.subject
        or number in args.subject
        or p.name.lower() in [str(x).lower() for x in args.subject]
    )
    print(
        "Discovered subject folders:",
        ", ".join(p.name for p, _ in candidates) or "none",
        flush=True,
    )
    print(
        "Selected subject folders:",
        ", ".join(p.name for p in folders) or "none",
        flush=True,
    )
    if not folders:
        raise ValueError(
            "No selected subject folders found. Select the Data directory directly containing Calgary101, etc., and enter numeric subject IDs."
        )

    def test(a, b, mask, paired, context):
        reason = (
            "statistics disabled"
            if args.no_stats
            else (
                "trial exchangeability not confirmed"
                if not paired and not args.trials_exchangeable
                else (
                    "fewer than five observations"
                    if min(len(a), len(b)) < 5
                    else "no valid points" if not mask.any() else None
                )
            )
        )
        if reason:
            counts["skipped_tests"] += 1
            report(f"{context}: CBPT skipped ({reason})")
            return None
        report(f"{context}: CBPT started")
        result = cluster_test(
            a,
            b,
            paired=paired,
            statistic=args.group_statistic if paired else "independent",
            permutations=args.permutations,
            valid=mask,
            progress=lambda i, n: report(context, i, n),
        )
        counts["tests"] += 1
        report(f"{context}: CBPT complete")
        return result

    def process(kind, components, suffix, nets, network_folder):
        group = {}
        reference = None

        def save(rows, axes, level, name, ids):
            if not any(rr for _, rr in rows):
                report(
                    f"{name} | {kind} | {network_folder}: no eligible electrodes; saving empty-panel figure"
                )
            report(
                f"{name} | {kind} | {suffix}: all eligible CBPT tests finished; saving statistics"
            )
            dest = root / "Figures" / kind / level / network_folder
            dest.mkdir(parents=True, exist_ok=True)
            base = dest / (
                name
                + "_"
                + args.prefix
                + "_"
                + suffix
                + ("_subnetworks" if network_folder == "Subnetworks" else "")
            )
            for label, rr in rows:
                for net, (a, b, detail, mask, result) in rr.items():
                    path = (
                        str(base)
                        + "_"
                        + net
                        + "_"
                        + label.replace(" ", "_").replace("/", "_")
                    )
                    payload = dict(
                        external=a,
                        internal=b,
                        valid=mask,
                        description=detail,
                        observations=ids.get(net, []),
                        axis=axes[0],
                        configuration=json.dumps(vars(args)),
                    )
                    if axes[1] is not None:
                        payload["time"] = axes[1]
                    if result is not None:
                        payload.update(
                            {k: v for k, v in result.items() if k != "records"}
                        )
                        records = []
                        for r in result["records"]:
                            ix = np.where(result["cluster_ids"] == r["cluster"])
                            rec = dict(
                                r,
                                axis_min=axes[0][ix[0]].min(),
                                axis_max=axes[0][ix[0]].max(),
                            )
                            if axes[1] is not None:
                                rec.update(
                                    time_min=axes[1][ix[1]].min(),
                                    time_max=axes[1][ix[1]].max(),
                                )
                            records.append(rec)
                        fields = [
                            "cluster",
                            "mass",
                            "sign",
                            "p",
                            "axis_min",
                            "axis_max",
                        ] + (["time_min", "time_max"] if axes[1] is not None else [])
                        with open(path + "_clusters.csv", "w", newline="") as file:
                            w = csv.DictWriter(file, fieldnames=fields)
                            w.writeheader()
                            w.writerows(records)
                    else:
                        Path(path + "_clusters.csv").unlink(missing_ok=True)
                    np.savez_compressed(path + "_data.npz", **payload)
            report(f"{name} | {kind} | {suffix}: generating final figures")
            if kind == "Morlet":
                plot_morlet(
                    *axes,
                    rows[0][1],
                    nets,
                    name + " Morlet",
                    base,
                    args.formats,
                    args.dpi,
                    db=args.morlet_baseline != "none",
                    ratio_average=not args.mean_db and level != "Group_Level",
                )
            else:
                plotter = {"HFA": plot_hfa, "FFT": plot_fft, "IRASA": plot_irasa}[kind]
                plotter(
                    axes[0], rows, nets, name + " " + kind, base, args.formats, args.dpi
                )
            counts["saved"] += 1
            report(f"Saved: {base}")

        for subject_index, subject in enumerate(folders, 1):
            report(
                f"{subject.name} ({subject_index}/{len(folders)}) | {kind} | {suffix}: loading"
            )
            folder = subject / "Switching" / "Analysis"
            loaded = []
            print("Searching:", folder, flush=True)
            try:
                for label, component in components:
                    if kind == "HFA":
                        t, d = load_hfa(folder, args.prefix)
                        axes = (t, None)
                        d = {
                            n: (a, b, k, np.ones(len(t), bool))
                            for n, (a, b, k) in d.items()
                        }
                    else:
                        axes, d = load_feature(
                            folder, args.prefix, kind, component, not args.raw_power
                        )
                    loaded.append((label, axes, d))
            except FileNotFoundError as e:
                counts["missing"] += 1
                report(f"Missing: {e.filename}")
                print(
                    "Available NPZ files:",
                    ", ".join(p.name for p in sorted(folder.glob("*.npz"))) or "none",
                    flush=True,
                )
                continue
            rows = []
            for label, axes, d in loaded:
                if reference is None:
                    reference = axes
                if any(
                    (x is None) != (y is None)
                    or (
                        x is not None
                        and (
                            x.shape != y.shape
                            or not np.allclose(x, y, atol=1e-7, rtol=0)
                        )
                    )
                    for x, y in zip(axes, reference)
                ):
                    raise ValueError("Grid mismatch: " + subject.name)
                rr = {}
                for net, (a, b, n, mask) in d.items():
                    if net not in nets:
                        continue

                    def summary(x):
                        return (
                            10 * np.log10(np.mean(10 ** (x / 10), axis=0))
                            if kind == "Morlet"
                            and args.morlet_baseline != "none"
                            and not args.mean_db
                            else x.mean(0)
                        )

                    group.setdefault((label, net), []).append(
                        (subject.name, summary(a), summary(b), mask)
                    )
                    tm = mask.copy()
                    if kind == "HFA":
                        tm &= (axes[0] >= -1e-9) & (axes[0] <= 3 + 1e-9)
                    if kind == "Morlet":
                        tm &= (axes[1] >= -1e-9) & (axes[1] <= 3 + 1e-9)
                    if args.level != "group":
                        rr[net] = (
                            a,
                            b,
                            f"{n} electrodes; trials {len(a)}/{len(b)}",
                            mask,
                            test(
                                a,
                                b,
                                tm,
                                False,
                                f"{subject.name} | {kind} | {label} | {net}",
                            ),
                        )
                rows.append((label, rr))
            if args.level != "group":
                save(rows, reference, "Individual_Subjects", subject.name, {})
        if reference is None:
            report(f"No matching {kind} files")
            return
        if args.level != "individual":
            rows = []
            ids = {}
            for label, _ in components:
                rr = {}
                for net in nets:
                    items = group.get((label, net), [])
                    if not items:
                        continue
                    names, a, b, m = zip(*items)
                    a, b = np.stack(a), np.stack(b)
                    mask = np.logical_and.reduce(m)
                    ids[net] = list(names)
                    tm = mask.copy()
                    if kind == "HFA":
                        tm &= (reference[0] >= -1e-9) & (reference[0] <= 3 + 1e-9)
                    if kind == "Morlet":
                        tm &= (reference[1] >= -1e-9) & (reference[1] <= 3 + 1e-9)
                    rr[net] = (
                        a,
                        b,
                        f"n = {len(a)} subjects",
                        mask,
                        test(a, b, tm, True, f"Group | {kind} | {label} | {net}"),
                    )
                rows.append((label, rr))
            save(rows, reference, "Group_Level", "Group", ids)

    power = "Power" if args.raw_power else "Log10 power"
    for network_folder, nets in network_sets:
        report(f"Network set: {network_folder}")

        def process_set(kind, components, suffix):
            return process(kind, components, suffix, nets, network_folder)

        for kind in args.analysis:
            if kind == "HFA":
                process_set(kind, [("HFA (z-score)", None)], "time")
            elif kind == "FFT":
                for method in args.fft_methods:
                    process_set(
                        kind,
                        [
                            (
                                power,
                                ("" if method == "single" else "_" + method, "power"),
                            )
                        ],
                        method + ("_raw" if args.raw_power else "_log"),
                    )
            elif kind == "IRASA":
                process_set(
                    kind,
                    [
                        (f"Original {power}", ("", "original")),
                        (f"Fractal {power}", ("", "aperiodic")),
                        ("Oscillatory residual", ("", "oscillatory")),
                    ],
                    "components" + ("_raw" if args.raw_power else "_log"),
                )
            elif kind == "Morlet":
                process_set(
                    kind,
                    [
                        (
                            "Power" if args.morlet_baseline == "none" else "Power (dB)",
                            (
                                "_" + args.morlet_baseline,
                                (
                                    "power"
                                    if args.morlet_baseline == "none"
                                    else "corrected_power"
                                ),
                            ),
                        )
                    ],
                    args.morlet_baseline + ("_mean_db" if args.mean_db else "_ratio"),
                )

    report(
        f"Completed: {counts['saved']} figure batches saved, {counts['missing']} missing inputs, {counts['tests']} CBPT tests completed, {counts['skipped_tests']} tests skipped"
    )
    return counts


def parser():
    """Construct the command-line argument parser."""
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir")
    p.add_argument("--prefix", default="HFA_recording_separate")
    p.add_argument("--subject", nargs="+")
    p.add_argument("--level", choices=["individual", "group", "both"], default="both")
    p.add_argument(
        "--group-statistic", choices=["paired", "independent"], default="paired"
    )
    p.add_argument("--permutations", type=int, default=5000)
    p.add_argument("--no-stats", action="store_true")
    p.add_argument("--trials-exchangeable", action="store_true")
    p.add_argument(
        "--formats", nargs="+", choices=["png", "tiff", "pdf", "svg"], default=["png"]
    )
    p.add_argument(
        "--analysis",
        nargs="+",
        choices=["HFA", "FFT", "IRASA", "Morlet"],
        default=["HFA"],
    )
    p.add_argument(
        "--fft-methods",
        nargs="+",
        choices=["single", "welch", "multitaper"],
        default=["single"],
    )
    p.add_argument(
        "--morlet-baseline", choices=["recording", "trial", "none"], default="recording"
    )
    p.add_argument("--raw-power", action="store_true")
    p.add_argument("--mean-db", action="store_true")
    p.add_argument("--subnetworks", action="store_true")
    p.add_argument("--subnetworks-only", action="store_true")
    p.add_argument("--dpi", type=int, default=600)
    return p


if __name__ == "__main__":
    configure_logging("main_results")
    args = parser().parse_args()
    if not args.data_dir:
        from gui.results_gui import launch

        launch()
    else:
        run(args)
