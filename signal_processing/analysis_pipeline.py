"""Coordinate subject-level EEG signal analysis independently of the GUI."""

import logging

import json

import numpy as np

from signal_processing.analysis_preparation import (
    channel_metadata,
    trial_positions,
    prepare_eeg,
)
from signal_processing.hfa_result_loader import load_hfa_results
from signal_processing.morlet_analysis import morlet_analysis, baseline_correct
from data_processing.data_loader import load_data
from data_processing.file_path_loader import EEGFilePathLoader
from data_processing.data_extractor import EEGDataExtractor
from data_processing.network_selector import EEGNetworkSelector
from data_processing.data_validator import EEGDataValidator
from data_processing.data_summary import display_summary
from signal_processing.hfa_analysis import EEGHFAAnalysis
from signal_processing.fft_analysis import fft_analysis
from signal_processing.irasa_analysis import irasa_analysis

# FFT parameters can be changed independently of HFA.
FFT_OPTIONS = dict(
    analysis_window=(0, 3),
    frequency_range=(1, 50),
    taper="hann",
    padding="nextpow2",
    detrend=True,
    method="single",
)


def save_fft_results(
    external_data,
    internal_data,
    hfa_results,
    save_dir,
    hfa_prefix: str,
    fft_options=None,
) -> None:
    """Select retained raw EEG trials/channels before calling the FFT function."""
    indices = np.asarray(hfa_results["final_indices"], dtype=int)
    if not indices.size:
        print(f"{hfa_prefix}: FFT skipped (no retained electrodes)")
        return
    output = channel_metadata(external_data, indices, hfa_prefix)
    for data in (external_data, internal_data):
        condition = data["condition"]
        numbers = np.asarray(hfa_results[f"{condition}_final_trials"])
        selected = trial_positions(data, numbers)
        output[f"{condition}_trial_numbers"] = numbers
        if not selected:
            print(f"{hfa_prefix}: no retained {condition} trials")
            continue
        # Use original preprocessed EEG, not normalized HFA arrays.
        eeg, time = prepare_eeg(data, selected, indices, "FFT")
        result = fft_analysis(
            eeg,
            data["fsample"],
            time,
            **(FFT_OPTIONS if fft_options is None else fft_options),
        )
        output[f"{condition}_power"] = result.pop("power")
        for key, value in result.items():
            output[f"{condition}_{key}"] = value
        print(f'{condition} FFT shape: {output[f"{condition}_power"].shape}')
    method = (FFT_OPTIONS if fft_options is None else fft_options).get(
        "method", "single"
    )
    suffix = "" if method == "single" else "_" + method
    path = save_dir / ("FFT_" + hfa_prefix.removeprefix("HFA_") + suffix + ".npz")
    np.savez_compressed(path, **output)
    print(f"FFT saved: {path}")


IRASA_OPTIONS = {}


def save_irasa_results(
    external_data,
    internal_data,
    hfa_results,
    save_dir,
    hfa_prefix: str,
    irasa_options=None,
) -> None:
    """Select retained raw EEG trials/channels before calling the IRASA function."""
    indices = np.asarray(hfa_results["final_indices"], dtype=int)
    if not indices.size:
        print(f"{hfa_prefix}: IRASA skipped (no retained electrodes)")
        return
    output = channel_metadata(external_data, indices, hfa_prefix)
    for data in (external_data, internal_data):
        condition = data["condition"]
        numbers = np.asarray(hfa_results[f"{condition}_final_trials"])
        selected = trial_positions(data, numbers)
        output[f"{condition}_trial_numbers"] = numbers
        if not selected:
            print(f"{hfa_prefix}: no retained {condition} trials")
            continue
        # Use original preprocessed EEG, not normalized HFA arrays.
        eeg, time = prepare_eeg(data, selected, indices, "IRASA")
        result = irasa_analysis(
            eeg,
            data["fsample"],
            time,
            **(IRASA_OPTIONS if irasa_options is None else irasa_options),
        )
        for key, value in result.items():
            output[f"{condition}_{key}"] = value
        print(f'{condition} IRASA shape: {output[f"{condition}_original"].shape}')
    output["configuration"] = json.dumps(
        IRASA_OPTIONS if irasa_options is None else irasa_options
    )
    path = save_dir / ("IRASA_" + hfa_prefix.removeprefix("HFA_") + ".npz")
    np.savez_compressed(path, **output)
    print(f"IRASA saved: {path}")


def save_morlet_results(
    external,
    internal,
    hfa,
    directory,
    prefix: str,
    baseline_data,
    site: str,
    sid,
    options=None,
) -> None:
    """Compute and save Morlet results for retained trials and electrodes."""
    opts = dict(options or {})
    source = opts.pop("baseline_source", "recording")
    shared_window = opts.pop("shared_window", (1.1, 1.4))
    special_window = opts.pop("special_window", (0.1, 0.4))
    trial_window = opts.pop("trial_window", (-0.4, -0.1))
    indices = np.asarray(hfa["final_indices"], dtype=int)
    if not indices.size:
        print("Morlet skipped: no retained electrodes")
        return
    output = channel_metadata(external, indices, prefix)
    output["configuration"] = json.dumps(options or {})

    def transform(d, positions, window=None):
        eeg, time = prepare_eeg(d, positions, indices, "Morlet")
        settings = dict(opts)
        if window is not None:
            settings["analysis_window"] = window
        return morlet_analysis(eeg, d["fsample"], time, **settings)

    for j, d in enumerate((external, internal)):
        c = d["condition"]
        numbers = hfa[c + "_final_trials"]
        positions = trial_positions(d, numbers)
        output[c + "_trial_numbers"] = numbers
        if not positions:
            continue
        raw = transform(d, positions)
        for k, v in raw.items():
            output[c + "_" + k] = v
        if source == "none":
            continue
        if source == "trial":
            baseline = transform(d, positions, trial_window)
            ref = baseline["power"]
        elif source == "recording":
            b = baseline_data[j]
            special = site == "WashU" or str(sid) == "109"
            baseline = transform(
                b,
                list(range(len(b["trial"]))),
                special_window if special else shared_window,
            )
            if site == "WashU":
                if len(b["trial"]) != 2:
                    raise ValueError("WashU requires two baseline trials")
                ref = baseline["power"][np.asarray(d["session_ids"])[positions]]
            else:
                ref = baseline["power"].mean(axis=0, keepdims=True)
        else:
            raise ValueError("Unknown baseline source")
        corrected, mean = baseline_correct(raw["power"], ref)
        output.update(
            {
                c + "_corrected_power": corrected,
                c + "_baseline_power": baseline["power"],
                c + "_baseline_time": baseline["time"],
                c + "_baseline_edge_valid": baseline["edge_valid"],
                c + "_baseline_mean": mean,
            }
        )
        print(c, "Morlet shape:", corrected.shape)
    path = directory / ("Morlet_" + prefix.removeprefix("HFA_") + "_" + source + ".npz")
    np.savez_compressed(path, **output)
    print("Morlet saved:", path)


class EEGAnalysisPipeline:
    """Manage configuration, subject discovery and signal analysis execution."""

    def __init__(self, config: dict):
        """Store configuration and initialize the subject file loader."""
        self.config = dict(config)
        self.loader = EEGFilePathLoader(self.config["data_dir"])

    def process_subject(self, subject: str) -> None:
        """Load one subject and execute the selected signal analyses."""
        loader, config = self.loader, self.config
        site, sid = loader.get_subject_info(subject)
        paths = loader.get_file_paths(subject)
        external_data, internal_data = [
            EEGDataExtractor(load_data(p), c).extract_data()
            for p, c in zip(paths, ("external", "internal"))
        ]
        EEGDataValidator.validate_data(external_data, internal_data)
        selector = EEGNetworkSelector(external_data)
        details = selector.get_network_details()
        indices = selector.get_selected_indices(details)
        save_dir = paths[0].parent.parent / "Analysis"
        save_dir.mkdir(parents=True, exist_ok=True)
        for d in (external_data, internal_data):
            selector.save_network_details(
                details, save_dir / f"{d['condition']}_network_details.json"
            )
            display_summary(d, details)
        baseline_data = None

        def get_baseline():
            nonlocal baseline_data
            if baseline_data is None:
                bp = loader.get_baseline_paths(subject)
                a = EEGDataExtractor(
                    load_data(bp[0]), "baseline"
                ).extract_baseline_data()
                b = (
                    a
                    if bp[0] == bp[1]
                    else EEGDataExtractor(
                        load_data(bp[1]), "baseline"
                    ).extract_baseline_data()
                )
                for d in (a, b):
                    EEGDataValidator.validate_data(external_data, d)
                baseline_data = (a, b)
            return baseline_data

        modes = (
            ("separate", "combined")
            if config["condition_mode"] == "both"
            else (config["condition_mode"],)
        )
        for mode in modes:
            prefix = (
                "HFA_"
                + config["baseline_mode"]
                + (
                    "_" + config.get("replacement", "with") + "_replacement"
                    if config["baseline_mode"] == "trial"
                    else ""
                )
                + "_"
                + mode
            )
            results = (
                None
                if config.get("perform_hfa", True)
                else load_hfa_results(
                    save_dir,
                    prefix,
                    dict(config, condition_mode=mode),
                    external_data,
                    internal_data,
                    indices,
                )
            )
            if results is None:
                if not config.get("perform_hfa", True):
                    print(
                        "Compatible HFA unavailable; HFA will run before selected analyses."
                    )
                analyzer = EEGHFAAnalysis(dict(config, condition_mode=mode))
                results = analyzer.run_analysis(
                    external_data,
                    internal_data,
                    get_baseline() if config["baseline_mode"] == "recording" else None,
                    indices,
                    site,
                    sid,
                )
                results["channel_labels"] = np.asarray(external_data["label"])[indices]
                results["final_matlab_indices"] = results["final_indices"] + 1

                def describe(values):
                    values = sorted(map(int, values))
                    return dict(
                        n_channels=len(values),
                        python_indices=values,
                        matlab_indices=[i + 1 for i in values],
                        channel_labels=[external_data["label"][i] for i in values],
                        original_network_labels=[
                            external_data["yeonetwork"][i] for i in values
                        ],
                    )

                report = {}
                for group, info in details.items():
                    if group == "excluded":
                        continue
                    eligible = set(info["python_indices"])
                    keys = {
                        "eligible": indices,
                        "responsive": results["responsive_indices"],
                        "outliers": results["removed_channel_indices"],
                        "final": results["final_indices"],
                    }
                    if mode == "separate":
                        keys.update(
                            external=results["external_responsive_indices"],
                            internal=results["internal_responsive_indices"],
                            union=results["responsive_indices"],
                        )
                    report[group] = {
                        key: describe(eligible.intersection(values))
                        for key, values in keys.items()
                    }
                np.savez_compressed(save_dir / (prefix + ".npz"), **results)
                selector.save_network_details(
                    report, save_dir / (prefix + "_responsive_electrodes.json")
                )
                (save_dir / (prefix + "_configuration.json")).write_text(
                    json.dumps(analyzer.cfg, indent=2), encoding="utf-8"
                )
                print(
                    f'{prefix}: {len(results["final_indices"])} final responsive electrodes'
                )
            else:
                print("Reusing compatible HFA:", prefix)
            if config.get("perform_fft", True):
                save_fft_results(
                    external_data,
                    internal_data,
                    results,
                    save_dir,
                    prefix,
                    config.get("fft_options", FFT_OPTIONS),
                )

            if config.get("perform_irasa", False):
                save_irasa_results(
                    external_data,
                    internal_data,
                    results,
                    save_dir,
                    prefix,
                    config.get("irasa_options"),
                )
            if config.get("perform_morlet", False):
                options = config.get("morlet_options") or {}
                save_morlet_results(
                    external_data,
                    internal_data,
                    results,
                    save_dir,
                    prefix,
                    (
                        get_baseline()
                        if options.get("baseline_source", "recording") == "recording"
                        else None
                    ),
                    site,
                    sid,
                    options,
                )

    def run(self) -> None:
        """Process selected subjects and report any failures."""
        loader, config = self.loader, self.config
        subjects = loader.discover_subjects()
        print(f"Available subjects: {len(subjects)}")
        failed = []
        if config["all_subjects"]:
            selected_subjects = subjects
        elif config.get("subject"):
            requested = str(config["subject"]).strip()
            selected_subjects = [
                s
                for s in subjects
                if s.lower() == requested.lower()
                or loader.get_subject_info(s)[1] == requested
            ]
            if len(selected_subjects) != 1:
                raise SystemExit(f"Invalid or ambiguous subject: {requested}")
        else:
            selected_subjects = subjects[:1]
        print("Selected subjects:", selected_subjects)
        for subject in selected_subjects:
            print(f"Processing {subject}")
            logging.getLogger(__name__).info("Processing %s", subject)
            try:
                self.process_subject(subject)
                logging.getLogger(__name__).info("Completed %s", subject)
            except Exception as e:
                print(f"Failed subject {subject}: {e}")
                logging.getLogger(__name__).exception("Subject %s failed", subject)
                failed.append(subject)
        if failed:
            raise SystemExit(f"Failed subjects: {failed}")
