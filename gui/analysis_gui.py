"""Collect signal analysis settings."""

import math


def parse_fft_options(
    start,
    end,
    low,
    high,
    taper,
    padding,
    duration,
    detrend,
    method="single",
    segment_duration=2,
    overlap_percent=50,
    nw=2,
    n_tapers=3,
):
    """Convert FFT interface settings into analysis options."""
    start, end, low, high = map(float, (start, end, low, high))
    if not all(map(math.isfinite, (start, end, low, high))):
        raise ValueError("Time and frequency limits must be finite.")
    if start >= end or not 0 <= low < high:
        raise ValueError(
            "Start must precede end; frequency limits must be nonnegative and increasing."
        )
    if method not in ("single", "welch", "multitaper"):
        raise ValueError("Unknown FFT method.")
    extra = dict(method=method)
    minimum_duration = end - start
    if method == "welch":
        segment_duration, overlap_percent = float(segment_duration), float(
            overlap_percent
        )
        if not 0 < segment_duration <= end - start or not 0 <= overlap_percent < 100:
            raise ValueError("Invalid Welch segment duration or overlap.")
        minimum_duration = segment_duration
        extra.update(segment_duration=segment_duration, overlap=overlap_percent / 100)
    elif method == "multitaper":
        nw, n_tapers = float(nw), int(n_tapers)
        if not math.isfinite(nw) or nw <= 0 or not 1 <= n_tapers <= 2 * nw:
            raise ValueError("Invalid DPSS parameters.")
        extra.update(nw=nw, n_tapers=n_tapers)
    if padding == "custom":
        padding = float(duration)
        if not math.isfinite(padding) or padding < minimum_duration:
            raise ValueError(
                "Total padded duration must be at least the spectral segment duration."
            )
    elif padding == "none":
        padding = None
    return dict(
        analysis_window=(start, end),
        frequency_range=(low, high),
        taper=taper,
        padding=padding,
        detrend=bool(detrend),
        **extra,
    )


def get_hfa_configuration():
    """Collect the selected signal analysis configuration."""
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from pathlib import Path
    import json
    from config import DEFAULTS
    from data_processing.file_path_loader import EEGFilePathLoader

    root = tk.Tk()
    root.title("iEEG Analysis Studio")
    root.geometry("700x680")
    root.minsize(620, 580)
    root.configure(bg="#eef2f6")
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(
        ".", font=("Segoe UI", 9), background="#eef2f6", foreground="#24364b"
    )
    style.configure("TNotebook", background="#eef2f6", borderwidth=0)
    style.configure("TNotebook.Tab", padding=(18, 6))
    style.map("TNotebook.Tab", background=[("selected", "#ffffff")])
    style.configure(
        "Accent.TButton", background="#245b91", foreground="white", padding=(12, 6)
    )
    style.map("Accent.TButton", background=[("active", "#194773")])
    style.configure("Heading.TLabel", font=("Segoe UI", 16, "bold"))
    ttk.Label(root, text="iEEG Analysis Studio", style="Heading.TLabel").pack(
        anchor="w", padx=14, pady=(10, 2)
    )
    top = ttk.Frame(root, padding=(14, 4))
    top.pack(fill="x")
    top.columnconfigure(1, weight=1)
    folder = tk.StringVar()
    baseline = tk.StringVar(value="recording")
    condition = tk.StringVar(value="both")
    replacement = tk.StringVar(value="with")
    all_subjects = tk.BooleanVar(value=False)
    result = {}
    subject = tk.StringVar()
    status = tk.StringVar(value="Select a dataset and verify HFA availability.")

    def refresh_subjects(*args):
        try:
            subjects = (
                EEGFilePathLoader(folder.get()).discover_subjects()
                if folder.get().strip()
                else []
            )
        except (OSError, ValueError):
            subjects = []
        subject_box.configure(values=subjects)
        if subject.get() not in subjects:
            subject.set(subjects[0] if subjects else "")
        reset_status()

    def browse():
        selected = filedialog.askdirectory()
        if selected:
            folder.set(selected)

    def reset_status(*args):
        status.set("Selection changed — verify HFA availability.")

    def toggle_subject():
        subject_box.configure(state="disabled" if all_subjects.get() else "readonly")
        reset_status()

    ttk.Label(top, text="Dataset directory").grid(
        row=0, column=0, sticky="w", padx=(0, 8), pady=2
    )
    ttk.Entry(top, textvariable=folder).grid(row=0, column=1, sticky="ew", pady=2)
    ttk.Button(top, text="Browse", command=browse).grid(row=0, column=2, padx=(8, 0))
    ttk.Label(top, text="Subject").grid(row=1, column=0, sticky="w")
    subject_box = ttk.Combobox(top, textvariable=subject, state="readonly", width=22)
    subject_box.grid(row=1, column=1, sticky="w", pady=2)
    ttk.Checkbutton(
        top, text="All subjects", variable=all_subjects, command=toggle_subject
    ).grid(row=1, column=2, sticky="w")
    folder.trace_add("write", refresh_subjects)
    for var in (subject, baseline, condition, replacement):
        var.trace_add("write", reset_status)
    selection = ttk.Frame(root, padding=(14, 4))
    selection.pack(fill="x")
    ttk.Label(selection, text="Analyses").pack(side="left", padx=(0, 14))
    verify_frame = ttk.Frame(root, padding=(14, 4))
    verify_frame.pack(fill="x")
    ttk.Label(
        verify_frame,
        text="HFA is required for downstream iEEG analyses in this pipeline.",
    ).pack(anchor="w")

    def verify_hfa():
        try:
            loader = EEGFilePathLoader(folder.get())
            subjects = (
                loader.discover_subjects() if all_subjects.get() else [subject.get()]
            )
            if not subjects or not all(subjects):
                raise ValueError("Select a subject first.")
            modes = (
                ("separate", "combined")
                if condition.get() == "both"
                else (condition.get(),)
            )
            lines = []
            ready = 0
            for name in subjects:
                directory = loader.get_file_paths(name)[0].parent.parent / "Analysis"
                missing = []
                mismatch = []
                for mode in modes:
                    prefix = (
                        "HFA_"
                        + baseline.get()
                        + (
                            "_" + replacement.get() + "_replacement"
                            if baseline.get() == "trial"
                            else ""
                        )
                        + "_"
                        + mode
                    )
                    archive = directory / (prefix + ".npz")
                    cfg = directory / (prefix + "_configuration.json")
                    if not archive.is_file() or not cfg.is_file():
                        missing.append(mode)
                        continue
                    expected = DEFAULTS | dict(
                        baseline_mode=baseline.get(),
                        condition_mode=mode,
                        replacement=replacement.get(),
                    )
                    try:
                        saved = json.loads(cfg.read_text())
                        if any(
                            json.dumps(saved.get(k)) != json.dumps(v)
                            for k, v in expected.items()
                            if not (
                                k == "replacement" and baseline.get() == "recording"
                            )
                        ):
                            mismatch.append(mode)
                    except (OSError, ValueError, TypeError):
                        mismatch.append(mode)
                if missing or mismatch:
                    lines.append(
                        name
                        + ": Run HFA analysis"
                        + (" | missing: " + ", ".join(missing) if missing else "")
                        + (
                            " | configuration mismatch: " + ", ".join(mismatch)
                            if mismatch
                            else ""
                        )
                    )
                else:
                    ready += 1
                    lines.append(name + ": HFA files and configuration available")
            status.set(
                f"{ready}/{len(subjects)} subjects ready (file/config check)."
                + (
                    " Run HFA analysis for remaining subjects."
                    if ready < len(subjects)
                    else ""
                )
            )
            messagebox.showinfo(
                "HFA availability",
                "\n".join(lines)
                + "\n\nFull electrode/trial compatibility is checked at runtime.",
            )
        except (OSError, ValueError) as exc:
            messagebox.showerror("HFA verification", str(exc))

    line = ttk.Frame(verify_frame)
    line.pack(fill="x", pady=2)
    ttk.Button(line, text="Verify HFA", command=verify_hfa).pack(side="left")
    ttk.Label(line, textvariable=status, wraplength=480).pack(side="left", padx=8)
    footer = ttk.Frame(root, padding=(14, 6))
    footer.pack(side="bottom", fill="x")
    notebook = ttk.Notebook(root)
    notebook.pack(fill="both", expand=True, padx=14, pady=2)
    hfa_tab = ttk.Frame(notebook, padding=10)
    fft_tab = ttk.Frame(notebook)
    notebook.add(hfa_tab, text="HFA")
    notebook.add(fft_tab, text="FFT")
    for title, var, options in [
        (
            "Baseline approach",
            baseline,
            [
                ("Common baseline (automatic site/session handling)", "recording"),
                ("Trial baseline: -300 to -50 ms", "trial"),
            ],
        ),
        (
            "Condition processing",
            condition,
            [
                ("Separate conditions", "separate"),
                ("Combined conditions", "combined"),
                ("Both approaches", "both"),
            ],
        ),
    ]:
        group = ttk.LabelFrame(hfa_tab, text=title, padding=6)
        group.pack(fill="x", pady=2)
        for label, value in options:
            ttk.Radiobutton(group, text=label, variable=var, value=value).pack(
                anchor="w"
            )
    group = ttk.LabelFrame(hfa_tab, text="Trial baseline sampling", padding=6)
    group.pack(fill="x", pady=2)
    replacement_controls = []
    for value in ("with", "without"):
        w = ttk.Radiobutton(
            group,
            text=value.title() + " replacement",
            variable=replacement,
            value=value,
        )
        w.pack(side="left", padx=5)
        replacement_controls.append(w)

    def toggle_replacement(*args):
        for w in replacement_controls:
            w.configure(state="normal" if baseline.get() == "trial" else "disabled")

    baseline.trace_add("write", toggle_replacement)
    toggle_replacement()
    perform_fft = tk.BooleanVar(value=True)
    detrend = tk.BooleanVar(value=True)
    start_time = tk.StringVar(value="0")
    end_time = tk.StringVar(value="3")
    low_freq = tk.StringVar(value="1")
    high_freq = tk.StringVar(value="50")
    taper = tk.StringVar(value="hann")
    padding = tk.StringVar(value="nextpow2")
    duration = tk.StringVar(value="5")
    method = tk.StringVar(value="single")
    segment = tk.StringVar(value="2")
    overlap = tk.StringVar(value="50")
    nw = tk.StringVar(value="2")
    tapers = tk.StringVar(value="3")
    controls = []

    def toggle_fft(*args):
        enabled = perform_fft.get()
        for widget, state in controls:
            widget.configure(state=state if enabled else "disabled")
        taper_box.configure(
            state="readonly" if enabled and method.get() != "multitaper" else "disabled"
        )
        for widget in welch_entries:
            widget.configure(
                state="normal" if enabled and method.get() == "welch" else "disabled"
            )
        for widget in dpss_entries:
            widget.configure(
                state=(
                    "normal" if enabled and method.get() == "multitaper" else "disabled"
                )
            )
        duration_entry.configure(
            state="normal" if enabled and padding.get() == "custom" else "disabled"
        )

    perform_hfa = tk.BooleanVar(value=True)
    ttk.Checkbutton(selection, text="HFA (recompute)", variable=perform_hfa).pack(
        side="left", padx=8
    )
    ttk.Checkbutton(
        selection, text="FFT", variable=perform_fft, command=toggle_fft
    ).pack(side="left", padx=8)
    settings = ttk.Frame(fft_tab)
    settings.pack(fill="x", padx=15)
    for row, (label, var) in enumerate(
        (
            ("Start time (s)", start_time),
            ("End time (s)", end_time),
            ("Minimum frequency (Hz)", low_freq),
            ("Maximum frequency (Hz)", high_freq),
        )
    ):
        ttk.Label(settings, text=label).grid(row=row, column=0, sticky="w", pady=2)
        entry = ttk.Entry(settings, textvariable=var, width=20)
        entry.grid(row=row, column=1, sticky="w", padx=12)
        controls.append((entry, "normal"))
    ttk.Label(settings, text="Taper").grid(row=4, column=0, sticky="w", pady=2)
    taper_box = ttk.Combobox(
        settings,
        textvariable=taper,
        values=("hann", "hamming", "blackman", "boxcar"),
        state="readonly",
        width=18,
    )
    taper_box.grid(row=4, column=1, sticky="w", padx=12)
    controls.append((taper_box, "readonly"))
    ttk.Label(settings, text="Spectral method").grid(row=5, column=0, sticky="w")
    method_box = ttk.Combobox(
        settings,
        textvariable=method,
        values=("single", "welch", "multitaper"),
        state="readonly",
    )
    method_box.grid(row=5, column=1, sticky="w", padx=12)
    controls.append((method_box, "readonly"))
    method_box.bind("<<ComboboxSelected>>", toggle_fft)
    smoothing = tk.StringVar(value=str(2 / 3))

    def update_dpss(*args):
        try:
            value = float(smoothing.get()) * (
                float(end_time.get()) - float(start_time.get())
            )
            nw.set(f"{value:.10g}")
            tapers.set(str(max(1, math.floor(2 * value - 1 + 1e-9))))
        except ValueError:
            pass

    for var in (smoothing, start_time, end_time):
        var.trace_add("write", update_dpss)
    welch_entries = []
    dpss_entries = []
    for row, (label, var, group) in enumerate(
        (
            ("Welch segment (s)", segment, welch_entries),
            ("Welch overlap (%)", overlap, welch_entries),
            ("DPSS half-bandwidth (Hz)", smoothing, dpss_entries),
            ("DPSS NW", nw, dpss_entries),
            ("DPSS taper count", tapers, dpss_entries),
        ),
        6,
    ):
        ttk.Label(settings, text=label).grid(row=row, column=0, sticky="w", pady=2)
        entry = ttk.Entry(settings, textvariable=var, width=20)
        entry.grid(row=row, column=1, sticky="w", padx=12)
        group.append(entry)
    padrow = ttk.Frame(fft_tab)
    padrow.pack(fill="x", padx=15, pady=2)
    ttk.Label(padrow, text="FFT padding").pack(side="left", padx=(0, 8))
    for label, value in (
        ("No padding", "none"),
        ("Next power of two", "nextpow2"),
        ("Custom (s)", "custom"),
    ):
        radio = ttk.Radiobutton(
            padrow, text=label, variable=padding, value=value, command=toggle_fft
        )
        radio.pack(side="left", padx=4)
        controls.append((radio, "normal"))
    duration_entry = ttk.Entry(padrow, textvariable=duration, width=7)
    duration_entry.pack(side="left", padx=4)
    check = ttk.Checkbutton(fft_tab, text="Remove DC offset", variable=detrend)
    check.pack(anchor="w", padx=15, pady=8)
    controls.append((check, "normal"))
    ttk.Label(
        fft_tab,
        text="No baseline correction. Output: individual trial power spectral density.",
    ).pack(anchor="w", padx=15, pady=2)
    toggle_fft()
    irasa_tab = ttk.Frame(notebook)
    notebook.add(irasa_tab, text="IRASA")
    perform_irasa = tk.BooleanVar(value=False)
    irasa_vars = {}
    fields = [
        ("Start time (s)", "start", "0"),
        ("End time (s)", "end", "3"),
        ("Minimum frequency (Hz)", "low", "3"),
        ("Maximum frequency (Hz)", "high", "30"),
        ("Minimum h-factor", "h_min", "1.1"),
        ("Maximum h-factor", "h_max", "1.9"),
        ("h-factor increment", "h_step", "0.05"),
        ("Internal overlap (%)", "internal_overlap", "50"),
        ("External segment duration (%)", "segment_fraction", "90"),
        ("External segment count", "n_segments", "10"),
        ("Custom padding duration (s)", "duration", "5"),
    ]
    widgets = {}
    for row, (label, key, default) in enumerate(fields):
        irasa_vars[key] = tk.StringVar(value=default)
        ttk.Label(irasa_tab, text=label).grid(
            row=row + (1 if row >= 8 else 0), column=0, sticky="w", padx=12, pady=2
        )
        widgets[key] = ttk.Entry(irasa_tab, textvariable=irasa_vars[key], width=18)
        widgets[key].grid(row=row + (1 if row >= 8 else 0), column=1, sticky="w")
    for row, (key, choices) in enumerate(
        [
            ("segmentation", ("native", "external")),
            ("taper", ("hann", "hamming", "blackman", "boxcar")),
            ("padding", ("nextpow2", "none", "custom")),
        ],
        len(fields),
    ):
        row = 8 if key == "segmentation" else row + 1
        irasa_vars[key] = tk.StringVar(value=choices[0])
        ttk.Label(irasa_tab, text=key.title()).grid(
            row=row, column=0, sticky="w", padx=12, pady=2
        )
        widgets[key] = ttk.Combobox(
            irasa_tab, textvariable=irasa_vars[key], values=choices, state="readonly"
        )
        widgets[key].grid(row=row, column=1, sticky="w")
    irasa_dc = tk.BooleanVar(value=True)
    dc_check = ttk.Checkbutton(irasa_tab, text="Remove DC offset", variable=irasa_dc)
    dc_check.grid(row=15, column=0, sticky="w", padx=12)

    def toggle_irasa(*args):
        for key, w in widgets.items():
            enabled = perform_irasa.get()
            if key in ("segment_fraction", "n_segments"):
                enabled &= irasa_vars["segmentation"].get() == "external"
            if key == "duration":
                enabled &= irasa_vars["padding"].get() == "custom"
            w.configure(
                state=(
                    (
                        "readonly"
                        if key in ("segmentation", "taper", "padding")
                        else "normal"
                    )
                    if enabled
                    else "disabled"
                )
            )
        dc_check.configure(state="normal" if perform_irasa.get() else "disabled")

    for key in ("segmentation", "padding"):
        widgets[key].bind("<<ComboboxSelected>>", toggle_irasa)
    ttk.Checkbutton(
        selection, text="IRASA", variable=perform_irasa, command=toggle_irasa
    ).pack(side="left", padx=8)
    toggle_irasa()
    morlet_tab = ttk.Frame(notebook, padding=8)
    notebook.add(morlet_tab, text="Morlet")
    perform_morlet = tk.BooleanVar(value=False)
    ttk.Checkbutton(selection, text="Morlet", variable=perform_morlet).pack(
        side="left", padx=8
    )
    mv = {}
    general = []
    common = []
    trial = []

    def field(parent, row, col, label, key, value, group):
        mv[key] = tk.StringVar(value=value)
        ttk.Label(parent, text=label).grid(
            row=row, column=col, sticky="w", padx=(4, 6), pady=2
        )
        w = ttk.Entry(parent, textvariable=mv[key], width=9)
        w.grid(row=row, column=col + 1, sticky="w", padx=(0, 12), pady=2)
        group.append(w)

    params = ttk.LabelFrame(morlet_tab, text="Time-frequency parameters", padding=5)
    params.pack(fill="x")
    for i, (label, key, value) in enumerate(
        [
            ("Output start (s)", "start", "-.2"),
            ("Output end (s)", "end", "3"),
            ("Min frequency (Hz)", "low", "1"),
            ("Max frequency (Hz)", "high", "150"),
            ("Frequency count", "count", "48"),
            ("Time step (s)", "step", ".05"),
            ("Min cycles", "cmin", "2"),
            ("Max cycles", "cmax", "12"),
        ]
    ):
        field(params, i // 2, (i % 2) * 2, label, key, value, general)
    source_row = ttk.Frame(morlet_tab)
    source_row.pack(fill="x", pady=2)
    ttk.Label(source_row, text="Baseline source").pack(side="left", padx=(0, 8))
    mv["source"] = tk.StringVar(value="Common baseline")
    source_box = ttk.Combobox(
        source_row,
        textvariable=mv["source"],
        values=("Common baseline", "Trial baseline", "No baseline"),
        state="readonly",
        width=20,
    )
    source_box.pack(side="left")
    common_frame = ttk.LabelFrame(morlet_tab, text="Common baseline", padding=5)
    common_frame.pack(fill="x", pady=2)
    for i, (label, key, value) in enumerate(
        [
            ("Calgary/CPMC start (s)", "bs", "1.1"),
            ("Calgary/CPMC end (s)", "be", "1.4"),
            ("WashU start (s)", "ss", ".1"),
            ("WashU end (s)", "se", ".4"),
        ]
    ):
        field(common_frame, i // 2, (i % 2) * 2, label, key, value, common)
    trial_frame = ttk.LabelFrame(morlet_tab, text="Trial baseline", padding=5)
    trial_frame.pack(fill="x", pady=2)
    field(trial_frame, 0, 0, "Trial start (s)", "ts", "-.4", trial)
    field(trial_frame, 0, 2, "Trial end (s)", "te", "-.1", trial)

    def toggle_morlet(*args):
        enabled = perform_morlet.get()
        source_box.configure(state="readonly" if enabled else "disabled")
        for group, active in (
            (general, enabled),
            (common, enabled and mv["source"].get() == "Common baseline"),
            (trial, enabled and mv["source"].get() == "Trial baseline"),
        ):
            for w in group:
                w.configure(state="normal" if active else "disabled")

    perform_morlet.trace_add("write", toggle_morlet)
    mv["source"].trace_add("write", toggle_morlet)
    toggle_morlet()

    def submit():
        from pathlib import Path

        if not folder.get() or not Path(folder.get()).is_dir():
            messagebox.showerror("Invalid folder", "Select dataset directory")
            return
        if not all_subjects.get() and not subject.get():
            messagebox.showerror("Invalid subject", "Select an available subject")
            return
        try:
            fft_options = (
                parse_fft_options(
                    start_time.get(),
                    end_time.get(),
                    low_freq.get(),
                    high_freq.get(),
                    taper.get(),
                    padding.get(),
                    duration.get(),
                    detrend.get(),
                    method.get(),
                    segment.get(),
                    overlap.get(),
                    nw.get(),
                    tapers.get(),
                )
                if perform_fft.get()
                else None
            )
        except ValueError as exc:
            notebook.select(fft_tab)
            messagebox.showerror("Invalid FFT settings", str(exc))
            return
        try:
            irasa_options = None
            if perform_irasa.get():
                v = {k: x.get() for k, x in irasa_vars.items()}
                irasa_options = parse_irasa_options(v, irasa_dc.get())
        except ValueError as exc:
            notebook.select(irasa_tab)
            messagebox.showerror("Invalid IRASA settings", str(exc))
            return
        if not any(
            v.get() for v in (perform_hfa, perform_fft, perform_irasa, perform_morlet)
        ):
            messagebox.showerror("Analysis", "Select at least one analysis")
            return
        try:
            mo = None
            if perform_morlet.get():

                def pair(a, b):
                    x, y = float(mv[a].get()), float(mv[b].get())
                    if not (math.isfinite(x) and math.isfinite(y) and x < y):
                        raise ValueError("Invalid Morlet interval")
                    return x, y

                mo = dict(
                    analysis_window=pair("start", "end"),
                    frequency_range=pair("low", "high"),
                    n_frequencies=int(mv["count"].get()),
                    cycle_range=pair("cmin", "cmax"),
                    time_step=float(mv["step"].get()),
                    baseline_source={
                        "Common baseline": "recording",
                        "Trial baseline": "trial",
                        "No baseline": "none",
                    }[mv["source"].get()],
                    shared_window=(
                        pair("bs", "be")
                        if mv["source"].get() == "Common baseline"
                        else (1.1, 1.4)
                    ),
                    special_window=(
                        pair("ss", "se")
                        if mv["source"].get() == "Common baseline"
                        else (0.1, 0.4)
                    ),
                    trial_window=(
                        pair("ts", "te")
                        if mv["source"].get() == "Trial baseline"
                        else (-0.4, -0.1)
                    ),
                )
                if mo["n_frequencies"] < 2 or not mo["time_step"] > 0:
                    raise ValueError("Invalid Morlet count or step")
        except ValueError as exc:
            notebook.select(morlet_tab)
            messagebox.showerror("Invalid Morlet settings", str(exc))
            return
        result.update(
            perform_hfa=perform_hfa.get(),
            perform_morlet=perform_morlet.get(),
            morlet_options=mo,
        )
        result.update(perform_irasa=perform_irasa.get(), irasa_options=irasa_options)
        result.update(perform_fft=perform_fft.get(), fft_options=fft_options)
        result.update(
            subject=subject.get() if not all_subjects.get() else None,
            data_dir=folder.get(),
            baseline_mode=baseline.get(),
            condition_mode=condition.get(),
            all_subjects=all_subjects.get(),
            replacement=replacement.get(),
        )
        root.destroy()

    ttk.Button(
        footer, text="Run selected analyses", command=submit, style="Accent.TButton"
    ).pack(side="right")
    root.mainloop()
    return result or None


def parse_irasa_options(v, detrend):
    """Convert IRASA interface settings into analysis options."""
    a, b, low, high, hmin, hmax, step, overlap = map(
        float,
        [
            v[k]
            for k in (
                "start",
                "end",
                "low",
                "high",
                "h_min",
                "h_max",
                "h_step",
                "internal_overlap",
            )
        ],
    )
    if not all(
        map(math.isfinite, (a, b, low, high, hmin, hmax, step, overlap))
    ) or not (
        a < b
        and 0 < low < high
        and 1 < hmin <= hmax
        and step > 0
        and 0 <= overlap < 100
    ):
        raise ValueError("Invalid IRASA limits or overlap.")
    opts = dict(
        analysis_window=(a, b),
        frequency_range=(low, high),
        h_min=hmin,
        h_max=hmax,
        h_step=step,
        internal_overlap=overlap / 100,
        taper=v["taper"],
        segmentation=v["segmentation"],
        detrend=detrend,
    )
    if v["segmentation"] == "external":
        fraction = float(v["segment_fraction"]) / 100
        count = int(v["n_segments"])
        if not 0 < fraction <= 1 or count < 1:
            raise ValueError("Invalid external segments.")
        opts.update(segment_fraction=fraction, n_segments=count)
    padding = v["padding"]
    opts["padding"] = (
        None
        if padding == "none"
        else float(v["duration"]) if padding == "custom" else padding
    )
    if padding == "custom" and (
        not math.isfinite(opts["padding"]) or opts["padding"] <= 0
    ):
        raise ValueError("Invalid padding duration.")
    return opts
