"""Launch the saved-results interface."""

import logging
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading, queue, time, traceback, re
from pathlib import Path


def launch():
    """Open the graphical interface."""
    from main_results import parser, run

    root = tk.Tk()
    root.title("EEG results • figures and statistics")
    root.columnconfigure(0, weight=1)
    panel = ttk.Frame(root, padding=14)
    panel.grid(sticky="nsew")
    panel.columnconfigure(1, weight=1)
    fields = {}
    checks = {}
    widgets = {}
    checkwidgets = {}

    def field(label, key, default, options=None):
        r = panel.grid_size()[1]
        ttk.Label(panel, text=label).grid(row=r, column=0, sticky="w", pady=3)
        v = tk.StringVar(value=default)
        fields[key] = v
        w = (
            ttk.Combobox(panel, textvariable=v, values=options, state="readonly")
            if options
            else ttk.Entry(panel, textvariable=v, width=48)
        )
        w.grid(row=r, column=1, sticky="ew", padx=6)
        widgets[key] = w
        return r

    r = field("Data folder", "data_dir", "")
    ttk.Button(
        panel,
        text="Browse",
        command=lambda: fields["data_dir"].set(
            filedialog.askdirectory() or fields["data_dir"].get()
        ),
    ).grid(row=r, column=2)
    r = panel.grid_size()[1]
    ttk.Label(panel, text="Analysis level").grid(row=r, column=0, sticky="w")
    fields["level"] = tk.StringVar(value="individual")
    levelbox = ttk.Frame(panel)
    levelbox.grid(row=r, column=1, sticky="w")
    for label, value in [
        ("Within subject", "individual"),
        ("Across subjects", "group"),
    ]:
        ttk.Radiobutton(
            levelbox, text=label, value=value, variable=fields["level"]
        ).pack(side="left")
    field("Subject", "subject", "All subjects", ["All subjects"])
    field(
        "HFA baseline",
        "baseline",
        "Common baseline",
        ["Common baseline", "Trial baseline"],
    )
    field(
        "HFA bootstrap sampling",
        "replacement",
        "With replacement",
        ["With replacement", "Without replacement"],
    )
    field("Condition mode", "mode", "separate", ["separate", "combined", "both"])

    def checkrow(label, keys, defaults):
        r = panel.grid_size()[1]
        ttk.Label(panel, text=label).grid(row=r, column=0, sticky="w")
        box = ttk.Frame(panel)
        box.grid(row=r, column=1, sticky="w")
        for k in keys:
            v = tk.BooleanVar(value=k in defaults)
            checks[k] = v
            w = ttk.Checkbutton(box, text=k, variable=v)
            w.pack(side="left")
            checkwidgets[k] = w

    checkrow("Analyses", ["HFA", "FFT", "IRASA", "Morlet"], ["HFA"])
    checkrow("FFT methods", ["single", "welch", "multitaper"], ["single"])
    field(
        "Morlet baseline",
        "morlet_baseline",
        "Common baseline",
        ["Common baseline", "Trial baseline", "None"],
    )
    field("Group statistic", "group_statistic", "paired", ["paired", "independent"])
    field("Permutations", "permutations", "5000")
    field("Resolution (DPI)", "dpi", "600")
    checkrow("Formats", ["png", "tiff", "pdf", "svg"], ["png"])
    checkrow(
        "Networks", ["Main networks", "Subnetworks"], ["Main networks", "Subnetworks"]
    )
    checkrow("Options", ["Statistics", "Raw power", "Mean dB"], ["Statistics"])
    checkrow("Individual CBPT", ["Allow trial-label shuffling"], [])

    def refresh_subjects(*_):
        folder = fields["data_dir"].get().strip().strip('"')
        names = []
        if folder:
            try:
                names = [
                    p.name
                    for p in Path(folder).iterdir()
                    if p.is_dir()
                    and re.fullmatch(r"(Calgary|CPMC|WashU)\s*\d+", p.name, re.I)
                ]
            except OSError:
                pass
        names.sort(key=lambda name: int(re.search(r"\d+$", name).group()))
        options = ["All subjects"] + names
        widgets["subject"].configure(values=options)
        if fields["subject"].get() not in options:
            fields["subject"].set("All subjects")

    def refresh_states(*_):
        group = fields["level"].get() == "group"
        stats = checks["Statistics"].get()
        widgets["subject"].configure(state="disabled" if group else "readonly")
        widgets["group_statistic"].configure(
            state="readonly" if group and stats else "disabled"
        )
        widgets["replacement"].configure(
            state=(
                "readonly"
                if fields["baseline"].get() == "Trial baseline"
                else "disabled"
            )
        )
        checkwidgets["Allow trial-label shuffling"].configure(
            state="normal" if stats and not group else "disabled"
        )
        if group or not stats:
            checks["Allow trial-label shuffling"].set(False)

    fields["data_dir"].trace_add("write", refresh_subjects)
    for key in ["level", "baseline"]:
        fields[key].trace_add("write", refresh_states)
    checks["Statistics"].trace_add("write", refresh_states)
    refresh_subjects()
    refresh_states()
    status = tk.StringVar(value="Ready")
    elapsed = tk.StringVar(value="Elapsed: 00:00")
    q = queue.Queue()
    started = None
    running = False

    def start():
        nonlocal started, running
        try:
            v = {k: x.get() for k, x in fields.items()}
            selected = lambda keys: [k for k in keys if checks[k].get()]
            args = parser().parse_args([])
            args.data_dir = v["data_dir"]
            args.subject = (
                None
                if v["level"] == "group" or v["subject"] == "All subjects"
                else [v["subject"]]
            )
            args.level = v["level"]
            args.group_statistic = v["group_statistic"]
            args.permutations = int(v["permutations"])
            args.dpi = int(v["dpi"])
            args.morlet_baseline = {
                "Common baseline": "recording",
                "Trial baseline": "trial",
                "None": "none",
            }[v["morlet_baseline"]]
            args.analysis = selected(["HFA", "FFT", "IRASA", "Morlet"])
            args.fft_methods = selected(["single", "welch", "multitaper"])
            args.formats = selected(["png", "tiff", "pdf", "svg"])
            args.no_stats = not checks["Statistics"].get()
            args.trials_exchangeable = checks["Allow trial-label shuffling"].get()
            args.subnetworks = checks["Subnetworks"].get()
            args.subnetworks_only = not checks["Main networks"].get()
            args.raw_power = checks["Raw power"].get()
            args.mean_db = checks["Mean dB"].get()
            if not (checks["Main networks"].get() or checks["Subnetworks"].get()):
                raise ValueError("Select at least one network set")
            if (
                not Path(args.data_dir.strip().strip(chr(34))).is_dir()
                or not args.analysis
                or not args.formats
                or args.permutations < 1
                or args.dpi < 1
                or ("FFT" in args.analysis and not args.fft_methods)
            ):
                raise ValueError("Select valid folder, analyses, methods and formats")
            v["baseline"] = {"Common baseline": "recording", "Trial baseline": "trial"}[
                v["baseline"]
            ]
            v["replacement"] = {
                "With replacement": "with",
                "Without replacement": "without",
            }[v["replacement"]]
            modes = ["separate", "combined"] if v["mode"] == "both" else [v["mode"]]
            prefixes = [
                "HFA_"
                + v["baseline"]
                + (
                    "_" + v["replacement"] + "_replacement"
                    if v["baseline"] == "trial"
                    else ""
                )
                + "_"
                + m
                for m in modes
            ]
        except Exception as e:
            messagebox.showerror("Settings", str(e))
            return
        button.configure(state="disabled")
        status.set("Running")
        elapsed.set("Elapsed: 00:00")
        started = time.monotonic()
        running = True
        bar.configure(value=0)
        log.delete("1.0", "end")

        def worker():
            try:
                totals = dict(saved=0, missing=0, tests=0, skipped_tests=0)
                for prefix in prefixes:
                    args.prefix = prefix
                    result = run(
                        args, progress=lambda msg, i, n: q.put(("progress", msg, i, n))
                    )
                    for key in totals:
                        totals[key] += result[key]
                q.put(("finished", totals))
            except Exception as e:
                logging.getLogger(__name__).exception("Visualization failed")
                q.put(("failed", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def append(message):
        log.insert("end", message + "\n")
        log.see("end")

    def poll():
        nonlocal running
        if running:
            seconds = int(time.monotonic() - started)
            elapsed.set(f"Elapsed: {seconds//60:02d}:{seconds%60:02d}")
        try:
            while True:
                event = q.get_nowait()
                if event[0] == "progress":
                    _, msg, i, n = event
                    status.set(msg if i is None else f"{msg}: {i}/{n} permutations")
                    if i is None:
                        append(msg)
                        bar.configure(value=0)
                    else:
                        bar.configure(maximum=n, value=i)
                elif event[0] == "finished":
                    running = False
                    button.configure(state="normal")
                    bar.configure(maximum=100, value=100)
                    t = event[1]
                    msg = f"Finished: {t['saved']} figure batches, {t['missing']} missing inputs, {t['tests']} CBPT completed, {t['skipped_tests']} tests skipped."
                    status.set(msg)
                    append(msg)
                    messagebox.showinfo("Analysis finished", msg)
                else:
                    running = False
                    button.configure(state="normal")
                    status.set("Failed")
                    append(event[1])
                    messagebox.showerror("Analysis error", event[1])
        except queue.Empty:
            pass
        root.after(150, poll)

    def close():
        if not running:
            root.destroy()
        else:
            messagebox.showinfo(
                "Analysis running",
                "Please wait until the current analysis finishes before closing.",
            )

    button = ttk.Button(panel, text="Generate figures", command=start)
    button.grid(column=1, sticky="e", pady=8)
    ttk.Label(panel, textvariable=status, wraplength=620).grid(
        column=0, columnspan=3, sticky="w"
    )
    bar = ttk.Progressbar(panel, mode="determinate")
    bar.grid(column=0, columnspan=3, sticky="ew", pady=4)
    ttk.Label(panel, textvariable=elapsed).grid(column=0, columnspan=3, sticky="w")
    log = tk.Text(panel, height=7, width=75, wrap="word")
    log.grid(column=0, columnspan=3, sticky="nsew", pady=5)
    panel.rowconfigure(panel.grid_size()[1] - 1, weight=1)
    root.rowconfigure(0, weight=1)
    root.protocol("WM_DELETE_WINDOW", close)
    root.after(150, poll)
    root.mainloop()


if __name__ == "__main__":
    launch()
