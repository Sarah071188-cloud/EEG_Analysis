"""Launch the machine-learning interface."""

import logging
from utils.logging_config import configure_logging

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import threading, queue, time, importlib.util, json, os, sys, subprocess
from machine_learning.ml_data import load, configurations, BANDS
from machine_learning.ml_networks import COMBINATIONS
from machine_learning.ml_pipeline import EEGMLPipeline


def main() -> None:
    """Launch the application entry point."""
    root = tk.Tk()
    root.title("EEG | Machine Learning Classification")
    root.geometry("1050x720")
    root.minsize(760, 520)
    style = ttk.Style()
    style.theme_use("clam")
    style.configure("TButton", padding=6)
    style.configure("TLabelframe.Label", font=("Segoe UI", 11, "bold"))
    tk.Label(
        root,
        text="EEG  /  Machine Learning",
        bg="#23465D",
        fg="white",
        font=("Segoe UI", 20, "bold"),
        anchor="w",
        padx=20,
        pady=14,
    ).pack(fill="x")
    footer = ttk.Frame(root, padding=8)
    footer.pack(side="bottom", fill="x")
    viewport = ttk.Frame(root)
    viewport.pack(fill="both", expand=True)
    canvas = tk.Canvas(viewport, highlightthickness=0)
    scroll = ttk.Scrollbar(viewport, orient="vertical", command=canvas.yview)
    scroll.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)
    canvas.configure(yscrollcommand=scroll.set)
    body = ttk.Frame(canvas, padding=12)
    window = canvas.create_window((0, 0), window=body, anchor="nw")
    body.bind(
        "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
    )
    canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=e.width))
    source = ttk.LabelFrame(body, text="01  Trial-level feature dataset", padding=8)
    source.pack(fill="x")
    path = tk.StringVar()
    ttk.Entry(source, textvariable=path).pack(side="left", fill="x", expand=True)
    ttk.Button(
        source,
        text="Browse",
        command=lambda: path.set(
            filedialog.askopenfilename(filetypes=[("Feature dataset", "*.xlsx *.csv")])
            or path.get()
        ),
    ).pack(side="left")
    cancel = threading.Event()
    state = {}
    q = queue.Queue()
    boxes = {}
    selected = {}
    configs = {}
    busy = False
    feature = ttk.LabelFrame(
        body, text="02  Feature combination and configuration", padding=8
    )
    feature.pack(fill="x", pady=5)
    feature.columnconfigure(1, weight=1)
    combo = tk.StringVar(value="HFA")
    ttk.Combobox(
        feature,
        textvariable=combo,
        values=[
            "HFA",
            "FFT",
            "IRASA",
            "Morlet",
            "HFA + FFT",
            "HFA + Morlet",
            "HFA + IRASA",
        ],
        state="readonly",
    ).grid(row=0, column=1, sticky="ew")
    ttk.Label(feature, text="Feature combination").grid(row=0, column=0)
    for i, a in enumerate(BANDS, 1):
        selected[a] = tk.BooleanVar(value=a == "HFA")
        ttk.Label(feature, text=a).grid(row=i, column=0, sticky="w")
        boxes[a] = ttk.Combobox(feature, state="readonly", width=85)
        boxes[a].grid(row=i, column=1, sticky="ew", padx=6, pady=2)

    def sync(*args):
        for a in BANDS:
            selected[a].set(a in combo.get().split(" + "))
            boxes[a].configure(state="readonly" if selected[a].get() else "disabled")

    combo.trace_add("write", sync)
    sync()

    def log(s):
        output.insert("end", str(s) + "\n")
        output.see("end")

    def read():
        try:
            p = Path(path.get())
            d = load(p)
            state.update(data=d, path=p)
            for a in BANDS:
                configs[a] = configurations(d, a)
                boxes[a]["values"] = [
                    " | ".join(v or "—" for v in c) for c in configs[a]
                ]
                boxes[a].set("")
                if configs[a]:
                    boxes[a].current(0)
            log(
                f"Loaded {len(d):,} feature rows. Select configurations, then Preview trials."
            )
        except Exception as e:
            messagebox.showerror("Load failed", str(e))

    ttk.Button(source, text="Load features", command=read).pack(side="left")
    net = ttk.LabelFrame(body, text="02b  Network combinations", padding=8)
    net.pack(fill="x", pady=5)
    netvars = {n: tk.BooleanVar(value=n == COMBINATIONS[-1]) for n in COMBINATIONS}
    for i, n in enumerate(COMBINATIONS):
        ttk.Checkbutton(net, text=n, variable=netvars[n]).grid(
            row=i // 3, column=i % 3, sticky="w"
        )
    ttk.Button(
        net, text="Select all", command=lambda: [v.set(True) for v in netvars.values()]
    ).grid(row=5, column=0)
    ttk.Button(
        net, text="Clear all", command=lambda: [v.set(False) for v in netvars.values()]
    ).grid(row=5, column=1)
    cohort = tk.StringVar(value="Combination-specific")
    ttk.Combobox(
        net,
        textvariable=cohort,
        values=["Combination-specific", "Common subjects and trials"],
        state="readonly",
        width=30,
    ).grid(row=6, column=0, columnspan=2, sticky="w")
    heatmap = tk.BooleanVar(value=True)
    ttk.Checkbutton(net, text="Comparison heatmaps", variable=heatmap).grid(
        row=6, column=2, sticky="w"
    )
    settings = ttk.LabelFrame(body, text="03  Classification and validation", padding=8)
    settings.pack(fill="x", pady=5)
    scope = tk.StringVar(value="Within")
    validation = tk.StringVar(value="K-fold")
    k = tk.StringVar(value="5")
    test = tk.StringVar(value="30")
    neighbors = tk.StringVar(value="5")
    seed = tk.StringVar(value="42")
    ttk.Radiobutton(
        settings,
        text="Individual Subject Classification",
        variable=scope,
        value="Within",
    ).pack(anchor="w")
    ttk.Radiobutton(
        settings, text="Across-subject Classification", variable=scope, value="Across"
    ).pack(anchor="w")
    variables = {}
    controls = {}

    def field(parent, key, label, default, options=None, var=None):
        v = var if var is not None else tk.StringVar(value=str(default))
        variables[key] = v
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label, width=36).pack(side="left")
        w = (
            ttk.Combobox(
                row, textvariable=v, values=options, state="readonly", width=30
            )
            if options
            else ttk.Entry(row, textvariable=v, width=12)
        )
        w.pack(side="left")
        controls[key] = row
        return v

    within = ttk.LabelFrame(
        settings, text="Within-subject: trial-level partitions", padding=6
    )
    field(
        within,
        "outer_validation",
        "Outer evaluation",
        "K-fold",
        ["K-fold", "Hold-out"],
        validation,
    )
    field(within, "outer_k", "Outer folds", 5, var=k)
    field(within, "outer_test", "Outer test percentage", 30, var=test)
    field(
        within,
        "inner_validation",
        "Feature selection validation",
        "K-fold",
        ["K-fold", "Hold-out"],
    )
    field(within, "inner_k", "Feature selection folds", 3)
    field(within, "inner_test", "Feature validation percentage", 30)
    field(within, "min_trials", "Minimum trials per condition", 10)
    across = ttk.LabelFrame(
        settings, text="Across-subject: entire subjects held out", padding=6
    )
    strategy = tk.StringVar(value="Both")
    variables["strategies"] = strategy
    for value, label in [
        ("A", "LOSO with Subject-wise Hold-out (A)"),
        ("B", "Nested LOSO (B)"),
        ("Both", "Compare Both LOSO Strategies"),
    ]:
        ttk.Radiobutton(across, text=label, variable=strategy, value=value).pack(
            anchor="w"
        )
    a_panel = ttk.LabelFrame(
        across,
        text="A: development subjects split into training and intermediate test",
        padding=6,
    )
    field(a_panel, "split", "Intermediate test percentage", 30)
    field(a_panel, "repeats", "Repeated subject partitions", 1)
    ttk.Label(
        a_panel,
        text="Inner LOSO feature selection uses training subjects only. Outer subject remains untouched.",
        wraplength=650,
    ).pack(anchor="w")
    b_panel = ttk.LabelFrame(
        across, text="B: all remaining subjects used for development", padding=6
    )
    ttk.Label(
        b_panel,
        text="Inner LOSO feature selection; final training on all remaining subjects. No intermediate hold-out.",
        wraplength=650,
    ).pack(anchor="w")
    common = ttk.LabelFrame(settings, text="Shared validation settings", padding=6)
    common.pack(fill="x")
    field(common, "stratified", "Stratified splitting", "Yes", ["Yes", "No"])
    field(common, "warn_trials", "Warn below trials per class", 10)
    field(common, "warn_subjects", "Warn below subjects", 5)
    field(common, "seed", "Random seed", 42, var=seed)
    tuning = ttk.LabelFrame(settings, text="Hyperparameter optimization", padding=6)
    tuning.pack(fill="x")
    field(tuning, "tuning", "Search method", "None", ["None", "Grid", "Randomized"])
    field(
        tuning, "tune_validation", "Tuning validation", "K-fold", ["K-fold", "Hold-out"]
    )
    field(tuning, "tune_k", "Tuning folds", 3)
    field(tuning, "tune_test", "Tuning validation percentage", 30)
    field(tuning, "iterations", "Random search iterations", 10)
    modelpanel = ttk.LabelFrame(body, text="04  Classifiers", padding=6)
    modelpanel.pack(fill="x")
    models = {
        a: tk.BooleanVar(value=(a == "LDA")) for a in ["SVM", "RF", "KNN", "LDA", "LR"]
    }
    for a, v in models.items():
        ttk.Checkbutton(modelpanel, text=a, variable=v).pack(side="left", padx=8)
    params = ttk.Frame(body)
    params.pack(fill="x")
    model_frames = {}
    for name, fields in {
        "SVM": [
            ("svm_kernel", "Kernel", "rbf", ["rbf", "linear", "poly"]),
            ("svm_c", "C", 1, None),
            ("svm_gamma", "Gamma", "scale", ["scale", "auto"]),
        ],
        "RF": [
            ("rf_trees", "Classifier trees", 200, None),
            ("rf_depth", "Maximum depth", "None", None),
            ("rf_features", "Maximum features", "sqrt", ["sqrt", "log2", "All"]),
        ],
        "KNN": [
            ("neighbors", "Neighbors", 5, None),
            (
                "knn_metric",
                "Distance",
                "euclidean",
                ["euclidean", "manhattan", "minkowski"],
            ),
            ("knn_weights", "Weights", "uniform", ["uniform", "distance"]),
        ],
        "LDA": [("lda_mode", "Estimator", "Shrinkage", ["Standard", "Shrinkage"])],
        "LR": [
            ("lr_penalty", "Regularization", "l2", ["l1", "l2"]),
            ("lr_c", "C", 1, None),
        ],
    }.items():
        frame = ttk.LabelFrame(params, text=name, padding=4)
        model_frames[name] = frame
        for key, label, default, options in fields:
            field(
                frame,
                key,
                label,
                default,
                options,
                neighbors if key == "neighbors" else None,
            )

    notebook = ttk.Notebook(body)
    notebook.pack(fill="x", pady=4)

    def tab(name, fields):
        frame = ttk.Frame(notebook, padding=8)
        notebook.add(frame, text=name)
        for key, label, default, options in fields:
            field(frame, key, label, default, options)

    def show(widget, visible, before=None):
        if visible:
            if not widget.winfo_manager():
                widget.pack(fill="x", pady=3, **({"before": before} if before else {}))
        else:
            widget.pack_forget()

    def refresh(*_):
        w = scope.get() == "Within"
        show(within, w, common)
        show(across, not w, common)
        show(a_panel, not w and strategy.get() in ("A", "Both"))
        show(b_panel, not w and strategy.get() in ("B", "Both"))
        show(controls["outer_k"], validation.get() == "K-fold")
        show(controls["outer_test"], validation.get() == "Hold-out")
        fs = variables.get("method")
        active = fs is None or fs.get() != "None"
        show(controls["inner_validation"], active and w)
        show(
            controls["inner_k"],
            active and w and variables["inner_validation"].get() == "K-fold",
        )
        show(
            controls["inner_test"],
            active and w and variables["inner_validation"].get() == "Hold-out",
        )
        show(controls["warn_subjects"], not w)
        for name, frame in model_frames.items():
            show(frame, models[name].get())
        if "balance" in variables:
            method = variables["method"].get()
            mode = variables["consensus"].get()
            bal = variables["balance"].get()
            for key in (
                "consensus",
                "top",
                "subset",
                "trees",
                "selection_metric",
                "selection_model",
            ):
                show(controls[key], active)
            show(controls["threshold"], active and mode == "Frequency")
            show(controls["weight"], active and mode == "Hybrid")
            show(controls["permutation_repeats"], active and method == "RF permutation")
            show(
                controls["smote_k"],
                bal in ("SMOTE", "Borderline-SMOTE", "ADASYN", "SMOTE-Tomek"),
            )
            show(controls["ratio"], bal not in ("None", "Class weighting"))
        tune = variables["tuning"].get()
        show(controls["tune_validation"], tune not in ("Fixed", "None"))
        show(
            controls["tune_k"],
            tune not in ("Fixed", "None")
            and variables["tune_validation"].get() == "K-fold",
        )
        show(
            controls["tune_test"],
            tune not in ("Fixed", "None")
            and variables["tune_validation"].get() == "Hold-out",
        )
        show(controls["iterations"], tune == "Randomized")

    for v in [
        scope,
        strategy,
        validation,
        variables["inner_validation"],
        variables["tuning"],
        variables["tune_validation"],
    ]:
        v.trace_add("write", refresh)
    tab(
        "Feature selection",
        [
            (
                "method",
                "Ranking method",
                "None",
                [
                    "Random Forest",
                    "RF permutation",
                    "Mutual information",
                    "mRMR",
                    "Sequential forward",
                    "None",
                ],
            ),
            (
                "consensus",
                "Consensus",
                "Mean rank",
                ["Mean rank", "Frequency", "Mean importance", "Hybrid"],
            ),
            ("top", "Maximum features", 10, None),
            ("threshold", "Frequency threshold %", 70, None),
            ("weight", "Hybrid frequency weight %", 50, None),
            ("subset", "Evaluate subset sizes", "No", ["Yes", "No"]),
            ("trees", "RF trees", 200, None),
            (
                "selection_metric",
                "Subset metric",
                "Balanced accuracy",
                ["Balanced accuracy", "MCC", "F1", "Accuracy"],
            ),
            (
                "selection_model",
                "Subset evaluator",
                "RF",
                ["RF", "SVM", "KNN", "LDA", "LR"],
            ),
            ("permutation_repeats", "Permutation repetitions", 5, None),
        ],
    )
    tab(
        "Balancing",
        [
            (
                "balance",
                "Final training only",
                "None",
                [
                    "None",
                    "SMOTE",
                    "Borderline-SMOTE",
                    "ADASYN",
                    "Random oversampling",
                    "Random undersampling",
                    "SMOTE-Tomek",
                    "Class weighting",
                ],
            ),
            ("smote_k", "Synthetic neighbors", 5, None),
            ("ratio", "Minority/majority ratio", 1.0, None),
        ],
    )
    tab(
        "Output",
        [
            ("dpi", "Figure DPI", 300, ["300", "600", "1200"]),
            (
                "formats",
                "Figure formats",
                "png",
                ["png", "png,pdf", "png,tiff,pdf,svg"],
            ),
            ("save_models", "Save trained models", "Yes", ["Yes", "No"]),
            ("workers", "CPU workers", 1, None),
        ],
    )
    figure_frame = ttk.LabelFrame(body, text="Figures (optional)", padding=5)
    figure_frame.pack(fill="x")
    figure_vars = {
        name: tk.BooleanVar(value=True)
        for name in (
            "Performance",
            "Subjects",
            "Confusion",
            "ROC",
            "FeatureFrequency",
            "FeatureStability",
            "Balancing",
            "FeatureImportance",
            "Tuning",
            "TrialDistribution",
        )
    }
    for i, (name, v) in enumerate(figure_vars.items()):
        ttk.Checkbutton(figure_frame, text=name, variable=v).grid(
            row=i // 3, column=i % 3, sticky="w"
        )
    for v in [variables[x] for x in ("method", "consensus", "balance")] + list(
        models.values()
    ):
        v.trace_add("write", refresh)
    refresh()
    panel = ttk.LabelFrame(body, text="05  Eligible trials before splitting", padding=6)
    panel.pack(fill="both", expand=True, pady=5)
    tree = ttk.Treeview(
        panel, columns=("subject", "external", "internal"), show="headings", height=6
    )
    for c, t in [
        ("subject", "Subject"),
        ("external", "External switch"),
        ("internal", "Internal switch"),
    ]:
        tree.heading(c, text=t)
        tree.column(c, width=150, anchor="center")
    tree.pack(fill="both", expand=True)
    subject_frame = ttk.Frame(panel)
    subject_frame.pack(fill="x")
    ttk.Label(
        subject_frame,
        text="Within-subject selection (blank = all; comma-separated IDs)",
    ).pack(side="left")
    subjects = tk.StringVar()
    ttk.Entry(subject_frame, textvariable=subjects, width=25).pack(side="left")
    output = tk.Text(body, height=7, wrap="word", font=("Consolas", 10))
    output.pack(fill="both", expand=True, pady=5)

    def preview():
        if "data" not in state or Path(path.get()) != state["path"]:
            raise ValueError("Load features first.")
        sel = {
            a: configs[a][boxes[a].current()]
            for a in BANDS
            if selected[a].get() and boxes[a].current() >= 0
        }
        if not sel or len(sel) != sum(v.get() for v in selected.values()):
            raise ValueError(
                "Select available configurations for all checked analyses."
            )
        ids = (
            {x.strip() for x in subjects.get().split(",")}
            if scope.get() == "Within" and subjects.get().strip()
            else None
        )
        datasets = EEGMLPipeline(sel).prepare(
            state["data"],
            [n for n, v in netvars.items() if v.get()],
            cohort.get() == "Common subjects and trials",
            ids,
        )
        tree.delete(*tree.get_children())
        for name, (wide, counts) in datasets.items():
            for subject, r in counts.iterrows():
                tree.insert(
                    "", "end", values=(f"{name}: {subject}", int(r[1]), int(r[2]))
                )
            log(
                f"{name}: {len(counts)} subjects | {len(wide)} trials | {len(wide.columns)-3} features"
            )
            log(counts.attrs["eligibility"].to_string())
        return datasets, sel

    def preview_click():
        try:
            preview()
        except Exception as e:
            messagebox.showerror("Preview failed", str(e))

    def start():
        nonlocal busy
        if busy:
            return
        try:
            datasets, s = preview()
            w, cnt = max(datasets.values(), key=lambda x: len(x[0]))
            kv = (
                int(k.get())
                if scope.get() == "Within" and validation.get() == "K-fold"
                else 5
            )
            tv = (
                float(test.get()) / 100
                if scope.get() == "Within" and validation.get() == "Hold-out"
                else 0.30
            )
            nv = int(neighbors.get()) if models["KNN"].get() else 5
            sv = int(seed.get())
            mv = [a for a, v in models.items() if v.get()]
            sc = scope.get()
            va = validation.get()
            if kv < 2 or not 0 < tv < 1 or nv < 1 or not mv or w.empty:
                raise ValueError("Invalid settings or no eligible trials.")
            if not messagebox.askyesno(
                "Confirm trial counts",
                "\n".join(
                    f"{n}: {len(ct)} subjects; {len(wd)} trials"
                    for n, (wd, ct) in datasets.items()
                )
                + "\nProceed?",
            ):
                return
            c = {
                key: v.get()
                for key, v in variables.items()
                if key not in ("outer_validation", "outer_k", "outer_test", "seed")
            }
            # Inactive controls retain safe defaults and never constrain the chosen strategy.
            if sc == "Across":
                c.update(inner_k="3", inner_test="30", min_trials="10")
                kv, tv = 5, 0.30
            if sc == "Within" or c["strategies"] == "B":
                c.update(split="30", repeats="1")
            if c["tuning"] == "None":
                c["tuning"] = "Fixed"
            if c["tuning"] == "Fixed":
                c.update(tune_k="3", tune_test="30", iterations="10")
            if c["tuning"] != "Randomized":
                c["iterations"] = "10"
            if c["tune_validation"] == "K-fold":
                c["tune_test"] = "30"
            else:
                c["tune_k"] = "3"
            if c["inner_validation"] == "K-fold":
                c["inner_test"] = "30"
            else:
                c["inner_k"] = "3"
            if c["method"] == "None":
                c.update(
                    inner_k="3",
                    inner_test="30",
                    top="10",
                    trees="200",
                    threshold="70",
                    weight="50",
                    subset="No",
                    permutation_repeats="5",
                )
            if c["consensus"] != "Frequency":
                c["threshold"] = "70"
            if c["consensus"] != "Hybrid":
                c["weight"] = "50"
            if c["method"] != "RF permutation":
                c["permutation_repeats"] = "5"
            if c["balance"] in ("None", "Class weighting"):
                c["ratio"] = "1"
            if c["balance"] not in (
                "SMOTE",
                "Borderline-SMOTE",
                "ADASYN",
                "SMOTE-Tomek",
            ):
                c["smote_k"] = "5"
            c["workers"] = int(c["workers"])
            c["permutation_repeats"] = int(c["permutation_repeats"])
            c["figures"] = [n for n, v in figure_vars.items() if v.get()]
            if c["workers"] == 0 or c["workers"] < -1 or c["permutation_repeats"] < 1:
                raise ValueError("Workers must be -1 or positive; repetitions positive")
            for name, defaults in {
                "SVM": {"svm_c": "1"},
                "RF": {"rf_trees": "200", "rf_depth": "None"},
                "LR": {"lr_c": "1"},
            }.items():
                if name not in mv and (
                    c["method"] == "None" or c["selection_model"] != name
                ):
                    c.update(defaults)
            for key in ("svm_c", "lr_c"):
                c[key] = float(c[key])
            c["rf_trees"] = int(c["rf_trees"])
            c["rf_depth"] = (
                None if c["rf_depth"].lower() == "none" else int(c["rf_depth"])
            )
            if min(c["svm_c"], c["lr_c"], c["rf_trees"]) <= 0 or (
                c["rf_depth"] is not None and c["rf_depth"] < 1
            ):
                raise ValueError("Invalid classifier parameters")
            if sc == "Within":
                c["warn_subjects"] = "5"
            for key in [
                "top",
                "trees",
                "smote_k",
                "repeats",
                "warn_trials",
                "warn_subjects",
                "dpi",
                "inner_k",
                "tune_k",
                "min_trials",
                "iterations",
            ]:
                c[key] = int(c[key])
            for key in ["split", "threshold", "weight", "inner_test", "tune_test"]:
                c[key] = float(c[key]) / 100
            c["ratio"] = float(c["ratio"])
            c["strategies"] = (
                ["A", "B"] if c["strategies"] == "Both" else [c["strategies"]]
            )
            c["formats"] = c["formats"].split(",")
            c["subset"] = c["subset"] == "Yes"
            c["save_models"] = c["save_models"] == "Yes"
            c["stratified"] = c["stratified"] == "Yes"
            c.update(
                scope=sc, validation=va, k=kv, test=tv, neighbors=nv, seed=sv, models=mv
            )
            if (
                min(c["inner_k"], c["tune_k"]) < 2
                or not 0 < c["inner_test"] < 1
                or not 0 < c["tune_test"] < 1
                or min(c["min_trials"], c["iterations"]) < 1
            ):
                raise ValueError("Invalid validation settings")
            if (
                not all(
                    c[x] > 0
                    for x in [
                        "top",
                        "trees",
                        "smote_k",
                        "repeats",
                        "warn_trials",
                        "warn_subjects",
                    ]
                )
                or not 0 < c["split"] < 1
                or not 0 < c["ratio"] <= 1
                or not 0 <= c["threshold"] <= 1
                or not 0 <= c["weight"] <= 1
            ):
                raise ValueError("Invalid advanced settings")
            if c["balance"] == "Class weighting" and any(
                m in mv for m in ("KNN", "LDA")
            ):
                raise ValueError(
                    "KNN and LDA do not support this class weighting option; select another balancing method or deselect KNN."
                )
            if (
                c["balance"] not in ("None", "Class weighting")
                and importlib.util.find_spec("imblearn") is None
            ):
                raise ValueError("Install imbalanced-learn before resampling.")
            if sc == "Across" and len(cnt) < (
                3
                if c["method"] != "None"
                or "A" in c["strategies"]
                or c["tuning"] != "Fixed"
                else 2
            ):
                raise ValueError(
                    "Across-subject analysis requires at least three eligible subjects for the configured nested workflow."
                )
            if not messagebox.askyesno(
                "Confirm execution settings",
                f'Features: {combo.get()}\nScope: {sc}\nStrategies: {c["strategies"] if sc=="Across" else va}\nModels: {mv}\nFeature selection: {c["method"]}\nTuning: {c["tuning"]}\nBalancing: {c["balance"]}\nProceed?',
            ):
                return
            cancel.clear()
            state["started"] = time.monotonic()
            c.update(network_eligibility=cohort.get(), network_heatmap=heatmap.get())
            pipeline = EEGMLPipeline(s)
            args = (datasets, state["path"].parent, c)
            busy = True
            go.config(state="disabled")
            bar.configure(value=0)

            def worker():
                try:
                    out = pipeline.run(
                        *args, log=lambda x: q.put(("log", x)), cancel=cancel
                    )
                    q.put(("done", str(out)))
                except Exception as e:
                    logging.getLogger(__name__).exception("Classification failed")
                    q.put(("error", str(e)))

            threading.Thread(target=worker, daemon=True).start()
        except Exception as e:
            messagebox.showerror("Invalid settings", str(e))

    def open_results():
        p = state.get("result")
        if not p:
            return
        if sys.platform == "win32":
            os.startfile(p)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", p])

    buttons = ttk.Frame(footer)
    buttons.pack(fill="x")
    ttk.Button(buttons, text="Preview trials", command=preview_click).pack(side="left")
    go = ttk.Button(buttons, text="Execute classification", command=start)
    go.pack(side="right")
    ttk.Button(buttons, text="Stop", command=cancel.set).pack(side="right")
    ttk.Button(buttons, text="Open results", command=open_results).pack(side="left")
    bar = ttk.Progressbar(footer, mode="determinate", maximum=100)
    bar.pack(fill="x", pady=5)
    status = tk.StringVar(value="Ready")
    ttk.Label(footer, textvariable=status, wraplength=950).pack(fill="x")

    def poll():
        nonlocal busy
        while not q.empty():
            kind, msg = q.get()
            log(msg)
            logging.getLogger(__name__).log(
                logging.ERROR if kind == "error" else logging.INFO, "%s", msg
            )
            if kind == "log" and msg.startswith("Fold "):
                a, b = msg.split()[1].rstrip(":").split("/")
                bar.configure(value=100 * (int(a) - 1) / int(b))
            state["last"] = msg
            if kind != "log":
                busy = False
                go.config(state="normal")
                bar.stop()
                if kind == "done":
                    state["result"] = msg
                    if (Path(msg) / "Cancelled.txt").exists():
                        msg = "Stopped; partial results saved in " + msg
                (messagebox.showinfo if kind == "done" else messagebox.showerror)(
                    "ML toolbox", msg
                )
        if busy:
            status.set(
                f'Elapsed {time.monotonic()-state["started"]:.0f}s | {state.get("last","Starting")}'
            )
        else:
            status.set(state.get("last", "Ready"))
        root.after(150, poll)

    root.protocol(
        "WM_DELETE_WINDOW",
        lambda: (
            messagebox.showinfo("Running", "Wait for classification to finish.")
            if busy
            else root.destroy()
        ),
    )
    poll()
    root.mainloop()


if __name__ == "__main__":
    configure_logging("main_ml")
    main()
