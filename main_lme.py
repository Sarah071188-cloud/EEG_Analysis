"""Launch the mixed-effects analysis interface."""

from pathlib import Path
from datetime import datetime
import logging
from utils.logging_config import configure_logging

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading, queue
from statistical_analysis.lme_analysis import load, run, CONFIG


def main() -> None:
    """Launch the application entry point."""
    root = tk.Tk()
    root.title("EEG Mixed-Effects Analysis")
    root.geometry("850x720")
    root.minsize(740, 650)
    style = ttk.Style()
    style.configure("TButton", padding=6)
    style.configure("TLabelframe.Label", font=("Segoe UI", 11, "bold"))
    tk.Label(
        root,
        text="EEG Mixed-Effects Analysis",
        bg="#23465D",
        fg="white",
        font=("Segoe UI", 20, "bold"),
        pady=16,
    ).pack(fill="x")
    body = ttk.Frame(root, padding=14)
    body.pack(fill="both", expand=True)
    body.columnconfigure(1, weight=1)
    path = tk.StringVar()
    level = tk.StringVar(value="Average")
    analysis = tk.StringVar()
    config = tk.StringVar()
    correction = tk.StringVar(value="fdr_bh")
    mainnet = tk.BooleanVar(value=True)
    subnet = tk.BooleanVar()
    q = queue.Queue()
    state = {}
    busy = False
    ttk.Label(body, text="Data folder").grid(row=0, column=0, sticky="w")
    ttk.Entry(body, textvariable=path).grid(row=0, column=1, sticky="ew")
    ttk.Button(
        body,
        text="Browse",
        command=lambda: path.set(filedialog.askdirectory() or path.get()),
    ).grid(row=0, column=2)
    ttk.Label(body, text="Data level").grid(row=1, column=0, sticky="w")
    ttk.Combobox(
        body, textvariable=level, values=["Trial", "Average"], state="readonly"
    ).grid(row=1, column=1, sticky="ew")
    ttk.Button(body, text="Load available features", command=lambda: reload()).grid(
        row=1, column=2
    )
    ttk.Label(body, text="Analysis").grid(row=2, column=0, sticky="w")
    ac = ttk.Combobox(body, textvariable=analysis, state="readonly")
    ac.grid(row=2, column=1, sticky="ew")
    ttk.Label(body, text="Power type / configuration").grid(row=3, column=0, sticky="w")
    cc = ttk.Combobox(body, textvariable=config, state="readonly", width=70)
    cc.grid(row=3, column=1, columnspan=2, sticky="ew")
    ttk.Label(body, text="Network sets").grid(row=4, column=0, sticky="w")
    f = ttk.Frame(body)
    f.grid(row=4, column=1, sticky="w")
    ttk.Checkbutton(f, text="Main networks", variable=mainnet).pack(side="left")
    ttk.Checkbutton(f, text="Subnetworks", variable=subnet).pack(side="left")
    ttk.Label(body, text="Correction").grid(row=5, column=0, sticky="w")
    ttk.Combobox(
        body,
        textvariable=correction,
        values=["fdr_bh", "holm", "none"],
        state="readonly",
    ).grid(row=5, column=1, sticky="ew")
    minimum = tk.StringVar(value="5")
    ttk.Label(body, text="Minimum paired subjects").grid(row=7, column=0, sticky="w")
    ttk.Spinbox(body, from_=2, to=100, textvariable=minimum, width=8).grid(
        row=7, column=1, sticky="w"
    )
    formats = {
        x: tk.BooleanVar(value=x == "png") for x in ["png", "tiff", "pdf", "svg"]
    }
    f = ttk.Frame(body)
    f.grid(row=6, column=1, sticky="w")
    ttk.Label(body, text="Figure formats (600 dpi)").grid(row=6, column=0, sticky="w")
    for x, v in formats.items():
        ttk.Checkbutton(f, text=x.upper(), variable=v).pack(side="left")
    log = tk.Text(body, height=13, wrap="word", font=("Consolas", 10))
    log.grid(row=10, column=0, columnspan=3, sticky="nsew", pady=8)
    body.rowconfigure(10, weight=1)
    bar = ttk.Progressbar(body, mode="indeterminate")
    bar.grid(row=9, column=0, columnspan=3, sticky="ew", pady=6)

    def say(s):
        log.insert("end", str(s) + "\n")
        log.see("end")

    def choices(*_):
        if "data" not in state:
            return
        d = state["data"]
        configs = d[d.Analysis == analysis.get()][CONFIG].drop_duplicates()
        state["configs"] = {
            " | ".join(
                f"{k}={v}" for k, v in r.items() if k != "Analysis" and v != ""
            ): r
            for r in configs.to_dict("records")
        }
        cc["values"] = list(state["configs"])
        config.set(next(iter(state["configs"]), ""))

    def reload():
        if busy:
            return
        try:
            d, p = load(path.get(), level.get())
            state.update(data=d, source=p, level=level.get(), root=path.get())
            ac["values"] = sorted(d.Analysis.unique())
            analysis.set("HFA" if "HFA" in ac["values"] else ac["values"][0])
            choices()
            say(f"Loaded {len(d):,} rows from {p.name}")
        except Exception as e:
            messagebox.showerror("Load failed", str(e))

    ac.bind("<<ComboboxSelected>>", choices)

    def start():
        nonlocal busy
        try:
            if busy:
                return
            if state.get("level") != level.get() or state.get("root") != path.get():
                raise ValueError(
                    "Load features for the selected folder and level first"
                )
            cfg = state["configs"][config.get()]
            d = state["data"]
            mask = True
            for k, v in cfg.items():
                mask = mask & (d[k] == v)
            d = d[mask].copy()
            sets = [
                k for k, v in [("Network", mainnet), ("Subnetwork", subnet)] if v.get()
            ]
            fm = [k for k, v in formats.items() if v.get()]
            if not sets or not fm:
                raise ValueError("Select network sets and figure formats")
            min_n = int(minimum.get())
            if min_n < 2:
                raise ValueError("Minimum paired subjects must be at least 2")
            out = (
                Path(path.get())
                / "LME_Results"
                / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            )
            lev = level.get()
            corr = correction.get()
            source = str(state["source"])
            busy = True
            button.state(["disabled"])
            bar.start(12)

            def worker():
                try:
                    rows = run(
                        d,
                        lev,
                        sets,
                        corr,
                        out,
                        fm,
                        progress=lambda s: q.put(("log", s)),
                        min_subjects=min_n,
                    )
                    (out / "Configuration.txt").write_text(
                        str(
                            dict(
                                cfg,
                                DataLevel=lev,
                                Source=source,
                                Correction=corr,
                                MinimumPairedSubjects=min_n,
                            )
                        )
                    )
                    q.put(
                        (
                            "done",
                            f'Finished: {sum("Beta" in r for r in rows)}/{len(rows)} models fitted.\n{out}',
                        )
                    )
                except Exception as e:
                    logging.getLogger(__name__).exception("LME failed")
                    q.put(("error", str(e)))

            threading.Thread(target=worker, daemon=True).start()
        except Exception as e:
            messagebox.showerror("Selection error", str(e))

    def poll():
        nonlocal busy
        while not q.empty():
            k, s = q.get()
            say(s)
            logging.getLogger(__name__).log(
                logging.ERROR if k == "error" else logging.INFO, "%s", s
            )
            if k != "log":
                busy = False
                bar.stop()
                button.state(["!disabled"])
                (messagebox.showinfo if k == "done" else messagebox.showerror)(
                    "LME analysis", s
                )
        root.after(150, poll)

    button = ttk.Button(body, text="Run LME analysis", command=start)
    button.grid(row=8, column=0, columnspan=3, sticky="ew", pady=8)

    def close():
        if busy:
            messagebox.showinfo("Running", "Wait for the current analysis to finish.")
        else:
            root.destroy()

    root.protocol("WM_DELETE_WINDOW", close)
    poll()
    root.mainloop()


if __name__ == "__main__":
    configure_logging("main_lme")
    main()
