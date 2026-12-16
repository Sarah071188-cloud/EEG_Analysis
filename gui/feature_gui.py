"""Launch the feature extraction interface."""

import logging
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import threading, queue, time


def launch(run):
    """Open the graphical interface."""
    root = tk.Tk()
    root.title("EEG Feature Extraction | Switching Study")
    root.geometry("820x650")
    root.minsize(700, 560)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TButton", padding=8)
    style.configure("TLabelframe.Label", font=("Segoe UI", 11, "bold"))
    style.configure("TCheckbutton", font=("Segoe UI", 10))
    header = tk.Frame(root, bg="#23465D")
    header.pack(fill="x")
    tk.Label(
        header,
        text="EEG Feature Extraction",
        bg="#23465D",
        fg="white",
        font=("Segoe UI", 20, "bold"),
    ).pack(anchor="w", padx=24, pady=(18, 2))
    tk.Label(
        header,
        text="Trial-level features  /  Electrode-level averages  /  Subjects 101–120",
        bg="#23465D",
        fg="#DDEBF4",
        font=("Segoe UI", 10),
    ).pack(anchor="w", padx=24, pady=(0, 18))
    body = ttk.Frame(root, padding=20)
    body.pack(fill="both", expand=True)
    folder = ttk.LabelFrame(body, text="01  Data source", padding=12)
    folder.pack(fill="x")
    path = tk.StringVar()
    ttk.Entry(folder, textvariable=path).pack(side="left", fill="x", expand=True)
    ttk.Button(
        folder,
        text="Browse…",
        command=lambda: path.set(filedialog.askdirectory() or path.get()),
    ).pack(side="left", padx=(8, 0))
    panel = ttk.LabelFrame(body, text="02  Analysis selection", padding=12)
    panel.pack(fill="x", pady=10)
    choices = {}
    for name in ("HFA", "FFT", "IRASA", "Morlet"):
        choices[name] = tk.BooleanVar(value=True)
        ttk.Checkbutton(panel, text=name, variable=choices[name]).pack(
            side="left", padx=12
        )
    ttk.Label(
        body,
        text="All available saved configurations • 0–3 s • No signal recomputation",
    ).pack(anchor="w")
    ttk.Label(
        body, text="Outputs: EEG_LME_Features.xlsx and EEG_AvgTrial_Features.xlsx"
    ).pack(anchor="w", pady=(4, 10))
    status = tk.StringVar(value="Ready")
    ttk.Label(body, textvariable=status, wraplength=720).pack(anchor="w")
    bar = ttk.Progressbar(body, mode="determinate")
    bar.pack(fill="x", pady=8)
    log = tk.Text(body, height=9, font=("Consolas", 10), wrap="word", state="disabled")
    log.pack(fill="both", expand=True)
    q = queue.Queue()
    busy = False
    started = 0

    def append(s):
        logging.getLogger(__name__).info("%s", s)
        log.configure(state="normal")
        log.insert("end", s + "\n")
        log.see("end")
        log.configure(state="disabled")

    def start():
        nonlocal busy, started
        selected = [k for k, v in choices.items() if v.get()]
        p = path.get().strip().strip('"')
        if not p or not Path(p).is_dir() or not selected:
            messagebox.showerror(
                "Selection required", "Choose a data folder and at least one analysis."
            )
            return
        if not messagebox.askyesno(
            "Generate datasets",
            "Rebuild both consolidated outputs from the selected analyses and all available subjects? Existing outputs of the same format will be replaced.",
        ):
            return
        busy = True
        started = time.monotonic()
        button.configure(state="disabled")
        bar["value"] = 0

        def worker():
            try:
                q.put(
                    (
                        "done",
                        run(p, selected, lambda i, n, s: q.put(("progress", i, n, s))),
                    )
                )
            except Exception as e:
                logging.getLogger(__name__).exception("Feature export failed")
                q.put(("error", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def poll():
        nonlocal busy
        while not q.empty():
            item = q.get()
            if item[0] == "progress":
                _, i, n, s = item
                bar["maximum"] = max(n, 1)
                bar["value"] = i
                status.set(f"{i}/{n} files | {int(time.monotonic()-started)} s | {s}")
                append(s)
            else:
                busy = False
                button.configure(state="normal")
                if item[0] == "done":
                    outputs, errors = item[1]
                    status.set(
                        "Finished" if not errors else "Finished with skipped files"
                    )
                    msg = (
                        "\n".join(f"{p}: {n:,} rows" for p, n in outputs)
                        + f"\nSkipped/error files: {len(errors)}"
                    )
                    append(msg)
                    messagebox.showinfo("Extraction complete", msg)
                else:
                    status.set("Failed")
                    append(item[1])
                    messagebox.showerror("Extraction failed", item[1])
        root.after(150, poll)

    button = ttk.Button(body, text="Extract and save features", command=start)
    button.pack(anchor="e", pady=(10, 0))
    root.protocol(
        "WM_DELETE_WINDOW",
        lambda: (
            messagebox.showinfo("Running", "Please wait until extraction completes.")
            if busy
            else root.destroy()
        ),
    )
    root.after(150, poll)
    root.mainloop()
