"""Master launcher for the five independent EEG tools."""

import logging
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import messagebox, ttk


class EEGToolboxApp:
    """Manage the launcher and independently running tool windows."""

    TOOLS = (
        ("Signal processing", "HFA, FFT, IRASA and Morlet", "main.py"),
        ("Results visualization", "Individual and group plots", "main_results.py"),
        ("Feature extraction", "Trial and averaged feature tables", "main_features.py"),
        ("Statistical analysis", "Linear mixed-effects models", "main_lme.py"),
        ("Machine learning", "Classification and network comparisons", "main_ml.py"),
    )

    def __init__(self, root: tk.Tk):
        self.root = root
        self.directory = Path(__file__).resolve().parents[1]
        self.processes = {}
        self.buttons = {}
        self.status = tk.StringVar(master=root, value="Select a tool to begin.")
        root.title("EEG Analysis Toolbox")
        root.resizable(False, False)
        body = ttk.Frame(root, padding=12)
        body.pack(fill="both", expand=True)
        ttk.Label(
            body, text="EEG Analysis Toolbox", font=("Segoe UI", 16, "bold")
        ).pack(anchor="w")
        ttk.Label(body, text="Select one tool at a time.").pack(anchor="w", pady=(0, 8))
        for title, description, script in self.TOOLS:
            row = ttk.Frame(body, padding=(0, 3))
            row.pack(fill="x")
            button = ttk.Button(
                row, text=title, width=32, command=lambda s=script: self.launch(s)
            )
            button.pack(fill="x")
            self.buttons[script] = button
        ttk.Separator(body).pack(fill="x", pady=6)
        ttk.Label(body, textvariable=self.status, wraplength=270).pack(anchor="w")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(500, self.poll)

    def launch(self, script: str):
        """Start a tool with the same Python interpreter as the launcher."""
        if script not in self.buttons or self.processes:
            return
        try:
            process = subprocess.Popen(
                [sys.executable, str(self.directory / script)], cwd=self.directory
            )
        except OSError as exc:
            logging.getLogger(__name__).exception("Tool launch failed")
            messagebox.showerror("Launch failed", str(exc), parent=self.root)
            return
        self.processes[script] = process
        for button in self.buttons.values():
            button.state(["disabled"])
        self.status.set("Tool open. Close its window to select another tool.")
        logging.getLogger(__name__).info("Started %s", script)

    def poll(self):
        """Restore launch buttons when child processes exit."""
        for script, process in list(self.processes.items()):
            code = process.poll()
            if code is not None:
                del self.processes[script]
                for button in self.buttons.values():
                    button.state(["!disabled"])
                self.status.set(f"{script} closed (exit code {code}).")
                logging.getLogger(__name__).log(
                    logging.INFO if code == 0 else logging.ERROR,
                    "%s exited: %s",
                    script,
                    code,
                )
        self.root.after(500, self.poll)

    def close(self):
        """Avoid closing the launcher while tools are still running."""
        if any(p.poll() is None for p in self.processes.values()):
            messagebox.showinfo(
                "Tools running",
                "Close the open tools before exiting the launcher.",
                parent=self.root,
            )
        else:
            self.root.destroy()

    def run(self):
        """Start the GUI event loop."""
        self.root.mainloop()
