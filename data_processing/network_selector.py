"""Classify electrodes by network labels."""

import re, json
from pathlib import Path
import numpy as np


class EEGNetworkSelector:
    """Organize electrodes by network membership."""

    NETWORK_GROUPS = {
        "FPCN": ("FPCN-A", "FPCN-B"),
        "DMN": ("DMN-A", "DMN-B", "DMN-C", "DMN-D"),
        "DAN": ("DAN-A", "DAN-B"),
        "VAN": ("VAN-A", "VAN-B"),
    }

    def __init__(self, eeg_data):
        """Initialize the analysis object."""
        self.channel_labels = eeg_data["label"]
        self.network_labels = eeg_data["yeonetwork"]
        if len(self.channel_labels) != len(self.network_labels):
            raise ValueError("Label count mismatch")

    def classify_network(self, network_label):
        """Map an electrode network label to its network memberships."""
        label = re.sub(r"\s+", "", str(network_label).upper())
        contacts = re.findall(r"FPCN-[AB]|DMN-[ABCD]|DAN-[AB]|VAN-[AB]|WM", label)
        if "-".join(contacts) != label or not 1 <= len(contacts) <= 2:
            return []
        contacts = [c for c in contacts if c != "WM"]
        mains = {c.split("-")[0] for c in contacts}
        if len(mains) != 1:
            return []
        return [next(iter(mains))] + ([contacts[0]] if len(set(contacts)) == 1 else [])

    def get_network_details(self):
        """Collect electrode indices and labels by network."""
        groups = [
            g for main, subs in self.NETWORK_GROUPS.items() for g in (main, *subs)
        ] + ["excluded"]
        d = {
            g: dict(
                python_indices=[],
                matlab_indices=[],
                channel_labels=[],
                original_network_labels=[],
                n_channels=0,
            )
            for g in groups
        }
        for i, (ch, net) in enumerate(zip(self.channel_labels, self.network_labels)):
            for g in self.classify_network(net) or ["excluded"]:
                v = d[g]
                v["python_indices"].append(i)
                v["matlab_indices"].append(i + 1)
                v["channel_labels"].append(ch)
                v["original_network_labels"].append(net)
                v["n_channels"] += 1
        return d

    def get_selected_indices(self, details):
        return np.unique(
            np.array(
                [i for g in self.NETWORK_GROUPS for i in details[g]["python_indices"]],
                dtype=int,
            )
        )

    def save_network_details(self, details, save_path):
        """Write network details to a JSON file."""
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(details, indent=2), encoding="utf-8")
