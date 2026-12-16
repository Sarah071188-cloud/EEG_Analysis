"""Load saved EEG arrays for visualization."""

import json
import numpy as np

NETWORKS = ("FPCN", "DMN", "DAN", "VAN")


def positions(original, selected):
    """Map selected electrode identifiers to positions in the saved arrays."""
    original = list(map(int, original))
    selected = list(map(int, selected))
    if len(set(original)) != len(original) or len(set(selected)) != len(selected):
        raise ValueError("Duplicate indices")
    lookup = {v: i for i, v in enumerate(original)}
    return np.array([lookup[v] for v in selected], dtype=int)


def load_hfa(folder, prefix):
    """Read saved HFA arrays for plotting."""
    report = json.loads((folder / (prefix + "_responsive_electrodes.json")).read_text())
    output = {}
    with np.load(folder / (prefix + ".npz"), allow_pickle=False) as d:
        time = d["time"].ravel()
        if not np.isfinite(time).all() or not np.all(np.diff(time) > 0):
            raise ValueError("Invalid time grid")
        for network, info in report.items():
            channels = info["final"]["python_indices"]
            if not channels:
                continue
            if not set(channels).issubset(d["final_indices"]):
                raise ValueError("Network report disagrees with HFA file")
            ci = positions(d["channel_indices"], channels)
            rows = []
            for c in ("external", "internal"):
                ti = positions(d[c + "_trial_numbers"], d[c + "_final_trials"])
                x = d[c + "_hfa"]
                if x.shape != (
                    len(d[c + "_trial_numbers"]),
                    len(d["channel_indices"]),
                    len(time),
                ):
                    raise ValueError("Unexpected HFA dimensions")
                rows.append(x[ti][:, ci].mean(axis=1))
            if all(len(x) and np.isfinite(x).all() for x in rows):
                output[network] = (*rows, len(ci))
    return time, output


SUBNETWORKS = (
    "FPCN-A",
    "FPCN-B",
    "DMN-A",
    "DMN-B",
    "DMN-C",
    "DMN-D",
    "DAN-A",
    "DAN-B",
    "VAN-A",
    "VAN-B",
)


def load_feature(folder, prefix, kind, component, log=True, ratio_average=True):
    """Read a saved spectral or time-frequency feature for plotting."""
    report = json.loads((folder / (prefix + "_responsive_electrodes.json")).read_text())
    path = folder / (kind + "_" + prefix.removeprefix("HFA_") + component[0] + ".npz")
    key = component[1]
    output = {}
    with np.load(path, allow_pickle=False) as d:
        if str(d["hfa_source"]) != prefix:
            raise ValueError("HFA source mismatch")
        f = d["external_frequencies"]
        t = d["external_time"] if kind == "Morlet" else None
        if not np.allclose(f, d["internal_frequencies"], rtol=0, atol=1e-7):
            raise ValueError("Frequency mismatch")
        if t is not None and not np.allclose(t, d["internal_time"], rtol=0, atol=1e-7):
            raise ValueError("Time mismatch")
        valid = (
            np.ones((len(f), len(t)), bool) if t is not None else np.ones(len(f), bool)
        )
        arrays = []
        for c in ("external", "internal"):
            x = d[c + "_" + key].astype(float)
            if t is not None:
                valid &= d[c + "_edge_valid"].astype(bool)
            if log and kind != "Morlet" and key != "oscillatory":
                if np.any(x <= 0):
                    raise ValueError("Nonpositive spectral power; select raw power")
                x = np.log10(x)
            arrays.append(x)
        with np.load(folder / (prefix + ".npz"), allow_pickle=False) as h:
            if set(d["channel_indices"]) != set(h["final_indices"]):
                raise ValueError("Stale electrode selection")
            for c in ("external", "internal"):
                if not np.array_equal(d[c + "_trial_numbers"], h[c + "_final_trials"]):
                    raise ValueError("Stale trial selection")
        for net, info in report.items():
            channels = info["final"]["python_indices"]
            if not channels:
                continue
            ci = positions(d["channel_indices"], channels)
            a, b = [x[:, ci].mean(1) for x in arrays]
            mask = valid & np.isfinite(a).all(0) & np.isfinite(b).all(0)
            if not len(a) or not len(b):
                continue
            output[net] = (a, b, len(ci), mask)
    return (f, t), output
