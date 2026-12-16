"""Extract features from existing analysis archives; never modify source data."""

import json, re
import numpy as np
import pandas as pd

BANDS = [
    ("Theta", 4, 8, False),
    ("Alpha", 8, 13, False),
    ("Beta", 13, 30, False),
    ("LowGamma50", 31, 50, True),
    ("LowGamma75", 31, 75, False),
    ("HighGamma", 75, 150, True),
]
PATTERN = re.compile(
    r"(HFA|FFT|IRASA|Morlet)_(recording|trial_(?:with|without)_replacement)_(separate|combined)(?:_(single|welch|multitaper|recording|trial|none))?\.npz$"
)


def extract(path, subject, site):
    """Extract trial-level features from one saved analysis file."""
    kind, base, mode, suffix = PATTERN.fullmatch(path.name).groups()
    prefix = f"HFA_{base}_{mode}"
    report = json.loads(
        path.with_name(prefix + "_responsive_electrodes.json").read_text()
    )
    nets = {}
    subs = {}
    for name, info in report.items():
        if name in ("FPCN", "DMN", "DAN", "VAN") or name in (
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
        ):
            for i in info["final"]["python_indices"]:
                target = subs if "-" in name else nets
                if i in target and target[i] != name:
                    raise ValueError("Ambiguous network assignment")
                target[i] = name
    frames = []
    with np.load(path, allow_pickle=False) as d, np.load(
        path.with_name(prefix + ".npz"), allow_pickle=False
    ) as h:
        indices = d["channel_indices"].astype(int)
        labels = d["channel_labels"].astype(str)
        final = h["final_indices"].astype(int)
        if kind != "HFA" and (
            str(d["hfa_source"]) != prefix or set(indices) != set(final)
        ):
            raise ValueError("Stale HFA selection")
        ci = np.array([i for i, v in enumerate(indices) if v in final], dtype=int)
        if any(indices[i] not in nets for i in ci):
            raise ValueError("Missing main network assignment")
        for c, code in [("external", 1), ("internal", 2)]:
            trials = d[c + "_trial_numbers"].astype(int)
            retained = h[c + "_final_trials"].astype(int)
            if kind != "HFA" and not np.array_equal(trials, retained):
                raise ValueError("Stale trial selection")
            ti = np.array([list(trials).index(v) for v in retained], dtype=int)
            if not len(ti) or not len(ci):
                continue

            def emit(values, band, lo, hi, ptype, npoints):
                if values.shape != (len(ti), len(ci)):
                    raise ValueError("Unexpected feature dimensions")
                frames.append(
                    pd.DataFrame(
                        dict(
                            Subject=subject,
                            Site=site,
                            Electrode=np.tile(labels[ci], len(ti)),
                            ElectrodeIndex=np.tile(indices[ci] + 1, len(ti)),
                            Network=np.tile([nets[indices[i]] for i in ci], len(ti)),
                            Subnetwork=np.tile(
                                [subs.get(indices[i], "") for i in ci], len(ti)
                            ),
                            Condition=code,
                            Trial=np.repeat(retained, len(ci)),
                            Analysis=kind,
                            Frequency=band,
                            FreqMin=lo,
                            FreqMax=hi,
                            Power=values.ravel(),
                            PowerType=ptype,
                            Method=(suffix or "single") if kind == "FFT" else "",
                            HFABaseline="Common" if base == "recording" else "Trial",
                            MorletBaseline=(
                                {
                                    "recording": "Common",
                                    "trial": "Trial",
                                    "none": "None",
                                }.get(suffix, "")
                                if kind == "Morlet"
                                else ""
                            ),
                            ConditionMode=mode,
                            Replacement=(
                                "" if base == "recording" else base.split("_")[1]
                            ),
                            TimeStart=0,
                            TimeEnd=3,
                            NPoints=npoints,
                        )
                    )
                )

            if kind == "HFA":
                t = d["time"].ravel()
                mask = (t >= -1e-8) & (t <= 3 + 1e-8)
                if not mask.any() or t[0] > 1e-8 or t[-1] < 3 - 0.002:
                    raise ValueError("Incomplete HFA time window")
                emit(
                    d[c + "_hfa"][ti][:, ci][:, :, mask].mean(-1),
                    "HFA",
                    70,
                    160,
                    "HFA_ZScore",
                    int(mask.sum()),
                )
                continue
            f = d[c + "_frequencies"].ravel()
            key = "oscillatory" if kind == "IRASA" else "power"
            x = d[c + "_" + key][ti][:, ci]
            for band, lo, hi, closed in BANDS[
                : 3 if kind == "IRASA" else 4 if kind == "FFT" else 6
            ]:
                m = (f >= lo - 1e-9) & ((f <= hi + 1e-9) if closed else (f < hi - 1e-9))
                if not m.any():
                    continue
                if kind == "Morlet":
                    t = d[c + "_time"].ravel()
                    tm = (t >= -1e-8) & (t <= 3 + 1e-8)
                    if t[0] > 1e-8 or t[-1] < 3 - 1e-7:
                        raise ValueError("Incomplete Morlet time window")
                    valid = d[c + "_edge_valid"].astype(bool) & m[:, None] & tm[None, :]
                    if not valid.any():
                        continue
                    emit(
                        x[:, :, valid].mean(-1),
                        band,
                        lo,
                        hi,
                        "Morlet_RawPower",
                        int(valid.sum()),
                    )
                    if c + "_corrected_power" in d:
                        y = d[c + "_corrected_power"][ti][:, ci]
                        emit(
                            y[:, :, valid].mean(-1),
                            band,
                            lo,
                            hi,
                            "Morlet_Mean_dB",
                            int(valid.sum()),
                        )
                else:
                    y = x[:, :, m].mean(-1)
                    emit(
                        y,
                        band,
                        lo,
                        hi,
                        (
                            "IRASA_OscillatoryResidual"
                            if kind == "IRASA"
                            else "FFT_MeanPSD"
                        ),
                        int(m.sum()),
                    )
                    if kind == "FFT":
                        with np.errstate(divide="ignore", invalid="ignore"):
                            z = np.log10(np.where(y > 0, y, np.nan))
                        emit(z, band, lo, hi, "FFT_Log10MeanPSD", int(m.sum()))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
