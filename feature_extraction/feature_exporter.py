"""Export consolidated trial and electrode feature tables."""

import pandas as pd
import numpy as np


def save_features(root, frames):
    """Write consolidated trial-level and averaged feature tables."""
    if not frames:
        raise ValueError("No eligible features; existing outputs unchanged")
    data = pd.concat(frames, ignore_index=True)
    data["Power"] = data.Power.replace([np.inf, -np.inf], np.nan)
    keys = [c for c in data if c not in ("Power", "NPoints")]
    if data.duplicated(keys).any():
        raise ValueError("Duplicate feature identities")
    group = [c for c in keys if c != "Trial"]
    avg = (
        data.groupby(group, dropna=False, sort=False)
        .Power.agg(Power="mean", NTrials="count")
        .reset_index()
    )
    outputs = []
    for name, df in [("EEG_LME_Features", data), ("EEG_AvgTrial_Features", avg)]:
        if len(df) > 1048575:
            target = root / (name + ".csv")
            tmp = root / (name + ".tmp.csv")
            df.to_csv(tmp, index=False)
        else:
            target = root / (name + ".xlsx")
            tmp = root / (name + ".tmp.xlsx")
            with pd.ExcelWriter(tmp, engine="openpyxl") as w:
                df.to_excel(w, index=False, sheet_name="Features")
                s = w.sheets["Features"]
                s.freeze_panes = "A2"
                s.auto_filter.ref = s.dimensions
                from openpyxl.styles import Font, PatternFill

                for cell in s[1]:
                    cell.font = Font(bold=True, color="FFFFFF")
                    cell.fill = PatternFill("solid", fgColor="23465D")
                    s.column_dimensions[cell.column_letter].width = max(
                        14, len(str(cell.value)) + 3
                    )
        outputs.append((tmp, target))
    for tmp, target in outputs:
        tmp.replace(target)
    return [(str(target), len(df)) for (_, target), df in zip(outputs, (data, avg))]
