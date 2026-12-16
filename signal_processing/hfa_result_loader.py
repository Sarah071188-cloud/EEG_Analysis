"""Load only downstream selection metadata from compatible HFA archives."""

import json
import numpy as np
from config import DEFAULTS


def load_hfa_results(directory, prefix, config, external, internal, indices):
    """Read cached HFA results if compatible with the requested analysis."""
    try:
        saved = json.loads((directory / (prefix + "_configuration.json")).read_text())
        expected = DEFAULTS | {
            k: config[k]
            for k in ("baseline_mode", "condition_mode", "replacement")
            if k in config
        }
        if (
            config.get("random_seed") is not None
            and saved.get("random_seed") != config["random_seed"]
        ):
            return None
        for k, v in expected.items():
            if k == "replacement" and config["baseline_mode"] == "recording":
                continue
            if json.dumps(saved.get(k)) != json.dumps(v):
                return None
        with np.load(directory / (prefix + ".npz"), allow_pickle=False) as archive:
            keys = [
                "final_indices",
                "channel_indices",
                "channel_labels",
                "external_final_trials",
                "internal_final_trials",
                "external_trial_numbers",
                "internal_trial_numbers",
            ]
            result = {k: archive[k] for k in keys}
        if not np.array_equal(result["channel_indices"], indices) or not np.array_equal(
            result["channel_labels"], np.asarray(external["label"])[indices]
        ):
            return None
        final = result["final_indices"]
        if not np.isin(final, indices).all() or len(np.unique(final)) != len(final):
            return None
        for d in (external, internal):
            c = d["condition"]
            retained = result[c + "_final_trials"]
            if (
                not np.array_equal(result[c + "_trial_numbers"], d["trial_numbers"])
                or not np.isin(retained, d["trial_numbers"]).all()
                or len(np.unique(retained)) != len(retained)
            ):
                return None
        return result
    except (OSError, ValueError, KeyError, TypeError):
        return None
