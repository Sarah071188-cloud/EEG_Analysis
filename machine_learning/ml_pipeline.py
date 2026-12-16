"""Coordinate network-level classification experiments."""

from machine_learning.ml_networks import prepare_networks, run_networks


class EEGMLPipeline:
    """Store experiment settings and delegate preparation and evaluation."""

    def __init__(self, selections: dict):
        self.selections = dict(selections)

    def prepare(self, data, names, common=False, subjects=None):
        """Prepare trial datasets using the existing eligibility rules."""
        return prepare_networks(data, self.selections, names, common, subjects)

    def run(self, datasets, root, config: dict, log=print, cancel=None):
        """Execute the existing network classification workflow."""
        return run_networks(datasets, root, self.selections, config, log, cancel)
