# Scientific methodology and assumptions

This document describes the implementation in the packaged source, not a new analysis protocol. The existing calculations and parameters are unchanged. Confirm the study protocol, units, baseline conventions, selected electrode population and statistical assumptions before interpreting real-data results.

## 1. Input and workflow

- The expected input is already preprocessed EEG, organized as channels × samples per trial in a MATLAB `data_preproc` structure. The functions for spectral computation accept trials × channels × samples arrays.
- Sampling frequency comes from the recording metadata. The data extractor can reconstruct minor regular time-vector discrepancies using that frequency; it does not resample the recorded EEG to repair a major mismatch.
- Channels have network/subnetwork assignments, and selected trials use MATLAB's one-based trial numbers. The main four networks are FPCN, DMN, DAN and VAN; other assignments may be excluded.
- Keep the original MATLAB files and generated analysis files separate. Check sampling frequency, trial identity, channel identity, matching time grids and the retained-electrode report.
- The path and baseline rules are deliberately dataset-specific: the file loader handles Calgary/CPMC/WashU directories and a special numeric subject rule. Review `data_processing/file_path_loader.py`, `config.py` and the baseline logic before reusing this software or distributing those study-specific conventions.

## 2. Signal processing

### HFA

By default, 70–160 Hz is divided into 10 Hz bins. Each bin is filtered with a Butterworth bandpass (order 4) and zero-phase SOS filtering. The absolute Hilbert transform yields an amplitude envelope. Baseline bootstrap statistics normalize each frequency-bin envelope; the z-scores are then averaged across HFA bins.

Default parameters: 1,000 bootstrap iterations, 200 samples in each bootstrap mean, recording-baseline block size 10 samples, z threshold 1.96 and response duration 50 ms. The bootstrap SD is the SD of sampled means, not the raw amplitude SD. The normalized quantity is therefore not conventional raw power.

Common recording baselines use the recording/site/session logic; the trial-baseline mode samples pooled pre-cue amplitudes (−0.300 to −0.050 s), optionally with or without replacement. Separate vs. combined processing changes the baseline pooling where applicable and the responsive-electrode criterion. A duration threshold and subsequent channel/trial artifact thresholds identify the retained population. Use the HFA configuration JSON and responsive-electrode JSON when interpreting the result. The optional `--hfa-seed 42` fixes the bootstrap random seed for reproducible runs; without a seed, bootstrap results can differ.

### FFT and IRASA

Spectral analysis takes the retained preprocessed EEG, not the HFA-normalized output. The default task interval is [0, 3) s. FFT estimates one-sided PSD in input units squared/Hz using single periodogram, Welch, or averaged DPSS multitaper estimates. Padding refines the sampled frequency grid but does not increase intrinsic spectral resolution.

IRASA uses PyRASA and reciprocal non-integer resampling to separate an aperiodic spectrum from the original spectrum and calculate an oscillatory residual. The default band is 3–30 Hz; the default h-factor range is 1.10–1.90 in 0.05 increments. The oscillatory residual can be signed and should not be blindly log-transformed. Both native and external segment configurations are supported.

### Morlet

By default, the transform uses 48 logarithmically spaced frequencies from 1–150 Hz, with cycles increasing from 2 to 12. The transform uses each **entire available epoch** for convolution before selecting the requested output time grid (default −0.2 to 3 s at 0.05 s spacing). Actual endpoint availability depends on the time vector (e.g., a 7,000-sample epoch beginning at −2 s at 1,000 Hz ends at 4.999 s). A requested output endpoint cannot exceed the available samples.

The edge-valid mask describes whether full real-data wavelet support is available at each output frequency/time bin. Raw power is preserved. Where selected, common or trial baseline correction uses 10 × log10(power/reference mean power), rather than a z-score. The GUI exposes baseline and output settings.

## 3. Cluster-based permutation tests (CBPT)

The results workflow averages retained electrodes within each network. Individual inference uses trials as observations; group inference averages trials first and uses subjects as observations. The group analysis uses subjects having both conditions for that network. HFA and Morlet tests are restricted to 0–3 s; displayed/saved descriptive axes may extend outside this window.

The tests use two-sided max-cluster-mass statistics with 1D or 2D nearest-neighbor adjacency, a nominal cluster-forming alpha of 0.05, 5,000 permutations by default, and condition-label exchange within subject for paired observations. The GUI can use either a paired t statistic or pooled-variance independent t statistic for group-level inference, **while still swapping the paired condition labels within subjects**. Choosing an independent statistic does not turn these observations into independent samples. Individual trials are shuffled across conditions only when the user confirms that they are exchangeable; session-confounded conditions may violate this assumption. The current code does not implement session-blocked permutations.

By design, the cluster correction is within each tested axis or time-frequency grid, not across networks, subnetworks, spectral components, analysis types or figures. Interpret multiple exploratory comparisons accordingly. With fewer than five observations per condition, no valid points, disabled testing or unconfirmed trial exchangeability, the results workflow may save descriptive figures without inferential testing. Check the cluster CSV, mask, counts and status rather than inferring significance from a plot alone.

## 4. Feature extraction

The feature extractor requires the corresponding HFA archive and responsive-electrode JSON, and checks matching retained channels and trial identities for the other analyses.

| Frequency name | Range (Hz) | Exported analysis |
| --- | --- | --- |
| HFA | 70–160 (default HFA filter settings) | HFA |
| Theta | [4, 8) | FFT, IRASA, Morlet |
| Alpha | [8, 13) | FFT, IRASA, Morlet |
| Beta | [13, 30) | FFT, IRASA, Morlet |
| LowGamma50 | [31, 50] | FFT, Morlet |
| LowGamma75 | [31, 75) | Morlet |
| HighGamma | [75, 150] | Morlet |

Bracket notation denotes inclusive/exclusive endpoints. Notice the intentional 30–31 Hz gap and that the two low-gamma definitions overlap; these are distinct feature definitions, not independent physiological categories. IRASA exports only the available oscillatory residual in theta, alpha and beta; gamma is not exported. HFA is a separate broadband amplitude-derived feature.

- HFA: average of saved HFA z-scores over 0–3 s.
- FFT: arithmetic mean of available PSD bins in each band and log10 of that mean for positive values.
- IRASA: arithmetic mean of available oscillatory residual bins.
- Morlet: mean across valid time-frequency points in the band and 0–3 s, in raw power and, when available, mean dB.

The exporter averages over available discrete bins, not an integral or bandwidth-normalized continuous estimate. Partial frequency coverage can yield a feature even if an entire nominal band is not covered. Verify coverage (including `NPoints` in the trial file) before pooling configurations. The current export metadata fixes HFA band bounds and the task window to their default values even when upstream settings are customized. This documented constraint is retained intentionally rather than silently modifying existing scientific code.

## 5. Linear mixed-effects models

A separate model fits each selected network × frequency for a single analysis/power configuration. The data level is either trial or average trial.

Fixed effects: `Power ~ Internal`, with categorical Site added if more than one site is represented. `Internal = 1` represents switch to internal, and 0 represents switch to external. Random effects: subject intercept and electrode-within-subject variance component; trial-level models also add trial-within-subject variance components. Trial identities include condition.

The model uses REML and the asymptotic two-sided Wald z test, not the same small-sample degrees-of-freedom procedures as R lmerTest. It keeps paired eligible subjects and defaults to a minimum of five. Numeric subject IDs should be unique across sites. Positive beta indicates higher modeled values for the internal condition. Adjusted means weight represented sites equally. Optional FDR or Holm correction is applied within the main-network and subnetwork testing families separately; no correction is also available.

Check `Reliable`, `Converged`, `Boundary`, `Warnings` and `Error` in the saved contrasts. Boundary or singular fits, small samples, misspecification and repeated-trial dependence can make inference unreliable. The paired line plots show descriptive subject means and do not replace the model.

## 6. Machine learning

One trial is one observation. The feature matrix is created by averaging retained electrodes for each selected network × analysis × frequency and matching trial identities. Incomplete selected feature vectors and subjects without both conditions are excluded. If all four networks are required, choose the four-network combination. When comparing several combinations, the common cohort option intersects complete trial identities and sorts rows before seeded splitting. Subjects and trials can otherwise differ across combinations.

### Validation strategies

```mermaid
flowchart TD
    A[All eligible subjects] --> B[Outer leave-one-subject-out]
    B --> T[Outer test subject]
    B --> D[Remaining subjects]
    D --> C{Evaluation strategy}
    C -->|A| E[Development training subjects]
    C -->|A| I[Intermediate test subjects]
    C -->|B| F[All remaining subjects for training]
    E --> G[Inner LOSO feature selection and optional nested tuning]
    F --> G
    G --> H[Consensus features and selected hyperparameters]
    H --> J[Fit scaler on original training set]
    J --> K[Optional training-only balancing]
    K --> L[Fit final classifier]
    L --> M[Predict outer held-out subject]
    T --> M
    L --> N[Strategy A only: predict intermediate subjects]
    I --> N
```

Strategy A splits the remaining subjects by group, default 70% development training and 30% intermediate evaluation; the exact percentage of trials may differ. Strategy B trains on all remaining subjects. In neither strategy is the outer test subject used for feature selection, model tuning, scaler fitting or synthetic resampling. Within-subject evaluation uses k-fold or hold-out trial partitions instead.

Feature selection may be disabled, or use RF importance, validation RF permutation importance, mutual information, an mRMR-style relevance/redundancy heuristic, or sequential forward selection. Consensus can use mean rank (rank 1 best), selection frequency, mean importance or a hybrid. Subset size evaluation is optional; selected sets may differ across outer folds. The mRMR method uses mutual information relevance and absolute-correlation redundancy, not exact mutual-information redundancy.

Hyperparameter settings are fixed or selected from predefined grid/randomized candidates. During tuning, selection is repeated in tuning-training subpartitions, and scaling is fit on those partitions. Final scaling is fitted to original training data before optional resampling. Class weighting is supported for SVM, RF and LR. SMOTE and other samplers are not applied during feature selection or tuning, nor to intermediate or outer test trials. Consequently, tuning on unbalanced data need not optimize the final balanced fit. SMOTE generates synthetic feature vectors, not EEG recordings.

Accuracy and balanced accuracy, MCC, F1 and class-specific sensitivity/specificity are reported with internal condition (2) as positive. Subject-average summaries and pooled-trial summaries answer different questions; repeated intermediate predictions in Strategy A are not independent. Interpret results with the audit counts, excluded cases and `Errors.csv`. Small sample counts and many features may yield unstable estimates.

### Essential limitation: preprocessing leakage

Downstream training/test partitions are disjoint at the chosen unit, but HFA responsive-electrode selection and condition-dependent or pooled baselines may have used trial labels and observations before splitting. **This is not a guarantee of leakage-free end-to-end decoding.** For prospective subject-independent prediction, upstream selection/normalization must be label-independent or refit using training-only data, with a valid procedure for an unseen participant. Random trial splits within subject do not establish session independence. Model comparisons across different cohorts cannot isolate effects of network features.

## 7. Interpretation and verification

The toolbox is an offline exploratory research implementation. The included unit tests and synthetic demonstration are meant to identify basic implementation problems; they do not independently validate all statistical assumptions, establish clinical performance, or reproduce the original published findings. Before using real data for publication, compare representative numerical outputs with trusted reference calculations and verify every analysis configuration.
