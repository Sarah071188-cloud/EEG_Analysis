# EEG Analysis Toolbox

A modular Python research toolbox for offline intracranial EEG (iEEG/SEEG) analysis, statistical modeling, and machine-learning classification of internal versus external attention switching.

The project connects trial-level electrophysiological signal processing with functional brain network analysis. It provides five independently runnable interfaces and a compact master launcher, using NumPy, SciPy, MNE, PyRASA, statsmodels and scikit-learn.

**Research software, not a clinical diagnostic tool or real-time BCI.** No participant recordings, patient-derived outputs or trained models are distributed with this source package.

## What the toolbox does

| Module | Capabilities |
| --- | --- |
| Signal processing | HFA using bandpass filtering and Hilbert envelopes; FFT-based PSD (single periodogram, Welch, multitaper); IRASA (original, aperiodic and oscillatory components); Morlet time-frequency power |
| Results visualization | Individual and group comparisons, main networks and subnetworks, cluster-based permutation tests, high-resolution figures |
| Feature extraction | Trial-by-electrode features and condition-specific trial averages; consolidated Excel/CSV exports |
| Statistical analysis | Linear mixed-effects condition contrasts for each network and frequency band, adjusted means, boxplots and paired subject plots |
| Machine learning | Within-subject and across-subject classification; subject-wise validation, configurable feature selection, hyperparameter tuning and final-training balancing; network combination comparisons |

Network labels follow the study's Yeo-based assignment: frontoparietal control (FPCN), default mode (DMN), dorsal attention (DAN), and ventral attention (VAN), with supported subnetworks.

## Workflow

```mermaid
flowchart TD
    A[Preprocessed EEG and network labels] --> B[Load and validate trials]
    B --> C[HFA and responsive electrode selection]
    C --> D[FFT, IRASA, Morlet on retained raw EEG]
    C --> E[Saved HFA results]
    D --> F[Saved spectral results]
    E --> G[Figures and permutation tests]
    F --> G
    E --> H[Trial-level feature extraction]
    F --> H
    H --> I[Trial features]
    H --> J[Average-trial features]
    I --> K[Trial-level mixed models]
    J --> L[Average-trial mixed models]
    I --> M[Machine learning]
```

HFA is the upstream selection step in this study workflow. Compatible HFA results can be reused. FFT, IRASA and Morlet are calculated from the retained **original preprocessed EEG**, not from HFA z-scores. The signal-processing functions can also be called independently with correctly shaped EEG arrays.

## Installation

Use Python 3.10 or newer at the language level; actual supported versions depend on the installed scientific packages. The working user setup was exercised on Windows with Python 3.14. The original runtime dependency list is preserved.

From the extracted repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main_toolbox.py
```

On Linux/macOS, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. A graphical desktop and working Tkinter installation are required for the GUI. Check Tkinter with `python -m tkinter` using the chosen interpreter.

If the packages are already installed in an existing Python environment, use that interpreter instead; creating a new environment is optional. Install `scikit-learn` (import name `sklearn`) and `imbalanced-learn` (import name `imblearn`) using the same interpreter that launches the toolbox. The `setup_environment.py` script is an alternative installer for the runtime requirements.

The requirements file pins PyRASA 1.1.1, but is not a fully locked environment. Record installed versions with `python -m pip freeze` for reproducible research runs.

## Running the toolbox

```bash
python main_toolbox.py
```

The launcher opens one subtool at a time using the current Python interpreter. Once the tool finishes, review its results and close that subtool window to enable the next tool. The five modules are also directly accessible:

| Entry point | Use |
| --- | --- |
| `python main.py` | Select data directory, subjects, HFA configuration and spectral analyses |
| `python main_results.py` | Plot saved results and run cluster-based permutation tests |
| `python main_features.py` | Export consolidated trial and average-trial features |
| `python main_lme.py` | Fit network/frequency mixed-effects models |
| `python main_ml.py` | Evaluate classifiers from the trial-level feature workbook |

For signal analysis and results visualization, command-line options are also available via `python main.py --help` and `python main_results.py --help`.

### Input organization

Select the data root containing the subject directories, not an individual subject's `Analysis` folder. Example, using a **synthetic** subject identifier:

```text
Data_root/
└── Calgary901/
    └── Switching/
        ├── Pre-processed/
        │   ├── S901_Switching_preprocessed_data_ItoE_external_switching.mat
        │   ├── S901_Switching_preprocessed_data_EtoI_internal_switching.mat
        │   └── S901_Switching_preprocessed_data_baseline.mat
        └── Analysis/                                  # created by the toolbox
```

The MATLAB files contain a `data_preproc` structure with trial arrays, time vectors, sampling frequency, electrode labels, network labels, selected MATLAB trial numbers and trial/sample metadata. The loader follows the study-specific Calgary, CPMC and WashU file conventions, including condition/session-specific baselines where required. See [methodology and assumptions](docs/METHODS.md) before adapting to another dataset.

### Try it without patient data

Generate a small demonstration (new folder; the generator will not overwrite an existing folder):

```bash
python examples/generate_synthetic.py --output Synthetic_Data_small --subjects 1 --trials 5
```

Open the master toolbox and select `Synthetic_Data_small` as the data root. Choose subject Calgary901, enable HFA, FFT, IRASA and Morlet, and run the analysis. For visualization, choose the corresponding HFA baseline/condition configuration, FFT method, and Morlet baseline. Export features from the same directory afterwards.

For group-level analysis and across-subject ML, generate a larger dataset:

```bash
python examples/generate_synthetic.py --output Synthetic_Data_full --subjects 6 --trials 30 --seed 42
```

Use the five tools in the order shown above. Select all subjects during signal processing and the corresponding configurations in the remaining tools. Start with fixed classifier parameters, no feature selection and no balancing to check the ML workflow; add more complex settings after verifying trial counts. Six simulated subjects are enough to illustrate some across-subject workflows, not all nested tuning combinations. See [the example guide](examples/README.md).

### Feature outputs

Both files are written to the data root:

| File | Observation unit |
| --- | --- |
| `EEG_LME_Features.xlsx` | Subject × electrode × condition × trial × analysis/frequency/configuration |
| `EEG_AvgTrial_Features.xlsx` | Same grouping, averaging over trials within each subject/electrode/condition/configuration |

CSV is used instead if the corresponding table exceeds Excel's row limit. Select the correct, latest output from the run. Condition **1** = switch to external, **2** = switch to internal. Records include `Subject`, `Site`, `Electrode`, `ElectrodeIndex`, `Network`, `Subnetwork`, `Condition`, `Trial` (trial file), `Analysis`, `Frequency`, `Power`, `PowerType` and processing metadata; averaged records include `NTrials`.

The `Power` field stores the selected feature value (not always physical power units). Do not pool different analysis configurations or power types as though they were interchangeable. The current exporter assumes 0–3 s and default HFA frequency bounds in its metadata; use the matching settings when producing tables for modeling.

### Machine-learning evaluation

Select the trial-level workbook, an analysis (HFA, FFT, IRASA, Morlet) or one HFA-plus-other combination, its matching power/configuration settings and one or more of the 15 possible main-network combinations. Each trial becomes a row after averaging retained electrodes within the chosen networks.

Classifiers: support vector machine (SVM), random forest (RF), k-nearest neighbors (KNN), linear discriminant analysis (LDA) and logistic regression (LR).

- **Within subject:** k-fold or hold-out, with optional stratification. Separate inner validation can select features and tune models.
- **Across subject – A (LOSO with subject-wise hold-out):** leave one subject out for final testing; split the remaining subjects into a development-training subset and an intermediate test subset (default 70/30). Inner LOSO selects features in development training only. Refit on that training subset and evaluate intermediate and outer subjects separately.
- **Across subject – B (nested LOSO):** leave one subject out; use all remaining subjects for development, inner LOSO feature selection and final training. Evaluate the outer subject only.

Ranking, consensus feature selection, grid/randomized hyperparameter search and balancing can be enabled independently. Optional resampling (including SMOTE) happens only after selection/tuning and only on final training feature vectors. Stratified group hold-out approximates class proportions while preserving subject boundaries. Use the common-subject/trial mode to compare network combinations on the same cohort and seeded partitions.

Accuracy, balanced accuracy, MCC, F1, sensitivity, specificity and confusion counts are exported. Internal is the positive class. See [methodology and limitations](docs/METHODS.md) for important upstream leakage and validation considerations.

### Other outputs

- `<subject>/Switching/Analysis/`: compressed NumPy result archives (`.npz`), HFA configuration and responsive-electrode metadata.
- `Figures/`: individual/group main-network and subnetwork figures; statistical arrays and cluster CSV files when eligible tests run.
- `LME_Results/<timestamp>/`: model summaries, fixed effects, condition contrasts, estimated means, boxplots, paired plots and fitted model files.
- `ML_Results/<timestamp>/`: eligibility, trial counts, split membership, feature rankings, consensus, hyperparameters, balancing audit, predictions, metrics, plots and optional saved models.
- `logs/`: local timestamped execution logs.

Inspect warnings, fit diagnostics, skipped tests and ML `Errors.csv` even when the GUI reports completion. Back up existing outputs before rerunning with the same filenames.

## Repository layout

```text
main_toolbox.py          # master Tkinter launcher
main.py                 # signal analysis entry point
main_results.py         # result visualization and CBPT
main_features.py        # feature export
main_lme.py             # linear mixed-effects modeling
main_ml.py              # machine-learning interface
config.py               # study defaults
data_processing/        # loading, validation, trial/network selection
signal_processing/      # HFA, FFT, IRASA, Morlet, analysis pipeline
visualization/          # figures and saved-result readers
feature_extraction/     # feature computation and consolidated export
statistical_analysis/   # cluster tests and mixed models
machine_learning/       # data preparation, splits, models, selection, evaluation
gui/                    # Tkinter interfaces and launcher
utils/                  # logging
examples/               # synthetic MATLAB EEG generator
tests/                  # deterministic core unit tests
docs/                   # methodology and release checklist
```

Core functions are separated from interface code where practical. The launcher, analysis pipeline and ML pipeline coordinate their respective workflows; the underlying signal processing and model helpers remain reusable.

## Tests and validation

Run from the repository root with the chosen Python interpreter:

```bash
python -m unittest discover -s tests -v
```

The seven included tests cover synthetic MAT loading, network selection, time windows, three PSD methods, HFA bootstrap repeatability, Morlet baseline-ratio arithmetic and grouped split isolation. The tests use the standard-library `unittest`; pytest is not required.

All seven tests passed during final packaging (Python 3.12.16). A separate smoke test generated one subject (five trials per condition), ran HFA and FFT, and exported 1,440 trial-feature rows and 288 average-trial rows with no extraction errors. The smoke test retained all 16 simulated electrodes. The project owner also completed an earlier Windows Python 3.14 workflow check with generated EEG and reported that all five tools worked. These checks establish basic functionality, not complete numerical equivalence, clinical validity or exhaustive coverage. The full GUI and all scientific modes were not independently rerun during final packaging.

## Research scope and responsible use

This is an offline, study-specific research pipeline for preprocessed iEEG; it does not acquire data, provide automatic clinical interpretation or implement real-time neurofeedback. HFA selection and condition-specific baselines may have used all available trials before the ML split. Thus subject-isolated downstream validation is not proof of leakage-free prospective decoding.

See [methodology and assumptions](docs/METHODS.md) for the calculations, output definitions and limitations, and [the publication checklist](docs/GITHUB_CHECKLIST.md) before making a repository public.

No distribution license has been selected in this package. Confirm ownership, institutional permissions and appropriate attribution before public release.
