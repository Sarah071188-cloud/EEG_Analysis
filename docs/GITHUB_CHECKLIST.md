# GitHub publication checklist

The source package is designed to be easy to inspect and run, without redistributing recordings or generated results. It has not been published.

## Before uploading

- Keep the original working toolbox and all patient data backed up privately; use a **new** folder for the cleaned source archive.
- Confirm your institution and data-use agreements permit releasing the source code, including study-specific naming and baseline conventions. Review collaborator attribution and rights. Do not add patient data, screenshots of real results, electrode metadata, private paths or identifiable subject information to the repository or README.
- Choose a repository visibility and, after confirming rights, an appropriate license. No license has been assigned on your behalf. A public repository without a license does not automatically grant general reuse rights.
- Check `.gitignore`; it is a safeguard against accidental staging, not a security boundary. It does not remove files already tracked in Git. Keep all real recordings and results outside the repository.
- Review the README and methodology, including caveats about upstream preprocessing leakage, statistical assumptions and validation coverage.
- Run the unit tests and a small synthetic demo from a fresh extraction on your computer.

## Suggested repository metadata

- Repository name: `EEG-Analysis-Toolbox`
- Description: Modular Python toolbox for offline iEEG signal processing, network-level statistics, feature engineering and machine-learning classification of attention switching.
- Topics: `eeg`, `ieeg`, `neuroscience`, `signal-processing`, `time-frequency-analysis`, `machine-learning`, `scientific-python`.

## Local Git preparation (optional)

In a new, cleaned project folder, if Git is installed:

```bash
git init
git status --short --untracked-files=all
git add .
git diff --cached --stat
git diff --cached --name-only
```

Review every staged filename and make sure only source code and intentional documentation are present. If something sensitive is listed, remove it from staging and investigate before continuing. Do not initialize or push the original directory containing research outputs.

When you are satisfied with the review:

```bash
git commit -m "Initial research toolbox release"
```

Create an empty GitHub repository through your own account, preferably private until permissions are confirmed. GitHub will display commands to connect the local repository to its remote. Review your repository contents in the browser before changing its visibility. No remote or GitHub account is configured by this package.

## Explaining the project in an interview

Be ready to walk through the data flow, the difference between HFA and PSD, the purpose of IRASA and Morlet, the trial and subject units of analysis, how Strategy A differs from B, and why training-only balancing and subject isolation matter. Explain which parts of the workflow were your research methodology, which parts were translated or developed with coding assistance, and which validation checks you performed yourself. Present it as an offline research toolbox rather than a production-ready or clinically validated BCI product.
