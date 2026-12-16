# Synthetic demonstration

The generator creates artificial MATLAB-format EEG in the project's expected input layout. It does not read or include patient data. A generated dataset contains a `SYNTHETIC_ONLY.txt` marker.

From the repository root:

```bash
python examples/generate_synthetic.py --output Synthetic_Data_small --subjects 1 --trials 5 --seed 42
python examples/generate_synthetic.py --output Synthetic_Data_full --subjects 6 --trials 30 --seed 42
```

Use either command; choose unused output names. The generator refuses to overwrite an existing directory. Each simulated subject has 16 channels, four channels per network, 1,000 Hz sampling, -2 to 4.999 s epochs, the requested number of trials **per condition**, and a separate baseline recording. The subjects begin at Calgary901. Noise is combined with designed 6 Hz (FPCN), 10 Hz (DMN), 20 Hz (DAN), 40 Hz (VAN) oscillations and broadband task activation. Theta/alpha are stronger for internal switching, beta/gamma for external switching, by construction.

Use the master launcher in the project root:

1. Signal processing: choose the generated data root. Select all desired subjects and enable HFA, FFT, IRASA and Morlet. Start with common recording baseline and separate conditions. Use 0–3 s for FFT/IRASA and the default Morlet output window.
2. Results: choose the same HFA configuration and the exact saved spectral methods/baseline. Begin with individual figures; add group figures with the larger dataset. Artificial trials are generated independently, but real-data exchangeability requires a study-specific assessment.
3. Features: select all available analyses and run. Check the consolidated trial and average-trial workbooks.
4. Statistics: use the larger dataset, select a matching power/configuration and network set. Inspect warnings and any failed fits; simulated data may produce boundary fits.
5. ML: choose the **trial** feature table, HFA or a different matching feature combination, and the desired network combination. Start with a simple fixed-parameter run without feature selection or resampling. The one-subject demo is not sufficient for across-subject validation. More subjects/trials are needed for more demanding inner validation schemes.

Generated data and all synthetic results are excluded from the release archive. Depending on subject count, number of trials, analyses, figures, permutations and model choices, the demo can consume substantial disk space and CPU time. These artificial signals demonstrate functionality; their separability and results do not represent clinical or patient performance.
