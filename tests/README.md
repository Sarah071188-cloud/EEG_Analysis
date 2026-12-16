# Unit tests

From the project root, with the runtime dependencies installed:

```bash
python -m unittest discover -s tests -v
```

The seven deterministic tests in `test_toolbox.py` exercise MAT roundtrip and validation, network mapping, time selection, FFT peaks with three methods, reproducible HFA bootstrap, Morlet baseline-ratio arithmetic, and subject-disjoint LOSO splitting. The synthetic MAT roundtrip uses a temporary directory.

The suite uses Python's standard `unittest`. A passing run is a basic regression check, not exhaustive numerical validation or a GUI test. For end-to-end workflow checks, follow the example guide.
