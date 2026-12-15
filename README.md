# scared-contrib

Extensions for [SCAred](https://gitlab.com/eshard/scared), eShard's side-channel analysis library.
Not affiliated with eShard.

## Install

```
pip install git+https://github.com/batieman/scared-contrib.git
```

## Contents

- `preprocesses`: LMS filter, Wiener filter, LDA projection, scikit-learn transformer wrapper
- `analysis`: classifier-based profiled attacks, MBV reverse analysis
- `point_selectors`: leakage point selection from a reverse analysis
- `Shuffler`: random trace subsets of a trace header set
- `MultiDiscriminant`: run several discriminants in one attack

## Development

```
uv sync
uv run pytest
```
