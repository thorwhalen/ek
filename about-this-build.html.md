# About this build

This documentation was built on **2026-12-29 19:13 UTC** from commit 4a721eb on branch main, for **ek 0.1.27** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.27) is behind the latest release on PyPI (0.1.28): `pip install ek` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 4a721eb45738852384518d665940c0e83d5cacb5 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/ek         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/ek                                                                 |
| Run          | 52593697103                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 4a721eb45738852384518d665940c0e83d5cacb5 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.36  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme pydata_sphinx_theme) |
| accent        | #006d6b                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.1.28, newer than the documented version (0.1.27).

## Reproduce

```bash
git clone https://github.com/thorwhalen/ek && cd ek
git checkout 4a721eb45738852384518d665940c0e83d5cacb5
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
