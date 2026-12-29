# About this build

This documentation was built on **2026-12-29 19:00 UTC** from commit 6885b59 on branch main, for **ek 0.1.27** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 6885b59d22b158d261004d3853d42b168024bd3f |
| Branch              | main                                     |
| Tags at this commit | 0.1.27                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/ek         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/ek                                                                 |
| Run          | 52591268630                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 3ffd656f0f84b49dea2a9af2738a61867bc6e325 (in the history of the built commit) |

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

Latest release: 0.1.27, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/ek && cd ek
git checkout 6885b59d22b158d261004d3853d42b168024bd3f
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
