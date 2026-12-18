# About this build

This documentation was built on **2026-12-18 15:09 UTC** from commit 6495770 on branch main, for **ek 0.1.21** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 6495770ce88243c9bc06fc3081e71ca4480ea8e5 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/ek         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/ek                                                                 |
| Run          | 50322774469                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 6495770ce88243c9bc06fc3081e71ca4480ea8e5 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.26  |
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

Latest release: 0.1.21, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/ek && cd ek
git checkout 6495770ce88243c9bc06fc3081e71ca4480ea8e5
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
