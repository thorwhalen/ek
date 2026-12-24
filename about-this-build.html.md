# About this build

This documentation was built on **2026-12-24 08:33 UTC** from commit 36a488b on branch main, for **ek 0.1.25** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 36a488b820050936ee788c2d75cd3afa501c1e38 |
| Branch              | main                                     |
| Tags at this commit | 0.1.25                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/ek         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/ek                                                                 |
| Run          | 51546196310                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 625970e1b3610c24a2d0a411c317d224ddcdcfa7 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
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

Latest release: 0.1.25, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/ek && cd ek
git checkout 36a488b820050936ee788c2d75cd3afa501c1e38
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
