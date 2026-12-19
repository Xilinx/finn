# FINN Coding Rules

Coding rules for FINN and, for what all sources share, its kernel library.

The SystemVerilog, C++ and HLS rules (`style_sv.md`, `style_cpp.md`,
`style_hls.md`) are the kernel library's, in the
[`rules/`](https://github.com/Xilinx/finn-hlslib/blob/finnlib/rules/README.md) of finn-hlslib's `finnlib` branch. They apply
to FINN's sources of these languages too: its generated wrappers and `finn_xsi`.

| File | Scope | Content |
|---|---|---|
| [`style_common.md`](style_common.md) | all sources | file headers and licenses, comments, deviations, domain abbreviations |
| [`style_python.md`](style_python.md) | `*.py` | Python formatting and linting, naming, docstrings, type hints, errors |
| [`patterns_finn.md`](patterns_finn.md) | FINN sources and tests | node attributes, custom op hierarchy, transformations, analysis passes, tests |

Each file declares its scope in a `paths:` frontmatter block. Tools that apply
rules by path, such as Claude Code, can use this directory directly, e.g. by
linking it as `.claude/rules`.

Formatting of Python code is enforced by the pre-commit hooks
(`.pre-commit-config.yaml`); everything else is checked in code review. When in
doubt, follow the patterns of the surrounding code and ask during review.
