# PyPTO model PTO coverage

This inventory lists the PyPTO model kernel samples currently checked in.
See each sample README for its pypto-lib and PyPTO revisions.

The sample set contains one PTOAS-compilable representative per generated
kernel family. Repeated per-layer/per-rank files such as `foo_0.pto` are omitted
when the export also contains the unsuffixed `foo.pto`. Draft files are omitted,
matching pypto-lib CI.

| pypto-lib model | PTOAS sample coverage | Arch | Included families |
| --- | --- | --- | ---: |
| `qwen3_14b` | `Qwen3_14BDecodeA3`, `Qwen3_14BPrefillA3` | A3 | 19 + 21 |
| `qwen3_32b` | `Qwen3DecodeA3` | A3 | 14 |
| `qwen3_32b` | `Qwen3DecodeA5`, `Qwen3_32BDecode4DA5` | A5 | 14 + 17 |

The A5 `qwen` group discovers 31 checked-in PTO cases. The A3 `qwen`
group discovers 54, including 14 in `Qwen3DecodeA3`.

The legacy DeepSeek samples have been removed. Updated DeepSeek V4.1 A5
samples and board goldens are not part of this inventory yet.

Board results use `SampleName/testcase` identifiers so identically named
kernels from different model versions remain distinguishable. Passing cases
without an independent CPU oracle are still reported as `OK`, with
`validation=determinism-only` in the result metadata; the runner summary keeps
separate independent-golden and determinism-only counts.
