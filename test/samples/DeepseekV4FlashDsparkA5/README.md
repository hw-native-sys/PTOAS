# DeepSeek V4 Flash DSpark operators (A5)

Generated from all 32 non-draft runnable entry points under
`models/deepseek_v4_flash_dspark` at pypto-lib commit
`fcc141b7ac547259630e241a679d26fe31311eee`, using PyPTO commit
`508caf4e4f27190ce471e796028ea0eae3635843` and platform `a5`.

The original export contained 152 unique PTO families; 148 compiled with PTOAS
level 3 for A5. The four parse failures are listed in `../PYPTO_MODEL_COVERAGE.md`.
This directory now contains 147 families. On November 24, pypto-lib commit
`4e870b03` folded the standalone `prefill_idx_qr_rope` operation into
`prefill_idx_qr_proj_full` and `prefill_idx_qr_proj_tail`.

The projection entries are not verified A5 replacements. In the upstream PyPTO
API, `pl.cross_core_slot(local_slot_num=...)` is supported only on A2/A3; A5
requires omitting `local_slot_num`. The full scope passes it at line 508. The
tail scope at line 558 does not, but the projection-tail entry also invokes
`hadamard_quant`, which passes it at line 619. Both A5 entries therefore fail
before PTO generation. A2/A3 generated PTO only; those runs were not board tests.
