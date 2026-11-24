# Current VMIPAT registration and retirement queue

> 2026-11-18 更新：`pto.vmi.shuffle` 已删除；下文涉及该 op 的数量和状态仅为历史快照。当前删除范围与验证见 [shuffle 退役记录](vmipat-shuffle-retirement.md)。


Generated from current Python registration and build-recon ODS metadata. This is a registration inventory, not a legal-domain or end-to-end coverage certificate.

ODS roots: 126; registered roots: 100; generated signatures: 534952; owned roots: 64.

Non-owned roots below require either retirement, additional implementation, or alias/structural classification. A zero signature count does not establish missing lowering; default root/relation flags do not establish full-domain ownership.

| Root | Registered signatures | Default root | Generated relation |
|---|---:|---|---|
| `pto.vmi.bitcast` | 25949 | False | False |
| `pto.vmi.compress` | 175 | True | True |
| `pto.vmi.compress_store` | 175 | True | True |
| `pto.vmi.constant` | 2525 | False | True |
| `pto.vmi.deinterleave_load` | 172 | False | False |
| `pto.vmi.ensure_layout` | 0 | False | False |
| `pto.vmi.ensure_mask_granularity` | 434 | True | True |
| `pto.vmi.ensure_mask_layout` | 258 | True | True |
| `pto.vmi.expand_load` | 84 | True | True |
| `pto.vmi.extf` | 150 | False | True |
| `pto.vmi.extsi` | 54 | False | True |
| `pto.vmi.extui` | 54 | False | True |
| `pto.vmi.fptosi` | 3516 | False | True |
| `pto.vmi.fptoui` | 624 | False | True |
| `pto.vmi.gather` | 224 | True | True |
| `pto.vmi.group_broadcast_load` | 11616 | False | False |
| `pto.vmi.group_iota` | 810 | True | True |
| `pto.vmi.group_load` | 2217 | False | True |
| `pto.vmi.group_slot_load` | 768 | True | True |
| `pto.vmi.group_store` | 2896 | False | True |
| `pto.vmi.interleave_store` | 172 | False | False |
| `pto.vmi.iota` | 6426 | True | True |
| `pto.vmi.load` | 2419 | False | False |
| `pto.vmi.masked_load` | 700 | False | False |
| `pto.vmi.masked_store` | 1463 | False | False |
| `pto.vmi.pack` | 0 | False | False |
| `pto.vmi.pge` | 0 | False | False |
| `pto.vmi.plt` | 0 | False | False |
| `pto.vmi.pset` | 0 | False | False |
| `pto.vmi.scatter` | 420 | True | True |
| `pto.vmi.shuffle` | 289147 | False | True |
| `pto.vmi.sitofp` | 112 | False | True |
| `pto.vmi.store` | 1937 | False | False |
| `pto.vmi.stride_load` | 350 | False | False |
| `pto.vmi.stride_store` | 175 | False | True |
| `pto.vmi.truncf` | 1020 | False | True |
| `pto.vmi.trunci` | 935 | False | True |
| `pto.vmi.unpack` | 0 | False | False |
| `pto.vmi.vand` | 0 | False | False |
| `pto.vmi.vbrc` | 0 | False | False |
| `pto.vmi.vcadd` | 0 | False | False |
| `pto.vmi.vci` | 0 | False | False |
| `pto.vmi.vcmax` | 0 | False | False |
| `pto.vmi.vcmin` | 0 | False | False |
| `pto.vmi.vcmp` | 0 | False | False |
| `pto.vmi.vcmps` | 0 | False | False |
| `pto.vmi.vcvt` | 0 | False | False |
| `pto.vmi.vdintlv` | 354 | False | False |
| `pto.vmi.vexpdif` | 41 | False | False |
| `pto.vmi.vgather` | 0 | False | False |
| `pto.vmi.vgatherb` | 0 | False | False |
| `pto.vmi.vinterpret_cast` | 0 | False | False |
| `pto.vmi.vintlv` | 354 | False | False |
| `pto.vmi.vload` | 0 | False | False |
| `pto.vmi.vmull` | 18 | False | False |
| `pto.vmi.vnot` | 0 | False | False |
| `pto.vmi.vor` | 0 | False | False |
| `pto.vmi.vscatter` | 0 | False | False |
| `pto.vmi.vsel` | 0 | False | False |
| `pto.vmi.vsstb` | 0 | False | False |
| `pto.vmi.vstore` | 0 | False | False |
| `pto.vmi.vxor` | 0 | False | False |

Reproduce: `python3 tools/vmipat-gen/audit_registration.py --ods-json <build>/vmipat/PTOOps.json --output <inventory.json>`.

Retirement audit is in progress. For example, gather/scatter/iota still register old OneToNVMIRule patterns in VMIToVPTOPatternInternals7.cpp; their default flags must not be reported as deletion of old lowering.
