# VMIPAT memory 批量迁移验收状态

本记录区分 Python 图、默认接入、原生验收，不能用规则数代表完整迁移。
M1 源码统计来自实际 Registry 与 DEFAULT_PATTERN_IDS；完整签名工作记录为
`.scratch/memory-current-domain.json`。M2 indexed memory 由另一任务负责。

| Python 模块 | 已生成图 | 默认 ID 集合包含 |
|---|---:|---:|
| memory_basic | 5326 | 0 |
| memory_deinterleaved | 1887 | 0 |
| group_load | 1766 | 1616 |
| group_store | 2896 | 1043 |
| group_slot_load | 768 | 768 |
| group_broadcast_load | 11616 | 0 |

默认集合来自当前源码，不代表正在构建的二进制已包含最新图。
group_load 当前150条非默认图为tf32/f8E8M0后端缺口；其余非默认图仍需按类型、分布和地址合同做后端/默认验收，不能误记成缺少pattern。下文各旧批次数字为历史证据，最新冻结状态见末节。

## 本批次实际完成的实现

- group_slot_load slots8：逐元素BRC读取、明确lane mask/vsel合并；
  slots1保留按行标量读取。400图物理verifier通过，独立坐标400案例通过。
- group_load F1：aligned vlds和unaligned vldas/vldus并列；F2逐行重启
  stream状态，声明每行offset+group*row_stride读取范围；F3/F4直接块读
  要求地址证明aligned32，非对齐/未知地址使用逐元素BRC和显式lane合并。
  1283图物理verifier通过，F2坐标375案例、F3/F4标量坐标9案例通过。
- 短D2/D4 store：628图，vintlv恢复连续顺序、有效数量控制vstus/vstas；
  禁止用忽略predicate的vstsx2限制短写。永久坐标检查1884案例通过。
- lane_stride masked_store：441图，较宽物理predicate与有效前缀pand后
  PK/PK4；永久坐标检查30492案例通过。
- D2/D4 masked_store：672图，数据vintlv与mask pintlv同步，尾部pand后
  普通vsts；永久坐标检查46464案例通过。

永久检查位于`test/lit/vmi_new/Inputs/check_vmipat_{partial_stores,
masked_lane_stores,masked_channel_stores}.py`，由对应lit调用。
这些解释实际生成图的地址/有效值/mask/flush关系；不是硬件时序模型。

## 已执行的集成证据与限制

Build7新链接pto-test-opt上的16项严格memory/bridge lit全部通过，日志
`.scratch/memory-native-build7-lit.log`。涵盖基础memory、D部分读取、
原始groupstore/slot、ReadEnvelope正反范围/loop/警告策略和bridge清理。
**随后新增的F1/F2/F3/F4安全分支、slots8标量合并、短D store和masked
store不属于这16项通过证据。** 新增端到端lit目前仅解析通过，等待下一生成。

实际生成的物理图另做LLVM导出：9个slots8标量图、10个F2 stream图、
23个短D store图、3个块读取标量图、18个masked store图通过。
这些是后端可表达性证据，不替代layout assignment或设备数值验收。

## 下一批验收与真实剩余域

先执行新增group_load_stream/affine/affine_policy/unaligned_blocks、
group_slot_load_scalar_packet、memory_partial_deinterleaved_store、
memory_masked_lane_stride、memory_masked_channels的严格lit；同步更新
旧vsldb指令断言，保留其语义覆盖。读取范围不足、负地址、溢出必须拒绝。

仍需核对：未对齐D读取、非连续地址的masked-store可执行合同、group
内其他合法布局组合，以及各低精度payload后端。旧表masked_load只列C，
不能凭mask/value arity有效就宣称非C masked_load原来可执行。
普通memory6593图尚未默认接入。完成默认路径、跨op和数值验证前，不能
删除旧memory layout/lowering；也不能把默认ID集合当作验收成功。

## Group memory 完整族补充（2026-11-09）

- `group_store.py` 当前1965图：169条C/D2 full安全stream、169条显式
  每行对齐的direct候选，以及新增432条slots8逐点写入候选。
  direct要求destination+offset aligned32且row_stride常量为32/elementBytes
  的整数倍；stream不依赖行对齐。slots8逐点方案明确选择group*lane_stride，
  再1PT写入，因此涵盖审计中77条缺失signature及非单位row_stride。
- `group_broadcast_load.py` 11616图覆盖C/LS/D/BD、ptr与可表达identity memref。
  每组仅一次BRC读取；结果用显式位置mask合并。每组带仿射ReadEnvelope，
  readBytes=logicalBytes=elementBytes，blockBytes=0（精确读取无块取整）。
- 永久生成图检查：full store169/845，packet store432/1728，broadcast
  load11616/34848通过；分别核对有序精确写入/每行flush、无效lane毒值、
  精确读取和有效目标lane。全部1965+11616物理图verifier通过。
- 55条实际新store图(ui8/f16/f32)成功导出LLVM，文件
  `.scratch/group-store-new-backend.pto/.ll`。这不替代默认入口、layout
  assignment或设备数值验收。新严格lit仍待生成与链接；既有C/D2 lit的
  direct指令断言需要用最新真实输出更新。未删除legacy路径。

补充验证：full store检查现覆盖338图/1352案例（含direct地址条件与数据顺序）；
broadcast load33条ui8/f16/f32真实图LLVM导出通过。初次scratch封装缺少
vecscope、随后嵌套module导致intrinsic符号不可见，修正测试封装后通过。
aligned direct与stream候选存在匹配重叠；新增aligned_candidates测试，
仍等待共享selector接通，不能据此宣称默认候选选择已完成。

非对齐D读取补充：memory_deinterleaved现1843图，新增576条D2/D4读取。
显式连续vldus状态递推，再vdintlv分离channel；N1保留精确BRC。
短向量可能读取额外物理字节，ReadEnvelope如实声明整块数量和32B取整。
永久检查576/1728通过，1843物理图verifier通过；新增padding充足/不足
的load→store完整链路lit待新构建执行，不能把图检查等同端到端验收。

完整D非对齐写入补充：新增44条full D2/D4 stream store，模块现1887图。
D2按channel bank配对再vintlv；D4两级交织。全部1887物理图通过，永久
store检查扩大到672图/2016案例，覆盖短写与全块写的精确地址、payload
与flush。36条新channel读取图、4条全块写图导出LLVM通过，均为实际生成
图，使用合法vecscope。新增channel_stream_store完整链路lit解析通过。
此批完成时主任务开始build9快照，44条store是否包含须查生成目录；未
把后端图导出计为默认layout+lowering通过。

channel stream进一步逐类型验证：25种storage元素各一条真实D2/N8图，23种
LLVM导出通过；tf32、f8E8M0在physical vldus合法化失败。逐项诊断与输入
位于`.scratch/channel-all-types-backend.json`、`channel-type-*.pto`。
覆盖包含hif8x2、bf16x2、fp4x2；这证明该读取形态的逐类型后端边界，
不证明每种layout/N组合的默认链路闭合。两种失败类型不能默认算作可执行。

两种失败元素的unsigned transport试验未闭合：tf32的castptr被verifier
拒绝；f8E8M0删除语义类型后可导出，但保留输入输出bitcast的真实语义
类型会使ptoas后端SIGSEGV，pto-test-opt解析/验证通过。复现保留于
`.scratch/channel-raw-f8E8M0.pto`及`channel-raw-f8E8M0-result.json`。
不能通过删除语义payload的试验把它记作可执行支持。

崩溃进一步缩小至`.scratch/f8e8m0-minimal-bitcast.pto`：ui8物理vreg参数
经f8E8M0再回ui8并store；不含load/stream/castptr。解析验证成功，LLVM
导出exit -11。gdb回溯在MLIR19 TypeToLLVMIRTranslatorImpl::translateType，
因此不是新channel地址图特有失败；共享后端修复由主任务负责。

## stride_load 尚未闭合的地址合同

实际严格入口`.scratch/stride-offset1.pto`成功降低到
`.scratch/stride-offset1.mlir`，f32 offset1仍发射vsldb，地址只偏移4B。
ISA `03-vector-load-store.md`的vsldb约束要求有效地址32B对齐；现175条
stride_load图没有该证明。其mask关闭整个块且禁止该块访问/异常，不能
用无条件stream读取全部块作为修复。共享条件数据流或明确对齐合同尚待
落地，这些图不能以“能够降低”为理由标为语义验收通过。

slots8旧77项缺失签名逐项对账：77/77已匹配Registry，包含IdentityMemRefSpec。明细`.scratch/group-store-slots-gap-closure.json`。实际G4/slots8/LS4物理图逐25种元素LLVM导出：23通过，tf32和f8E8M0在vsts合法化失败，记录`group-point-all-types-backend.json`。规则存在不代表默认assignment与后端验收闭合。

### Cross-op acceptance queued after build9

`test/lit/vmi_new/vmi_vmipat_memory_compute_chains.pto` now connects actual grouped reads and scalar-per-group broadcast through `vadd` to unaligned grouped stores, plus D4 stream loads through `vadd` to stream stores. Both use strict VMIPAT root selection, layout assignment and Error read-safety policy; final checks reject residual VMI, lowering bridges and candidate-selection attributes. Current `pto-test-opt ... -o /dev/null` passes parsing and verification only. Full native RUN awaits regenerated sources including the 44 full channel stores added after build9 snapshot; it is not yet an end-to-end pass.

Stride_load safety delta: all175 candidates now require source,offset aligned32; independent Registry assertion PASS175; whole memory_basic graph generation and physical verifier PASS5326. New vmi_vmipat_stride_load_alignment_invalid.pto parses/verifies but expected strict rejection awaits next generator snapshot. Logical verifier unchanged; unaligned masked semantics remain unresolved (not closed by guard).
Installed CANN9.2 evidence vsstb: asc/include/c_api/reg_compute/reg_store.h:888+ names API asc_storealign with dst_align32b; asc/impl/c_api/instr_impl/npu_arch_3510/vector_datamove_impl/reg_store/asc_storealign_impl.h:1848-1855 forwards that pointer directly to vsstb. This supports aligned API contract, not a hardware simulation result. Parent notified.

Group blockstore closure increment: guarded directvsstb destination,offset aligned32 (installed CANN asc_storealign API contract); stride_store175 likewise guarded. Added63 generic block_stream alternatives, explicit vci->vselr->typedview->per-row vstus(group_size)->vstas; arbitraryoffset/zero/negative/overlaprowstride. group_store now2028 allphysicalverifierPASS. Permanent full-store oracle now401rules/1667casesPASS with partial-carrier poison lanes, exactorderedwrites/rowflush. Initial ui scalar constant rejectedphysicalverifier; fixed tosignless scalar following existingvciinterface. Backend7 actual ui8/f16/f32 generatedblockgraphs LLVMexportPASS (.scratch/group-block-stream-backend.pto/.ll). New strict group_store_block_stream lit parsePASS; selectedcandidate/nativepending nextgeneration. No logicalverifier narrowing, no legacyretirementclaim. New63rows and bothstrideguards postbuild9snapshot.

General shortrow closure supersedes limited63blockstream: sameexplicit vci/vselr->typedrow->vstus/vstas recurrence now931shortrowcandidates across alllegalN/types/G/ptr+memref (packedmemref exclusions unchanged), totalgroupstore2896. Source carrier index start//lanes and lane start%lanes explicit. Whole2896physicalPASS; permanentfullstoreoracle1269rules/6007casesPASS includingpoisoninvalidlanes,zero/negative/overlapstride. Newgroup_store_short_rows.pto includesN8G4ptr andN256G8memrefmulticarrier, parsePASS/nativepending. Earlier7backend and25typesweep referformerblocksubset; notclaimedwhole931backend.

Shortrow backend sweep completed allpointerN/Gforms:446graphs across23types LLVMexportPASS; tf32/F8E8M0 remaining37graphs failvstuslegalization. Exactcommands/results group-shortrows-all-types-backend.json; memref materialization and assignment notincluded. Also completed missingexactaffineReadEnvelope for3 group_load scalarblockfallbacks (pergroup (count/8)*4B, no rounding), whole1283graphs physicalPASS. This fixes safetycontract omission without changing graphdataflow. Postbuild9source delta.

Scalarblock followup: added3identitymemref forms so exactaffine envelopes can be proven; group_load1286allphysicalPASS. Updated existing strict group_load_unaligned_blocks test to memref320f32+offset1 (lastreadends313), parsePASS; priorunknownpointer underError wouldcorrectlyfail newlyenforcedenvelope. Nativependinglatestgeneration.

Scalarblock finalvalidation: permanent check_vmipat_group_scalar_blocks.py PASS6rules/18cases with exactalllogicalreads, validlanes, all8rowenvelopes. Fullgroup_loadRegistry1286 has0missingreadenvelopes. Added3last-rowOOB strictnegativecases (288/296/312f32 extents,offset1,row40), parsePASS. GenerateddefaultIDs grow1173->1176 automatically via existingregister-derivedgate; main mustreview latestnative beforeacceptance.

Group_slot_load readcontract+memref batch:400existingpointer graphs now exactper-groupReadEnvelope,368identitymemref variants added(ODS alreadyPtrOrMemRef), total768 physicalPASS. Permanentcheck_vmipat_group_slot_loads.py768rules/1728casesPASS reads/validlanes/descriptor. Positive scalar_packet usesmemref5f32offset1, newboundsnegativeusesmemref4, parsePASS/nativepending. Existingregistration-deriveddefault IDs autoexpand400->768; parentnotifiedneedsnativegate. No sharedC++edits.

Added cross-op slots_memref_writeback in scalar_packet lit: boundedmemref5 -> group_slot_load slots8LS4 -> arbitraryrowstride3 group_store -> memref16, strictbothroots/Error/noresidual. ParsePASS onlypendingnative. Permanentgslot768/1728 andscalarblock6/18 revalidated after readabilitycleanup. No productsemanticchange thisfollowup.

Gslot memref acceptance strengthened: bounds file now3split-input negatives, so slots8LS2/LS4 andslots1stride3 eachmustdiagnose lastgroupOOB independently. Positive slots1 memref11offset1stride3 returns4physicalparts; parsePASS. Genericmemrefport C++confirmedmaterializeBufferPointer forsingleoperandgroup; graph-level pointer checks alone doNOTexercise this, latestnativecasesremainrequired.

Gslot strideclosure: removed legacy slots8unit/slots1positive guards; verifierVMIMem.cpp57-66,151-169 imposesnostrideconstraint. ExactBRCgraph nowusesoffset+group*source_group_stride forALLslots; affineReadEnvelopechecks eachrealaddress. Same768rowsphysicalPASS, permanentoracle3840casesPASS positive/zero/negative inclinvalidlanes. Addedreverse_slots8(memref11,offset10,stride-3) and repeat_slots1(memref2,offset1,stride0) strictError positives, parsePASS/nativepending. No C++orverifier edits.

Groupstore slots1 stridecleanup: removed positive_if_constant rowstride gate; verifierVMIMem.cpp332-345 hasnostrideconstraint, explicitpointaddressrecurrence alreadyvalidzero/negative. Extended permanentpacketoracle to192slots1plus432slots8points=624rules/2496casesPASS exactorderedwrites withpoisoninvalidlanes. InitialselectionbyIDsubstring accidentallyincludedrows_streamls1; correctedchecker to actualsourcespecslots1. Addedstrictslots1reverse/overlapmemrefpositives, parsePASS/nativepending; domaincountsunchanged2896.

Native acceptance consolidation:76memory/bridge litfiles enumerated memory-next-native-tests.txt and regex memory-next-native-filter.txt. Obsolete group_store_nonpositive_stride nowstrictpositive, one_block_invalid renamed one_block_stream_strides (zero/negative/nonblock/large/dynamic acceptedbyexplicitrowstream, all5splitparsePASS). These areexpectedsemanticcorrections awaitingnative, notclaimedgreen. Default slots8unaligned_invalid unchangeduntildefaultgateclosure.


## Build10 frozen M1 snapshot

M1 product files and tests are now FROZEN for parent build10 generation. No further domain expansion or native build by this owner before parent releases the snapshot.
Actual combined Registry: 24259 rules / 12 roots; unique IDs, unique exact signatures and ODS root validation PASS. This does not prove conditional-overlap selection or native acceptance.
Current graphs/default IDs: memory_basic 5326/0; memory_deinterleaved 1887/0; group_load 1766/1616; group_store 2896/1043; group_slot_load 768/768; group_broadcast_load 11616/0. Defaults are current registration gates, not tested-native completion.
Last change adds 480 short-row group_load graphs for N=1/2/4/8, 25 storage elements, dividing num_groups=1/2/4/8, pointer and supported identity-memref forms. Each logical lane explicitly computes group/within, performs its exact scalar BRC read, and selects its destination lane. Per-row affine ReadEnvelope; zero/negative/dynamic row stride preserved. The existing paired packed-memref exclusion remains explicit.
Verified commands: python3 .scratch/check_group_load_latest.py /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/vmipat/PTOOps.json => GRAPHS_OK 1766; pto-test-opt .scratch/group-load-fragments.mlir -o /dev/null => exit 0; permanent check_vmipat_group_scalar_blocks.py => GROUP_EXACT_LOAD rules=486 cases=2418 reads=exact valid_lanes=correct. New vmi_vmipat_group_short_row_chain.pto parses/verifies only, strict native RUN pending.
Exact pending native test list: .scratch/memory-next-native-tests.txt (77 files); matching lit regex: .scratch/memory-next-native-filter.txt. This includes vmi_vmipat_group_short_row_chain.pto. The list includes existing regression tests and new tests; it is not 77 new passing tests.
Remaining actual gaps: unaligned arbitrary-masked stride_load/store safe graphs and mask-dependent read footprint; group_load N=64/128/256 partial-row nonunit-stride variants; grouped layouts outside implemented C/D2/LS/BD signatures; tf32/F8E8M0 backend memory support; default gates, selected-ID overlap, full layout assignment and cross-op acceptance. No C++ retirement claim.

## native134 D2/D4 + block-deinterleaved completion

The product baseline already contains native120, native122 and native126. This
batch closes the two memory-layout leftovers named by native126 section 9:

- `patterns/memory_deinterleaved.py` registers **1887** partial/stream
  `deinterleaved = 2/4` load/store graphs but had no default or relation ID.
  `memory_deinterleaved_defaults.py` declares **18** disjoint recipe families
  (partial BRC/paired/quad reads, channel streams, partial stores, full D4
  stores, full stream stores) over the actual dry registration; every rule must
  match exactly one family and the expected counts are part of the gate.  The
  1887 IDs now enter both `DEFAULT_PATTERN_IDS` and
  `DEFAULT_RELATION_PATTERN_IDS`.  No memory root is added to `DEFAULT_ROOTS`.
- The C++ block-deinterleaved group-load table has three legal f32 triples:
  `(factor=2, count=128, num_groups=8)`,
  `(factor=2, count=256, num_groups=16)` and
  `(factor=4, count=256, num_groups=8)`.  Only the first and third were
  enumerated by the old factor-only loop; `(2,256,16)` is now registered as an
  aligned `vsldb` group, a scalar BRC/vsel pointer group and a scalar
  identity-memref group.  The existing registration-derived group-load gate
  selects the three new IDs automatically.

Measured source counts: `memory_deinterleaved` 1887 rules; block-deinterleaved
group-load rules 9 (was 6); `group_load` 6108 rules (was 6105).  The oracle
rebuilds every graph from the real ODS schemas, derives physical placement from
the installed layout formula rather than `source_windows`, checks reads,
writes, stream state, `vstsx2` banks and the physical recipe, and verifies the
fragments with `pto-test-opt`.  Compiled default selection, lowering and LLVM
RUN lines remain pending the next catalog rebuild; this batch does not claim
E2E or device semantics.  The prepared deletion list is recorded in
`native134-memory-layout-completion.md` and must not be applied before those
compiled gates pass.
