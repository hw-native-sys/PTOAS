# VMIPAT native backend 验收记录

默认构建由 Python pattern 生成候选查询、cost 和 lowering C++，移除旧 catalog binary/text backend、incbin 接线与运行时 fragment/type 文本解析。生成器共享同构函数和参数表，不为每条候选复制完整函数；参数表仍是编译产物的一部分。候选 ID 为当前构建内的整数，保持此前按名称排序的平局顺序，不提供跨构建重读合同。

## 构建与体积

同一 Release 配置、LLVM 19，实际链接 `libPTOASCompiler.so`：

| 构建 | 文件字节数 |
|---|---:|
| 接入前默认 backend | 185,465,920 |
| native 默认 backend | 59,969,928 |
| 保存的主线基线 | 40,139,928 |

这是完整编译器共享库的大小，不是 VMIPAT 独占体积。native 比保存的主线库大约 19.83 MB，尚不能宣称增量小于 10 MB。基线来自本地保存的主线源码与构建，其精确提交未确认，也不是最新 origin/master；不能据此宣称最新主线性能已对齐。

```sh
cmake --build ../../../build-recon --target PTOASCompiler pto-test-opt -j12
python -m unittest discover -s tools/vmipat-gen -p 'test_*.py'
llvm-lit -j12 -sv ../../../build-recon/test/lit
```

全量生成 252,948 条候选；Release 链接成功。Python 114 通过、1 跳过；lit 2790 通过、1 unsupported、0 失败。更新的五项 lit 不再写死合法字符串候选 ID；从当前构建的 assignment 获取选择，继续覆盖失效布局、对齐、读取范围及非法 ID。没有跨构建恢复候选的承诺。

## 编译 .pto 的测量

现有 `test/lit/vmi_new/opt` 八个 case，native 与接入前 VPTO 输出逐字一致。共同成功的七个 case，各编译器预热一次、测五次，轮换顺序，使用 `--pto-arch=a5 --pto-backend=vpto --emit-vpto`。以下为各 case 墙钟时间中位数，单位秒：

| case | 保存主线 | 接入前 | native |
|---|---:|---:|---:|
| blockquant_bf16_group4_scale_expand_vmi_opt | .30 | .35 | .32 |
| compute_mrope_f16_vmi_opt | .32 | .36 | .33 |
| compute_single_row_vf_vmi_opt | .32 | .45 | .37 |
| compute_y1_to_fp8_fp16_vmi_opt | .31 | .34 | .33 |
| fa4_vsstb_cast_layout_opt | .30 | .32 | .31 |
| mhc_pre_apply_mix_bwd_vmi_opt | .35 | .41 | .37 |
| per_block_bf16_group8_quant_vmi_opt | .32 | .42 | .36 |
| 中位数之和 | 2.22 | 2.65 | 2.39 |

native 相比接入前快约 9.8%，相比保存主线慢约 7.7%。各 case 峰值 RSS 中位数再取中位数为 111 / 220.34 / 126.75 MiB。`fused_quant_dequant_vmi_opt` 在保存主线耗尽搜索预算，未计入时间对比；接入前与 native 均成功。短任务耗时含 Python 启动，当前结果不用于推断所有 workload。

本地原始记录位于 `.scratch/compile-time-ab/`，不提交生成物、性能脚本或日志。下一轮应使用确认提交号的最新主线重建基线，再定位剩余查询和 layout assignment 开销。
