<!-- Copyright (c) 2026 Huawei Technologies Co., Ltd. -->

# 结构化 TableGen DAG 原型验证

## 结论

`emitExpr` 当前是 PTOAS 自定义字符串 DSL：`VMICommon.td` 把它声明为
`string`，`VMIRuleEmitStepsEmitter.cpp` 自己实现 lexer/parser。它不是 LLVM
指令选择 pattern，也不是 MLIR ODS 的标准语法。

TableGen 原生 `dag` 可以承载同样的数据流结构。原型把一条规则写成嵌套
`DagInit`，由 `RecordKeeper` 直接读取 opcode、参数值和参数名；因此后续
可以删除字符串 parser，改为遍历结构化 DAG。

## 最小实测

原型文件位于 `/tmp/ptoas-dag-probe/probe.td`，核心内容：

```tablegen
def sequence;
def pto_pset;
def pto_vcvt;
class EmitRule<dag body> { dag emit = body; }
def Rule : EmitRule<
  (sequence
    (pto_pset 16, mask:$mask),
    (pto_vcvt src:$src, mask:$mask, part:$part, out:$out)
  )>;
```

命令：

```bash
/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/llvm-tblgen \
  -print-records /tmp/ptoas-dag-probe/probe.td
```

输出保留完整 DAG：

```text
def Rule { dag emit = (sequence (pto_pset 16, mask:$mask),
  (pto_vcvt src:$src, mask:$mask, part:$part, out:$out)); }
```

进一步编译的 scratch backend 直接调用 `DagInit::getOperator()`,
`getArg()`, `getArgName()`，输出：

```text
rule=Rule root=sequence args=2
  child=pto_pset childArgs=2
  childArg0=16
  childArg1=mask name=...
  child=pto_vcvt childArgs=4
  childArg0=src name=...
  childArg1=mask name=...
  childArg2=part name=...
  childArg3=out name=...
```

## 边界与下一步

`sequence`、`ForEach`、`ops` 不是 LLVM 内建语义；它们必须定义成受限的
TableGen DAG operator/record，并由 PTOAS backend 解释。但它们不再需要文本
语法、第二套 lexer 或字符串 token 表。下一步应先把一条 `Vcvt` 规则改成
结构化 DAG，只生成校验/投影表；确认 DAG 到 `OperationState` 的映射后，
再迁移实际发射，最后删除 `emitExpr` 与临时 `ods*` 字段。
