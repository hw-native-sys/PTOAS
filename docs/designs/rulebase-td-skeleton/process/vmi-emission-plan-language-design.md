<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, either express or implied,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI 发射计划语言设计

> **状态更新（2026-10-12）**：本文记录的通用 executor/表达式语言方案已被
> [静态计划编译方案](static-plan-compiler-direction.md) 取代。`emitExpr`、
> `ForEach` 和字符串下标只作为历史设计证据保留，不再作为下一阶段产品语法；
> 新方案使用 TableGen 原生 `DagInit`，构建期编译成闭集静态计划，运行时只绑定
> OneToN 物理槽。slot 契约的最新实测见
> [static-plan-slot-contract-findings.md](static-plan-slot-contract-findings.md)。

> **性质**：可评审、可实现的设计；本文件只定义目标架构，不改变产品代码、TD、生成器或数据。
> **证据基线**：当前四种 `VMIDerivation` 及字段见 `lib/PTO/Transforms/VMI/rules/VMICommon.td:558-621`；四臂求值见 `lib/PTO/Transforms/VMIToVPTO/VMIDerivationPolicy.cpp:91-140`；原语注册表见 `lib/PTO/Transforms/VMIToVPTO/VMIPrimitiveRegistry.cpp:46-175`；EDL v1.2 的规则体和结果槽约束见 `docs/designs/rulebase-td-skeleton/process/edl-language-spec.md:1-120, 2.1`。行号以本文设计基线 `d28cd6fc10026c9070a3df19733b5860b1a64c45` 为准，后续变更以符号和段落为准。

## 1. 目标、非目标与扩展性定义

### 1.1 目标

1. 把“规则选择后如何计算事实、类型和发射计划”表示为可组合的、受检的表达式 DAG；解释器只有一个求值入口。
2. 新增规则、新增可由现有关系表达的类型、新增可复用推导，优先只增加数据记录；名称只作为声明文本，实际引用使用稳定 ID。
3. 原语操作统一经过 `VMIPrimitiveRegistry`。`packed_view` 不得再读取表后直接断言并构造 bitcast；现状旁路证据见 `packed-view-op-dispatch-findings.md:1-8`。
4. 保持现有生成 VPTO IR 的行为，验收以 SSA 同构和必要的字节级 golden 为准。

### 1.2 非目标

- 不把规则选择谓词、内存过程、地址计算或任意控制流纳入计划语言；EDL v1.2 已把这些留在规则选择、`call` 或类型/接受关系中（`edl-language-spec.md:0`）。
- 不允许用户在规则体中任意声明 MLIR 类型；类型记录描述布局事实，合法性仍由类型系统检查。
- 不承诺任意新硬件语义零代码：新的原语构造策略、新的类型关系或新的求值算子属于框架扩展，必须有通用实现和测试。

### 1.3 可检验的新增成本

| 扩展 | 数据允许改动 | 必须改动 | 禁止改动 |
|---|---|---|---|
| 新增规则，复用已有计划节点和原语 | 规则记录、选择键、计划根 ID | 生成表（自动生成） | 解释器、原语 C++、旧规则分支 |
| 新增推导，组合已有算子/引用已有推导 | 一个 `derivation` 记录及节点数组 | 生成表、构建期引用检查 | 求值器分支、规则发射 C++ |
| 新增类型，已有 `packedOf/elementOf/viewOf/storageBits` 关系可表达 | 类型记录及其 MLIR 类型声明/合法性表 | 类型系统 plumbing（宽度、谓词、解析） | 计划求值器、规则分支 |
| 新增 ISA 指令，复用已有 builder/type rule | 一条 primitive 注册记录 | 原语注册表 C++ 一处（签名、builder、type rule） | 规则/派生数据、解释器分支 |
| 新增 ISA 指令且需要新构造语义 | primitive 记录 | 一个通用 builder/算子实现、注册、验证 | 每条规则的特判 |
| 新增不能由现有代数表达的事实或关系 | 数据记录 | 类型/事实提供器或新算子实现 | 静默 `call` 或名字特判 |

“只改数据”具体指表记录及由记录生成的 `.gen.inc`；不是把手写 C++ 数组当作数据。新类型的必要类型系统改动是 E2 的可见、一次性成本。

## 2. 数据模型

### 2.1 记录类别和规范 schema

计划文件生成四类记录：`type`、`fact`、`primitive`、`derivation`。规则记录只保存 `planRoot`，不保存自由字符串策略名。

```text
Type {
  id: TypeId; kind: vreg | mask; elem: ElementId;
  storageBits: u32; lanes: u32; gran: u32;
  packedOf: optional<TypeId>; elementOf: optional<TypeId>; viewOf: optional<TypeId>;
}
Fact {
  id: FactId; domain: rule | source[i] | result[i] | type(TypeId);
  type: FactType = i64 | bool | string | TypeId | OpId | Pattern | Plan;
  required: bool;             // 缺失是否是构建期错误
}
Primitive {
  id: OpId; emittedName: string; builder: BuilderId;
  operands: [OperandSpec{name, role=value|mask|index|attr, typeConstraint}];
  results: u32; resultType: TypeRule; attrs: [AttrSpec];
}
Derivation {
  id: DerivationId; name: string; params: [ParamSpec];
  result: ValueType; root: NodeId; nodes: [Node];
}
Rule {
  id: RuleId; match: ...; planRoot: DerivationId | NodeId;
}
```

`Node` 是带稳定本地 ID 的闭集记录：

```text
Node {
  id: NodeId; op: NodeOp;
  args: [NodeId | FactRef | Literal];
  result: ValueType; source: SourceSpan;
}
```

`ValueType` 为 `i64 | bool | string | TypeRef | OpRef | Pattern | Operand | ResultSlot | Plan`。节点数组按 `id` 拓扑排序；禁止隐含声明顺序。`Plan` 是原语调用和结果槽的 DAG，复用 EDL v1.2 的 `let`/`ForEach`/slot 双射语义（`edl-language-spec.md:1-2.1`），不另造第二套发射体语法。

### 2.2 类型环境和事实环境

求值上下文为：

```text
Env {
  facts: FactMap<FactId, Value>;       // 规则选择后冻结
  types: TypeEnv<TypeId, TypeRecord>;  // TypeId 已解析
  derivations: DerivationEnv<DerivationId, CompiledDerivation>;
  primitives: PrimitiveEnv<OpId, PrimitiveSpec>;
  bindings: BindingMap<NodeId, Value>; // 仅当前 DAG
}
```

事实提供器把现有 `activeLanes`、`lanesPerPart`、`slots`、`bits`、`packed`、源/结果类型属性导入 `FactId`；事实名称只在编译表时出现。运行时查找使用 `FactId`，缺失必报错，不把 `StringMap::lookup` 的默认零值当作事实（当前实现的默认读取见 `VMIDerivationPolicy.cpp:70-88`）。类型关系由 `TypeEnv` 的 `packedOf/elementOf/viewOf/storageBits` 校验，不能从字符串拼接推断。

### 2.3 受检引用替代按名字查找

每个引用分三步处理：

1. **解析**：tblgen 读取 `FactRef(name)`、`DerivationRef(name)`、`OpRef(name)`、`TypeRef(name)`；在各自命名空间建立唯一表。输出稳定枚举 ID 和源位置，不把名字写进运行时节点。
2. **构建期校验**：检查存在性、命名空间、参数 arity、输入/输出 `ValueType`、无环（推导引用只能指向更早的已编译节点或另一个无环记录）、primitive 签名、类型关系、结果槽域。记录根必须可达且无孤立节点。
3. **解释器求值**：只接收已解析 ID；ID 越界、表缺项或版本不匹配都显式失败。

错误码（构建期 `D*`，求值期 `E*`）如下：

| 码 | 条件 |
|---|---|
| `D_REF_UNKNOWN` | 名称不在声明命名空间 |
| `D_REF_KIND` | 以事实 ID 引用原语/类型等错误命名空间 |
| `D_REF_DUPLICATE` | 同命名空间重复 ID/名称 |
| `D_REF_CYCLE` | 推导或节点存在环 |
| `D_ARITY` / `D_TYPE` | 算子参数个数或静态类型不符 |
| `D_FACT_UNDECLARED` | 节点读取未声明事实 |
| `D_OP_SIGNATURE` | op-reference 与 primitive 签名不匹配 |
| `D_DERIVATION_ROOT` | 根不存在、结果类型不符或有不可达节点 |
| `E_BAD_ID` | 生成表 ID 越界/版本不匹配 |
| `E_FACT_MISSING` | required 事实缺失 |
| `E_FACT_DOMAIN` | 事实值超出声明域 |
| `E_NO_MATCH` | lookup 无匹配且无 default |
| `E_OP_UNSUPPORTED` | primitive 存在但 builder 为 Unsupported |
| `E_TYPE_RELATION` | packed/view/element 关系不满足 |
| `E_SLOT_*` | 沿用 EDL 的 duplicate/out-of-range/type/bijection 错误（`edl-language-spec.md:2.1`） |
| `E_PLAN_INVALID` | 计划展开后非 SSA DAG 或结果数不符 |

诊断必须包含 `ruleId/derivationId/nodeId/sourceSpan`、期望类型、实际值和建议；不得回退旧路径。

## 3. 算子语义

算子集合是**有限且封闭**的；每个算子有固定输入/输出类型，组合通过节点引用实现。新增业务规则不增加算子。必要算子如下。

| 算子 | 输入 → 输出 | 语义与错误 |
|---|---|---|
| `fact(F)` | `FactId → Value` | 返回环境事实；缺失 `E_FACT_MISSING`，类型/域不符 `E_FACT_DOMAIN`。 |
| `const(v:T)` | literal → `T` | 只允许表声明的标量、token、Pattern；非法字面量 `D_TYPE`。 |
| `lookup(table, key, default?)` | `Table<K,V> × K → V` | 按声明顺序首个 key 相等项；无项且无 default `E_NO_MATCH`。键类型必须一致。 |
| `select(pred, then, else)` | `bool × T × T → T` | 只求值选中分支；分支类型必须相同。谓词非 bool `D_TYPE`。 |
| `template(format, fields...)` | `string × fields → string` | 仅替换声明 `{field}`，字段必须全部绑定；未填孔/重复孔 `E_TEMPLATE`，禁止任意代码求值。 |
| `op-reference(name)` | `OpId → OpRef` | 解析已注册 primitive；未知 `D_REF_UNKNOWN`，Unsupported 在求值 `E_OP_UNSUPPORTED`。输出只含 ID，不直接构造 IR。 |
| `derive(ref,args...)` | `DerivationId → Value` | 在同一冻结 Env 中递归求值；参数签名、无环在构建期保证；坏 ID `E_BAD_ID`。 |
| `type-of(value)` | `Operand/TypeRef → TypeRef` | 返回绑定值/槽类型；无类型 `E_TYPE_RELATION`。 |
| `field(type, f)` | `TypeRef × field → scalar/TypeRef` | 读取 `packedOf/elementOf/viewOf/storageBits/lanes/gran`；字段不存在或关系不匹配 `E_TYPE_RELATION`。 |
| `compare(pred,a,b)` | `scalar × scalar → bool` | `eq,in,le,ge,gt,lt` 的固定集合；不兼容标量 `D_TYPE`。现有四谓词直接映射，新增 `gt/lt` 只作为一次通用算子扩展。 |
| `fill(format, field, value)` | `string × field × scalar → string` | `template` 的单字段受检形式；字段类型必须可格式化。 |
| `plan(opRef, operands, attrs, resultSlots)` | `OpRef × ... → Plan` | 校验 primitive 签名、mask/value 角色、结果数和 slot；失败 `D_OP_SIGNATURE`/`E_SLOT_*`。 |
| `concat/choose-plan` | `Plan[] → Plan` | 只连接不重排依赖；重复 slot/环 `E_PLAN_INVALID`。 |

`lookup/select/template/op-reference` 足以表达当前四族：表查值、门控分支、字符串 token 生成、原语选择分别由它们承担；`fact/derive/type-of/field/compare/plan` 只提供环境和受检发射边界。任意算术、循环、动态代码执行不在集合内，因此集合不会退化为不可验证的通用语言。

### 3.1 `op-reference` 与原语注册表

`op-reference` 只能返回注册表中的 `OpId`。`plan` 将其交给唯一发射入口；入口按 `PrimitiveSpec.builder` 调用通用 builder，按 `typeRule` 推导结果类型，按签名检查 operand role。`emitOp` 字符串只在生成表和诊断中保留，不能被计划直接拼接。这样可消除现有 `packed_view` 对 `pto.vbitcast` 的文字断言和旁路（`packed-view-op-dispatch-findings.md:1-8`）。

## 4. 旧四 kind 的精确 lower 与兼容

兼容层把旧记录编译为节点 DAG；旧表 ABI 可继续生成一段时间，但解释器只执行 lower 后的统一节点。

### 4.1 `prefix_table`

旧字段：`params[0]=activeLanes`、`allFalse`、`supportedLanes`、`vlTemplate`、`runtimeOpTemplate`（`VMICommon.td:592-599`）。

```text
L = fact(activeLanes)
lookup({ supportedLanes[i] -> template(vlTemplate, lane=i) },
       L,
       template(runtimeOpTemplate, bits=fact(bits)))
```

先 `select(compare(le,L,0), const(allFalse), ...)`，再执行 lookup；因此 `L<=0` 仍返回 `PAT_ALLF`，命中支持 lane 返回 `PAT_VL{L}`，否则返回 runtime `pto.plt_b{bits}`。旧求值顺序和结果对应 `VMIDerivationPolicy.cpp:94-109`。

### 4.2 `prefix_table_gated`

旧字段 `allFalse/allTrue/base`（`VMICommon.td:601-607`）lower 为：

```text
select(compare(le,fact(activeLanes),0), const(allFalse),
  select(compare(ge,fact(activeLanes),fact(lanesPerPart)), const(allTrue),
         derive(ref(base), activeLanes=fact(activeLanes), bits=fact(bits))))
```

`base` 是 `DerivationId`，不是名字查找；行为对应旧 `VMIDerivationPolicy.cpp:110-125`。

### 4.3 `lookup_default`

旧 `table=[eq(slots,1)->PAT_VL1]`、`default=PAT_VL8`（`VMICommon.td:609-614`）lower 为：

```text
lookup([{key=const(1), value=const(PAT_VL1)}], fact(slots), const(PAT_VL8))
```

保留首项优先和无匹配默认行为；不能把该表与 prefix 表合并，现有材料已记录二者在 `slots != 1` 时可能分歧（`b3-policy-data-product-plan.md:90-95`）。

### 4.4 `packed_view`

旧字段 `detectAttr=packed`、`detectGt=1`、`unpackOp=wrapOp=pto.vbitcast`（`VMICommon.td:616-621`）lower 为两个可复用推导：

```text
isPacked = compare(gt, field(type-of(input), packedOf), const(1))
viewType = select(isPacked,
                  field(type-of(input), viewOf),
                  type-of(input))
unpack = plan(op-reference(Vbitcast), [input], resultSlot=viewType)
wrap   = plan(op-reference(Vbitcast), [value],  resultSlot=targetType)
```

实际 `packedOf/elementOf/viewOf/storageBits` 关系先由 `field` 校验，再由 `plan` 交给注册表；若数据改为未注册或 Unsupported op，构建/求值失败 `D_REF_UNKNOWN`/`E_OP_UNSUPPORTED`，绝不继续构造 bitcast。旧行为在合法 bf16x2 路径上保持相同 op、操作数、结果类型和槽。

### 4.5 迁移顺序与行为保证

先生成兼容 lower 并保留旧 golden；逐族切换 `prefix_table`、`prefix_table_gated`、`lookup_default`、`packed_view`。每族切换前必须通过字节级表 diff、SSA 同构和负控。旧 `evalEmit`/按 rule-id 分派只有在全部规则迁移、golden 冻结且失败集合相同后删除；迁移期间禁止双重求值或结果择优。

## 5. 解释器架构

```
Rule selection → bind Facts/Types → resolve IDs (build time)
      → compile DAG → evaluateDerivation(root, Env)
      → plan interpreter → PrimitiveRegistry builder → VPTO SSA
      → slot assembly + diagnostics
```

`evaluateDerivation(root, Env)` 是唯一公共入口；`derive` 只能调用已编译子图，不能按名字重新查表。计划解释器是唯一创建 VPTO op 的位置：

1. 解析 `OpId`，取 `PrimitiveSpec`；缺失/Unsupported 报 `E_OP_UNSUPPORTED`。
2. 依据 operand signature 绑定值、mask、index、attribute；mask 必须是 mask type。
3. 依据 `typeRule` 和 `TypeEnv` 推导结果；`SameAsSource`、`ResultSlot`、`MaskBits` 是注册表元数据，不是 op 名特判。
4. 写入显式 result slot；展开后检查 EDL 的 slot 双射和 SSA DAG。
5. 输出确定性 trace（`ruleId, derivationId, nodeId, opId, operands, types, slot`），诊断携带 source span。

解释器不得调用旧 `eval*` 过程；尚未迁移的记录由兼容 lower 进入同一入口。`call` 仍是 EDL v1.2 的显式逃逸，必须列入批准表并产生边界 trace；不能作为未知算子的隐式 fallback。

## 6. 验证与验收

### 6.1 等价关系

- **表级**：现有生成表除统一计划表外逐字节相同；每个差异有记录 ID 解释。
- **IR 级**：优先比较 SSA 同构：`op + 有序操作数引用 + 操作数类型 + 结果类型 + result slot`；允许拓扑顺序不同，禁止值、类型、槽不同。对需要稳定编码的产物另做逐字节 golden。
- **行为级**：运行时数值 oracle/CA simulator golden；旧失败集合与新失败集合相同或新错误码更具体。

### 6.2 负控

1. 把 `Vbitcast` 改为不存在的 `Vextract`：构建 `D_REF_UNKNOWN`。
2. 把 `packedOf` 指向不兼容类型：`E_TYPE_RELATION`。
3. 删除 default 或制造重复结果槽：`E_NO_MATCH`/`E_SLOT_DUPLICATE`。
4. 把 `wrapOp` 改成已注册但 Unsupported 的 op：`E_OP_UNSUPPORTED`，不得生成 IR。

### 6.3 三个扩展实验和预期 diff

| 实验 | 数据 diff | 预期生成/代码 diff | 不可避免代码 |
|---|---|---|---|
| 新增推导：`getHalfPrefix`，`lookup({1:PAT_VL1,2:PAT_VL2}, slots, PAT_VL8)` | 一条 `Derivation` 和节点行；规则只改 `planRoot` 引用 | 新 derivation table 行；解释器和旧规则 IR 无 diff | 无 |
| 新增类型：`f16x2`，`packedOf=f16, elementOf=f16, viewOf=f16x2, storageBits=32` | 一条 Type 行及类型声明 | type table 一行，受影响规则的中间 view 类型出现在 golden | 类型系统中声明/宽度/合法性 plumbing（不能藏在解释器） |
| 新增 ISA 指令：`pto.vzip`，已有“一输入、一结果、ResultSlot” builder 可承载 | 一条 Primitive 注册行（C++ registry）及其 fixture | registry/generated signature 一行；使用它的新规则只改数据；旧 IR 不变 | 一次 registry C++ 记录；若无现成 builder，则一个通用 builder 实现 |

每个实验都运行表 diff、SSA 同构、负控和 CA/golden；报告新增行数与手写 C++ 行数，不能只报告总文件大小。

## 附录 A：四类记录、DAG 与规则的完整 TableGen 示例

下面的片段采用 LLVM TableGen 的真实语法（`class`、`def`、`dag`、`!foreach`），
是 §2 schema 的一个可落地实例。`TypeRef`、`FactRef`、`OpRef`、`DerivationRef`
都是带类型参数的记录引用；生成器把引用解析成稳定整数 ID，因此 `planRoot` 不
是字符串。为使节点参数保持异构但可检查，`Node` 的 `expr` 使用 TableGen 原生
`dag`，每个算子定义自己的参数形状；后端在读 `dag` 时检查输入节点 ID 和结果类型。

```tablegen
// ---- Type records -------------------------------------------------------
class VMIType<string id_, string kind_, string elem_, int storageBits_,
              int lanes_, int gran_, VMIType packedOf_ = ?,
              VMIType elementOf_ = ?, VMIType viewOf_ = ?> {
  string id = id_; string kind = kind_; string elem = elem_;
  int storageBits = storageBits_; int lanes = lanes_; int gran = gran_;
  VMIType packedOf = packedOf_; VMIType elementOf = elementOf_;
  VMIType viewOf = viewOf_;
}
def T_f16  : VMIType<"f16",  "vreg", "f16", 16, 1, 16>;
def T_bf16 : VMIType<"bf16", "vreg", "bf16", 16, 1, 16>;
def T_bf16x2 : VMIType<"bf16x2", "vreg", "bf16", 32, 2, 16,
                       T_bf16, T_bf16, T_bf16>;

// ---- Fact records -------------------------------------------------------
class VMIFact<string id_, string domain_, string valueType_, bit required_> {
  string id = id_; string domain = domain_; string valueType = valueType_;
  bit required = required_;
}
def F_activeLanes : VMIFact<"activeLanes", "rule", "i64", 1>;
def F_lanesPerPart : VMIFact<"lanesPerPart", "rule", "i64", 1>;
def F_slots : VMIFact<"slots", "rule", "i64", 1>;
def F_bits : VMIFact<"bits", "rule", "i64", 1>;

// ---- Primitive records --------------------------------------------------
class VMIOperand<string name_, string role_, string typeConstraint_> {
  string name = name_; string role = role_; string typeConstraint = typeConstraint_;
}
class VMIPrimitive<string id_, string emittedName_, string builder_,
                   list<VMIOperand> operands_, int results_, string typeRule_,
                   list<string> attrs_> {
  string id = id_; string emittedName = emittedName_; string builder = builder_;
  list<VMIOperand> operands = operands_; int results = results_;
  string typeRule = typeRule_; list<string> attrs = attrs_;
}
def OP_Vcvt : VMIPrimitive<"Vcvt", "pto.vcvt", "Vcvt",
  [VMIOperand<"src", "value", "Operand">,
   VMIOperand<"mask", "mask", "Mask">], 1, "ResultSlot", ["rounding"]>;
def OP_Vbitcast : VMIPrimitive<"Vbitcast", "pto.vbitcast", "Bitcast",
  [VMIOperand<"input", "value", "Operand">], 1, "SameAsSource", []>;

// ---- Typed references and node DAG -------------------------------------
def Op_fact; def Op_compare; def Op_const; def Op_lookup; def Op_template;
def Op_select;
class NRef<int id_> { int id = id_; }
class TypeRef<VMIType t_> { VMIType target = t_; }
class FactRef<VMIFact f_> { VMIFact target = f_; }
class OpRef<VMIPrimitive p_> { VMIPrimitive target = p_; }
class VMINode<int id_, string result_, dag expr_> {
  int id = id_; string result = result_; dag expr = expr_;
}
class DerivationRef<VMIDerivation d_> { VMIDerivation target = d_; }
class VMIDerivation<string id_, list<string> params_, string result_,
                    list<VMINode> nodes_, int root_> {
  string id = id_; list<string> params = params_; string result = result_;
  list<VMINode> nodes = nodes_; int root = root_;
}

// getStaticPrefixPattern: L<=0 -> PAT_ALLF; then supported-lane lookup;
// otherwise pto.plt_b{bits}.  Node references are the #N tokens in the DAG.
def D_StaticPrefix : VMIDerivation<"getStaticPrefixPattern", ["activeLanes","bits"],
  "Pattern", [
    VMINode<0, "i64", (Op_fact (FactRef<F_activeLanes>))>,
    VMINode<1, "bool", (Op_compare "le", (NRef<0>), (Op_const "i64", 0))>,
    VMINode<2, "Pattern", (Op_const "Pattern", "PAT_ALLF")>,
    VMINode<3, "Pattern", (Op_lookup "StaticPrefixTable", (NRef<0>),
      (Op_template "pto.plt_b{bits}" (Op_fact (FactRef<F_bits>))))>,
    VMINode<4, "Pattern", (Op_select (NRef<1>), (NRef<2>), (NRef<3>))>
  ], 4>;

// getGroupSlotTruncPrefixToken: slots==1 -> PAT_VL1, otherwise PAT_VL8.
def D_GroupSlotTrunc : VMIDerivation<"getGroupSlotTruncPrefixToken", ["slots"],
  "Pattern", [
    VMINode<0, "i64", (Op_fact (FactRef<F_slots>))>,
    VMINode<1, "Pattern", (Op_lookup "GroupSlotTable", (NRef<0>),
      (Op_const "Pattern", "PAT_VL8"))>
  ], 1>;

// ---- Rule with a checked, stable planRoot reference --------------------
class VMIRule<string id_, string matchOp_, list<int> srcBits_, list<int> dstBits_,
              VMIType srcType_, VMIType dstType_, VMIDerivation planRoot_> {
  string id = id_; string matchOp = matchOp_; list<int> srcBits = srcBits_;
  list<int> dstBits = dstBits_; VMIType srcType = srcType_; VMIType dstType = dstType_;
  VMIDerivation planRoot = planRoot_;
}
def R_Bf16ToF16 : VMIRule<"R_Bf16ToF16", "cast", [16], [16],
                           T_bf16, T_f16, D_StaticPrefix>;
```

`NRef<0>`、`NRef<1>` 是 DAG 节点引用，不是字符串查找；`FactRef<F_slots>` 等参数在
TableGen 解析时即绑定到声明记录。后端生成表的一行可写成：
`{ruleId=R_Bf16ToF16, matchOp=cast, srcBits=[16], dstBits=[16],
srcType=T_bf16, dstType=T_f16, planRoot=DERIVATION_0}`。`DERIVATION_0` 是稳定
枚举值，规则加载时若越界报 `E_BAD_ID`，而不是回退到旧 evaluator。

### 附录 A.1 旧四 kind 的一条完整对照

旧记录 `D_GetGroupSlotTruncPrefixToken : VMIDerivation<"...", "lookup_default">`
（`params=["slots"]`、`table=[eq(slots,1)->PAT_VL1]`、`defaultToken=PAT_VL8`）
完整 lower 为上面的 `D_GroupSlotTrunc`：`F_slots` → 节点 0，
`lookup("GroupSlotTable", #0, const("PAT_VL8"))` → 节点 1，根为 1。旧
`prefix_table` 对照为 `D_StaticPrefix`（fact + `le` 门控 + lookup + runtime
template）；`prefix_table_gated` 只再包一层 `select(le(L,0),allFalse,
select(ge(L,lanesPerPart),allTrue,derive(D_StaticPrefix)))`；`packed_view`
则是 `field(type-of(input),packedOf/viewOf)` 加两个 `plan(OpRef<OP_Vbitcast>,...)`。
因此四种旧 kind 都落到同一 `Node`/`Plan` 表，差异只在数据记录。

## 附录 B：扩展边界：成对实例与生成表/C++ 影响

下表中的“生成表 diff”指 `.gen.inc` 的字段级变化；未列出的旧行保持字节不变。

| 成对实例 | 要加的 def | 生成表 diff | C++ 是否改、位置与规模 |
|---|---|---|---|
| 只需数据：同形规则 | `R_Bf16ToF32`，复用 `D_StaticPrefix` | 新 `RuleRow{matchKey, planRoot=DERIVATION_0}` 一行 | 否；解释器 0 行 |
| 只需数据：新 lookup 推导 | `D_GroupSlotTrunc4`，同样的 `lookup` DAG、表项 `1→PAT_VL1, 2→PAT_VL2` | 新 derivation 行、2 个常量表项 | 否；`lookup` 已是闭集 |
| 只需数据：新类型 | `T_f16x2`，`packedOf=T_f16, elementOf=T_f16, viewOf=T_f16, storageBits=32` | 一行 TypeRow；受影响规则多一个 `viewType=T_f16` | 通常否；若 ODS 尚未声明 f16x2，类型 plumbing 一次性约 20–40 行 |
| 只需数据：复用 builder 的 ISA 指令 | `OP_VcvtSat`，`builder="Vcvt"`、同 operands、`typeRule=ResultSlot` | PrimitiveRow 一行；新规则只改 `OpRef` ID | 是，`VMIPrimitiveRegistry.cpp` 注册表约 5–10 行；不改解释器 |

下面是必须改框架的边界实例；每例都先给出失败点，再给出一次性机制。

| 例子（成对边界） | 失败点与错误码 | 改动位置/规模 | 能否一次性通用化 |
|---|---|---|---|
| 新构造策略：`pto.vscatter` 需要两阶段地址准备，现有 `Mask/Vcvt/Bitcast/Vor` builder 均不适用 | 构建表可通过，但运行期 primitive 为 `Unsupported`，报 `E_OP_UNSUPPORTED`（若签名字段不符则构建期 `D_OP_SIGNATURE`） | `VMIPrimitiveRegistry.cpp` 增加 `Scatter` strategy、`VMIRuleStepInterpreter.cpp` 的通用 builder 分派及验证，约 60–100 行；补一条 registry fixture | 可以；以后同类 scatter 只加 Primitive/Rule 数据 |
| 新类型关系：`interleaveOf(A,B)`，`packedOf/elementOf/viewOf` 无法表达双源交错布局 | 构建期 `field(type, interleaveOf)` 无字段，报 `E_TYPE_RELATION`；若硬塞字符串会在运行期得到错误 view | TypeEnv/类型关系校验（`VMIDerivationPolicy` 的类型访问层）增加关系枚举、生成表字段和 verifier，约 40–80 行 | 可以；加入通用 `interleaveOf` 后后续类型只改 Type def |
| 新求值算子：需要 `roundUpDiv(a,b)`，现有 `compare/lookup/select/template` 无法表达 | 构建期节点结果无法满足 `i64` 类型，报 `D_TYPE`/`D_ARITY`，不能用 `call` 静默逃逸 | `VMIDerivation` 节点 opcode、生成器类型检查、唯一 evaluator 分派各加一处，约 30–50 行，并固定除零为 `E_FACT_DOMAIN` | 可以；算子加入闭集后同类规则只改 DAG 数据 |
| 新事实提供器：`tileQuanta` 来自运行时硬件查询，既非现有 rule/source/result/type 域 | 构建期声明可存在，但运行期 provider 未绑定，required fact 报 `E_FACT_MISSING` | `VMI fact provider` 接口、A5 上下文绑定及诊断，约 50–80 行；增加 provider contract 测试 | 可以；provider 接口落地后同域事实只加 Fact def/绑定表 |

这四个失败例子修正了 §1.3 的措辞：**“新增类型只改数据”仅适用于已有
`packedOf/elementOf/viewOf/storageBits` 关系且 ODS 已有类型声明的情况**；新增
关系或 MLIR 类型声明属于一次性框架 plumbing。类似地，“新增 ISA 指令只改
数据”只适用于已注册 builder；闭集之外必须先扩展通用 strategy，不能在规则中
加入按名字特判。

## 7. 示例

### 7.1 四个旧 kind 的表达式

```text
D_getStaticPrefix(activeLanes,bits) =
  select(le(fact(activeLanes),0), const(PAT_ALLF),
    lookup({1:PAT_VL1,2:PAT_VL2,3:PAT_VL3,4:PAT_VL4,8:PAT_VL8,
            16:PAT_VL16,32:PAT_VL32,64:PAT_VL64,128:PAT_VL128},
           fact(activeLanes), template("pto.plt_b{bits}", bits=fact(bits))))

D_getPrefix(activeLanes,lanesPerPart,bits) =
  select(le(fact(activeLanes),0), const(PAT_ALLF),
    select(ge(fact(activeLanes),fact(lanesPerPart)), const(PAT_ALL),
          derive(D_getStaticPrefix, activeLanes, bits)))

D_getGroupSlot(slots) = lookup({1:PAT_VL1}, fact(slots), PAT_VL8)

D_packedView(input,target) = {
  t = type-of(input); p = compare(gt,field(t,packedOf),const(1));
  view = select(p, field(t,viewOf), t);
  unpack = plan(op-reference(Vbitcast), input, result=view);
  wrap = plan(op-reference(Vbitcast), value, result=target);
}
```

最后一个示例返回一个含 `unpack` 和 `wrap` 的 plan record；它不再以“packed_view”作为求值分派臂。

### 7.2 新推导一：只需数据

```text
D_getDoubleSlot(slots) = lookup(
  [{key=1,value=PAT_VL1}, {key=2,value=PAT_VL2}],
  fact(slots), const(PAT_VL8))
```

它只复用 `fact/lookup/const`；新增一条记录和引用行，无解释器代码。

### 7.3 新推导二：需要新算子

需求：对任意 `activeLanes` 计算“向上取最近支持 lane”的 token，而不是当前 prefix 表的精确命中或 runtime fallback。现有 `lookup` 只能精确键匹配，`select` 需要静态比较链，数据规模不应把任意排序搜索编码成数百节点。因此新增一次通用 `ceil-lookup(table,key,default)` 算子：输入有序 `(K,V)` 表和 `K`，输出首个 `K_i >= key` 的 `V_i`，无项用 default，键单调性在构建期检查。算子实现、错误码和单元测试是框架代码；之后 `D_getCeilPrefix` 只需数据：

```text
ceil-lookup({1:PAT_VL1,2:PAT_VL2,4:PAT_VL4,8:PAT_VL8},
            fact(activeLanes), const(PAT_VL8))
```

区别在于：新**推导**仍是数据；新**算子语义**才承担一次不可由现有封闭代数表达的通用机制成本。

## 8. 取舍、异议、风险与未决问题

### 8.1 与既有方向的关系

- **相对 EDL v1.1/v1.2**：保留 EDL 的规则体、原语签名、显式结果槽、SSA 同构验收；本语言只负责规则体之外的派生值、类型关系和 op 引用。这样不把 EDL 的“ISA facts only”边界扩大成任意脚本。
- **相对四 kind**：四 kind 作为兼容输入格式和 lower 规则保留，不再是运行时语义。它们的字段准确映射到 `lookup/select/template/op-reference`，因此已有数据可逐族迁移。
- **组合子核心 vs 通用表达式**：选择小型正交表达式 DAG，而非继续增加专用组合子。`lookup/select/template/op-reference` 是不可再拆的最小公共核；`fact/type-of/field/plan` 是边界适配。通过无环、静态类型、有限算子和无动态代码，避免通用表达式的不可审计性。
- **异议**：若团队更重视生成器实现简单性，可保留四 kind 但把 `base/unpackOp/wrapOp` 改成 ID 引用；这只能修复受检引用和 packed-view 旁路，不能表达“门控 + 查表 + 类型视图 + 原语计划”的新组合，新增推导仍需 enum 臂，故不满足本文 E1/E2 定义。

### 8.2 风险

1. **ID/表版本漂移**：生成文件必须带 schema version 和表 hash；`E_BAD_ID` 阻止加载。
2. **类型关系不完整**：`viewOf` 的双向一致性、storageBits 与 lanes 的乘积约束需在类型系统建立；否则 `E_TYPE_RELATION` 只会延迟暴露。
3. **计划与旧过程差异**：packed view、runtime prefix、multi-result 族要有 CA/golden；未验证的 runtime `plt` 不能宣称等价。
4. **诊断可读性**：节点 ID 对用户不够；保留 TD/数据源 span 和 derivation 名称，仅用于诊断，不用于运行时查找。
5. **性能**：构建期把 DAG 编译成拓扑数组；运行期禁止字符串查找，必要时缓存已解析 `OpId` 和 TypeId。
6. **遗留路径共存**：兼容 lower 与旧 `evalEmit` 同时存在会造成分歧；迁移表必须声明唯一 owner，最终删除旧白名单和旧步表分派。

### 8.3 未决问题

- `Pattern` token 是否应成为独立 interned 类型，还是由 primitive registry 直接产生 mask value？
- `ceil-lookup` 等非当前四谓词算子是否进入 v1，还是先用显式 `select` 节点验证需求？
- `call` 的批准表如何版本化并纳入 SSA/数值 oracle？
- 计划节点是否与 EDL `emitExpr` 共用同一生成器 AST，还是生成两个只读视图？
- type `viewOf` 的方向和多级 view 是否允许；若允许，构建期是否要求无环类型图？
- 是否需要把 `FactId` 分区为规则事实、类型事实和设备 profile，避免跨域误用？

## 9. 结束报告（<=12 行）

- 设计要点：四 kind lower 为无环、受检的 `lookup/select/template/op-reference` 表达式 DAG；唯一解释器和唯一 primitive 发射入口。
- 关键差异：运行时不再按 kind 或名字查找；packed-view 通过 `OpId` 注册表；类型/事实引用在构建期解析。
- 新增规则实验：一条 derivation/规则数据行，旧 IR 无 diff。
- 新增类型实验：一条 type 行，另有不可避免的类型系统 plumbing。
- 新增 ISA 实验：一条 registry 记录；无现成 builder 时增加一次通用 builder。
- 验收：表逐字节、SSA 同构、负控、CA/golden 和失败集合对账。
- 未决：Pattern 类型、ceil-lookup 是否入 v1、call 版本化、EDL AST 复用、view 图约束。
- 设计文档 commit：见本文件提交后的 Git hash。
