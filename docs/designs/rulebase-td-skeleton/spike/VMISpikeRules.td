// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- VMISpikeRules.td - A/B representation spike (BYPASS) --*- tablegen -*-===//
//
// NOT part of any build target.  No CMake rule, no pto-tblgen backend and no
// production translation unit reads this file.  It exists only for the
// representation comparison measured by
// docs/designs/rulebase-td-skeleton/spike-program-vs-code-findings.md and is
// parsed on demand by tools/vmi-rulegen --spike-program / --spike-code.
//
// Expression A (data + interpreter): a VMISpikeProgram declares the cell, the
// part map/iterate and the ordered primitive body.  The ratio is derived by the
// interpreter from srcBits/dstBits; it is never stored in the record.
//
// Expression B (TD embedded code): a VMISpikeCode record carries the same two
// rules as a C++ function body in a TableGen string.  A bypass generator wraps
// the string verbatim into a function that a driver compiles and runs.
//
// Only the primitives this spike needs are modelled: pset / vcvt / vor.
//===----------------------------------------------------------------------===//

class VMISpikePartMap<string id_, list<string> parts_> {
  string partMapId = id_;
  list<string> parts = parts_;
}

def PM_EvenOdd : VMISpikePartMap<"even_odd", ["EVEN", "ODD"]>;
def PM_Quad    : VMISpikePartMap<"quad", ["P0", "P1", "P2", "P3"]>;

class VMISpikePrim<string op_, string mask_ = "", int partIndex_ = -1> {
  string op = op_;
  string mask = mask_;
  int partIndex = partIndex_;
}

def SP_PsetSrc : VMISpikePrim<"pset", "src">;
def SP_PsetDst : VMISpikePrim<"pset", "dst">;
def SP_Vcvt0   : VMISpikePrim<"vcvt", "", 0>;
def SP_Vcvt1   : VMISpikePrim<"vcvt", "", 1>;
def SP_Vcvt2   : VMISpikePrim<"vcvt", "", 2>;
def SP_Vcvt3   : VMISpikePrim<"vcvt", "", 3>;
def SP_Vor     : VMISpikePrim<"vor">;

class VMISpikeProgram {
  string rule = "";
  string cell = "";
  string op = "";
  int srcBits = 0;
  int dstBits = 0;
  string srcLayout = "";
  string dstLayout = "";
  VMISpikePartMap partMap = PM_EvenOdd;
  int resultParts = 1;
  list<VMISpikePrim> prologue = [];
  list<VMISpikePrim> body = [];
}

def SP_R_TF_16_8_D4_D2 : VMISpikeProgram {
  let rule = "R_TF_16_8_D4_D2";
  let cell = "truncf 16->8 d(4)->d(2)";
  let op = "truncf";
  let srcBits = 16;
  let dstBits = 8;
  let srcLayout = "d(4)";
  let dstLayout = "d(2)";
  let partMap = PM_EvenOdd;
  let resultParts = 2;
  let prologue = [SP_PsetSrc];
  let body = [SP_PsetDst, SP_Vcvt0, SP_Vcvt1, SP_Vor];
}

def SP_R_TF_32_8_D4_C : VMISpikeProgram {
  let rule = "R_TF_32_8_D4_C";
  let cell = "truncf 32->8 d(4)->c()";
  let op = "truncf";
  let srcBits = 32;
  let dstBits = 8;
  let srcLayout = "d(4)";
  let dstLayout = "c()";
  let partMap = PM_Quad;
  let resultParts = 1;
  let prologue = [SP_PsetSrc];
  let body = [SP_PsetDst, SP_Vcvt0, SP_Vcvt1, SP_Vcvt2, SP_Vcvt3, SP_Vor, SP_Vor, SP_Vor];
}

class VMISpikeCode {
  string rule = "";
  string cell = "";
  string codeText = "";
}

def SC_R_TF_16_8_D4_D2 : VMISpikeCode {
  let rule = "R_TF_16_8_D4_D2";
  let cell = "truncf 16->8 d(4)->d(2)";
  let codeText = [{
  spike_pset(16);
  for (int c = 0; c < 2; ++c) {
    spike_pset(8);
    spike_vcvt("EVEN");
    spike_vcvt("ODD");
    spike_vor();
  }
}];
}

def SC_R_TF_32_8_D4_C : VMISpikeCode {
  let rule = "R_TF_32_8_D4_C";
  let cell = "truncf 32->8 d(4)->c()";
  let codeText = [{
  spike_pset(32);
  spike_pset(8);
  spike_vcvt("P0");
  spike_vcvt("P1");
  spike_vcvt("P2");
  spike_vcvt("P3");
  spike_vor();
  spike_vor();
  spike_vor();
}];
}
