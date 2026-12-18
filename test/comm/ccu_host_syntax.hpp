// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_TEST_COMM_CCU_HOST_SYNTAX_HPP
#define PTO_TEST_COMM_CCU_HOST_SYNTAX_HPP

// Only for -fsyntax-only on the rewritten AIV. Use the CPU tensor types and
// intrinsic declarations, without CPU instruction implementations (their
// TWAIT conflicts with the device version included by ccu_event.hpp).
#define PTO_INSTR_HPP
#include <pto/pto-inst.hpp>

// Enable the real A5 completion and submit headers in the extracted source.
// The host has no device trap intrinsic. No code is linked or executed.
void trap();
#define PTO_NPU_ARCH_A5

#endif // PTO_TEST_COMM_CCU_HOST_SYNTAX_HPP
