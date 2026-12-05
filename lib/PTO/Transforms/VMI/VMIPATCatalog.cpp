// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// Generated candidate construction and indexes share the same numeric row identity.
#include "PTO/IR/PTO.h"
#include "PTO/Transforms/VMIPATPatterns.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/Endian.h"
#include <algorithm>
#include <memory>
#include <mutex>
namespace mlir::pto {
namespace {
#include "VMIPATCatalog.gen.inc"
struct RootStorage {
    std::vector<uint64_t> rows;
    std::vector<VMIPATPattern> patterns;
    std::vector<const VMIPATPattern*> pointers;
};

const VMIPATCatalog& reader()
{
    static const VMIPATCatalog instance;
    return instance;
}

const RootStorage& rootStorage(llvm::StringRef root)
{
    static std::mutex mutex;
    static llvm::StringMap<std::unique_ptr<RootStorage>> roots;
    std::lock_guard<std::mutex> lock(mutex);
    auto found = roots.find(root);
    if (found != roots.end()) {
        return *found->second;
    }
    auto storage = std::make_unique<RootStorage>();
    const auto& catalog = reader();
    for (uint64_t i = catalog.lowerBound(root, false); i < catalog.rowCount(); ++i) {
        uint64_t row = catalog.indexedRow(i, false);
        if (catalog.key(row, false) != root) {
            break;
        }
        storage->rows.push_back(row);
        storage->patterns.push_back(catalog.pattern(row));
    }
    for (const auto& pattern : storage->patterns) {
        storage->pointers.push_back(&pattern);
    }
    auto* result = storage.get();
    roots[root] = std::move(storage);
    return *result;
}
} // namespace

bool isVMIPATOwnedRoot(llvm::StringRef root)
{
    const auto& catalog = reader();
    auto position = catalog.lowerBound(root, false);
    return position < catalog.rowCount() && catalog.key(catalog.indexedRow(position, false), false) == root;
}

llvm::ArrayRef<llvm::StringRef> getVMIPATRootNames()
{
    static const auto names = [] {
        std::vector<llvm::StringRef> result;
        const auto& catalog = reader();
        for (uint64_t i = 0; i < catalog.rowCount();) {
            auto name = catalog.key(catalog.indexedRow(i, false), false);
            result.push_back(name);
            i = catalog.lowerBound(name, false, true);
        }
        return result;
    }();
    return names;
}

ArrayRef<const VMIPATPattern*> getVMIPATPatternsForRoot(StringRef root) { return rootStorage(root).pointers; }

const VMIPATPattern* findVMIPATPattern(uint32_t row)
{
    const auto& catalog = reader();
    if (row >= catalog.rowCount()) {
        return nullptr;
    }
    const auto& root = rootStorage(catalog.key(row, false));
    auto found = std::lower_bound(root.rows.begin(), root.rows.end(), row);
    if (found == root.rows.end() || *found != row) {
        llvm::report_fatal_error("invalid embedded VMIPAT root index");
    }
    return root.pointers[found - root.rows.begin()];
}
#include "VMIPATQuery.gen.inc"
uint32_t getVMIPATPatternOrder(uint32_t row) { return legacyTieRank(row); }
} // namespace mlir::pto
