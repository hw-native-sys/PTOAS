// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Decode candidates by root; strings retain the embedded binary section lifetime.
#include "PTO/Transforms/VMIPATPatterns.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/ErrorHandling.h"
#include <algorithm>
#include <memory>
#include <limits>
#include <mutex>

namespace mlir::pto {
#ifdef PTO_VMIPAT_BINARY_DATA
extern "C" const unsigned char pto_vmipat_data_begin[];
extern "C" const unsigned char pto_vmipat_data_end[];
namespace {
constexpr uint64_t headerBytes = 40;

class CatalogReader {
public:
  CatalogReader() {
    auto begin = reinterpret_cast<uintptr_t>(pto_vmipat_data_begin);
    auto end = reinterpret_cast<uintptr_t>(pto_vmipat_data_end);
    if (end < begin) {
      fail();
    }
    size = end - begin;
    require(0, headerBytes);
    const llvm::StringRef magic(reinterpret_cast<const char *>(data), 8);
    if (magic != "VMIPAT05") {
      fail();
    }
    rows = word(8);
    strings = word(16);
    rootIndex = word(24);
    idIndex = word(32);
    if (strings > size ||
        rows > (size - headerBytes) / recordBytes) {
      fail();
    }
    if (rootIndex < strings || rootIndex > size || rows > (size - rootIndex) / 8 ||
        idIndex != rootIndex + rows * 8 || idIndex > size || rows > (size - idIndex) / 8) {
      fail();
    }
    if (strings != headerBytes + rows * recordBytes) {
      fail();
    }
  }

  uint64_t word(uint64_t offset) const {
    require(offset, 8);
    return llvm::support::endian::read64le(data + offset);
  }

  llvm::StringRef string(uint64_t offset) const {
    if (offset < strings || offset > rootIndex || rootIndex - offset < 8) {
      fail();
    }
    auto length = word(offset);
    if (length > rootIndex - offset - 8) {
      fail();
    }
    return llvm::StringRef(reinterpret_cast<const char *>(data + offset + 8), length);
  }

  unsigned smallInteger(uint64_t value) const {
    if (value > std::numeric_limits<uint32_t>::max()) {
      fail();
    }
    return static_cast<unsigned>(value);
  }

#define PTO_VMIPAT_DEFINE_READER
#include "VMIPATPatterns.gen.inc"
#undef PTO_VMIPAT_DEFINE_READER

  uint64_t rowCount() const { return rows; }

  uint64_t indexedRow(uint64_t position, bool byId) const {
    if (position >= rows) {
      fail();
    }
    uint64_t row = word((byId ? idIndex : rootIndex) + position * 8);
    if (row >= rows) {
      fail();
    }
    return row;
  }

  llvm::StringRef key(uint64_t row, bool byId) const {
    if (row >= rows) {
      fail();
    }
    return string(word(headerBytes + row * recordBytes + (byId ? 8 : 0)));
  }

  uint64_t lowerBound(llvm::StringRef value, bool byId, bool upper = false) const {
    uint64_t first = 0, last = rows;
    while (first < last) {
      uint64_t middle = first + (last - first) / 2;
      auto candidate = key(indexedRow(middle, byId), byId);
      if (candidate < value || (upper && candidate == value)) {
        first = middle + 1;
      } else {
        last = middle;
      }
    }
    return first;
  }

private:
  [[noreturn]] static void fail() {
    llvm::report_fatal_error("invalid embedded VMIPAT catalog");
  }
  void require(uint64_t offset, uint64_t length) const {
    if (offset > size || length > size - offset) {
      fail();
    }
  }
  const unsigned char *data = pto_vmipat_data_begin;
  uint64_t size = 0;
  uint64_t rows = 0;
  uint64_t strings = 0;
  uint64_t rootIndex = 0;
  uint64_t idIndex = 0;
};

struct RootStorage {
  std::vector<uint64_t> rows;
  std::vector<VMIPATPattern> patterns;
  std::vector<const VMIPATPattern *> pointers;
};

const CatalogReader &reader() {
  static const CatalogReader instance;
  return instance;
}

const RootStorage &rootStorage(llvm::StringRef root) {
  static std::mutex mutex;
  static llvm::StringMap<std::unique_ptr<RootStorage>> roots;
  std::lock_guard<std::mutex> lock(mutex);
  auto found = roots.find(root);
  if (found != roots.end()) {
    return *found->second;
  }
  auto storage = std::make_unique<RootStorage>();
  const auto &catalog = reader();
  for (uint64_t i = catalog.lowerBound(root, false); i < catalog.rowCount(); ++i) {
    uint64_t row = catalog.indexedRow(i, false);
    if (catalog.key(row, false) != root) {
      break;
    }
    storage->rows.push_back(row);
    storage->patterns.push_back(catalog.pattern(row));
  }
  for (const auto &pattern : storage->patterns) {
    storage->pointers.push_back(&pattern);
  }
  auto *result = storage.get();
  roots[root] = std::move(storage);
  return *result;
}
} // namespace

llvm::ArrayRef<VMIPATPattern> getVMIPATPatterns() {
  // Full enumeration remains explicit; normal root/ID queries avoid it.
  static const auto patterns = [] {
    std::vector<VMIPATPattern> result;
    const auto &catalog = reader();
    result.reserve(catalog.rowCount());
    for (uint64_t i = 0; i < catalog.rowCount(); ++i) {
      result.push_back(catalog.pattern(i));
    }
    return result;
  }();
  return patterns;
}

bool isVMIPATOwnedRoot(llvm::StringRef root) {
  const auto &catalog = reader();
  auto position = catalog.lowerBound(root, false);
  return position < catalog.rowCount() &&
         catalog.key(catalog.indexedRow(position, false), false) == root;
}

llvm::ArrayRef<llvm::StringRef> getVMIPATRootNames() {
  static const auto names = [] {
    std::vector<llvm::StringRef> result;
    const auto &catalog = reader();
    for (uint64_t i = 0; i < catalog.rowCount();) {
      auto name = catalog.key(catalog.indexedRow(i, false), false);
      result.push_back(name);
      i = catalog.lowerBound(name, false, true);
    }
    return result;
  }();
  return names;
}

ArrayRef<const VMIPATPattern *> getVMIPATPatternsForRoot(StringRef root) {
  return rootStorage(root).pointers;
}

const VMIPATPattern *findVMIPATPattern(llvm::StringRef id) {
  const auto &catalog = reader();
  auto position = catalog.lowerBound(id, true);
  if (position == catalog.rowCount()) {
    return nullptr;
  }
  auto row = catalog.indexedRow(position, true);
  if (catalog.key(row, true) != id) {
    return nullptr;
  }
  const auto &root = rootStorage(catalog.key(row, false));
  auto found = std::lower_bound(root.rows.begin(), root.rows.end(), row);
  if (found == root.rows.end() || *found != row) {
    llvm::report_fatal_error("invalid embedded VMIPAT root index");
  }
  return root.pointers[found - root.rows.begin()];
}
#else
#include "VMIPATCatalog.gen.inc"
bool isVMIPATOwnedRoot(llvm::StringRef root) {
  return !getVMIPATPatternsForRoot(root).empty();
}

llvm::ArrayRef<llvm::StringRef> getVMIPATRootNames() {
  static const auto names = [] {
    llvm::StringMap<bool> seen;
    std::vector<llvm::StringRef> result;
    for (const auto &pattern : getVMIPATPatterns()) {
      if (seen.try_emplace(pattern.opName, true).second) {
        result.push_back(pattern.opName);
      }
    }
    return result;
  }();
  return names;
}


ArrayRef<const VMIPATPattern *> getVMIPATPatternsForRoot(StringRef root) {
  static const auto index = [] {
    llvm::StringMap<SmallVector<const VMIPATPattern *>> result;
    for (const VMIPATPattern &pattern : getVMIPATPatterns()) {
      result[pattern.opName].push_back(&pattern);
    }
    return result;
  }();
  auto found = index.find(root);
  if (found == index.end()) {
    return {};
  }
  return found->second;
}

const VMIPATPattern *
findVMIPATPattern(llvm::StringRef id) {
  static const auto index = [] {
    llvm::StringMap<const VMIPATPattern *> result;
    for (const VMIPATPattern &pattern : getVMIPATPatterns()) {
      result[pattern.id] = &pattern;
    }
    return result;
  }();
  auto found = index.find(id);
  return found == index.end() ? nullptr : found->second;
}


#endif
} // namespace mlir::pto
