// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "acl/acl.h"
#include "test_common.h"
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>

using namespace PtoTestCommon;

#define ACL_CHECK(expr)                                                                                    \
    do {                                                                                                   \
        const aclError _ret = (expr);                                                                      \
        if (_ret != ACL_SUCCESS) {                                                                         \
            std::fprintf(stderr, "[ERROR] %s failed: %d (%s:%d)\n", #expr, (int)_ret, __FILE__, __LINE__); \
            rc = 1;                                                                                        \
            goto cleanup;                                                                                  \
        }                                                                                                  \
    } while (0)

void LaunchVmi_masked_load_partial_group_users_kernel(float* src, float* copy, float* sum, void* stream);

int main()
{
    constexpr size_t kRows = 8;
    constexpr size_t kCols = 32;
    constexpr size_t kSrcElems = kRows * kCols;
    constexpr size_t kSumElems = kRows;
    size_t srcBytes = kSrcElems * sizeof(float);
    size_t copyBytes = kSrcElems * sizeof(float);
    size_t sumBytes = kSumElems * sizeof(float);
    float* srcHost = nullptr;
    float* copyHost = nullptr;
    float* sumHost = nullptr;
    float* srcDevice = nullptr;
    float* copyDevice = nullptr;
    float* sumDevice = nullptr;
    int rc = 0;
    bool aclInited = false;
    bool deviceSet = false;
    int deviceId = 0;
    aclrtStream stream = nullptr;

    ACL_CHECK(aclInit(nullptr));
    aclInited = true;
    if (const char* envDevice = std::getenv("ACL_DEVICE_ID")) {
        char* end = nullptr;
        errno = 0;
        long parsed = std::strtol(envDevice, &end, 10);
        if (errno != 0 || end == envDevice || *end != '\0' || parsed < 0 || parsed > INT_MAX) {
            std::fprintf(stderr, "Invalid ACL_DEVICE_ID\n");
            rc = 1;
            goto cleanup;
        }
        deviceId = static_cast<int>(parsed);
    }
    ACL_CHECK(aclrtSetDevice(deviceId));
    deviceSet = true;
    ACL_CHECK(aclrtCreateStream(&stream));
    ACL_CHECK(aclrtMallocHost((void**)(&srcHost), srcBytes));
    ACL_CHECK(aclrtMallocHost((void**)(&copyHost), copyBytes));
    ACL_CHECK(aclrtMallocHost((void**)(&sumHost), sumBytes));
    ACL_CHECK(aclrtMalloc((void**)&srcDevice, srcBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)&copyDevice, copyBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void**)&sumDevice, sumBytes, ACL_MEM_MALLOC_HUGE_FIRST));

    {
        size_t actualBytes = 0;
        bool readOK = ReadFile("./v1.bin", actualBytes, srcHost, srcBytes);
        if (!readOK || actualBytes != srcBytes) {
            std::fprintf(stderr, "Invalid v1.bin size or read failure\n");
            rc = 1;
            goto cleanup;
        }
    }
    {
        size_t actualBytes = 0;
        bool readOK = ReadFile("./v2.bin", actualBytes, copyHost, copyBytes);
        if (!readOK || actualBytes != copyBytes) {
            std::fprintf(stderr, "Invalid v2.bin size or read failure\n");
            rc = 1;
            goto cleanup;
        }
    }
    {
        size_t actualBytes = 0;
        bool readOK = ReadFile("./v3.bin", actualBytes, sumHost, sumBytes);
        if (!readOK || actualBytes != sumBytes) {
            std::fprintf(stderr, "Invalid v3.bin size or read failure\n");
            rc = 1;
            goto cleanup;
        }
    }
    ACL_CHECK(aclrtMemcpy(srcDevice, srcBytes, srcHost, srcBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(copyDevice, copyBytes, copyHost, copyBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(sumDevice, sumBytes, sumHost, sumBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    LaunchVmi_masked_load_partial_group_users_kernel(srcDevice, copyDevice, sumDevice, stream);
    ACL_CHECK(aclrtSynchronizeStream(stream));
    ACL_CHECK(aclrtMemcpy(copyHost, copyBytes, copyDevice, copyBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    ACL_CHECK(aclrtMemcpy(sumHost, sumBytes, sumDevice, sumBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    if (!WriteFile("./v2.bin", copyHost, copyBytes)) {
        std::fprintf(stderr, "Failed to write v2.bin\n");
        rc = 1;
        goto cleanup;
    }
    if (!WriteFile("./v3.bin", sumHost, sumBytes)) {
        std::fprintf(stderr, "Failed to write v3.bin\n");
        rc = 1;
        goto cleanup;
    }

cleanup:
    aclrtFree(srcDevice);
    aclrtFree(copyDevice);
    aclrtFree(sumDevice);
    aclrtFreeHost(srcHost);
    aclrtFreeHost(copyHost);
    aclrtFreeHost(sumHost);
    if (stream) {
        aclrtDestroyStream(stream);
    }
    if (deviceSet) {
        aclrtResetDevice(deviceId);
    }
    if (aclInited) {
        aclFinalize();
    }
    return rc;
}
