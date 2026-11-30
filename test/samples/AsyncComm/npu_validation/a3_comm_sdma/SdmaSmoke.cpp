// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>

#include <acl/acl.h>

#if defined(__CCE_AICORE__)
#include "a3_comm_sdma-pto.cpp"
#else
#include <pto/comm/async/sdma/sdma_workspace_manager.hpp>
#endif

namespace {
constexpr size_t kElements = 128;
constexpr size_t kStride = 2 * kElements;
constexpr int32_t kCanary = -7;
using Data = std::array<int32_t, 5 * kStride>;
} // namespace

__global__ __aicore__ void LaunchA3Sdma(__gm__ int32_t *data, __gm__ int8_t *workspace)
{
#if defined(__CCE_AICORE__)
    a3_comm_sdma(data + kStride, data, data + 3 * kStride, data + 2 * kStride, workspace, data + 4 * kStride);
#endif
}

#if !defined(__CCE_AICORE__)
namespace {

std::string_view ReadEnv(const char *name)
{
    const char *value = std::getenv(name);
    return value == nullptr ? std::string_view{} : std::string_view(value);
}

bool HasNightlyDevices()
{
    const auto repository = ReadEnv("ATOMGIT_REPOSITORY");
    const auto workflow = ReadEnv("ATOMGIT_WORKFLOW");
    const auto job = ReadEnv("ATOMGIT_JOB");
    return ReadEnv("TASKQUEUE_INSIDE").empty() && ReadEnv("ATOMGIT_ACTIONS") == "true" &&
           (repository == "cann/pto-as" || repository == "CANN/pto-as") && workflow == "A3 Nightly Board" &&
           (job == "a3-board" || job == "A3 nightly board validation");
}

bool Check(aclError status, const char *operation)
{
    if (status == ACL_SUCCESS) {
        return true;
    }
    std::fprintf(stderr, "%s failed with ACL error %d\n", operation, status);
    return false;
}

class SdmaSmoke {
public:
    SdmaSmoke() = default;
    SdmaSmoke(const SdmaSmoke &) = delete;
    SdmaSmoke &operator=(const SdmaSmoke &) = delete;

    ~SdmaSmoke()
    {
        if (stream != nullptr) {
            Check(aclrtDestroyStream(stream), "aclrtDestroyStream");
        }
        manager.Finalize();
        if (workspace != nullptr) {
            Check(aclrtFree(workspace), "aclrtFree workspace");
        }
        if (data != nullptr) {
            Check(aclrtFree(data), "aclrtFree data");
        }
    }

    bool Run()
    {
        uint64_t workspaceBytes = 0;
        if (!Check(aclrtCreateStream(&stream), "aclrtCreateStream") ||
            !Check(aclrtMalloc(&data, sizeof(Data), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc data") ||
            !Check(manager.GetWorkspaceSize(&workspaceBytes), "GetWorkspaceSize") ||
            !Check(aclrtMalloc(&workspace, workspaceBytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc workspace")) {
            return false;
        }
        if (!manager.Init(workspace, workspaceBytes)) {
            std::fprintf(stderr, "Failed to initialize the SDMA workspace\n");
            return false;
        }

        Data input{};
        input.fill(kCanary);
        for (size_t i = 0; i < kElements; ++i) {
            input[i] = static_cast<int32_t>(1000 + i);
            input[2 * kStride + i] = -static_cast<int32_t>(2000 + i);
        }
        if (!Check(aclrtMemcpy(data, sizeof(input), input.data(), sizeof(input), ACL_MEMCPY_HOST_TO_DEVICE),
                   "copy input")) {
            return false;
        }
        LaunchA3Sdma<<<1, nullptr, stream>>>(static_cast<int32_t *>(data), static_cast<int8_t *>(workspace));
        Data output{};
        if (!Check(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream") ||
            !Check(aclrtMemcpy(output.data(), sizeof(output), data, sizeof(output), ACL_MEMCPY_DEVICE_TO_HOST),
                   "read output")) {
            return false;
        }
        for (size_t i = 0; i < kElements; ++i) {
            input[kStride + i] = input[i];
            input[3 * kStride + i] = input[2 * kStride + i];
        }
        input[4 * kStride] = 1;
        input[4 * kStride + 1] = 1;
        for (size_t i = 0; i < input.size(); ++i) {
            if (input[i] != output[i]) {
                std::fprintf(stderr, "SDMA mismatch at word %zu: got %d, expected %d\n", i, output[i], input[i]);
                return false;
            }
        }
        return true;
    }

private:
    aclrtStream stream = nullptr;
    void *data = nullptr;
    void *workspace = nullptr;
    pto::comm::sdma::SdmaWorkspaceManager manager;
};

} // namespace

int main(int argc, char **argv)
{
    const bool nightly = HasNightlyDevices();
    if (argc == 2 && std::string_view(argv[1]) == "--has-nightly-devices") {
        return nightly ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    auto id = nightly ? ReadEnv("DEVICE_ID") : ReadEnv("TASK_DEVICE");
    if (nightly && id.empty()) {
        id = "0";
    }
    if (argc != 1 || (!nightly && ReadEnv("TASKQUEUE_INSIDE").empty()) || id.empty()) {
        std::fprintf(stderr, "A3 SDMA needs a GitCode A3 Nightly or TaskQueue device assignment\n");
        return EXIT_FAILURE;
    }
    id = id.substr(0, id.find(','));
    int32_t device = -1;
    const auto parsed = std::from_chars(id.data(), id.data() + id.size(), device);
    if (parsed.ec != std::errc{} || parsed.ptr != id.data() + id.size() || device < 0 ||
        !Check(aclInit(nullptr), "aclInit")) {
        return EXIT_FAILURE;
    }
    const bool mapped = nightly || Check(aclrtGetLogicDevIdByPhyDevId(device, &device), "map reserved device");
    const bool selected = mapped && Check(aclrtSetDevice(device), "aclrtSetDevice");
    bool passed = false;
    if (selected) {
        SdmaSmoke smoke;
        passed = smoke.Run();
    }
    const bool reset = !selected || Check(aclrtResetDevice(device), "aclrtResetDevice");
    const bool finalized = Check(aclFinalize(), "aclFinalize");
    if (!passed || !reset || !finalized) {
        return EXIT_FAILURE;
    }
    std::puts("A3 SDMA TPUT_ASYNC/TGET_ASYNC verification passed");
    return EXIT_SUCCESS;
}
#endif
