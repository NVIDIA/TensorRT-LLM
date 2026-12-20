/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <cassert>
#include <condition_variable>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace tensorrt_llm::runtime
{

class WorkerPool
{
public:
    explicit WorkerPool(std::size_t numWorkers = 1, std::int32_t deviceId = -1);

    WorkerPool(WorkerPool const&) = delete;
    WorkerPool(WorkerPool&&) = delete;
    WorkerPool& operator=(WorkerPool const&) = delete;
    WorkerPool& operator=(WorkerPool&&) = delete;
    ~WorkerPool();

    template <class F>
    auto enqueue(F&& task) -> std::future<std::invoke_result_t<std::decay_t<F>&>>
    {
        using TaskType = std::decay_t<F>;
        using returnType = std::invoke_result_t<TaskType&>;
        auto taskPromise = std::make_shared<std::promise<returnType>>();
        auto future = taskPromise->get_future();
        {
            std::lock_guard<std::mutex> lock(mQueueMutex);
            mTasks.push(
                [taskHolder = std::optional<TaskType>(std::in_place, std::forward<F>(task)),
                    taskPromise = std::move(taskPromise)]() mutable
                {
                    try
                    {
                        if constexpr (std::is_void_v<returnType>)
                        {
                            (*taskHolder)();
                            // Destroy task captures before fulfilling the future so callers do not race teardown.
                            taskHolder.reset();
                            taskPromise->set_value();
                        }
                        else if constexpr (std::is_reference_v<returnType>)
                        {
                            returnType result = (*taskHolder)();
                            taskHolder.reset();
                            taskPromise->set_value(result);
                        }
                        else
                        {
                            returnType result = (*taskHolder)();
                            taskHolder.reset();
                            taskPromise->set_value(std::move(result));
                        }
                    }
                    catch (...)
                    {
                        auto const exception = std::current_exception();
                        taskHolder.reset();
                        taskPromise->set_exception(exception);
                    }
                });
        }
        condition.notify_one();
        return future;
    }

private:
    std::vector<std::thread> mWorkers;
    std::queue<std::function<void()>> mTasks;

    std::mutex mQueueMutex;
    std::condition_variable condition;
    bool stop{};
};

} // namespace tensorrt_llm::runtime
