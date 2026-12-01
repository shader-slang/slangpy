// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "testing.h"
#include "sgl/core/deferred.h"

#include <stdexcept>
#include <vector>

using namespace sgl;

TEST_SUITE_BEGIN("deferred");

TEST_CASE("Deferred")
{
    SUBCASE("scope_exit")
    {
        int count = 0;
        {
            SGL_DEFERRED(++count;);
            CHECK(count == 0);
        }
        CHECK(count == 1);
    }

    SUBCASE("reverse_order")
    {
        std::vector<int> order;
        {
            SGL_DEFERRED(order.push_back(1););
            SGL_DEFERRED(order.push_back(2););
        }
        CHECK(order == std::vector<int>{2, 1});
    }

    SUBCASE("sees_later_changes")
    {
        // Variables are captured by reference, so the block sees their value at scope exit.
        int value = 0;
        int observed = -1;
        {
            SGL_DEFERRED(observed = value;);
            value = 42;
        }
        CHECK(observed == 42);
    }

    SUBCASE("exception")
    {
        int count = 0;
        auto func = [&]()
        {
            SGL_DEFERRED(++count;);
            throw std::runtime_error("error");
        };
        CHECK_THROWS_AS(func(), std::runtime_error);
        CHECK(count == 1);
    }
}

TEST_SUITE_END();
