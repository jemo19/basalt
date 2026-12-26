#include "models/mistral5/image_group.hpp"

#include <cstdio>
#include <vector>

using namespace basalt;
using namespace basalt::models::mistral5;

int main() {
    std::vector<float> rows(3);
    model::PrefillImageSpan images[] = {
        {100, rows.data(), 660, {24, 25, 672, 700}},
        {760, rows.data(), 660, {24, 25, 672, 700}},
        {1420, rows.data(), 660, {24, 25, 672, 700}},
    };
    ImageGroupPlan plan;
    int fail = 0;
    const auto expect = [&](bool want, const char* name) {
        const bool got = image_group_plan(images, 3, true, false, false, true, plan);
        if (got != want) std::printf("FAIL %s\n", name), ++fail;
        if (!got && (plan.rows_each || plan.rows_total)) std::printf("FAIL stale %s plan\n", name), ++fail;
    };
    expect(true, "three adjacent equal pictures");
    if (plan.rows_each != 660 || plan.rows_total != 1980) ++fail;
    if (!image_group_plan(images, 2, true, false, false, true, plan) || plan.rows_each != 660 || plan.rows_total != 1320) ++fail;
    if (image_group_plan(nullptr, 3, true, false, false, true, plan) ||
        image_group_plan(images, 1, true, false, false, true, plan) ||
        image_group_plan(images, 4, true, false, false, true, plan))
        ++fail;
    images[1].pos++;
    expect(false, "text or a gap between pictures");
    images[1].pos--;
    images[0].pos = -1;
    expect(false, "negative position");
    images[0].pos = std::numeric_limits<int64_t>::max();
    expect(false, "position overflow");
    images[0].pos = 100;
    images[2].n_rows++;
    expect(false, "different row counts");
    images[2].n_rows--;
    images[2].grid.w++;
    expect(false, "different image shapes");
    // A different third picture must not disqualify the first two. Both pairs in A,A,B,B can be read.
    model::PrefillImageSpan pairs[] = {images[0], images[1], images[2], images[2]};
    pairs[3].pos += pairs[2].n_rows;
    if (!pairs[0].same_shape(pairs[1]) || pairs[0].same_shape(pairs[2]) || !pairs[2].same_shape(pairs[3])) ++fail;
    for (int start : {0, 2})
        if (!image_group_plan(pairs + start, 2, true, false, false, true, plan)) ++fail;
    images[2].grid.w--;
    images[2].rows = nullptr;
    expect(false, "missing data");
    images[2].rows = rows.data();
    if (image_group_plan(images, 3, false, false, false, true, plan) ||
        image_group_plan(images, 3, true, true, false, true, plan) ||
        image_group_plan(images, 3, true, false, true, true, plan) ||
        image_group_plan(images, 3, true, false, false, false, plan))
        ++fail;
    images[0].n_rows = images[1].n_rows = images[2].n_rows = 320;
    images[1].pos = images[0].pos + images[0].n_rows;
    images[2].pos = images[1].pos + images[1].n_rows;
    expect(false, "window-sized pictures");
    images[0].n_rows = images[1].n_rows = images[2].n_rows = 8193;
    images[1].pos = images[0].pos + images[0].n_rows;
    images[2].pos = images[1].pos + images[1].n_rows;
    expect(false, "excessively large pictures");
    std::printf("image_group_test: %s\n", fail ? "FAILED" : "ok");
    return fail ? 1 : 0;
}
