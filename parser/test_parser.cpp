#include <cassert>
#include <cstdio>

#include "ovd_parser.cpp"

static uint16_t to_half(float f)
{
    uint32_t x; std::memcpy(&x, &f, 4);
    return f == 0 ? 0 : (uint16_t)(((x >> 16) & 0x8000) | ((((x >> 23) & 0xff) - 127 + 15) << 10) | ((x >> 13) & 0x3ff));
}

static NvDsInferLayerInfo layer(const char *name, NvDsInferDataType t, void *buf, unsigned n, unsigned a, unsigned b)
{
    return {t, {3, {n, a, b}, n * a * b}, name, buf};
}

int main()
{
    float det[4][6] = {{10, 10, 50, 50, 0.9f, 0}, {12, 12, 52, 52, 0.8f, 0}, {0, 0, 100, 30, 0.7f, 1}, {60, 60, 90, 90, 0.1f, 0}};
    uint16_t det16[4][6]; for (int i = 0; i < 4; ++i) for (int j = 0; j < 6; ++j) det16[i][j] = to_half(det[i][j]);
    float mask[4][4][4]; uint16_t mask16[4][4][4];
    for (int i = 0; i < 4; ++i) for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) { mask[i][r][c] = i + 0.1f * c + 0.01f * r; mask16[i][r][c] = to_half(mask[i][r][c]); }
    NvDsInferNetworkInfo net = {100, 100, 3};
    NvDsInferParseDetectionParams params = {2, {}, {0.3f, 0.3f}};

    for (int half = 0; half < 2; ++half) {
        std::vector<NvDsInferLayerInfo> out = {half ? layer("detections", HALF, det16, 4, 6, 1) : layer("detections", FLOAT, det, 4, 6, 1)};
        out[0].inferDims.numDims = 2;
        std::vector<NvDsInferObjectDetectionInfo> objs;
        assert(OvdParseBoxes(out, net, params, objs));
        assert(objs.size() == 2);
        assert(objs[0].classId == 0 && std::abs(objs[0].detectionConfidence - 0.9f) < 2e-3f && std::abs(objs[0].left - 10) < 0.1f);
        assert(objs[1].classId == 1);

        NvDsInferParseDetectionParams strict = {2, {}, {0.3f, 0.95f}};
        objs.clear();
        assert(OvdParseBoxes(out, net, strict, objs) && objs.size() == 1 && objs[0].classId == 0);

        std::vector<NvDsInferLayerInfo> both = {out[0], half ? layer("masks", HALF, mask16, 4, 4, 4) : layer("masks", FLOAT, mask, 4, 4, 4)};
        std::vector<NvDsInferInstanceMaskInfo> inst;
        assert(OvdParseBoxesMasks(both, net, params, inst) && inst.size() == 2);
        auto near = [](float a, float b) { return std::abs(a - b) < 3e-3f; };
        const float u0[4] = {0.1f, 0.5f, 0.9f, 1.3f};
        assert(inst[0].mask && inst[0].mask_width == 4 && inst[0].mask_height == 4 && inst[0].mask_size == 16 * sizeof(float));
        for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) assert(near(inst[0].mask[r * 4 + c], 0.1f * u0[c] + 0.01f * u0[r]));
        const float u2[8] = {0, 0.25f, 0.75f, 1.25f, 1.75f, 2.25f, 2.75f, 3}, v2[3] = {0, 0.1f, 0.5f};
        assert(inst[1].mask && inst[1].mask_width == 8 && inst[1].mask_height == 3 && std::abs(inst[1].left) < 0.1f && std::abs(inst[1].width - 100) < 0.1f);
        for (int r = 0; r < 3; ++r) for (int c = 0; c < 8; ++c) assert(near(inst[1].mask[r * 8 + c], 2 + 0.1f * u2[c] + 0.01f * v2[r]));
        for (auto &o : inst) std::free(o.mask);
    }

    setenv("OVD_SNAPSHOT_PREFIX", "output/test_snapshot_", 1);
    auto write_snapshot = [](unsigned gen, unsigned rows, unsigned slots, int base) {
        uint8_t file[2][3][4];
        for (unsigned r = 0; r < 2; ++r) for (unsigned k = 0; k < 3; ++k) for (unsigned t = 0; t < 4; ++t) file[r][k][t] = base + 100 * r + 10 * k + t;
        std::string path = "output/test_snapshot_g" + std::to_string(gen) + "_text_mask.bin";
        FILE *f = fopen(path.c_str(), "wb"); fwrite(file, 1, rows * slots * 4, f); fclose(f);
        f = fopen("output/test_snapshot_meta.txt.tmp", "w"); fprintf(f, "%u %u %u\n", rows, slots, gen); fclose(f);
        std::rename("output/test_snapshot_meta.txt.tmp", "output/test_snapshot_meta.txt");
    };
    write_snapshot(0, 2, 3, 0);
    uint8_t buf[2][2][4];
    std::vector<NvDsInferLayerInfo> in = {{UINT8, {2, {2, 4}, 8}, "text_mask", buf}};
    assert(NvDsInferInitializeInputLayers(in, net, 2));
    for (int r = 0; r < 2; ++r) for (int k = 0; k < 2; ++k) for (int t = 0; t < 4; ++t) assert(buf[r][k][t] == 100 * r + 10 * k + t);

    auto parse_gen = [&](int cls) {
        float one[1][6] = {{10, 10, 50, 50, 0.9f, (float)cls}};
        std::vector<NvDsInferLayerInfo> o = {layer("detections", FLOAT, one, 1, 6, 1)};
        o[0].inferDims.numDims = 2;
        std::vector<NvDsInferObjectDetectionInfo> objs;
        assert(OvdParseBoxes(o, net, params, objs) && objs.size() == 1);
        return objs[0].classId;
    };
    assert(!NvDsInferUpdateInputLayers(in, net, 2, 2));
    assert(parse_gen(1) == 1 && parse_gen(1) == 1);
    write_snapshot(2, 2, 3, 70);
    std::remove("output/test_snapshot_g2_text_mask.bin");
    assert(!NvDsInferUpdateInputLayers(in, net, 2, 1));
    assert(!NvDsInferUpdateInputLayers(in, net, 2, 0));
    write_snapshot(3, 2, 3, 70);
    assert(NvDsInferUpdateInputLayers(in, net, 2, 3));
    for (int r = 0; r < 2; ++r) for (int k = 0; k < 2; ++k) for (int t = 0; t < 4; ++t) assert(buf[r][k][t] == 70 + 100 * r + 10 * k + t);
    assert(!NvDsInferUpdateInputLayers(in, net, 2, 2));
    assert(parse_gen(1) == 1);
    assert(parse_gen(1) == 3 * CLASS_STRIDE + 1 && parse_gen(1) == 3 * CLASS_STRIDE + 1 && parse_gen(0) == 3 * CLASS_STRIDE);
    assert(parse_gen(2) == 3 * CLASS_STRIDE + 2);
    for (const char *n : {"output/test_snapshot_meta.txt", "output/test_snapshot_g0_text_mask.bin", "output/test_snapshot_g2_text_mask.bin", "output/test_snapshot_g3_text_mask.bin"}) std::remove(n);
    std::puts("parser tests passed (float32 and float16, snapshot input layers, live update with generation tags)");
}
