#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "nvdsinfer_custom_impl.h"

static const float SCORE_THRESHOLD = 0.3f;
static const float NMS_IOU_THRESH  = 0.6f;
static const int   MASK_H          = 36;
static const int   MASK_W          = 36;
static const float MASK_OVERSAMPLE = 2.0f;
static const int   CLASS_STRIDE    = 16;
static const int   GEN_MOD         = 8;

struct LiveState {
    std::mutex mu;
    bool text = false;
    unsigned applied = 0, failed = ~0u;
    unsigned long long queued = 0, parsed = 0;
    std::vector<std::pair<unsigned long long, unsigned>> starts;
};
static LiveState g_live;

static unsigned frame_generation()
{
    std::lock_guard<std::mutex> lk(g_live.mu);
    if (!g_live.text) return 0;
    unsigned long long n = g_live.parsed++;
    size_t keep = 0;
    for (size_t i = 0; i < g_live.starts.size(); ++i)
        if (g_live.starts[i].first <= n) keep = i;
    g_live.starts.erase(g_live.starts.begin(), g_live.starts.begin() + keep);
    return g_live.starts.front().second;
}

static float fp16_to_float(uint16_t h)
{
    uint32_t sign =  (h >> 15) & 0x1u;
    uint32_t exp  =  (h >> 10) & 0x1fu;
    uint32_t mant =   h        & 0x3ffu;
    uint32_t f;

    if (exp == 0) {
        if (mant == 0) {
            f = sign << 31;
        } else {
            exp = 1;
            while (!(mant & 0x400u)) { mant <<= 1; --exp; }
            mant &= 0x3ffu;
            f = (sign << 31) | ((exp + 127u - 15u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = (sign << 31) | 0x7f800000u | (mant << 13);
    } else {
        f = (sign << 31) | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float result;
    std::memcpy(&result, &f, sizeof(float));
    return result;
}

static float at(const NvDsInferLayerInfo &l, size_t i)
{
    return l.dataType == HALF ? fp16_to_float(((const uint16_t *)l.buffer)[i]) : ((const float *)l.buffer)[i];
}

static float iou_xyxy(float ax1, float ay1, float ax2, float ay2,
                      float bx1, float by1, float bx2, float by2)
{
    float ix1 = std::max(ax1, bx1), iy1 = std::max(ay1, by1);
    float ix2 = std::min(ax2, bx2), iy2 = std::min(ay2, by2);
    float inter = std::max(0.0f, ix2 - ix1) * std::max(0.0f, iy2 - iy1);
    if (inter == 0.0f) return 0.0f;
    float a = (ax2 - ax1) * (ay2 - ay1);
    float b = (bx2 - bx1) * (by2 - by1);
    return inter / (a + b - inter);
}

struct Det {
    float x1, y1, x2, y2, score;
    int   cls_id, query_idx;
};

static std::vector<Det> collect_and_nms(
    const NvDsInferLayerInfo &det, int N,
    const std::vector<float> &threshVec)
{
    std::vector<Det> candidates;
    candidates.reserve(32);

    for (int i = 0; i < N; ++i) {
        size_t o     = (size_t)i * 6;
        float score  = at(det, o + 4);
        int   cls    = (int)(at(det, o + 5) + 0.5f);

        float thresh = SCORE_THRESHOLD;
        if (!threshVec.empty())
            thresh = (cls >= 0 && cls < (int)threshVec.size())
                     ? threshVec[cls] : threshVec[0];

        if (score < thresh) continue;
        float x1 = at(det, o), y1 = at(det, o + 1);
        float x2 = at(det, o + 2), y2 = at(det, o + 3);
        if (x2 <= x1 || y2 <= y1) continue;

        candidates.push_back({x1, y1, x2, y2, score, cls, i});
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const Det &a, const Det &b){ return a.score > b.score; });

    std::vector<bool> sup(candidates.size(), false);
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (sup[i]) continue;
        for (size_t j = i + 1; j < candidates.size(); ++j) {
            if (sup[j] || candidates[i].cls_id != candidates[j].cls_id) continue;
            if (iou_xyxy(candidates[i].x1, candidates[i].y1,
                         candidates[i].x2, candidates[i].y2,
                         candidates[j].x1, candidates[j].y1,
                         candidates[j].x2, candidates[j].y2) > NMS_IOU_THRESH)
                sup[j] = true;
        }
    }

    std::vector<Det> out;
    for (size_t i = 0; i < candidates.size(); ++i)
        if (!sup[i]) out.push_back(candidates[i]);
    return out;
}

static bool parse_det(
    std::vector<NvDsInferLayerInfo> const &outputLayersInfo,
    NvDsInferParseDetectionParams   const &detectionParams,
    std::vector<NvDsInferObjectDetectionInfo> &objectList)
{
    const NvDsInferLayerInfo *det_layer = nullptr;
    for (const auto &l : outputLayersInfo)
        if (std::string(l.layerName) == "detections") { det_layer = &l; break; }
    if (!det_layer && !outputLayersInfo.empty())
        det_layer = &outputLayersInfo[0];
    if (!det_layer) return false;

    unsigned gen_code = frame_generation() % GEN_MOD * CLASS_STRIDE;

    int N = det_layer->inferDims.d[0];
    if (N <= 0) return false;

    auto dets = collect_and_nms(*det_layer, N, detectionParams.perClassPreclusterThreshold);

    for (const auto &d : dets) {
        NvDsInferObjectDetectionInfo obj = {};
        obj.classId             = (unsigned int)d.cls_id + gen_code;
        obj.detectionConfidence = d.score;
        obj.left                = d.x1;
        obj.top                 = d.y1;
        obj.width               = d.x2 - d.x1;
        obj.height              = d.y2 - d.y1;
        objectList.push_back(obj);
    }
    return true;
}

extern "C"
bool OvdParseBoxes(
    std::vector<NvDsInferLayerInfo> const &outputLayersInfo,
    NvDsInferNetworkInfo              const &networkInfo,
    NvDsInferParseDetectionParams     const &detectionParams,
    std::vector<NvDsInferObjectDetectionInfo> &objectList)
{
    return parse_det(outputLayersInfo, detectionParams, objectList);
}

CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(OvdParseBoxes);


static float *box_mask(const NvDsInferLayerInfo &l, size_t src, int mask_w, int mask_h,
                       float bx, float by, float bw, float bh, int &ow, int &oh)
{
    ow = std::max(2, (int)std::ceil(bw * MASK_OVERSAMPLE - 1e-3f));
    oh = std::max(2, (int)std::ceil(bh * MASK_OVERSAMPLE - 1e-3f));
    float *out = (float *)std::malloc((size_t)ow * oh * sizeof(float));
    if (!out) return nullptr;
    std::vector<int>   x0(ow), x1(ow);
    std::vector<float> fx(ow);
    for (int c = 0; c < ow; ++c) {
        float u  = bx + (c + 0.5f) * bw / ow - 0.5f;
        int   i  = (int)std::floor(u);
        fx[c] = u - i;
        x0[c] = std::clamp(i,     0, mask_w - 1);
        x1[c] = std::clamp(i + 1, 0, mask_w - 1);
    }
    for (int r = 0; r < oh; ++r) {
        float v  = by + (r + 0.5f) * bh / oh - 0.5f;
        int   j  = (int)std::floor(v);
        float fy = v - j;
        size_t r0 = src + (size_t)std::clamp(j,     0, mask_h - 1) * mask_w;
        size_t r1 = src + (size_t)std::clamp(j + 1, 0, mask_h - 1) * mask_w;
        for (int c = 0; c < ow; ++c) {
            float top = at(l, r0 + x0[c]) * (1 - fx[c]) + at(l, r0 + x1[c]) * fx[c];
            float bot = at(l, r1 + x0[c]) * (1 - fx[c]) + at(l, r1 + x1[c]) * fx[c];
            out[r * ow + c] = top * (1 - fy) + bot * fy;
        }
    }
    return out;
}

extern "C"
bool OvdParseBoxesMasks(
    std::vector<NvDsInferLayerInfo> const &outputLayersInfo,
    NvDsInferNetworkInfo              const &networkInfo,
    NvDsInferParseDetectionParams     const &detectionParams,
    std::vector<NvDsInferInstanceMaskInfo>  &objectList)
{
    const NvDsInferLayerInfo *det_layer   = nullptr;
    const NvDsInferLayerInfo *masks_layer = nullptr;

    for (const auto &l : outputLayersInfo) {
        std::string name(l.layerName);
        if (name == "detections") det_layer   = &l;
        if (name == "masks")      masks_layer = &l;
    }
    if (!det_layer || !masks_layer) {
        if (outputLayersInfo.size() >= 2) {
            det_layer   = &outputLayersInfo[0];
            masks_layer = &outputLayersInfo[1];
        } else {
            return false;
        }
    }

    unsigned gen_code = frame_generation() % GEN_MOD * CLASS_STRIDE;

    int N = det_layer->inferDims.d[0];
    if (N <= 0) return false;

    int mask_h = (masks_layer->inferDims.numDims >= 3) ? masks_layer->inferDims.d[1] : MASK_H;
    int mask_w = (masks_layer->inferDims.numDims >= 3) ? masks_layer->inferDims.d[2] : MASK_W;

    float net_w = (float)networkInfo.width;
    float net_h = (float)networkInfo.height;

    auto dets = collect_and_nms(*det_layer, N, detectionParams.perClassPreclusterThreshold);

    for (const auto &d : dets) {
        NvDsInferInstanceMaskInfo obj = {};
        obj.classId             = (unsigned int)d.cls_id + gen_code;
        obj.detectionConfidence = d.score;
        obj.left                = d.x1;
        obj.top                 = d.y1;
        obj.width               = d.x2 - d.x1;
        obj.height              = d.y2 - d.y1;

        int ow = 0, oh = 0;
        float *m = box_mask(*masks_layer, (size_t)d.query_idx * mask_h * mask_w, mask_w, mask_h,
                            d.x1 * mask_w / net_w, d.y1 * mask_h / net_h,
                            (d.x2 - d.x1) * mask_w / net_w, (d.y2 - d.y1) * mask_h / net_h, ow, oh);
        if (m) {
            obj.mask        = m;
            obj.mask_width  = (unsigned int)ow;
            obj.mask_height = (unsigned int)oh;
            obj.mask_size   = ow * oh * sizeof(float);
        }
        objectList.push_back(obj);
    }
    return true;
}

CHECK_CUSTOM_INSTANCE_MASK_PARSE_FUNC_PROTOTYPE(OvdParseBoxesMasks);

static size_t elemSize(NvDsInferDataType t)
{
    switch (t) {
    case INT64: return 8;
    case INT32: case FLOAT: return 4;
    case HALF: return 2;
    case INT8: case UINT8: return 1;
    default: return 0;
    }
}

static bool read_meta(const std::string &prefix, unsigned &rows, unsigned &slots, unsigned &gen)
{
    FILE *mf = fopen((prefix + "meta.txt").c_str(), "r");
    if (!mf) return false;
    bool ok = fscanf(mf, "%u %u %u", &rows, &slots, &gen) == 3;
    fclose(mf);
    return ok;
}

static std::string snapshot_prefix()
{
    const char *env = std::getenv("OVD_SNAPSHOT_PREFIX");
    return env && *env ? env : "/dev/shm/ovd_";
}

static bool load_snapshot(std::vector<NvDsInferLayerInfo> const &layers, unsigned maxBatchSize,
                          unsigned fileRows, unsigned fileSlots, unsigned gen, bool verbose)
{
    std::string prefix = snapshot_prefix() + "g" + std::to_string(gen) + "_";
    for (auto const &layer : layers) {
        size_t es = elemSize(layer.dataType);
        int slots = layer.inferDims.numDims > 0 ? layer.inferDims.d[0] : 0;
        if (slots <= 0) {
            printf("[ovd] layer %s has unresolved slot dim (d[0]=%d)\n", layer.layerName, slots);
            return false;
        }
        size_t slotBytes = layer.inferDims.numElements * es / slots;
        size_t rowBytes = slotBytes * slots;
        size_t fileRowBytes = slotBytes * fileSlots;
        std::string path = prefix + layer.layerName + ".bin";

        FILE *f = fopen(path.c_str(), "rb");
        if (!f) {
            printf("[ovd] MISSING snapshot %s (write it before pipeline.start())\n", path.c_str());
            return false;
        }
        std::vector<char> src(fileRowBytes * fileRows);
        size_t rd = fread(src.data(), 1, src.size(), f);
        fclose(f);
        if (rd != src.size()) {
            printf("[ovd] SHORT read %s: %zu/%zu bytes\n", path.c_str(), rd, src.size());
            return false;
        }
        char *dst = (char *)layer.buffer;
        memset(dst, 0, rowBytes * maxBatchSize);
        size_t copySlots = std::min((size_t)slots, (size_t)fileSlots);
        if ((size_t)slots < fileSlots)
            printf("[ovd] WARNING: engine has %d class slots < snapshot K_MAX=%u, extra classes are dropped\n", slots, fileSlots);
        for (unsigned int r = 0; r < maxBatchSize && r < fileRows; ++r)
            memcpy(dst + r * rowBytes, src.data() + r * fileRowBytes, copySlots * slotBytes);
        if (verbose)
            printf("[ovd] loaded %s: %u rows x %d slots x %zu bytes (file: %u slots, generation %u)\n",
                   layer.layerName, maxBatchSize, slots, slotBytes, fileSlots, gen);
    }
    fflush(stdout);
    return true;
}

extern "C" bool NvDsInferInitializeInputLayers(
    std::vector<NvDsInferLayerInfo> const &inputLayers,
    NvDsInferNetworkInfo const &networkInfo,
    unsigned int maxBatchSize)
{
    unsigned rows = 0, slots = 0, gen = 0;
    if (!read_meta(snapshot_prefix(), rows, slots, gen)) {
        printf("[ovd] MISSING/bad %smeta.txt (write it before pipeline.start())\n", snapshot_prefix().c_str());
        return false;
    }
    if (!load_snapshot(inputLayers, maxBatchSize, rows, slots, gen, true)) return false;
    std::lock_guard<std::mutex> lk(g_live.mu);
    g_live.text = true;
    g_live.applied = gen;
    g_live.failed = ~0u;
    g_live.queued = g_live.parsed = 0;
    g_live.starts.assign(1, {0ULL, gen});
    return true;
}

extern "C" bool NvDsInferUpdateInputLayers(
    std::vector<NvDsInferLayerInfo> const &inputLayers,
    NvDsInferNetworkInfo const &networkInfo,
    unsigned int maxBatchSize,
    unsigned int numFrames)
{
    unsigned rows = 0, slots = 0, gen = 0, applied = 0, failed = ~0u;
    bool live;
    {
        std::lock_guard<std::mutex> lk(g_live.mu);
        live = g_live.text;
        applied = g_live.applied;
        failed = g_live.failed;
    }
    bool changed = false, tried = false;
    if (live && read_meta(snapshot_prefix(), rows, slots, gen) && gen != applied && gen != failed) {
        tried = true;
        changed = load_snapshot(inputLayers, maxBatchSize, rows, slots, gen, true);
    }
    std::lock_guard<std::mutex> lk(g_live.mu);
    if (changed) {
        g_live.applied = gen;
        g_live.starts.push_back({g_live.queued, gen});
    } else if (tried) {
        g_live.failed = gen;
    }
    g_live.queued += numFrames;
    return changed;
}
