#!/usr/bin/env python3
"""Let a custom library refresh the extra (non-image) input layers of a loaded nvinfer context, without reloading the engine.
Before every batch is enqueued, nvinfer calls the optional symbol `NvDsInferUpdateInputLayers(inputLayers, networkInfo, maxBatchSize, numFrames)` of the custom library
(host buffers, same layout as `NvDsInferInitializeInputLayers`); when it returns true the buffers are copied into the shared device binding buffers on the inference stream,
so batches already enqueued keep the old values and later ones get the new ones. Libraries without the symbol are unaffected.

    python3 patch_nvdsinfer_inputs.py <copy of sources/libs/nvdsinfer>     (DeepStream 9.2.0)
"""
import os, sys

root = sys.argv[1]

header = os.path.join(root, "nvdsinfer_context_impl.h")
h = open(header).read()
if "updateInputLayers" in h:
    print("nvdsinfer inputs already patched")
    sys.exit(0)
anchor = "    NvDsInferStatus queueInputBatch(NvDsInferContextBatchInput &batchInput) override;\n"
assert h.count(anchor) == 1
h = h.replace(anchor, anchor + """    NvDsInferStatus updateInputLayers(unsigned int numFrames);
    bool (*m_UpdateInputsFcn)(std::vector<NvDsInferLayerInfo> const &, NvDsInferNetworkInfo const &, unsigned int, unsigned int) = nullptr;
    bool m_UpdateInputsResolved = false;
    std::vector<NvDsInferLayerInfo> m_UpdateInputLayers;
    std::vector<std::vector<uint8_t>> m_UpdateInputBuffers;
""")
open(header, "w").write(h)

path = os.path.join(root, "nvdsinfer_context_impl.cpp")
s = open(path).read()
anchor = "NvDsInferStatus\nNvDsInferContextImpl::queueInputBatch(NvDsInferContextBatchInput &batchInput)\n"
assert s.count(anchor) == 1
func = """extern "C" bool NvDsInferUpdateInputLayers(
    std::vector<NvDsInferLayerInfo> const &inputLayers,
    NvDsInferNetworkInfo const &networkInfo,
    unsigned int maxBatchSize,
    unsigned int numFrames);

NvDsInferStatus
NvDsInferContextImpl::updateInputLayers(unsigned int numFrames)
{
    if (!m_UpdateInputsResolved)
    {
        m_UpdateInputsResolved = true;
        if (m_CustomLibHandle)
            m_UpdateInputsFcn = READ_SYMBOL(m_CustomLibHandle, NvDsInferUpdateInputLayers);
        if (m_UpdateInputsFcn)
        {
            for (const auto& layer : m_AllLayerInfo)
            {
                if (layer.isInput && layer.bindingIndex != INPUT_LAYER_INDEX)
                {
                    NvDsInferLayerInfo info = layer;
                    m_UpdateInputBuffers.emplace_back(layer.inferDims.numElements *
                        getElementSize(layer.dataType) * m_MaxBatchSize);
                    info.buffer = (void *) m_UpdateInputBuffers.back().data();
                    m_UpdateInputLayers.push_back(info);
                }
            }
        }
    }
    if (!m_UpdateInputsFcn || m_UpdateInputLayers.empty())
        return NVDSINFER_SUCCESS;

    if (!m_UpdateInputsFcn(m_UpdateInputLayers, m_NetworkInfo, m_MaxBatchSize, numFrames))
        return NVDSINFER_SUCCESS;

    for (size_t i = 0; i < m_UpdateInputLayers.size(); i++)
    {
        RETURN_CUDA_ERR(
            cudaMemcpyAsync(m_BindingBuffers[m_UpdateInputLayers[i].bindingIndex],
                m_UpdateInputBuffers[i].data(), m_UpdateInputBuffers[i].size(),
                cudaMemcpyHostToDevice, *m_InferStream),
            "Failed to update input layer %s", m_UpdateInputLayers[i].layerName);
    }
    return NVDSINFER_SUCCESS;
}

"""
s = s.replace(anchor, func + anchor)
call_anchor = "    /* We may use multiple sets of the output device and host buffers since"
first = s.index(call_anchor, s.index(anchor) + len(anchor))
assert first < s.index("NvDsInferContextImpl::queueInputBatchPreprocessed(")
s = s[:first] + "    RETURN_NVINFER_ERROR(updateInputLayers(batchSize),\n        \"Updating input layers failed.\");\n\n" + s[first:]
open(path, "w").write(s)
print("patched nvdsinfer_context_impl.h and nvdsinfer_context_impl.cpp")
