#include <vector>
#include "nvdsinfer_custom_impl.h"

extern "C"
bool OvdParseNone(
    std::vector<NvDsInferLayerInfo> const &,
    NvDsInferNetworkInfo const &,
    NvDsInferParseDetectionParams const &,
    std::vector<NvDsInferObjectDetectionInfo> &)
{
    return true;
}

CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(OvdParseNone);
