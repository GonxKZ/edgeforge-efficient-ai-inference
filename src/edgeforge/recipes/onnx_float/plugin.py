from edgeforge.contracts.plugin import PluginKind, PluginSpec

PLUGIN = PluginSpec(
    PluginKind.RECIPE,
    "onnx_float",
    "ONNX file in FP32",
    "edgeforge.recipes.onnx_float.recipe:create",
    ("torch", "onnxscript"),
)
