from edgeforge.contracts.plugin import PluginKind, PluginSpec

PLUGIN = PluginSpec(
    PluginKind.ENGINE, "onnxruntime", "ONNX Runtime", "edgeforge.engines.onnxruntime.engine:create", ("onnxruntime",)
)
