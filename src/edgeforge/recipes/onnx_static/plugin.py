from edgeforge.contracts.plugin import PluginKind, PluginSpec

PLUGIN = PluginSpec(
    PluginKind.RECIPE,
    "onnx_static",
    "INT8 weights and activations with fixed scales",
    "edgeforge.recipes.onnx_static.recipe:create",
    ("torch", "onnxscript", "onnxruntime"),
    example={
        "recipe": {"name": "onnx_static"},
        "calibration": {"size": 32},
        "precision": {
            "weights": "int8",
            "compute": "int8",
            "activations": "static",
            "granularity": {"kind": "channel"},
        },
    },
)
