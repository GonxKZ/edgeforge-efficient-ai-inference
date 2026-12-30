from edgeforge.contracts.plugin import PluginKind, PluginSpec

PLUGIN = PluginSpec(
    PluginKind.TRANSFORM,
    "magnitude",
    "Unstructured pruning by magnitude, retrained with the mask fixed",
    "edgeforge.transforms.magnitude.transform:create",
    ("torch",),
    example={"transforms": [{"name": "magnitude", "parameters": {"zeros": 0.8}}]},
)
