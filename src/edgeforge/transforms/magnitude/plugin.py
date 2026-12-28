from edgeforge.contracts.plugin import PluginKind, PluginSpec

PLUGIN = PluginSpec(
    PluginKind.TRANSFORM,
    "magnitude",
    "Zero the smallest weights and retrain",
    "edgeforge.transforms.magnitude.transform:create",
    ("torch",),
)
