from edgeforge.contracts.plugin import PluginKind, PluginSpec

PLUGIN = PluginSpec(
    PluginKind.FAMILY,
    "synthetic_text",
    "Documents of a made-up language",
    "edgeforge.families.synthetic_text.family:create",
)
