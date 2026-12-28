from edgeforge.contracts.plugin import PluginKind, PluginSpec

PLUGIN = PluginSpec(
    PluginKind.FAMILY, "synthetic", "Striped images made on the fly", "edgeforge.families.synthetic.family:create"
)
