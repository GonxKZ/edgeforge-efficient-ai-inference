from edgeforge.contracts.plugin import PluginKind, PluginSpec

PLUGIN = PluginSpec(
    PluginKind.ENGINE, "compiled", "It compiles before it runs", f"{__package__}.engine:create", compiles=True
)
