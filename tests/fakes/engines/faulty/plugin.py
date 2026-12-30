from edgeforge.contracts.plugin import PluginKind, PluginSpec

PLUGIN = PluginSpec(PluginKind.ENGINE, "faulty", "It fails in a way that can be chosen", f"{__package__}.engine:create")
