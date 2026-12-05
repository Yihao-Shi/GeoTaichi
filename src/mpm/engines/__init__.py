from importlib import import_module

__all__ = [
    "Engine",
    "IncompressibleEngine",
    "TLExplicitEngine",
    "ULExplicitEngine",
    "ULExplicitTwoPhaseEngine",
    "ImplicitEngine",
    "TLImplicitEngine",
    "ULIPCEngine",
    "TLIPCEngine",
    "ULStaticTwoPhaseEngine",
    "ULSemiImplicitTwoPhaseDoubleLayerEngine",
    "ULSemiImplicitTwoPhaseEngine",
    "ULSemiImplicitTwoPhaseEngineUP",
]

_LAZY_EXPORTS = {
    "TLImplicitEngine": ("src.mpm.engines.TLImplicitEngine", "TLImplicitEngine"),
    "ULIPCEngine": ("src.mpm.engines.ULIPCEngine", "ULIPCEngine"),
    "TLIPCEngine": ("src.mpm.engines.TLIPCEngine", "TLIPCEngine"),
    "ULStaticTwoPhaseEngine": ("src.mpm.engines.ULStaticTwoPhaseEngine", "ULStaticTwoPhaseEngine"),
    "Engine": ("src.mpm.engines.Engine", "Engine"),
    "IncompressibleEngine": ("src.mpm.engines.IncompressibleEngine", "IncompressibleEngine"),
    "TLExplicitEngine": ("src.mpm.engines.TLExplicitEngine", "TLExplicitEngine"),
    "ULExplicitEngine": ("src.mpm.engines.ULExplicitEngine", "ULExplicitEngine"),
    "ULExplicitTwoPhaseEngine": ("src.mpm.engines.ULExplicitTwoPhaseEngine", "ULExplicitTwoPhaseEngine"),
    "ImplicitEngine": ("src.mpm.engines.ULImplicitEngine", "ImplicitEngine"),
    "ULSemiImplicitTwoPhaseDoubleLayerEngine": (
        "src.mpm.engines.ULSemiImplicitTwoPhaseDoubleLayerEngine",
        "ULSemiImplicitTwoPhaseDoubleLayerEngine",
    ),
    "ULSemiImplicitTwoPhaseEngine": ("src.mpm.engines.ULSemiImplicitTwoPhaseEngine", "ULSemiImplicitTwoPhaseEngine"),
    "ULSemiImplicitTwoPhaseEngineUP": (
        "src.mpm.engines.ULSemiImplicitTwoPhaseEngineUP",
        "ULSemiImplicitTwoPhaseEngineUP",
    ),
}


def __getattr__(name):
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        value = getattr(import_module(module_name), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
