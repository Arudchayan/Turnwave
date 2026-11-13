import importlib

AVAILABLE_PLUGINS = ("agent", "self_improve", "jarvis", "session_archive")

def load_plugin(name: str):
    if name not in AVAILABLE_PLUGINS:
        raise ValueError(f"Unknown plugin: {name}")
    return importlib.import_module(name)
