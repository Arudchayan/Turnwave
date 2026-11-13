import sys
from pathlib import Path

if not any(Path(p).resolve() == Path(__file__).resolve().parent.parent for p in sys.path):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

__version__ = "0.2.0"

from config import TurnwaveConfig

def __getattr__(name):
    if name == "Assistant":
        from app import Assistant
        return Assistant
    raise AttributeError(f"module 'turnwave' has no attribute '{name}'")
