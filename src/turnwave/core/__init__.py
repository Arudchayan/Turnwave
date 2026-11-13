from turn_job import Job
from client import Turn
from floor import FloorPolicy as FloorStateMachine, FloorPolicy
from eot import CompletionPolicy

def __getattr__(name):
    if name == "EndOfTurnDetector":
        from eot import CompletionPolicy
        return CompletionPolicy
    if name == "Assistant":
        from app import Assistant
        return Assistant
    raise AttributeError(f"module 'turnwave.core' has no attribute '{name}'")
