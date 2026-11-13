"""Turn job tracking and turn exceptions."""
import queue
import threading
import time
from dataclasses import dataclass, field

from client import Turn


class _JarvisUnavailable(RuntimeError):
    """Signal that a JARVIS turn should use the normal local path instead."""


@dataclass
class Job:
    turn: Turn = field(default_factory=Turn)
    chunks: queue.Queue = field(default_factory=lambda: queue.Queue(maxsize=128))
    produced: threading.Event = field(default_factory=threading.Event)
    epoch: int = 0
    reply_id: int = 0
    user_id: int = 0
    first: bool = True
    wav: bytes = b''
    recovery_wav: bytes = b''
    recovery_reply: str = ''
    t0: float = field(default_factory=time.perf_counter)
    played_samples: int = 0
    test: bool = False
    id: int = 0
    first_play_at: float = 0.0
    archive: object = None
    generation_closed: threading.Event = field(default_factory=threading.Event)
    playback_closed: threading.Event = field(default_factory=threading.Event)
    agent_input: str = ''
    agent_input_saved: bool = False
    agent_reply_saved: bool = False
    asr_s: float = 0.0
    agent_s: float = 0.0
    agent_trace: object = None
    sources: list = field(default_factory=list)
    cover_queued: threading.Event = field(default_factory=threading.Event)
    cover_started: threading.Event = field(default_factory=threading.Event)
    cover_done: threading.Event = field(default_factory=threading.Event)
    cover_samples: int = 0
    prebuffer_ms: int = 0
    queue_fill_ms: float = 0.0
    stream_open_ms: float = 0.0
    play_t0: float = 0.0
    archive_generation_done: bool = False
    archive_playback_done: bool = False
    echo_metrics: object = None
    jarvis_armed: bool = False
    jarvis_user: str = ''
    jarvis_answer: str = ''
    jarvis_kind: str = 'model'
    jarvis_tool: str = ''
    jarvis_prompt_stats: object = None
    clarification: bool = False
