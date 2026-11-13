"""Tests for rolling context summary across turns and reconnect ceilings."""
import base64
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from client import CHAT_SYS, Turn, wav16k_bytes
from lfm3_client import LFM3Client
import realtime_client
from realtime_client import RealtimeClient


class MockSocket:
    def __init__(self, events=None):
        self.events = list(events or [])
        self.sent = []
        self.closed = False

    def recv(self):
        if not self.events:
            raise EOFError("No more events on mock socket")
        event = self.events.pop(0)
        return event if isinstance(event, str) else json.dumps(event)

    def send(self, data):
        self.sent.append(json.loads(data))

    def settimeout(self, timeout):
        pass

    def close(self):
        self.closed = True


def make_lfm3_turn_events(text_reply):
    pcm = np.array([500, -500], dtype='<i2').tobytes()
    return [
        {'type': 'response.output_text.delta', 'delta': text_reply},
        {'type': 'response.output_audio.delta', 'delta': base64.b64encode(pcm).decode()},
        {'type': 'response.done', 'response': {'status': 'completed'}},
    ]


def make_lfm3_handshake_events():
    return [
        {'type': 'session.created', 'session': {'audio': {'input': {'format': {'rate': 16000}},
                                                           'output': {'format': {'rate': 24000}}}}},
        {'type': 'session.updated'},
    ]


def test_lfm3_rolling_context_rollover_at_max_turns(monkeypatch):
    """LFM3Client(rolling_context=True) automatically rolls over at max_context_turns = 2

    on turn 3 (first=False) and injects the summary of turns 1-2 into the new
    socket's session.update instructions.
    """
    sockets = [
        # Socket 1 for turn 1 and turn 2
        MockSocket(make_lfm3_handshake_events() +
                   make_lfm3_turn_events('I am doing well.') +
                   make_lfm3_turn_events('The weather is sunny.')),
        # Socket 2 for turn 3 after reconnect rollover
        MockSocket(make_lfm3_handshake_events() +
                   make_lfm3_turn_events('It is 2 PM.')),
    ]
    created = []

    def mock_create_connection(*args, **kwargs):
        sock = sockets[len(created)]
        created.append(sock)
        return sock

    monkeypatch.setattr('lfm3_client.websocket.create_connection', mock_create_connection)

    client = LFM3Client(rolling_context=True)
    client.max_context_turns = 2

    # Turn 1: first=True
    turn1 = Turn()
    client.chat_text('How are you?', turn1, first=True)
    assert turn1.error is None
    assert turn1.text == 'I am doing well.'

    # Initial session.update should have standard instructions without prior context
    update1 = next(m for m in sockets[0].sent if m.get('type') == 'session.update')
    assert 'Prior conversation context:' not in update1['session']['instructions']
    assert update1['session']['instructions'] == client.instructions

    # Turn 2: first=False (same socket reused)
    turn2 = Turn()
    client.chat_text('How is the weather?', turn2, first=False)
    assert turn2.error is None
    assert turn2.text == 'The weather is sunny.'
    assert len(created) == 1

    # Turn 3: first=False (hits max_context_turns=2 ceiling -> automatic rollover)
    turn3 = Turn()
    client.chat_text('What time is it?', turn3, first=False)
    assert turn3.error is None
    assert turn3.text == 'It is 2 PM.'
    assert len(created) == 2
    assert sockets[0].closed

    # Socket 2 session.update instructions must include prior conversation summary
    update2 = next(m for m in sockets[1].sent if m.get('type') == 'session.update')
    instructions2 = update2['session']['instructions']
    assert client.instructions in instructions2
    assert '\n\nPrior conversation context:\n' in instructions2
    expected_summary = (
        "- User: How are you?\n  Assistant: I am doing well.\n"
        "- User: How is the weather?\n  Assistant: The weather is sunny."
    )
    assert expected_summary in instructions2

    # And after connecting, pending summary is cleared
    assert client._pending_rollover_summary == ''
    client.close()


def test_lfm3_rolling_context_cleared_on_first_turn(monkeypatch):
    """LFM3Client(rolling_context=True) clears the rolling summary when first=True is passed."""
    sockets = [
        # Socket 1 for turn 1
        MockSocket(make_lfm3_handshake_events() +
                   make_lfm3_turn_events('My name is Assistant.')),
        # Socket 2 for turn 2 (explicit reset with first=True)
        MockSocket(make_lfm3_handshake_events() +
                   make_lfm3_turn_events('Hello anew!')),
    ]
    created = []

    def mock_create_connection(*args, **kwargs):
        sock = sockets[len(created)]
        created.append(sock)
        return sock

    monkeypatch.setattr('lfm3_client.websocket.create_connection', mock_create_connection)

    client = LFM3Client(rolling_context=True)
    turn1 = Turn()
    client.chat_text('Who are you?', turn1, first=True)
    assert turn1.error is None
    assert len(client._rolling_turns) == 1
    assert client.rolling_context_summary() != ''

    # Explicit conversation reset
    turn2 = Turn()
    client.chat_text('Start over', turn2, first=True)
    assert turn2.error is None
    assert len(created) == 2

    # Socket 2 instructions must NOT contain prior conversation context
    update2 = next(m for m in sockets[1].sent if m.get('type') == 'session.update')
    assert 'Prior conversation context:' not in update2['session']['instructions']
    assert update2['session']['instructions'] == client.instructions
    client.close()


def test_lfm3_rolling_context_audio_input_formatting(monkeypatch):
    """Spoken audio turn without typed text formats as '- Assistant: ...'."""
    sockets = [
        MockSocket(make_lfm3_handshake_events() +
                   make_lfm3_turn_events('Heard you loud and clear.')),
        MockSocket(make_lfm3_handshake_events() +
                   make_lfm3_turn_events('Second reply.')),
    ]
    created = []

    def mock_create_connection(*args, **kwargs):
        sock = sockets[len(created)]
        created.append(sock)
        return sock

    monkeypatch.setattr('lfm3_client.websocket.create_connection', mock_create_connection)

    client = LFM3Client(rolling_context=True)
    client.max_context_turns = 1

    wav = wav16k_bytes(np.ones(1600, np.float32) * 0.1)
    turn1 = Turn()
    client.chat_turn(wav, turn1, first=True)
    assert turn1.error is None
    assert turn1.text == 'Heard you loud and clear.'
    assert client.rolling_context_summary() == '- Assistant: Heard you loud and clear.'

    turn2 = Turn()
    client.chat_turn(wav, turn2, first=False)
    assert turn2.error is None
    assert len(created) == 2
    update2 = next(m for m in sockets[1].sent if m.get('type') == 'session.update')
    assert '- Assistant: Heard you loud and clear.' in update2['session']['instructions']
    client.close()


def test_realtime_client_rolling_context_rollover(monkeypatch):
    """RealtimeClient(rolling_context=True, max_context_turns=2) reconnects on turn 3

    (first=False) and injects the rolling summary into session.update instructions.
    """
    def make_rt_events(text):
        pcm = base64.b64encode(np.ones(2400, dtype='<i2').tobytes()).decode()
        return [
            {'type': 'session.created'},
            {'type': 'session.updated'},
            {'type': 'response.created', 'response': {'status': 'in_progress'}},
            {'type': 'response.output_text.delta', 'delta': text},
            {'type': 'response.output_audio.delta', 'delta': pcm},
            {'type': 'response.done', 'response': {'status': 'completed'}},
        ]

    sock1 = MockSocket(make_rt_events('Reply one') + [
        # For turn 2 on same socket
        {'type': 'response.created', 'response': {'status': 'in_progress'}},
        {'type': 'response.output_text.delta', 'delta': 'Reply two'},
        {'type': 'response.output_audio.delta',
         'delta': base64.b64encode(np.ones(2400, dtype='<i2').tobytes()).decode()},
        {'type': 'response.done', 'response': {'status': 'completed'}},
    ])
    sock2 = MockSocket(make_rt_events('Reply three'))

    sockets = [sock1, sock2]
    created = []

    def mock_create_connection(*args, **kwargs):
        sock = sockets[len(created)]
        created.append(sock)
        return sock

    monkeypatch.setattr('realtime_client.websocket.create_connection', mock_create_connection)

    client = RealtimeClient(url='ws://127.0.0.1:8090/v1/realtime',
                            rolling_context=True,
                            max_context_turns=2)

    # Turn 1
    t1 = Turn()
    client.chat_text('Question 1', t1, first=True)
    assert t1.error is None
    assert t1.text == 'Reply one'
    assert len(created) == 1

    update1 = next(m for m in sock1.sent if m.get('type') == 'session.update')
    assert 'Prior conversation context:' not in update1['session']['instructions']
    assert update1['session']['instructions'] == CHAT_SYS

    # Turn 2 (reusing socket 1)
    t2 = Turn()
    client.chat_text('Question 2', t2, first=False)
    assert t2.error is None
    assert t2.text == 'Reply two'
    assert len(created) == 1
    assert not sock1.closed

    # Turn 3 (ceiling hit -> reconnects to socket 2)
    t3 = Turn()
    client.chat_text('Question 3', t3, first=False)
    assert t3.error is None
    assert t3.text == 'Reply three'
    assert len(created) == 2
    assert sock1.closed

    update2 = next(m for m in sock2.sent if m.get('type') == 'session.update')
    instructions2 = update2['session']['instructions']
    assert instructions2.startswith(CHAT_SYS)
    assert '\n\nPrior conversation context:\n' in instructions2
    expected = (
        "- User: Question 1\n  Assistant: Reply one\n"
        "- User: Question 2\n  Assistant: Reply two"
    )
    assert expected in instructions2
    client.close()


def test_realtime_client_clears_rolling_context_on_first_turn(monkeypatch):
    """RealtimeClient clears rolling context on first=True."""
    def make_rt_events(text):
        pcm = base64.b64encode(np.ones(2400, dtype='<i2').tobytes()).decode()
        return [
            {'type': 'session.created'},
            {'type': 'session.updated'},
            {'type': 'response.created', 'response': {'status': 'in_progress'}},
            {'type': 'response.output_text.delta', 'delta': text},
            {'type': 'response.output_audio.delta', 'delta': pcm},
            {'type': 'response.done', 'response': {'status': 'completed'}},
        ]

    sock1 = MockSocket(make_rt_events('Answer 1'))
    sock2 = MockSocket(make_rt_events('Fresh answer'))
    sockets = [sock1, sock2]
    created = []

    def mock_create_connection(*args, **kwargs):
        sock = sockets[len(created)]
        created.append(sock)
        return sock

    monkeypatch.setattr('realtime_client.websocket.create_connection', mock_create_connection)

    client = RealtimeClient(url='ws://127.0.0.1:8090/v1/realtime', rolling_context=True)
    t1 = Turn()
    client.chat_text('First question', t1, first=True)
    assert t1.error is None
    assert len(client._rolling_turns) == 1

    t2 = Turn()
    client.chat_text('Reset question', t2, first=True)
    assert t2.error is None
    update2 = next(m for m in sock2.sent if m.get('type') == 'session.update')
    assert 'Prior conversation context:' not in update2['session']['instructions']
    client.close()


def test_rolling_context_summary_capping_and_history_length():
    """Verify 4-turn maxlen and 600-char cap logic."""
    client = LFM3Client(rolling_context=True)
    # Add 5 long turns
    for i in range(5):
        client._rolling_turns.append((f"User question {i} " + "x" * 250,
                                      f"Assistant answer {i} " + "y" * 250))
    # deque maxlen=4 keeps only the last 4
    assert len(client._rolling_turns) == 4
    assert client._rolling_turns[0][0].startswith("User question 1")

    summary = client.rolling_context_summary()
    assert len(summary) <= 600
    # Make sure user and assistant parts are individually truncated to <= 200 chars
    for line in summary.splitlines():
        if line.startswith("- User: "):
            assert len(line[len("- User: "):]) <= 200
        elif line.startswith("  Assistant: "):
            assert len(line[len("  Assistant: "):]) <= 200


def test_rolling_context_env_resolution(monkeypatch):
    """Verify LOCALVOICE_ROLLING_CONTEXT env var defaults."""
    monkeypatch.setenv('LOCALVOICE_ROLLING_CONTEXT', '1')
    c1 = LFM3Client()
    assert c1.rolling_context is True
    r1 = RealtimeClient()
    assert r1.rolling_context is True

    monkeypatch.setenv('LOCALVOICE_ROLLING_CONTEXT', '0')
    c2 = LFM3Client()
    assert c2.rolling_context is False
    r2 = RealtimeClient()
    assert r2.rolling_context is False


def test_lfm3_preserve_rolling_context_on_next_first(monkeypatch):
    """preserve_rolling_context_on_next_first() preserves rolling context across first=True."""
    sockets = [
        MockSocket(make_lfm3_handshake_events() +
                   make_lfm3_turn_events('My name is Assistant.')),
        MockSocket(make_lfm3_handshake_events() +
                   make_lfm3_turn_events('You asked for my name.')),
        MockSocket(make_lfm3_handshake_events() +
                   make_lfm3_turn_events('Brand new session.')),
    ]
    created = []

    def mock_create_connection(*args, **kwargs):
        sock = sockets[len(created)]
        created.append(sock)
        return sock

    monkeypatch.setattr('lfm3_client.websocket.create_connection', mock_create_connection)

    client = LFM3Client(rolling_context=True)

    # Turn 1: first=True
    turn1 = Turn()
    client.chat_text('Who are you?', turn1, first=True)
    assert turn1.error is None
    assert 'Who are you?' in client.rolling_context_summary()

    # Preserving rolling context on next first=True
    client.preserve_rolling_context_on_next_first()
    assert client._preserve_rolling_on_first is True

    # Turn 2: first=True with preserved context
    turn2 = Turn()
    client.chat_text('What did I ask?', turn2, first=True)
    assert turn2.error is None
    assert len(created) == 2
    assert client._preserve_rolling_on_first is False  # consumed flag

    update2 = next(m for m in sockets[1].sent if m.get('type') == 'session.update')
    assert 'Prior conversation context:' in update2['session']['instructions']
    assert 'Who are you?' in update2['session']['instructions']

    # Turn 3: first=True without preserve -> should clear rolling context
    turn3 = Turn()
    client.chat_text('Start over', turn3, first=True)
    assert turn3.error is None
    assert len(created) == 3

    update3 = next(m for m in sockets[2].sent if m.get('type') == 'session.update')
    assert 'Prior conversation context:' not in update3['session']['instructions']
    assert client.rolling_context_summary() != ''
    client.close()


def test_realtime_client_preserve_rolling_context_on_next_first(monkeypatch):
    """RealtimeClient preserve_rolling_context_on_next_first() preserves context across first=True."""
    def make_rt_events(text):
        pcm = base64.b64encode(np.ones(2400, dtype='<i2').tobytes()).decode()
        return [
            {'type': 'session.created'},
            {'type': 'session.updated'},
            {'type': 'response.created', 'response': {'status': 'in_progress'}},
            {'type': 'response.output_text.delta', 'delta': text},
            {'type': 'response.output_audio.delta', 'delta': pcm},
            {'type': 'response.done', 'response': {'status': 'completed'}},
        ]

    sock1 = MockSocket(make_rt_events('Reply to question 1'))
    sock2 = MockSocket(make_rt_events('Reply to question 2'))
    sock3 = MockSocket(make_rt_events('Fresh response'))
    sockets = [sock1, sock2, sock3]
    created = []

    def mock_create_connection(*args, **kwargs):
        sock = sockets[len(created)]
        created.append(sock)
        return sock

    monkeypatch.setattr('realtime_client.websocket.create_connection', mock_create_connection)

    client = RealtimeClient(url='ws://127.0.0.1:8090/v1/realtime', rolling_context=True)

    # Turn 1
    t1 = Turn()
    client.chat_text('Question 1', t1, first=True)
    assert t1.error is None
    assert 'Question 1' in client.rolling_context_summary()

    # Preserve for next first=True
    client.preserve_rolling_context_on_next_first()
    assert client._preserve_rolling_on_first is True

    # Turn 2: first=True with preserved context
    t2 = Turn()
    client.chat_text('Question 2', t2, first=True)
    assert t2.error is None
    assert len(created) == 2
    assert client._preserve_rolling_on_first is False

    update2 = next(m for m in sock2.sent if m.get('type') == 'session.update')
    assert 'Prior conversation context:' in update2['session']['instructions']
    assert 'Question 1' in update2['session']['instructions']

    # Turn 3: first=True without preserve -> should clear rolling context
    t3 = Turn()
    client.chat_text('Reset everything', t3, first=True)
    assert t3.error is None
    assert len(created) == 3

    update3 = next(m for m in sock3.sent if m.get('type') == 'session.update')
    assert 'Prior conversation context:' not in update3['session']['instructions']
    client.close()


def test_note_user_transcript_attaches_to_direct_audio_turn(monkeypatch):
    """note_user_transcript attaches user transcript both before and after turn finishes."""
    sockets = [
        # Socket 1 for before-finish test
        MockSocket(make_lfm3_handshake_events() +
                   make_lfm3_turn_events('Response to before.')),
        # Socket 2 for after-finish test
        MockSocket(make_lfm3_handshake_events() +
                   make_lfm3_turn_events('Response to after.')),
    ]
    created = []

    def mock_create_connection(*args, **kwargs):
        sock = sockets[len(created)]
        created.append(sock)
        return sock

    monkeypatch.setattr('lfm3_client.websocket.create_connection', mock_create_connection)

    wav = wav16k_bytes(np.ones(1600, np.float32) * 0.1)

    # Case 1: note_user_transcript called BEFORE chat_turn finishes
    c1 = LFM3Client(rolling_context=True)
    c1.note_user_transcript("hello world before")
    assert c1._pending_user_transcript == "hello world before"

    t1 = Turn()
    c1.chat_turn(wav, t1, first=True)
    assert t1.error is None
    assert c1._pending_user_transcript == ""
    summary1 = c1.rolling_context_summary()
    assert "hello world before" in summary1
    assert "Response to before." in summary1

    # Case 2: note_user_transcript called AFTER chat_turn finishes
    c2 = LFM3Client(rolling_context=True)
    t2 = Turn()
    c2.chat_turn(wav, t2, first=True)
    assert t2.error is None
    assert c2.rolling_context_summary() == "- Assistant: Response to after."

    c2.note_user_transcript("hello world after")
    summary2 = c2.rolling_context_summary()
    assert "- User: hello world after | Assistant: Response to after." in summary2
    c1.close()
    c2.close()


def test_realtime_client_note_user_transcript_direct_audio(monkeypatch):
    """RealtimeClient note_user_transcript attaches user transcript before and after turn finishes."""
    def make_rt_events(text):
        pcm = base64.b64encode(np.ones(2400, dtype='<i2').tobytes()).decode()
        return [
            {'type': 'session.created'},
            {'type': 'session.updated'},
            {'type': 'response.created', 'response': {'status': 'in_progress'}},
            {'type': 'response.output_text.delta', 'delta': text},
            {'type': 'response.output_audio.delta', 'delta': pcm},
            {'type': 'response.done', 'response': {'status': 'completed'}},
        ]

    sock1 = MockSocket(make_rt_events('Audio answer 1'))
    sock2 = MockSocket(make_rt_events('Audio answer 2'))
    sockets = [sock1, sock2]
    created = []

    def mock_create_connection(*args, **kwargs):
        sock = sockets[len(created)]
        created.append(sock)
        return sock

    monkeypatch.setattr('realtime_client.websocket.create_connection', mock_create_connection)

    wav = wav16k_bytes(np.ones(1600, np.float32) * 0.1)

    # Case 1: Before turn finishes
    c1 = RealtimeClient(url='ws://127.0.0.1:8090/v1/realtime', rolling_context=True)
    c1.note_user_transcript("spoken input before")
    t1 = Turn()
    c1.chat_turn(wav, t1, first=True)
    assert t1.error is None
    assert "spoken input before" in c1.rolling_context_summary()
    assert "Audio answer 1" in c1.rolling_context_summary()

    # Case 2: After turn finishes
    c2 = RealtimeClient(url='ws://127.0.0.1:8090/v1/realtime', rolling_context=True)
    t2 = Turn()
    c2.chat_turn(wav, t2, first=True)
    assert t2.error is None
    assert c2.rolling_context_summary() == "- Assistant: Audio answer 2"
    c2.note_user_transcript("spoken input after")
    assert "- User: spoken input after | Assistant: Audio answer 2" in c2.rolling_context_summary()
    c1.close()
    c2.close()


def test_assistant_next_context_first_preserves_rolling_context_on_limit():
    """Assistant._next_context_first calls preserve_rolling_context_on_next_first when hitting _context_limit."""
    from assistant_turn import AssistantTurnMixin

    class DummyClient:
        def __init__(self):
            self.preserve_called = 0

        def preserve_rolling_context_on_next_first(self):
            self.preserve_called += 1

    class DummyAssistant(AssistantTurnMixin):
        def __init__(self, client, context_limit=2):
            self.client = client
            self._context_limit = context_limit
            self._context_turns = 0
            self.context_note = None

    class DummyJob:
        test = False

    client = DummyClient()
    assistant = DummyAssistant(client, context_limit=2)

    # Turn 1: normal turn, count becomes 1 (< 2)
    turn1 = Turn()
    res1 = assistant._next_context_first(turn1, DummyJob())
    assert res1 is False
    assert assistant._context_turns == 1
    assert client.preserve_called == 0

    # Turn 2: ceiling reached (_context_turns == 2 >= _context_limit)
    turn2 = Turn()
    res2 = assistant._next_context_first(turn2, DummyJob())
    assert res2 is True
    assert assistant._context_turns == 0
    assert client.preserve_called == 1
    assert 'Memory refreshed' in assistant.context_note

    # Turn with error resets turns to 0 and returns True without calling preserve
    turn_err = Turn()
    turn_err.error = 'Transport failure'
    res_err = assistant._next_context_first(turn_err, DummyJob())
    assert res_err is True
    assert client.preserve_called == 1
