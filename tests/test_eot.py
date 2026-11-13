"""Focused timing tests for the Smart Turn completion policy.

The policy must not release a turn on the first confident score at the edge of
the playback echo tail. TTS sentence pauses score 0.9-0.99, so timing and a
separate commit floor carry the safety, not a higher threshold alone.
"""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from eot import (CompletionPolicy, DEFAULT_FIRST_QUERY_MS,
                 DEFAULT_MIN_COMMIT_MS, MAX_TIMEOUT_MS)


@pytest.fixture(autouse=True)
def clean_schedule_environment(monkeypatch):
    monkeypatch.delenv('LOCALVOICE_EOT_FIRST_QUERY_MS', raising=False)
    monkeypatch.delenv('LOCALVOICE_EOT_MIN_COMMIT_MS', raising=False)


class FakeScorer:
    def __init__(self, score):
        self.value = score
        self.calls = 0

    def score(self, audio):
        self.calls += 1
        return self.value


def test_bare_constructor_derives_a_compatible_default_timeout():
    # Regression: the old timeout default (1000 ms) was below the default first
    # query (1100 ms), so CompletionPolicy(scorer) raised before doing any work.
    policy = CompletionPolicy(FakeScorer(.99))
    assert policy.first_query_ms == DEFAULT_FIRST_QUERY_MS == 1100
    assert policy.min_commit_ms == DEFAULT_MIN_COMMIT_MS == 1100
    assert policy.timeout_ms == 2000
    assert policy.due(1099) is False
    assert policy.update([0], 1100) == 'commit'


def test_environment_schedule_beyond_two_seconds_is_capped(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_EOT_FIRST_QUERY_MS', '2500')
    monkeypatch.setenv('LOCALVOICE_EOT_MIN_COMMIT_MS', '2500')
    policy = CompletionPolicy(FakeScorer(.99))
    assert MAX_TIMEOUT_MS == 2000
    assert policy.first_query_ms == 2000
    assert policy.timeout_ms == 2000
    assert policy.min_commit_ms == 2000


def test_completion_cap_cannot_be_extended_past_two_seconds():
    policy = CompletionPolicy(FakeScorer(.99), timeout_ms=5000)
    assert policy.timeout_ms == 2000
    policy.timeout_ms = 9000
    assert policy.timeout_ms == 2000
    with pytest.raises(ValueError):
        policy.timeout_ms = 500


def test_default_schedule_waits_out_the_echo_tail_and_short_pauses():
    # The measured acoustic echo tail is 300 ms and sentence pauses reach
    # 560-980 ms. A first query inside that band sees the assistant's sentence
    # ending, not whether the user has finished.
    scorer = FakeScorer(.99)
    policy = CompletionPolicy(scorer, timeout_ms=2000)
    assert DEFAULT_FIRST_QUERY_MS >= 1100
    assert policy.first_query_ms == DEFAULT_FIRST_QUERY_MS
    assert policy.min_commit_ms == DEFAULT_MIN_COMMIT_MS
    assert policy.due(299) is False
    assert policy.update([0], 299) is None
    assert policy.update([0], 300) is None
    assert scorer.calls == 0
    assert policy.update([0], policy.first_query_ms) == 'commit'
    assert scorer.calls == 1


def test_320ms_tts_sentence_pause_is_bridged_by_the_default_schedule():
    # Regression: the old 300 ms gate released the turn at the first frame of
    # silence. The default schedule waits past the pause; resumed speech then
    # clears the pending wait instead of splitting the prompt.
    old = CompletionPolicy(FakeScorer(.99), first_query_ms=300,
                           timeout_ms=2000)
    assert old.update([0], 300) == 'commit'

    scorer = FakeScorer(.99)
    policy = CompletionPolicy(scorer, timeout_ms=2000)
    assert policy.update([0], 300) is None
    assert policy.update([0], 320, speaking=True) is None
    assert policy.queries == 0
    assert scorer.calls == 0


def test_confident_sentence_pause_is_held_until_the_commit_floor():
    # 0.95 is inside the range observed on mid-prompt TTS pauses. The early
    # query records evidence but cannot release the turn before 600 ms.
    scorer = FakeScorer(.95)
    policy = CompletionPolicy(scorer, first_query_ms=300,
                              min_commit_ms=600, step_ms=200,
                              timeout_ms=2000)
    assert policy.update([0], 300) == 'hold'
    assert policy.update([0], 500) == 'hold'
    assert policy.update([0], 600) == 'commit'
    assert policy.queries == 3


def test_resumed_speech_clears_a_pending_high_score():
    scorer = FakeScorer(.99)
    policy = CompletionPolicy(scorer, first_query_ms=300,
                              min_commit_ms=600, step_ms=200,
                              timeout_ms=2000)
    assert policy.update([0], 300) == 'hold'
    assert policy.update([0], 400, speaking=True) is None
    assert policy.queries == 0
    # The next wait starts from scratch; even a new high score cannot commit
    # before the commit floor for that wait.
    assert policy.update([0], 500) == 'hold'
    assert policy.update([0], 600) == 'commit'


def test_commit_floor_forces_a_query_when_it_falls_between_steps():
    scorer = FakeScorer(.95)
    policy = CompletionPolicy(scorer, first_query_ms=300,
                              min_commit_ms=600, step_ms=200,
                              timeout_ms=2000)
    assert policy.update([0], 300) == 'hold'
    assert policy.update([0], 500) == 'hold'
    assert policy.due(600) is True
    assert policy.update([0], 600) == 'commit'
    assert scorer.calls == 3


def test_uncertain_score_still_times_out_at_the_cap():
    scorer = FakeScorer(.1)
    policy = CompletionPolicy(scorer, first_query_ms=300,
                              min_commit_ms=600, step_ms=200,
                              timeout_ms=1000)
    assert policy.update([0], 300) == 'hold'
    assert policy.update([0], 500) == 'hold'
    assert policy.update([0], 600) == 'hold'
    assert policy.update([0], 800) == 'hold'
    assert policy.update([0], 1000) == 'commit'
    assert scorer.calls == 5


def test_score_above_first_threshold_does_not_commit_before_the_floor():
    scorer = FakeScorer(1.0)
    policy = CompletionPolicy(scorer, first_threshold=1.0,
                              first_query_ms=300, min_commit_ms=600,
                              step_ms=200, timeout_ms=2000)
    assert policy.update([0], 300) == 'hold'
    assert policy.last_score == pytest.approx(1.0)
    assert policy.update([0], 600) == 'commit'


def test_environment_can_tune_default_timing_without_constructor_args(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_EOT_FIRST_QUERY_MS', '700')
    monkeypatch.setenv('LOCALVOICE_EOT_MIN_COMMIT_MS', '900')
    policy = CompletionPolicy(FakeScorer(.99), timeout_ms=2000)
    assert policy.first_query_ms == 700
    assert policy.min_commit_ms == 900
    assert policy.update([0], 700) == 'hold'
    assert policy.update([0], 900) == 'commit'


def test_invalid_or_missing_environment_values_fall_back(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_EOT_FIRST_QUERY_MS', 'not-a-number')
    monkeypatch.delenv('LOCALVOICE_EOT_MIN_COMMIT_MS', raising=False)
    policy = CompletionPolicy(FakeScorer(.99), timeout_ms=2000)
    assert policy.first_query_ms == DEFAULT_FIRST_QUERY_MS
    assert policy.min_commit_ms == DEFAULT_MIN_COMMIT_MS


def test_commit_floor_must_fit_between_the_query_and_the_cap():
    with pytest.raises(ValueError):
        CompletionPolicy(FakeScorer(.5), first_query_ms=600,
                         min_commit_ms=500, timeout_ms=2000)
    with pytest.raises(ValueError):
        CompletionPolicy(FakeScorer(.5), first_query_ms=600,
                         min_commit_ms=2100, timeout_ms=2000)


def test_snapshot_reports_the_effective_schedule():
    policy = CompletionPolicy(FakeScorer(.99), timeout_ms=2000)
    snapshot = policy.snapshot()
    assert snapshot['first_query_ms'] == DEFAULT_FIRST_QUERY_MS
    assert snapshot['min_commit_ms'] == DEFAULT_MIN_COMMIT_MS
    assert snapshot['timeout_ms'] == 2000
