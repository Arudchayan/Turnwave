"""The offline floor replay must keep its own A/B accounting honest."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from floor import HARD, REVERSIBLE
from synth.floor_replay import CASES, replay_case, summarize


def row(case_id, mode):
    case = next(case for case in CASES if case[0] == case_id)
    return replay_case(case, mode)


def test_hard_cancels_a_backchannel_but_reversible_preserves_it():
    hard = row('backchannel-180', HARD)
    reversible = row('backchannel-180', REVERSIBLE)
    assert hard['cancelled'] and hard['false_cancel']
    assert reversible['ducked'] and reversible['resumed']
    assert not reversible['cancelled'] and not reversible['false_cancel']


def test_reversible_still_commits_a_sustained_floor_take():
    hard = row('floor-take-900', HARD)
    reversible = row('floor-take-900', REVERSIBLE)
    assert hard['cancelled'] and not hard['missed_cancel']
    assert reversible['cancelled'] and not reversible['missed_cancel']
    assert reversible['cancel_from_onset_ms'] >= 100


def test_mid_pause_is_reported_as_a_known_limitation_not_hidden():
    # The shipped 500 ms confirm floor means a 400 ms prefix is now preserved
    # as a backchannel; the known limitation needs a prefix that reaches the
    # floor before the pause.
    case = row('mid-pause-700', REVERSIBLE)
    assert case['false_cancel']
    assert case['limitation'] == 'known EOT limitation'
    assert case['cancel_from_speech_ms'] >= 500


def test_short_command_below_the_backchannel_window_is_reported_as_a_miss():
    case = row('command-300', REVERSIBLE)
    assert case['missed_cancel'] and not case['cancelled']
    assert case['documented_tradeoff']
    assert case['documented_tradeoff_missed_cancel']


def test_summary_accepts_the_candidate_on_the_frozen_cases():
    rows = [replay_case(case, mode) for mode in (HARD, REVERSIBLE)
            for case in CASES]
    summary = summarize(rows)
    assert summary['decision'] == 'candidate for real-device A/B'
    assert summary['non_limitation_false_cancels']['reversible'] < \
        summary['non_limitation_false_cancels']['hard']
    # The documented 300 ms command miss stays visible rather than being
    # relabelled as success or removed from the frozen cases.
    assert summary['reversible']['missed_cancels'] == 1
    assert summary['reversible']['documented_tradeoff_missed_cancels'] == 1
    assert summary['reversible']['unexpected_missed_cancels'] == 0
    assert summary['documented_tradeoffs']['short_command_below_backchannel'] == 1
