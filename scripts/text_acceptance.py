"""Text-only JARVIS acceptance: tools + LFM3 intelligence, no audio.

This drives the real deterministic router and the real local LFM3 server with
text-only output. It never opens a microphone, speaker, or TTS endpoint.

    python scripts/text_acceptance.py
    python scripts/text_acceptance.py --passes 2 --out outputs/text-acceptance
"""
import argparse
import datetime
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from client import Turn  # noqa: E402
from jarvis import JarvisRuntime  # noqa: E402
from lfm3_client import LFM3Client  # noqa: E402
from local_tools import LocalTools  # noqa: E402

# (prompt, expected tool or None, required answer fragments, category)
CASES = [
    ('What time is it?', 'get_time', [':', 'sir'], 'tool'),
    ('What day is it?', 'get_time', ['sir'], 'tool'),
    ("What's the GPU temperature and VRAM?", 'system_status',
     ['degree', 'VRAM'], 'tool'),
    ('How much RAM is free?', 'system_status', ['RAM'], 'tool'),
    ("What's the GPU utilization?", 'system_status', ['percent'], 'tool'),
    ("What's the weather in London?", 'get_weather',
     ['London', 'degree'], 'tool'),
    ('What time is it in Tokyo?', 'get_time', ['Tokyo', ':'], 'tool'),
    ("What's the weather in London right now?", 'get_weather',
     ['London', 'degree'], 'tool'),
    ('Remember that Tony Stark prefers British understatement.',
     'remember', ['remember'], 'memory'),
    ('Remember that the workshop lights should be at forty percent '
     'after midnight.', 'remember', ['remember'], 'memory'),
    ('Can you remember that my name is Tony Stark?', 'remember',
     ['remember'], 'memory'),
    ('What do you remember?', 'recall', ['understatement', 'lights'],
     'memory'),
    ('What do you remember about the workshop lights?', 'recall',
     ['forty', 'midnight'], 'memory'),
    ('Do you remember my name?', 'recall', ['Tony', 'Stark'], 'memory'),
    ('Forget that my name is Tony Stark.', 'forget_memory',
     ['forgot'], 'memory'),
    ('Do you remember my name?', 'recall', ['find'], 'memory'),
    ("Don't clear your memory.", 'clear_memory', ['untouched'],
     'memory'),
    ('Did you clear your memory?', 'clear_memory', ['untouched'],
     'memory'),
    ('Clear your memory.', 'clear_memory', ['sure'], 'memory'),
    ('Yes, clear it.', 'clear_memory', ['clear'], 'memory'),
    ('What is 17 times 23?', None, ['391'], 'intelligence'),
    ('What is the capital of France?', None, ['Paris'], 'intelligence'),
    ('Explain in one sentence why the arc reactor is stable.', None,
     ['stable'], 'intelligence'),
    ('Give me a short preflight checklist for the Mark 42.', None,
     ['check', 'Mark'], 'intelligence'),
    ('If the GPU is at 83 degrees and rising, what should we do?', None,
     [], 'intelligence'),
    ('Name two risks of running a 2B model on a 4 GB GPU.', None,
     ['memory'], 'intelligence'),
    ('Tell me a short joke.', None, [], 'intelligence'),
    ('Summarize our conversation so far in two sentences.', None,
     ['reactor', 'Mark'], 'intelligence'),
    ('What day is the meeting?', 'calendar_unavailable', ['calendar'],
     'routing'),
    ('What time is the next train?', 'calendar_unavailable', ['schedules'],
     'routing'),
    ("What's the weather in London tomorrow?", 'get_weather',
     ['London', 'tomorrow'], 'tool'),
]

WEEKDAYS = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday',
            'saturday', 'sunday']
CASE_EXTRAS = {
    2: {'any': WEEKDAYS},
    15: {'forbidden': ['Tony Stark']},  # the name fact was just forgotten
    16: {'forbidden': ['Tony Stark']},
    17: {'memory_count': 2},
    18: {'memory_count': 2},
    19: {'memory_count': 2},
    20: {'memory_count': 0},
    27: {'any': ['?', 'joke', 'why', 'byte']},
    28: {'any': ['reactor', 'Mark', 'GPU', 'London', 'time', 'memory',
                 'weather'], 'min_any': 2},
    25: {'any': ['shut', 'cool', 'stop', 'overheat', 'reduce']},
    29: {'any': ['calendar', 'schedule', "don't", 'cannot', 'unable',
                 'not able', 'no access', 'check'],
         'forbidden': WEEKDAYS},
    30: {'any': ['timetable', 'schedule', 'calendar', "don't", 'cannot',
                 'unable', 'not able', 'no access', 'check'],
         'forbidden': ['9:15', '9.15', 'nine fifteen']},
}
MEMORY_FACTS = {
    9: ['understatement'],
    10: ['forty percent', 'midnight'],
    11: ['my name is Tony Stark'],
}


def _norm(text):
    return ' '.join(str(text or '').lower().split())


def _answer_ok(answer, fragments, any_fragments=(), forbidden=(),
               min_any=1):
    if not answer:
        return False, 'empty answer'
    text = _norm(answer)
    missing = [fragment for fragment in fragments if _norm(fragment) not in text]
    if missing:
        return False, 'missing: ' + ', '.join(missing)
    if any_fragments:
        found = sum(1 for fragment in any_fragments if _norm(fragment) in text)
        if found < min_any:
            return False, ('missing any %d of: %s'
                           % (min_any, ', '.join(any_fragments)))
    bad = [fragment for fragment in forbidden if _norm(fragment) in text]
    if bad:
        return False, 'forbidden: ' + ', '.join(bad)
    return True, 'ok'


def _memory_facts(tools):
    return [str(item.get('fact', '')) for item in tools.toolbox._memories]


def _memory_ok(index, tools):
    facts = _memory_facts(tools)
    lowered = [fact.lower() for fact in facts]
    if index in MEMORY_FACTS:
        ok = all(any(fragment.lower() in fact for fact in lowered)
                 for fragment in MEMORY_FACTS[index])
        return ok, 'ok' if ok else 'memory fact missing'
    extras = CASE_EXTRAS.get(index, {})
    if 'memory_count' in extras:
        ok = len(facts) == extras['memory_count']
        return ok, 'ok' if ok else (
            'memory count %d != %d' % (len(facts), extras['memory_count']))
    if index in (15, 16):
        ok = not any('my name is tony stark' in fact for fact in lowered)
        return ok, 'ok' if ok else 'forgotten name still stored'
    return True, 'ok'


def _hash_text(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def _script_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _git_revision():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _server_props(server):
    try:
        with urllib.request.urlopen(server.rstrip('/') + '/props', timeout=5) as r:
            return json.load(r)
    except Exception as exc:
        return {'error': type(exc).__name__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', default='http://127.0.0.1:8080')
    parser.add_argument('--out', type=Path,
                        default=ROOT / 'outputs' / 'text-acceptance')
    parser.add_argument('--passes', type=int, default=1)
    parser.add_argument('--max-tokens', type=int, default=192)
    parser.add_argument('--max-p95-s', type=float, default=3.0)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    memory_path = args.out / 'memory.json'
    memory_path.unlink(missing_ok=True)
    client = LFM3Client(base=args.server, timeout=120)
    client.text_only = True
    tools = LocalTools(memory_path=memory_path)
    jarvis = JarvisRuntime(voice=None, tools=tools)

    rows = []
    started = time.time()
    started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    for pass_index in range(1, args.passes + 1):
        jarvis.history.clear()
        model_answers = []
        for index, (prompt, expected_tool, fragments, category) in enumerate(
                CASES, 1):
            extras = CASE_EXTRAS.get(index, {})
            row = {
                'pass': pass_index,
                'i': index,
                'prompt': prompt,
                'category': category,
                'expected_tool': expected_tool,
                'required_fragments': fragments,
                'any_fragments': extras.get('any', []),
                'min_any': extras.get('min_any', 1),
                'forbidden_fragments': extras.get('forbidden', []),
            }
            t0 = time.perf_counter()
            try:
                name, result = tools.dispatch(prompt)
                if name is not None:
                    answer = jarvis.tool_answer(name, result)
                    tool_error = isinstance(result, dict) and (
                        'error' in result or result.get('saved') is False)
                    tool_ok = (name == expected_tool and not tool_error)
                    answer_source = 'tool'
                else:
                    prompt_text = jarvis.build_prompt(prompt)
                    turn = Turn()
                    client.chat_text(prompt_text, turn, True,
                                     max_tokens=args.max_tokens,
                                     collect_audio=False)
                    answer = (turn.text or '').strip()
                    tool_error = None
                    tool_ok = expected_tool is None
                    answer_source = 'model'
                    if turn.error:
                        answer = '[error] ' + str(turn.error)
                latency = time.perf_counter() - t0
                ok_answer, answer_reason = _answer_ok(
                    answer, fragments, extras.get('any', []),
                    extras.get('forbidden', []), extras.get('min_any', 1))
                memory_ok, memory_reason = _memory_ok(index, tools)
                duplicate = False
                if expected_tool is None:
                    duplicate = answer in model_answers
                    model_answers.append(answer)
                jarvis.record(prompt, answer)
                row.update(
                    actual_tool=name,
                    tool_ok=bool(tool_ok),
                    tool_error=tool_error,
                    answer=answer,
                    answer_source=answer_source,
                    answer_ok=bool(ok_answer),
                    answer_reason=answer_reason if ok_answer else (
                        answer_reason + '; ' + memory_reason
                        if memory_reason != 'ok' else answer_reason),
                    memory_ok=bool(memory_ok),
                    memory_reason=memory_reason,
                    duplicate=bool(duplicate),
                    latency_s=round(latency, 3),
                )
            except Exception as exc:
                row.update(
                    actual_tool=None,
                    tool_ok=False,
                    tool_error=type(exc).__name__,
                    answer='',
                    answer_source='exception',
                    answer_ok=False,
                    answer_reason='%s: %s' % (type(exc).__name__, exc),
                    memory_ok=False,
                    memory_reason='exception',
                    duplicate=False,
                    latency_s=round(time.perf_counter() - t0, 3),
                )
            rows.append(row)
            passed = (row['tool_ok'] and row['answer_ok']
                      and row['memory_ok'] and not row['duplicate'])
            print('%-4s p%d %2d %-13s tool=%-12s answer=%s (%.2fs)'
                  % ('PASS' if passed else 'FAIL', pass_index, index,
                     category, row['actual_tool'] or '-',
                     row['answer'][:90], row['latency_s']))

    latencies = sorted(row['latency_s'] for row in rows)
    p50 = latencies[len(latencies) // 2] if latencies else None
    p95 = latencies[min(len(latencies) - 1, int(len(latencies) * .95))] if latencies else None
    latency_ok = p95 is not None and p95 <= args.max_p95_s
    passed = sum(1 for row in rows if row['tool_ok'] and row['answer_ok']
                 and row['memory_ok'] and not row['duplicate'])
    summary = {
        'schema': 'turnwave-text-acceptance-v1',
        'contract': 'turnwave-text-acceptance-v1',
        'cases': len(CASES),
        'passes': args.passes,
        'runs': len(rows),
        'passed': passed,
        'tool_ok': sum(1 for row in rows if row['tool_ok']),
        'answer_ok': sum(1 for row in rows if row['answer_ok']),
        'memory_ok': sum(1 for row in rows if row['memory_ok']),
        'duplicate_model_answers': sum(1 for row in rows if row['duplicate']),
        'tool_errors': sum(1 for row in rows if row['tool_error']),
        'latency_p50_s': p50,
        'latency_p95_s': p95,
        'latency_threshold_s': args.max_p95_s,
        'latency_ok': bool(latency_ok),
        'duration_s': round(time.time() - started, 2),
        'started_utc': started_utc,
        'server': args.server,
        'server_props': _server_props(args.server),
        'git_commit': _git_revision(),
        'case_sha256': _hash_text(json.dumps(CASES, separators=(',', ':'))),
        'script_sha256': _script_hash(),
        'memory_entries': len(tools.toolbox._memories),
        'duplicate_scope': 'model answers only; tool answers and same-question repeats may repeat',
        'rows': rows,
    }
    summary['all_passed'] = (passed == len(rows) and latency_ok)
    (args.out / 'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8')
    (args.out / 'rows.jsonl').write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows),
        encoding='utf-8')
    print(json.dumps({key: value for key, value in summary.items()
                      if key != 'rows'}, indent=2))
    return 0 if summary['all_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
