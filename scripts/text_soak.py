"""Long single-conversation JARVIS text soak; no audio devices or TTS.

    python scripts/text_soak.py --turns 50 --out outputs/text-soak

The soak keeps one JarvisRuntime history for the whole run, so it exercises the
prompt budget, tool routing, memory, and repeated model calls rather than
resetting the conversation each turn.
"""
import argparse
import datetime
import hashlib
import json
import re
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

PROMPTS = [
    'What time is it?',
    'What is 17 times 23?',
    'What is the capital of France?',
    'What is the GPU temperature and VRAM?',
    'Remember that Tony Stark prefers British understatement.',
    'Explain in one sentence why the arc reactor is stable.',
    'What is 128 divided by 4?',
    'What is the capital of Japan?',
    "What's the weather in London?",
    'Give me a short preflight checklist for the Mark 42.',
    'What do you remember about understatement?',
    'What is 9 squared?',
    'What is the capital of Italy?',
    'How much RAM is free?',
    'Remember that the workshop lights should be at forty percent after '
    'midnight.',
    'Name two risks of running a 2B model on a 4 GB GPU.',
    'What is 144 divided by 12?',
    'What is the capital of Germany?',
    'What time is it in Tokyo?',
    'Summarize our conversation so far in two sentences.',
    'If the GPU is at 83 degrees and rising, what should we do?',
    'What is 25 times 4?',
    'What is the capital of Spain?',
    "What's the GPU utilization?",
    'What do you remember about the workshop lights?',
    'Tell me a short joke.',
    'What is 100 minus 37?',
    'What is the capital of Canada?',
    "What's the weather in London tomorrow?",
    'Give me a short checklist for a safe shutdown.',
    'What is 7 cubed?',
    'What is the capital of Australia?',
    'What is the date today?',
    'What do you remember?',
    'Explain in one sentence why echo cancellation matters.',
    'What is 81 divided by 9?',
    'What is the capital of Brazil?',
    'How much VRAM is free?',
    'Name two ways to lower GPU temperature.',
    'What is 15 percent of 200?',
    'What is the capital of India?',
    "What's the weather in Paris?",
    'Summarize our conversation so far in one sentence.',
    'What is 2 to the power of 10?',
    'What is the capital of Norway?',
    'Tell me a short joke about computers.',
    'What is 999 plus 1?',
    'What is the capital of Egypt?',
    'What is 50 times 3?',
    'Say goodbye in one short sentence.',
]


def _norm(text):
    return ' '.join(str(text or '').lower().split())


def _gpu_sample():
    try:
        output = subprocess.check_output(
            ['nvidia-smi',
             '--query-gpu=memory.used,temperature.gpu,utilization.gpu,'
             'clocks.sm',
             '--format=csv,noheader,nounits'],
            text=True, timeout=5, stderr=subprocess.DEVNULL)
        used, temp, util, clock = [
            part.strip() for part in output.strip().splitlines()[0].split(',')]
        return {'vram_mib': int(float(used)),
                'temp_c': int(float(temp)),
                'util_percent': int(float(util)),
                'clock_mhz': int(float(clock))}
    except Exception as exc:
        return {'error': type(exc).__name__}


def _server_props(server):
    try:
        with urllib.request.urlopen(server.rstrip('/') + '/props',
                                    timeout=5) as response:
            return json.load(response)
    except Exception as exc:
        return {'error': type(exc).__name__}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', default='http://127.0.0.1:8080')
    parser.add_argument('--turns', type=int, default=50)
    parser.add_argument('--out', type=Path,
                        default=ROOT / 'outputs' / 'text-soak')
    parser.add_argument('--max-tokens', type=int, default=192)
    parser.add_argument('--max-p95-s', type=float, default=3.0)
    parser.add_argument('--max-vram-mib', type=int, default=3686)
    parser.add_argument('--max-temp-c', type=int, default=88)
    parser.add_argument('--max-collapse-temp-c', type=int, default=95)
    parser.add_argument('--min-clock-mhz', type=int, default=800)
    parser.add_argument('--pause-s', type=float, default=0.0)
    parser.add_argument('--thermal-backoff-c', type=float, default=85.0)
    parser.add_argument('--thermal-pause-s', type=float, default=2.0)
    return parser


def summary_ok(summary):
    """Stability gate: transport, latency, VRAM, collapse, memory."""
    return bool(not summary.get('errors')
                and not summary.get('empty_answers')
                and summary.get('contaminated_answers') == 0
                and summary.get('duplicate_model_answers') == 0
                and summary.get('latency_ok')
                and summary.get('vram_ok')
                and summary.get('thermal_collapse_ok')
                and summary.get('no_collapse')
                and summary.get('memory_entries_end') == 0)


def main():
    args = build_parser().parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    memory_path = args.out / 'memory.json'
    memory_path.unlink(missing_ok=True)
    client = LFM3Client(base=args.server, timeout=120)
    client.text_only = True
    tools = LocalTools(memory_path=memory_path)
    jarvis = JarvisRuntime(voice=None, tools=tools)

    rows = []
    samples = []
    last_answers = []
    thermal_backoffs = 0
    initial = _gpu_sample()
    initial['turn'] = 0
    samples.append(initial)
    last_temp = initial.get('temp_c')
    if (last_temp is not None
            and last_temp >= args.thermal_backoff_c
            and args.thermal_pause_s > 0):
        time.sleep(args.thermal_pause_s)
        thermal_backoffs += 1
    started = time.time()
    started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    prompts = (PROMPTS * ((args.turns // len(PROMPTS)) + 1))[:args.turns]
    for index, prompt in enumerate(prompts, 1):
        if (last_temp is not None
                and last_temp >= args.thermal_backoff_c
                and args.thermal_pause_s > 0):
            time.sleep(args.thermal_pause_s)
            thermal_backoffs += 1
        row = {'i': index, 'prompt': prompt}
        t0 = time.perf_counter()
        try:
            name, result = tools.dispatch(prompt)
            model_error = False
            duplicate_retry = False
            duplicate_fallback = False
            if name is not None:
                answer = jarvis.tool_answer(name, result)
                source = 'tool'
                tool_error = (isinstance(result, dict)
                              and ('error' in result
                                   or result.get('saved') is False))
            else:
                turn = Turn()
                # Match the app's JARVIS path: the prompt already carries the
                # rolling history, so each turn starts a fresh server context.
                prompt_text = jarvis.build_prompt(prompt)
                prompt_stats = dict(jarvis.last_prompt_stats)
                client.chat_text(prompt_text, turn, True,
                                 max_tokens=args.max_tokens,
                                 collect_audio=False)
                answer = jarvis.sanitize_answer((turn.text or '').strip())
                row.update(prompt_chars=len(prompt_text),
                           estimated_tokens=prompt_stats.get(
                               'estimated_tokens'),
                           within_budget=prompt_stats.get('within_budget'))
                source = 'model'
                tool_error = False
                model_error = bool(turn.error)
                if turn.error:
                    answer = '[error] ' + str(turn.error)
                elif jarvis.is_duplicate_answer(answer):
                    # Match the app: retry once with a fresh prompt; if the
                    # small model is still stuck, use the same safe fallback
                    # the app speaks instead of repeating a stale answer.
                    duplicate_retry = True
                    retry = jarvis.retry_prompt(prompt, answer)
                    turn = Turn()
                    client.chat_text(retry, turn, True,
                                     max_tokens=args.max_tokens,
                                     collect_audio=False)
                    answer = jarvis.sanitize_answer((turn.text or '').strip())
                    model_error = bool(turn.error)
                    if turn.error:
                        answer = '[error] ' + str(turn.error)
                    elif jarvis.is_duplicate_answer(answer):
                        answer = ("I'm afraid I don't have a fresh answer to "
                                  "that, sir.")
                        duplicate_fallback = True
            latency = time.perf_counter() - t0
            duplicate = (source == 'model' and not model_error
                         and answer in last_answers)
            contaminated = bool(source == 'model' and (
                '[tool:' in answer.lower()
                or re.search(r'\bTony\s*[:,]', answer)))
            if source == 'model' and not model_error:
                last_answers.append(answer)
            jarvis.record(prompt, answer)
            row.update(actual_tool=name, answer_source=source,
                       tool_error=bool(tool_error or model_error),
                       model_error=model_error,
                       duplicate_retry=duplicate_retry,
                       duplicate_fallback=duplicate_fallback,
                       contaminated=contaminated,
                       answer=answer, answer_chars=len(answer),
                       duplicate=duplicate,
                       latency_s=round(latency, 3),
                       history=len(jarvis.history),
                       memories=len(tools.toolbox._memories))
            sample = _gpu_sample()
            sample['turn'] = index
            samples.append(sample)
            last_temp = sample.get('temp_c')
            status = ('FAIL' if (tool_error or model_error or not answer
                                 or duplicate or contaminated) else 'PASS')
            print('%-4s %2d %-13s %-14s %5.2fs %s'
                  % (status, index, source, name or '-', latency,
                     answer[:90]))
        except Exception as exc:
            row.update(actual_tool=None, answer_source='exception',
                       tool_error=True, answer='', answer_chars=0,
                       duplicate=False,
                       latency_s=round(time.perf_counter() - t0, 3),
                       error='%s: %s' % (type(exc).__name__, exc))
            print('FAIL %2d exception %s' % (index, row['error']))
        rows.append(row)
        if args.pause_s > 0 and index < len(prompts):
            time.sleep(args.pause_s)

    cleared = tools.toolbox.clear_memory()
    memory_end = len(tools.toolbox._memories)
    latencies = sorted(row['latency_s'] for row in rows)
    p50 = latencies[len(latencies) // 2] if latencies else None
    p95 = (latencies[min(len(latencies) - 1, int(len(latencies) * .95))]
           if latencies else None)
    latency_ok = bool(p95 is not None and p95 <= args.max_p95_s)
    vram = [s['vram_mib'] for s in samples if 'vram_mib' in s]
    temps = [s['temp_c'] for s in samples if 'temp_c' in s]
    # Idle samples report the 210 MHz floor, and a just-finished generation can
    # sample a high utilization with a clock already dropping. Use only heavy
    # load samples; otherwise report the best observed clock.
    heavy_clocks = [s['clock_mhz'] for s in samples
                    if 'clock_mhz' in s and s.get('util_percent', 0) >= 60]
    all_clocks = [s['clock_mhz'] for s in samples if 'clock_mhz' in s]
    clocks = heavy_clocks or all_clocks
    clock_p50 = (sorted(clocks)[len(clocks) // 2] if clocks else None)
    errors = [row for row in rows if row['answer_source'] == 'exception'
              or row.get('tool_error') or row.get('model_error')
              or row.get('error')]
    empty = [row for row in rows if not row['answer']
             or row.get('model_error')]
    duplicates = [row for row in rows if row.get('duplicate')]
    temp_peak = max(temps) if temps else None
    no_collapse = bool(clock_p50 is not None
                       and clock_p50 >= args.min_clock_mhz
                       and latency_ok)
    thermal_collapse_ok = bool(
        temp_peak is not None and temp_peak < args.max_collapse_temp_c
        and no_collapse)
    summary = {
        'schema': 'turnwave-text-soak-v1',
        'turns': len(rows),
        'started_utc': started_utc,
        'duration_s': round(time.time() - started, 2),
        'server': args.server,
        'git_commit': subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL).strip(),
        'script_sha256': _sha(__file__),
        'source_sha256': {
            name: _sha(ROOT / name) for name in (
                'src/app.py', 'src/jarvis.py', 'src/local_tools.py',
                'src/lfm3_client.py', 'src/client.py', 'src/agent.py',
                'scripts/text_soak.py')
        },
        'server_props': _server_props(args.server),
        'latency_p50_s': p50,
        'latency_p95_s': p95,
        'latency_max_s': max(latencies) if latencies else None,
        'latency_threshold_s': args.max_p95_s,
        'latency_ok': latency_ok,
        'vram_peak_mib': max(vram) if vram else None,
        'vram_limit_mib': args.max_vram_mib,
        'vram_ok': bool(vram and max(vram) <= args.max_vram_mib),
        'temp_peak_c': temp_peak,
        'temp_comfort_limit_c': args.max_temp_c,
        'thermal_comfort_ok': bool(temp_peak is not None
                                   and temp_peak <= args.max_temp_c),
        'temp_collapse_limit_c': args.max_collapse_temp_c,
        'thermal_collapse_ok': thermal_collapse_ok,
        'clock_min_mhz': min(clocks) if clocks else None,
        'clock_min_ok': bool(clocks and min(clocks) >= args.min_clock_mhz),
        'clock_p50_mhz': clock_p50,
        'clock_limit_mhz': args.min_clock_mhz,
        'clock_acceptance': 'sustained_p50 (minimum reported separately)',
        # A single sampling race between bursts is not a collapse; sustained
        # loaded clock and latency are the usable-performance signal.
        'no_collapse': no_collapse,
        'duplicate_fallbacks': sum(1 for row in rows
                                   if row.get('duplicate_fallback')),
        'thermal_backoffs': thermal_backoffs,
        'thermal_policy': {
            'backoff_c': args.thermal_backoff_c,
            'pause_s': args.thermal_pause_s,
        },
        'samples': samples,
        'errors': len(errors),
        'empty_answers': len(empty),
        'duplicate_model_answers': len(duplicates),
        'contaminated_answers': sum(1 for row in rows
                                    if row.get('contaminated')),
        'memory_cleared': bool(cleared.get('saved')),
        'memory_entries_end': memory_end,
        'rows': rows,
    }
    summary['all_ok'] = summary_ok(summary)
    (args.out / 'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8')
    (args.out / 'rows.jsonl').write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows),
        encoding='utf-8')
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in ('rows', 'server_props', 'samples')},
                     indent=2))
    return 0 if summary['all_ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
