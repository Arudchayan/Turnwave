"""JARVIS conversation layer: local tools, rolling history, and speech chunks.

The 2B voice model remains the only learned model. Kokoro runs on the CPU and
only turns text into the butler voice. Tool calls are deterministic so time,
weather, hardware status, and memory never depend on the model inventing JSON.
"""
import difflib
import os
import re
import weakref

from client import strip_think_tags

_COVER_HOSTS = weakref.WeakSet()

JARVIS_PROMPT = (
    "You are JARVIS, Tony Stark's calm, dry British AI butler. "
    "Address Tony as 'sir' in every reply. Use one or two short sentences. "
    "Begin every reply with a brief opening clause of at most six words, "
    "then answer. Be precise and understated, never obsequious, and never "
    "mention being a language model. Keep continuity with the recent "
    "conversation and stop when the answer is complete."
)


def split_sentences(text, first_min=8, next_min=45, max_chars=220):
    """Split text into speakable sentences without cutting common titles."""
    stream = SentenceStreamer(first_min=first_min, next_min=next_min,
                              max_chars=max_chars)
    return stream.feed(text) + stream.flush()


class SentenceStreamer:
    """Turn a stream of text deltas into complete, speakable segments."""

    def __init__(self, first_min=8, next_min=45, max_chars=180):
        self.first_min = max(1, int(first_min))
        self.next_min = max(1, int(next_min))
        self.max_chars = max(self.next_min, int(max_chars))
        self.buffer = ''
        self.first = True
        self._titles = {'mr', 'mrs', 'ms', 'dr', 'st', 'prof', 'sr', 'jr',
                        'vs', 'etc', 'e.g', 'i.e'}

    def _boundary(self, minimum):
        for index, char in enumerate(self.buffer):
            if index + 1 < minimum or char not in '.!?;:\n':
                continue
            if char == '.':
                word = re.search(r'([A-Za-z.]+)$', self.buffer[:index])
                if word and word.group(1).lower() in self._titles:
                    continue
                if (index + 1 < len(self.buffer)
                        and self.buffer[index + 1].isalnum()):
                    continue
            if char in ';:':
                # Never split a clock time or a ratio such as 4:43.
                if (index + 1 < len(self.buffer)
                        and not self.buffer[index + 1].isspace()):
                    continue
            return index + 1
        return -1

    def feed(self, delta):
        if not delta:
            return []
        self.buffer += str(delta).replace('\r', ' ')
        out = []
        while self.buffer:
            minimum = self.first_min if self.first else self.next_min
            boundary = self._boundary(minimum)
            if boundary < 0:
                break
            segment = self.buffer[:boundary].strip()
            self.buffer = self.buffer[boundary:].lstrip()
            if segment:
                out.append(segment)
                self.first = False
        if len(self.buffer) >= self.max_chars:
            cut = self.buffer.rfind(' ', 0, self.max_chars)
            if cut < self.first_min:
                cut = self.max_chars
            segment = self.buffer[:cut].strip()
            self.buffer = self.buffer[cut:].lstrip()
            if segment:
                out.append(segment)
                self.first = False
        return out

    def flush(self):
        segment = self.buffer.strip()
        self.buffer = ''
        return [segment] if segment else []


def _ordinal(value):
    try:
        value = int(value)
    except (TypeError, ValueError):
        return ''
    if 10 <= value % 100 <= 20:
        suffix = 'th'
    else:
        suffix = {1: 'st', 2: 'nd', 3: 'rd'}.get(value % 10, 'th')
    return str(value) + suffix


def _number(value, digits=0):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if digits:
        return f'{value:.{digits}f}'
    return str(int(round(value)))


class JarvisRuntime:
    """Own the JARVIS prompt, rolling history, and deterministic tool voice.

    History is token-budgeted and role-structured. Deterministic tool answers
    are tagged with their tool name, volatile system-status values are omitted
    from later prompts, and an answer that was not heard is never replayed as a
    normal assistant turn.
    """

    _INTERRUPT_SUFFIX = re.compile(
        r'\s*\[(?:interrupted|reply incomplete|reply reached length limit)\]\s*$',
        re.IGNORECASE)
    _PROMPT_MARKER = '[Earlier conversation omitted to stay within the prompt budget.]'

    def __init__(self, voice=None, tools=None, max_history=5,
                 max_prompt_tokens=None, max_prompt_chars=None):
        self.voice = voice
        self.tools = tools
        self.max_history = max(1, int(max_history))
        # The local model context is 1280 tokens. Reserve the output cap and
        # a safety margin before budgeting prompt text; the old 1280 prompt
        # allowance plus 192 output could exceed the context and truncate.
        self.context_tokens = max(256, int(
            max_prompt_tokens or os.getenv(
                'LOCALVOICE_JARVIS_CONTEXT_TOKENS', '1280')))
        self.output_reserve = max(0, int(os.getenv(
            'LOCALVOICE_JARVIS_OUTPUT_TOKENS', '192')))
        self.prompt_margin = max(0, int(os.getenv(
            'LOCALVOICE_JARVIS_PROMPT_MARGIN', '64')))
        header_tokens = self._estimate_tokens(self._header())
        self.instruction_tokens = header_tokens
        if max_prompt_tokens is not None:
            self.max_prompt_tokens = max(128, int(max_prompt_tokens) - self.output_reserve
                                         - self.prompt_margin - header_tokens)
        else:
            self.max_prompt_tokens = max(128, self.context_tokens - self.output_reserve
                                         - self.prompt_margin - header_tokens)
        if max_prompt_chars is not None:
            self.max_prompt_chars = max(512, int(max_prompt_chars))
        else:
            self.max_prompt_chars = max(512, int(os.getenv(
                'LOCALVOICE_JARVIS_PROMPT_CHARS',
                str(self.max_prompt_tokens * 4))))
        self.history = []
        self.last_tool = None
        self.cover_audio = None
        self.last_prompt_stats = {}
        self.last_turn_checks = {}
        self._current_question = ''
        self._last_tool_answer = None
        _COVER_HOSTS.add(self)

    @classmethod
    def invalidate_covers(cls):
        """Drop every cached cover phrase, e.g. after a voice change."""
        for runtime in list(_COVER_HOSTS):
            runtime.cover_audio = None

    @staticmethod
    def _header():
        return ('JARVIS style: calm British butler; address Tony as sir; '
                'one or two short sentences; begin with a brief clause.')

    def reset(self):
        self.history.clear()
        reset_tools = getattr(self.tools, 'reset', None)
        if callable(reset_tools):
            reset_tools()
        self.last_tool = None
        self.last_prompt_stats = {}
        self.last_turn_checks = {}
        self._current_question = ''
        self._last_tool_answer = None

    def set_voice(self, voice):
        """Replace the speech voice and drop audio cached for the old voice."""
        if voice is not self.voice:
            self.cover_audio = None
        self.voice = voice
        return voice

    def invalidate_cover(self):
        self.cover_audio = None

    def speaker_check(self, cancel=None):
        """Render the speaker check with the selected JARVIS voice.

        Piper and Kokoro must not fall back to the LFM3 ``/tts`` endpoint just
        because the app's generic speaker-test path only knows the model client.
        """
        if self.voice is None or not callable(getattr(self.voice, 'synth', None)):
            raise RuntimeError('No local JARVIS voice is available')
        audio = self.voice.synth('Speaker check. One, two, three.', cancel=cancel)
        return audio

    @staticmethod
    def _answer_key(text):
        return re.sub(r'[^a-z0-9]+', ' ', str(text or '').casefold()).strip()

    @classmethod
    def _question_key(cls, text):
        return re.sub(r'[^\w]+', ' ', str(text or '').casefold()).strip()

    def is_duplicate_answer(self, answer, threshold=0.9, question=None):
        """Whether a draft repeats an answer to a *different* question.

        Repeating the same correct answer when the user repeats the same
        question is not stale. Only compare drafts against answers whose
        originating question differs from the current one.
        """
        key = self._answer_key(answer)
        if len(key) < 8:
            return False
        current = self._question_key(
            question if question is not None else self._current_question)
        for entry in reversed(self.history[-self.max_history * 4:]):
            if entry.get('role') != 'assistant':
                continue
            if (entry.get('kind') == 'tool'
                    and entry.get('question') == current):
                # Repeating the same tool answer to the same question is
                # expected; repeating it to a different question is stale.
                continue
            if not entry.get('heard', True) or not entry.get('content'):
                continue
            previous_question = self._question_key(entry.get('question'))
            if current and previous_question and previous_question == current:
                # Same question asked again: a consistent answer is correct.
                continue
            previous = self._answer_key(entry.get('content'))
            if not previous:
                continue
            if key == previous:
                return True
            if abs(len(key) - len(previous)) > max(24, len(previous) // 2):
                continue
            if difflib.SequenceMatcher(None, key, previous).ratio() >= threshold:
                return True
        return False

    def _tool_answer(self, name, result):
        try:
            if name == 'get_time':
                return self._time_answer(result)
            if name == 'get_weather':
                return self._weather_answer(result)
            if name == 'system_status':
                return self._status_answer(result)
            if name == 'remember':
                return self._remember_answer(result)
            if name == 'recall':
                return self._recall_answer(result)
            if name == 'forget_memory':
                return self._forget_answer(result)
            if name == 'clear_memory':
                return self._clear_memory_answer(result)
            if name == 'calendar_unavailable':
                return result.get('message') or (
                    "I don't have access to your calendar, sir.")
            if name == 'tool_error':
                if (isinstance(result, dict)
                        and result.get('error') == 'unknown_timezone'
                        and result.get('location')):
                    return ("I'm afraid I don't know the time zone for %s, sir."
                            % result['location'])
                if (isinstance(result, dict)
                        and result.get('error') == 'multiple_timezones'):
                    return "I can only check one place at a time, sir."
                if (isinstance(result, dict)
                        and result.get('error') == 'scoped_clear_unsupported'):
                    return ("I can only clear all saved memories or one named "
                            "fact, sir. Your memory is untouched.")
                return "I'm afraid that request failed, sir."
        except Exception:
            pass
        return "I'm afraid I couldn't complete that request, sir."

    def tool_answer(self, name, result):
        """Return a short spoken answer for a deterministic local tool."""
        self.last_tool = name
        answer = self._tool_answer(name, result)
        self._last_tool_answer = (name, answer)
        return answer

    def record(self, user_text, answer, kind=None, tool=None,
               interrupted=False, heard=True, truncated=None):
        """Record a turn, marking how much of the answer was actually heard.

        ``heard=False`` with ``interrupted=True`` stores only a marker, never
        the full unheard draft. Tool answers are detected from the immediately
        preceding ``tool_answer`` call and tagged in later prompts. A reply
        that reached the model length limit is tagged so later prompts never
        treat a fragment as a complete answer.
        """
        user_text = str(user_text or '').strip()
        answer = str(answer or '').strip()
        if answer and self._INTERRUPT_SUFFIX.search(answer):
            suffix = self._INTERRUPT_SUFFIX.search(answer).group(0).lower()
            answer = self._INTERRUPT_SUFFIX.sub('', answer).strip()
            if 'length limit' in suffix:
                if truncated is None:
                    truncated = True
            else:
                interrupted = True
        pending = self._last_tool_answer
        self._last_tool_answer = None
        if kind is None and pending and answer == pending[1]:
            kind, tool = 'tool', pending[0]
        if (tool in ('clear_memory', 'forget_memory', 'remember', 'recall')
                or (pending and pending[0] in (
                    'clear_memory', 'forget_memory', 'remember', 'recall'))):
            # Memory exchanges are not useful prompt context: the facts live
            # in the toolbox and recall can retrieve them. Keeping them makes
            # the 2B model parrot memory answers into unrelated questions.
            return
        if truncated is None:
            truncated = False
        question = self._question_key(user_text)
        if question:
            self._current_question = user_text
        if user_text:
            self.history.append({'role': 'user', 'content': user_text,
                                 'kind': 'user', 'heard': True})
        if answer or interrupted:
            entry = {
                'role': 'assistant',
                'content': '' if interrupted and not heard else answer,
                'kind': kind or 'model',
                'tool': tool,
                'question': question,
                'interrupted': bool(interrupted),
                'truncated': bool(truncated),
                'heard': bool(heard),
            }
            if answer and not (interrupted and not heard):
                entry['duplicate'] = self.is_duplicate_answer(
                    answer, question=user_text)
            self.history.append(entry)
        limit = self.max_history * 2
        if len(self.history) > limit:
            self.history = self.history[-limit:]
        self.last_turn_checks = {
            'reply_non_empty': bool(answer),
            'reply_truncated': bool(truncated),
            'reply_heard': bool(heard),
            'interrupted': bool(interrupted),
            'answer_chars': len(answer),
            'tool': bool(kind == 'tool'),
        }

    @staticmethod
    def _history_line(entry):
        role = entry.get('role')
        content = str(entry.get('content') or '').strip()
        if role == 'user':
            return 'Tony: ' + content
        if entry.get('kind') == 'tool':
            # Keep the conversational turn without the copyable tool marker.
            return ('JARVIS: ' + content) if content else ''
        if entry.get('interrupted') and not entry.get('heard', True):
            return 'JARVIS: [Previous answer was interrupted before it was heard.]'
        if not content:
            return ''
        if entry.get('truncated'):
            return ('JARVIS: [Reply reached the length limit and may be '
                    'incomplete] ' + content)
        if entry.get('interrupted'):
            return 'JARVIS: [May not have been fully heard] ' + content
        return 'JARVIS: ' + content

    _TOOL_ECHO = re.compile(r'^\[tool:[^\]]+\]\s*', re.IGNORECASE)
    _TURN_ECHO = re.compile(r'\s+Tony\s*[:,]\s+', re.IGNORECASE)
    _TURN_PREFIX = re.compile(r'^Tony\s*:\s*', re.IGNORECASE)

    @classmethod
    def sanitize_answer(cls, answer):
        """Strip leaked reasoning blocks and history markers before speech synthesis."""
        text, _ = strip_think_tags(answer)
        text = text.strip()
        text = cls._TOOL_ECHO.sub('', text)
        text = cls._TURN_PREFIX.sub('', text)
        echo = cls._TURN_ECHO.search(text)
        if echo and echo.start() >= 12:
            text = text[:echo.start()].rstrip()
        return text

    @staticmethod
    def _estimate_tokens(text):
        """Conservative token estimate for prose, digits, and non-Latin text.

        ``(len + 3) // 4`` underestimates CJK and long numeric strings, which
        can overflow a 1280-token local context. This estimate takes the larger
        of a character-based bound and a script-aware count.
        """
        text = str(text or '')
        if not text:
            return 0
        char_bound = (len(text) + 3) // 4
        counted = 0
        for chunk in re.findall(r'[A-Za-z]+|\d+|[^\sA-Za-z\d]', text):
            if chunk.isdigit():
                counted += max(1, (len(chunk) + 2) // 3)
            elif chunk[0].isascii() and chunk[0].isalpha():
                counted += max(1, (len(chunk) + 3) // 4)
            else:
                counted += 1
        return max(1, char_bound, counted)

    def build_prompt(self, user_text, retry=False):
        header = self._header()
        question = str(user_text or '').strip()
        self._current_question = question
        reserve = len(header) + len('\nTony: \nJARVIS:') + len(self._PROMPT_MARKER) + 2
        available = max(32, self.max_prompt_chars - reserve)
        truncated = len(question) > available
        if truncated:
            question = question[:max(1, available - 3)].rstrip() + '...'
        history_lines = []
        history_entries = []
        omitted_volatile = 0
        for entry in self.history[-self.max_history * 2:]:
            if (entry.get('role') == 'assistant'
                    and entry.get('kind') == 'tool'
                    and entry.get('tool') == 'system_status'):
                # Status is volatile; time/weather/remember turns remain as
                # neutral JARVIS history so the model does not see a wall of
                # unanswered user questions.
                omitted_volatile += 1
                continue
            line = self._history_line(entry)
            if line:
                history_entries.append(entry)
                history_lines.append(line)

        def compose(selected, omitted):
            lines = [header]
            if omitted:
                lines.append(self._PROMPT_MARKER)
            lines.extend(selected)
            lines.append('Tony: ' + question)
            lines.append('JARVIS:')
            return '\n'.join(lines)

        def within_budget(text):
            return (len(text) <= self.max_prompt_chars
                    and self._estimate_tokens(text) <= self.max_prompt_tokens)

        selected = []
        omitted = 0
        index = len(history_entries) - 1
        while index >= 0:
            entry = history_entries[index]
            line = history_lines[index]
            group = [line]
            if entry.get('role') == 'user':
                index -= 1
            else:
                # Keep an answer with the question it answers; a dangling
                # assistant line is not structured history.
                if (index > 0 and history_entries[index - 1].get('role') == 'user'):
                    group = [history_lines[index - 1], line]
                    index -= 2
                else:
                    index -= 1
            candidate = [*group, *selected]
            text = compose(candidate, 1 if len(candidate) < len(history_lines) else 0)
            if within_budget(text):
                selected = candidate
            else:
                omitted += len(group)
        # The omission marker itself may not fit; drop the oldest turns until
        # the complete prompt is inside both budgets.
        while selected and not within_budget(compose(selected, omitted)):
            selected.pop(0)
            omitted += 1
        # A single huge current question must still leave room for the output
        # cap and instructions. Trim it rather than overflowing the context.
        trim_attempts = 0
        while not within_budget(compose(selected, omitted)) and len(question) > 24:
            trim_attempts += 1
            keep = max(20, int(len(question) * self.max_prompt_tokens /
                               max(1, self._estimate_tokens(
                                   compose(selected, omitted)))))
            question = question[:min(len(question) - 1, keep)].rstrip()
            truncated = True
            if trim_attempts > 20:
                break
        prompt = compose(selected, omitted)
        if len(prompt) > self.max_prompt_chars:
            prompt = prompt[:self.max_prompt_chars].rstrip()
        if not prompt.endswith('JARVIS:'):
            prompt = prompt.rstrip()
            prompt += '\nTony: ' + question + '\nJARVIS:'
            prompt = prompt[-self.max_prompt_chars:]
        if retry and prompt.endswith('JARVIS:'):
            note = ('System note: Your previous draft repeated an earlier answer. '
                    'Answer the current question directly with a different, '
                    'specific response.')
            prompt = prompt[:-len('JARVIS:')].rstrip() + '\n' + note + '\nJARVIS:'
        self.last_prompt_stats = {
            'chars': len(prompt),
            'estimated_tokens': self._estimate_tokens(prompt),
            'history_in': len(history_lines),
            'history_included': len(selected),
            'history_omitted': omitted,
            'volatile_tool_answers_excluded': omitted_volatile,
            'question_truncated': truncated,
            'question_tokens': self._estimate_tokens('Tony: ' + question),
            'instruction_tokens': self.instruction_tokens,
            'output_reserve': self.output_reserve,
            'prompt_margin': self.prompt_margin,
            'context_tokens': self.context_tokens,
            'max_prompt_tokens': self.max_prompt_tokens,
            'max_prompt_chars': self.max_prompt_chars,
            'within_budget': within_budget(prompt),
        }
        return prompt

    def retry_prompt(self, user_text, duplicate_answer=''):
        """Build a prompt that asks for a different answer after a repeat.

        The retry note is part of the budget: building the base prompt first and
        appending the note afterwards could overflow the model context.
        """
        note = ('System note: Your previous draft repeated an earlier answer. '
                'Answer the current question directly with a different, specific response.')
        if duplicate_answer:
            note += ' Do not repeat: ' + str(duplicate_answer).strip()[:160]
        note_tokens = self._estimate_tokens(note)
        saved_chars, saved_tokens = self.max_prompt_chars, self.max_prompt_tokens
        self.max_prompt_chars = max(512, saved_chars - len(note) - 2)
        self.max_prompt_tokens = max(128, saved_tokens - note_tokens)
        try:
            prompt = self.build_prompt(user_text)
        finally:
            self.max_prompt_chars, self.max_prompt_tokens = saved_chars, saved_tokens
        if prompt.endswith('JARVIS:'):
            prompt = prompt[:-len('JARVIS:')].rstrip() + '\n' + note + '\nJARVIS:'
        estimated = self._estimate_tokens(prompt)
        self.last_prompt_stats.update({
            'chars': len(prompt),
            'estimated_tokens': estimated,
            'retry_note': True,
            'within_budget': bool(len(prompt) <= saved_chars
                                  and estimated <= saved_tokens),
        })
        return prompt

    @staticmethod
    def _time_answer(result):
        if not isinstance(result, dict):
            return "I'm afraid I can't read the clock, sir."
        place = str(result.get('location') or '').strip()
        if result.get('error'):
            if result.get('error') == 'multiple_timezones':
                return 'I can only check one place at a time, sir.'
            if place:
                return f"I'm afraid I don't know the time zone for {place}, sir."
            return "I'm afraid I can't read that clock, sir."
        clock = result.get('time') or ''
        weekday = result.get('weekday') or ''
        date = result.get('date') or ''
        day = month = ''
        match = re.match(r'(\d{4})-(\d{2})-(\d{2})', str(date))
        if match:
            day = _ordinal(match.group(3))
            months = ('January', 'February', 'March', 'April', 'May', 'June',
                      'July', 'August', 'September', 'October', 'November',
                      'December')
            month = months[int(match.group(2)) - 1]
        parts = []
        if weekday:
            parts.append(weekday)
        if day and month:
            parts.append('the %s of %s' % (day, month))
        elif day:
            parts.append('the ' + day)
        elif month:
            parts.append(month)
        when = ', '.join(parts)
        where = (' in ' + place) if place else ''
        if clock and when:
            return f'It is {clock}{where} on {when}, sir.'
        if clock:
            return f'It is {clock}{where}, sir.'
        return "I'm afraid I can't read the clock, sir."

    @staticmethod
    def _weather_answer(result):
        report = result[0] if isinstance(result, (tuple, list)) and result else result
        if not isinstance(report, dict) or report.get('error'):
            return "I'm afraid I couldn't find that location, sir."
        location = report.get('location') or 'there'
        temp = _number(report.get('temperature_c'))
        condition = str(report.get('condition') or 'unsettled weather').lower()
        if str(report.get('requested_day') or '').lower() == 'tomorrow':
            high = _number(report.get('tomorrow_high_c'))
            low = _number(report.get('tomorrow_low_c'))
            if high is not None and low is not None:
                return (f'In {location} tomorrow, expect a low of {low} and '
                        f'a high of {high} degrees, sir.')
            return f"I don't have tomorrow's forecast for {location}, sir."
        high = _number(report.get('today_high_c'))
        low = _number(report.get('today_low_c'))
        if temp is None:
            return f'The forecast for {location} is unavailable, sir.'
        answer = f'In {location}, it is {temp} degrees with {condition}'
        if high is not None and low is not None:
            answer += f'. Today ranges from {low} to {high} degrees'
        precipitation = report.get('precipitation_mm')
        wet = (isinstance(precipitation, (int, float)) and precipitation > 0.1) or any(
            word in condition for word in
            ('rain', 'shower', 'drizzle', 'snow', 'sleet', 'thunder', 'hail'))
        if wet:
            return answer + '. You may want an umbrella, sir.'
        return answer + ', sir.'

    @staticmethod
    def _status_answer(result):
        if not isinstance(result, dict):
            return "I'm afraid the system telemetry is unavailable, sir."
        metric = str(result.get('requested_metric') or 'all').lower()
        facets = [str(f) for f in (result.get('requested_facets') or [])]
        temp = _number(result.get('gpu_temp_c'))
        util = _number(result.get('gpu_util_percent'))
        used = _number(result.get('vram_used_mb'))
        total = _number(result.get('vram_total_mb'))
        vram_free = _number(result.get('vram_free_mb'))
        disk_free = _number(result.get('disk_free_gb'), 1)
        disk_total = _number(result.get('disk_total_gb'), 1)
        disk_used = _number(result.get('disk_used_gb'), 1)
        disk_percent = _number(result.get('disk_percent'))
        ram_used = _number(result.get('ram_used_gb'), 1)
        ram_total = _number(result.get('ram_total_gb'), 1)
        ram_free = _number(result.get('ram_free_gb'), 1)
        ram_percent = _number(result.get('ram_percent'))
        cpu_percent = _number(result.get('cpu_percent'))
        cpu_temp = _number(result.get('cpu_temp_c'))

        gpu = []
        if temp is not None:
            gpu.append(f'the GPU is at {temp} degrees')
        if util is not None:
            gpu.append(f'GPU utilization is {util} percent')
        if used is not None and total is not None:
            gpu.append(f'using {used} of {total} megabytes of VRAM')
        ram = []
        if ram_percent is not None:
            ram.append(f'RAM usage is {ram_percent} percent')
        if ram_used is not None and ram_total is not None:
            if ram_percent is not None:
                ram[0] += f' ({ram_used} of {ram_total} gigabytes)'
            else:
                ram.append(f'using {ram_used} of {ram_total} gigabytes of RAM')
        cpu = []
        if cpu_percent is not None:
            cpu.append(f'CPU usage is {cpu_percent} percent')
        disk = []
        if disk_free is not None:
            if disk_total is not None:
                disk.append(f'{disk_free} of {disk_total} gigabytes of disk free')
            else:
                disk.append(f'{disk_free} gigabytes of disk free')

        if facets:
            parts = []
            for facet in facets:
                if facet == 'gpu_temp' and temp is not None:
                    parts.append(f'the GPU is at {temp} degrees')
                elif facet == 'gpu_util' and util is not None:
                    parts.append(f'GPU utilization is {util} percent')
                elif facet == 'vram' and used is not None and total is not None:
                    parts.append(f'VRAM usage is {used} of {total} megabytes')
                elif facet == 'vram_free':
                    free = (vram_free if vram_free is not None else
                            (total - used if total is not None and used is not None
                             else None))
                    if free is not None:
                        parts.append(f'{free} megabytes of VRAM free')
                elif facet == 'ram_used' and ram_used is not None:
                    if ram_total is not None:
                        parts.append(f'RAM usage is {ram_used} of {ram_total} gigabytes')
                    else:
                        parts.append(f'RAM usage is {ram_used} gigabytes')
                elif facet == 'ram_free' and ram_free is not None:
                    parts.append(f'{ram_free} gigabytes of RAM free')
                elif facet == 'ram_percent' and ram_percent is not None:
                    parts.append(f'RAM usage is {ram_percent} percent')
                elif facet == 'cpu_temp' and cpu_temp is not None:
                    parts.append(f'CPU temperature is {cpu_temp} degrees')
                elif facet == 'cpu_usage' and cpu_percent is not None:
                    parts.append(f'CPU usage is {cpu_percent} percent')
                elif facet == 'disk_used' and disk_used is not None:
                    parts.append(f'{disk_used} gigabytes of disk used')
                elif facet == 'disk_free' and disk_free is not None:
                    parts.append(f'{disk_free} gigabytes of disk free')
                elif facet == 'disk_percent' and disk_percent is not None:
                    parts.append(f'disk usage is {disk_percent} percent')
            if 'cpu_temp' in facets and cpu_temp is None:
                parts.append('CPU temperature is unavailable')
            if parts:
                # A misheard "VRAM" often arrives as "RAM". When the user asks
                # for a GPU metric alongside system RAM, include the actual
                # VRAM figure too so the answer covers both readings.
                gpu_facets = {'gpu_temp', 'gpu_util'}
                ram_facets = {'ram_used', 'ram_free', 'ram_percent'}
                has_vram = any('VRAM' in part for part in parts)
                if (not has_vram and used is not None and total is not None
                        and set(facets) & gpu_facets
                        and set(facets) & ram_facets):
                    parts.append(f'VRAM usage is {used} of {total} megabytes')
                return 'Sir, ' + ', '.join(parts) + '.'
            return "I'm afraid the requested telemetry is unavailable, sir."

        if metric == 'gpu':
            parts = gpu
        elif metric == 'ram':
            parts = ram
        elif metric == 'cpu':
            parts = cpu
        elif metric == 'disk':
            parts = disk
        else:
            parts = gpu + ram + cpu + disk
            if disk:
                parts = gpu + ram + cpu + ['with ' + disk[0]]
        if not parts:
            names = {'gpu': 'GPU', 'ram': 'RAM', 'cpu': 'CPU', 'disk': 'disk'}
            return "I'm afraid the %s telemetry is unavailable, sir." % names.get(
                metric, 'system')
        return 'Sir, ' + ', '.join(parts) + '.'

    @staticmethod
    def _remember_answer(result):
        if not isinstance(result, dict) or not result.get('saved'):
            return "I'm afraid I couldn't store that, sir."
        if result.get('duplicate'):
            return 'I already had that noted, sir.'
        entry = result.get('entry') or {}
        fact = str(entry.get('fact') or '').strip()
        if fact:
            return f'Noted, sir. I will remember that {fact.rstrip(".")}.'
        return 'Noted, sir.'

    @staticmethod
    def _recall_answer(result):
        if not isinstance(result, dict):
            return "I'm afraid I can't read my memory, sir."
        matches = result.get('matches') or []
        facts = [str(item.get('fact') or '').strip().rstrip('.')
                 for item in matches if isinstance(item, dict)]
        facts = [fact for fact in facts if fact][:3]
        total = result.get('total_saved')
        if not facts:
            if isinstance(total, int) and total > 0:
                return "I couldn't find a saved memory matching that, sir."
            return 'I have no memories stored yet, sir.'
        if len(facts) == 1:
            return f'You asked me to remember that {facts[0]}, sir.'
        return ('You asked me to remember that ' + '; and that '.join(facts) +
                ', sir.')

    @staticmethod
    def _forget_answer(result):
        if not isinstance(result, dict) or result.get('saved') is False:
            return "I'm afraid I couldn't update my memory, sir."
        removed = result.get('removed')
        if isinstance(removed, int) and removed > 0:
            return f"I've forgotten {removed} saved memor{'y' if removed == 1 else 'ies'}, sir."
        return "I couldn't find a saved memory matching that, sir."

    @staticmethod
    def _clear_memory_answer(result):
        if not isinstance(result, dict) or result.get('saved') is False:
            return "I'm afraid I couldn't clear my memory, sir."
        if result.get('confirmation_required'):
            return ('Are you sure you want me to erase every saved memory, sir?')
        if result.get('cancelled'):
            return 'I have left your memory untouched, sir.'
        cleared = result.get('cleared')
        if isinstance(cleared, int) and cleared > 0:
            return f"I've cleared {cleared} saved memor{'y' if cleared == 1 else 'ies'}, sir."
        return "I've cleared my memory, sir."
