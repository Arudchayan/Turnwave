"""Routing tests for the deterministic local tool dispatcher."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from local_tools import LocalTools, correct_transcript


class FakeToolbox:
    def __init__(self):
        self.calls = []

    def get_time(self, timezone=None):
        self.calls.append(('get_time',) if timezone is None
                          else ('get_time', timezone))
        result = {'time': '4:43 PM', 'weekday': 'Sunday', 'date': '2026-11-08'}
        if timezone:
            result['timezone'] = timezone
        return result

    def get_weather(self, location, turn):
        self.calls.append(('get_weather', location))
        return {'location': location}, []

    def system_status(self):
        self.calls.append(('system_status',))
        return {'gpu_temp_c': 70, 'vram_used_mb': 1000, 'vram_total_mb': 4096,
                'ram_percent': 55, 'cpu_percent': 20, 'disk_free_gb': 200.0}

    def remember(self, fact):
        self.calls.append(('remember', fact))
        return {'saved': True, 'entry': {'fact': fact}}

    def recall(self, query=''):
        self.calls.append(('recall', query))
        return {'matches': [], 'total_saved': 0}

    def forget(self, query=''):
        self.calls.append(('forget', query))
        return {'saved': True, 'removed': 1, 'total_saved': 0,
                'facts': ['The reactor is stable.']}

    def clear_memory(self):
        self.calls.append(('clear_memory',))
        return {'saved': True, 'cleared': 2, 'total_saved': 0}


def make_tools():
    tools = LocalTools()
    tools.toolbox = FakeToolbox()
    return tools


def test_question_about_a_name_uses_recall_without_saving():
    tools = make_tools()
    name, _ = tools.dispatch('Do you remember my name?')
    assert name == 'recall'
    assert tools.toolbox.calls == [('recall', 'name')]


def test_remember_question_does_not_become_a_saved_fact():
    tools = make_tools()
    for text in ('What do you remember?',
                 'Can you recall where I parked?',
                 'Did you remember to call the workshop?'):
        name, _ = tools.dispatch(text)
        assert name == 'recall', text
    assert not any(call[0] == 'remember' for call in tools.toolbox.calls)


def test_remember_command_saves_the_actual_fact():
    tools = make_tools()
    name, result = tools.dispatch('Remember that my name is Tony.')
    assert name == 'remember'
    assert tools.toolbox.calls == [('remember', 'my name is Tony.')]
    assert result == {'saved': True, 'entry': {'fact': 'my name is Tony.'}}


def test_explicit_memory_intent_precedes_tool_keywords():
    tools = make_tools()
    for text, expected in (
            ('Remember that the weather was nice.', ('remember', 'Remember that the weather was nice.')),
            ('Remember that I need more disk.', ('remember', 'Remember that I need more disk.')),
            ('Do you remember the weather in London?', ('recall', 'weather london')),
            ('What do you remember about the disk?', ('recall', 'disk')),
    ):
        name, _ = tools.dispatch(text)
        assert name == expected[0], text
    calls = tools.toolbox.calls
    assert calls[0] == ('remember', 'the weather was nice.')
    assert calls[1] == ('remember', 'I need more disk.')
    assert calls[2] == ('recall', 'weather london')
    assert calls[3] == ('recall', 'disk')
    assert not any(call[0] in ('get_weather', 'system_status') for call in calls)


def test_placeholder_remember_commands_are_not_saved():
    tools = make_tools()
    for text in ('Remember my name.', 'Remember that.', 'Remember it.'):
        assert tools.dispatch(text) == (None, None), text
    assert tools.toolbox.calls == []


def test_memory_hardware_questions_are_status_not_recall():
    tools = make_tools()
    for text in ('Memory free?', 'What is the memory usage?',
                 'How much RAM do I have?'):
        assert tools.dispatch(text)[0] == 'system_status', text
    assert tools.toolbox.calls == [('system_status',)] * 3


def test_ambient_temperature_does_not_trigger_hardware_status():
    tools = make_tools()
    for text in ("What's the temperature outside?",
                 'Is the temperature nice today?',
                 'The temperature outside is 30 degrees.'):
        assert tools.dispatch(text) == (None, None), text
    assert tools.toolbox.calls == []


def test_explicit_hardware_question_still_returns_status():
    tools = make_tools()
    for text in ('What is the GPU temperature?',
                 'How much VRAM is free?',
                 'Give me the system status.'):
        assert tools.dispatch(text)[0] == 'system_status', text
    assert len(tools.toolbox.calls) == 3


def test_weather_filler_words_are_removed_from_the_location():
    tools = make_tools()
    for text in ("What's the weather like in London?",
                 'What is the weather in London like?',
                 'Give me the forecast for London.'):
        name, _ = tools.dispatch(text)
        assert name == 'get_weather', text
    assert tools.toolbox.calls == [
        ('get_weather', 'london'),
        ('get_weather', 'london'),
        ('get_weather', 'london'),
    ]


def test_weather_without_a_location_is_not_guessed():
    tools = make_tools()
    for text in ("What's the weather like?",
                 'How is the weather?',
                 'The weather is nice today.'):
        assert tools.dispatch(text) == (None, None), text
    assert tools.toolbox.calls == []


def test_weather_location_keeps_multiword_places_and_question_punctuation():
    tools = make_tools()
    name, _ = tools.dispatch("What's the forecast for New York?")
    assert name == 'get_weather'
    assert tools.toolbox.calls == [('get_weather', 'new york')]


def test_narrow_domain_corrections_fix_known_asr_substitutions():
    assert correct_transcript(
        "What's the GPU temperature and frame?") == (
            "What's the GPU temperature and VRAM?")
    assert correct_transcript(
        'Remember that Tony Sark prefers British Undercover.') == (
            'Remember that Tony Stark prefers British understatement.')
    assert correct_transcript('Tell me a joke.') == 'Tell me a joke.'


def test_time_question_precedes_other_keywords():
    tools = make_tools()
    name, _ = tools.dispatch('What time is it?')
    assert name == 'get_time'
    assert tools.toolbox.calls == [('get_time',)]


def test_broader_date_and_time_phrases_are_routed():
    tools = make_tools()
    for text in ('What is the time?', 'Tell me the date.', 'What day is it today?',
                 "What's today's date?", 'What is the current time?',
                 'What day of the week is it?'):
        assert tools.dispatch(text)[0] == 'get_time', text
    assert len(tools.toolbox.calls) == 6


def test_place_qualified_time_uses_an_iana_timezone():
    tools = make_tools()
    name, result = tools.dispatch('What time is it in Tokyo right now?')
    assert name == 'get_time'
    assert tools.toolbox.calls == [('get_time', 'Asia/Tokyo')]
    assert result['location'] == 'Tokyo'
    assert result['requested_timezone'] == 'Asia/Tokyo'
    assert tools.dispatch('What is the date in New York?')[0] == 'get_time'
    assert tools.toolbox.calls[-1] == ('get_time', 'America/New_York')


def test_perth_qualifiers_do_not_get_the_wrong_country():
    tools = make_tools()
    for text, key in (
            ('What time is it in Perth, Scotland?', 'Europe/London'),
            ('What time is it in Perth, Canada?', 'America/Toronto'),
            ('What time is it in Perth, Australia?', 'Australia/Perth')):
        name, _ = tools.dispatch(text)
        assert name == 'get_time', text
        assert tools.toolbox.calls[-1] == ('get_time', key), text
    name, result = tools.dispatch('What time is it in Perth, USA?')
    assert name == 'tool_error', result
    assert result['error'] == 'unknown_timezone'


def test_event_before_time_calendar_forms_are_refused():
    tools = make_tools()
    for text in ('What is the meeting time?', "What's the meeting time?",
                 'What is the train time?', 'What is the meeting day?'):
        name, result = tools.dispatch(text)
        assert name == 'calendar_unavailable', text
        assert 'calendar' in result['message'].lower(), text


def test_favorite_and_possessive_memory_questions_route_to_recall():
    tools = make_tools()
    assert tools.dispatch(
        'Remember that my favorite tea is Earl Grey.')[0] == 'remember'
    assert tools.dispatch('Remember that my dog is named Rex.')[0] == 'remember'
    for text in ('What is my favorite tea?', "What's my favourite tea?",
                 "What is my dog's name?"):
        name, _ = tools.dispatch(text)
        assert name == 'recall', text


def test_country_and_state_qualified_cities_use_the_right_timezone():
    tools = make_tools()
    for text, key in (
            ('What time is it in London, Canada?', 'America/Toronto'),
            ('What time is it in Paris, Canada?', 'America/Toronto'),
            ('What time is it in New York, USA?', 'America/New_York'),
            ('What time is it in Toronto, Canada?', 'America/Toronto'),
            ('What time is it in New York, NY?', 'America/New_York'),
            ('What time is it in Paris, TX?', 'America/Chicago'),
            ('What time is it in Toronto, ON?', 'America/Toronto')):
        name, _ = tools.dispatch(text)
        assert name == 'get_time', text
        assert tools.toolbox.calls[-1] == ('get_time', key), text
    for text in ('What time is it in London, USA?',
                 'What time is it in Paris, USA?',
                 'What time is it in Melbourne, USA?',
                 'What time is it in Toronto, USA?'):
        name, result = tools.dispatch(text)
        assert name == 'tool_error', text
        assert result['error'] == 'unknown_timezone', text


def test_ambient_temperature_is_not_weather_or_hardware_status():
    tools = make_tools()
    for text in ("What's the temperature in the server room?",
                 "What's the temperature in the room?",
                 "What's the temperature in the hotel?",
                 "What's the temperature in the car?"):
        name, _ = tools.dispatch(text)
        assert name not in ('get_weather', 'system_status'), text
    assert all(call[0] not in ('get_weather', 'system_status')
               for call in tools.toolbox.calls)


def test_umbrella_destination_routes_to_weather():
    tools = make_tools()
    name, _ = tools.dispatch('Should I bring an umbrella to London?')
    assert name == 'get_weather'
    assert tools.toolbox.calls[-1][0] == 'get_weather'


def test_direct_memory_extras_route_to_recall():
    tools = make_tools()
    for text in ('Who am I?', 'What do I remember?',
                 'What are my preferences?', 'What did we discuss?'):
        name, _ = tools.dispatch(text)
        assert name == 'recall', text


def test_time_at_the_moment_in_tokyo_keeps_the_place():
    tools = make_tools()
    name, _ = tools.dispatch('What time is it at the moment in Tokyo?')
    assert name == 'get_time'
    assert tools.toolbox.calls[-1] == ('get_time', 'Asia/Tokyo')


def test_qualified_cities_and_ambiguous_countries_do_not_get_the_wrong_time():
    tools = make_tools()
    for text, key in (
            ('What time is it in London, Ontario?', 'America/Toronto'),
            ('What time is it in Paris, Texas?', 'America/Chicago'),
            ('What time is it in Portland, Maine?', 'America/New_York'),
            ('What time is it in Melbourne, Florida?', 'America/New_York'),
            ('What time is it in Washington, D.C.?', 'America/New_York')):
        name, result = tools.dispatch(text)
        assert name == 'get_time', text
        assert tools.toolbox.calls[-1] == ('get_time', key), text
    for text in ('What time is it in Australia?',
                 'What time is it in Russia?',
                 'What time is it in Washington?'):
        name, result = tools.dispatch(text)
        assert name == 'tool_error', text
        assert result['error'] == 'multiple_timezones', text


def test_local_temporal_phrases_are_not_places():
    tools = make_tools()
    for text in ('What time is it at the moment?',
                 'What time is it in the morning?',
                 "What's the date at the moment?"):
        assert tools.dispatch(text)[0] == 'get_time', text


def test_ambient_temperature_and_umbrella_are_not_weather_lookups():
    tools = make_tools()
    for text in ("What's the temperature in the room?",
                 "What's the temperature in the server room?",
                 "What's the temperature at home?",
                 'I left my umbrella at home.'):
        name, _ = tools.dispatch(text)
        assert name != 'get_weather', text
    assert all(call[0] != 'get_weather' for call in tools.toolbox.calls)


def test_direct_memory_questions_route_to_recall():
    tools = make_tools()
    assert tools.dispatch('Remember that my name is Tony Stark.')[0] == 'remember'
    for text in ('What is my name?', 'What do I like?',
                 'What did I tell you?', 'What do you know about me?',
                 'What have you remembered?', 'What are my memories?'):
        name, _ = tools.dispatch(text)
        assert name == 'recall', text


def test_weather_lookup_receives_the_active_turn():
    tools = make_tools()
    seen = {}

    def fake_weather(location, turn):
        seen['location'] = location
        seen['turn'] = turn
        return {'location': location, 'temperature_c': 10,
                'condition': 'clear'}, []

    tools.toolbox.get_weather = fake_weather
    marker = object()
    name, _ = tools.dispatch('What is the weather in London?', turn=marker)
    assert name == 'get_weather'
    assert seen['location'].lower() == 'london'
    assert seen['turn'] is marker


def test_unknown_place_for_time_is_refused_instead_of_using_local_time():
    tools = make_tools()
    name, result = tools.dispatch('What time is it in Atlantis?')
    assert name == 'tool_error'
    assert result['error'] == 'unknown_timezone'
    assert 'Atlantis' in result['message']
    assert tools.toolbox.calls == []


def test_calendar_and_schedule_questions_are_refused_not_read_as_clock_queries():
    tools = make_tools()
    for text in ('What day is the meeting?',
                 'What date is the meeting?',
                 'What time is the meeting?',
                 'What time is the meeting in London?',
                 'What time does the meeting start?',
                 'What time is the next train?',
                 'When is my flight?'):
        name, result = tools.dispatch(text)
        assert name == 'calendar_unavailable', text
        assert 'calendar' in result['message'].lower(), text
    assert tools.toolbox.calls == []


def test_clear_forget_erase_and_wipe_memory_intents_require_confirmation():
    tools = make_tools()
    for text in ('Clear your memory.', 'Forget everything you know about me.',
                 'Erase all memories.', 'Wipe my memory.', 'Delete saved facts.',
                 'Erase what you remember about me.'):
        before = len(tools.toolbox.calls)
        name, result = tools.dispatch(text)
        assert name == 'clear_memory', text
        assert result['confirmation_required'] is True
        assert len(tools.toolbox.calls) == before  # nothing erased yet
        assert tools.dispatch('yes, please do it.')[0] == 'clear_memory'
        assert tools.toolbox.calls[-1] == ('clear_memory',)
    assert tools.toolbox.calls == [('clear_memory',)] * 6


def test_clear_confirm_can_be_cancelled():
    tools = make_tools()
    assert tools.dispatch('Clear your memory.')[1]['confirmation_required'] is True
    name, result = tools.dispatch('No, leave it.')
    assert name == 'clear_memory' and result.get('cancelled') is True
    assert tools.toolbox.calls == []


def test_clear_intent_cancels_negations_and_questions_without_erasing():
    tools = make_tools()
    for text in ('Do not clear your memory.',
                 'Never forget everything you know about me.',
                 'Should I clear your memory?',
                 'What happens if I clear memory?'):
        name, result = tools.dispatch(text)
        assert name == 'clear_memory', text
        assert result.get('cancelled') is True, text


def test_clear_intent_rejects_gpu_cache_and_specific_removal():
    tools = make_tools()
    for text in ('Clear GPU memory.',
                 'Free the VRAM memory.',
                 'Clear the memory cache.',
                 'Clear the cache.',
                 'Delete the cache.',
                 'Forget when we met.'):
        assert tools.dispatch(text) == (None, None), text
    assert tools.toolbox.calls == []


def test_specific_forget_is_scoped_instead_of_clearing_everything():
    tools = make_tools()
    for text, query in (
            ('Forget my name.', 'my name'),
            ('Delete the fact that I like tea.', 'I like tea'),
            ('Can you forget about the workshop?', 'the workshop'),
            ('Remove my birthday from memory.', 'my birthday from memory')):
        name, result = tools.dispatch(text)
        assert name == 'forget_memory', text
        assert result['removed'] == 1
    assert [call for call in tools.toolbox.calls if call[0] == 'clear_memory'] == []
    assert [call[0] for call in tools.toolbox.calls] == ['forget'] * 4


def test_polite_and_punctuated_remember_commands_are_saved():
    tools = make_tools()
    for text in ('Please remember that I like tea.',
                 'Could you please remember my birthday is May 4.',
                 'Remember: the reactor is stable.',
                 'Remember, the workshop is quiet.'):
        assert tools.dispatch(text)[0] == 'remember', text
    assert [call[1] for call in tools.toolbox.calls] == [
        'I like tea.', 'my birthday is May 4.',
        'the reactor is stable.', 'the workshop is quiet.']


def test_remember_when_and_junk_commands_are_rejected():
    tools = make_tools()
    for text in ('Remember when we met.', 'Remember to call the workshop.',
                 'Remember this.', 'Remember that.', 'Remember ???',
                 'Remember something.'):
        assert tools.dispatch(text) == (None, None), text
    assert tools.toolbox.calls == []


def test_status_questions_request_the_named_metric():
    tools = make_tools()
    for text, metric in (
            ('How much RAM do I have?', 'ram'),
            ('What is the CPU usage?', 'cpu'),
            ('How much disk space is free?', 'disk'),
            ('What is the GPU temperature?', 'gpu'),
            ('Ram and disk usage?', 'all'),
    ):
        name, result = tools.dispatch(text)
        assert name == 'system_status', text
        assert result['requested_metric'] == metric
    assert len(tools.toolbox.calls) == 5


def test_weather_parser_strips_temporal_filler_and_conjunctions():
    tools = make_tools()
    for text in ('What is the weather in London tomorrow morning?',
                 'Will it rain in London this weekend?',
                 'Do I need an umbrella in London right now?',
                 'Weather in London and Paris?',
                 'What is the forecast for London on Monday?'):
        name, _ = tools.dispatch(text)
        assert name == 'get_weather', text
    assert tools.toolbox.calls == [('get_weather', 'london')] * 5


def test_weather_parser_handles_unicode_places():
    tools = make_tools()
    for text in ('What is the weather in Zürich?',
                 'weather in São Paulo',
                 'Weather in St. Petersburg?'):
        assert tools.dispatch(text)[0] == 'get_weather', text
    assert [call[1] for call in tools.toolbox.calls] == [
        'zürich', 'são paulo', 'st. petersburg']


def test_weather_statements_are_not_lookups_but_nice_city_is():
    tools = make_tools()
    for text in ('The weather is nice today.',
                 'The forecast for London is sunny.',
                 'It is beautiful weather outside.'):
        assert tools.dispatch(text) == (None, None), text
    assert tools.dispatch('What is the weather in Nice?')[0] == 'get_weather'
    assert tools.toolbox.calls == [('get_weather', 'nice')]

# --- Loop 3: facets, time places, weather, recall ---

def test_status_facets_are_parsed_individually():
    tools = make_tools()
    cases = (
        ('What is the GPU temperature?', 'gpu', ['gpu_temp']),
        ('GPU utilization?', 'gpu', ['gpu_util']),
        ('How much VRAM is used?', 'gpu', ['vram']),
        ('How much VRAM is free?', 'gpu', ['vram_free']),
        ('How much RAM is used?', 'ram', ['ram_used']),
        ('How much RAM is free?', 'ram', ['ram_free']),
        ('What is the RAM usage?', 'ram', ['ram_percent']),
        ('CPU temperature?', 'cpu', ['cpu_temp']),
        ('What is the CPU usage?', 'cpu', ['cpu_usage']),
        ('How much disk is used?', 'disk', ['disk_used']),
        ('How much disk space is free?', 'disk', ['disk_free']),
        ('What percentage of disk is used?', 'disk', ['disk_used']),
        ('GPU temperature and RAM free?', 'all', ['gpu_temp', 'ram_free']),
    )
    for text, metric, facets in cases:
        name, result = tools.dispatch(text)
        assert name == 'system_status', text
        assert result['requested_metric'] == metric, text
        assert result['requested_facets'] == facets, text


def test_gpu_memory_is_not_reported_as_system_ram():
    tools = make_tools()
    name, result = tools.dispatch('GPU memory usage?')
    assert name == 'system_status'
    assert result['requested_metric'] == 'gpu'
    assert result['requested_facets'] == ['vram']


def test_time_places_work_without_prepositions_and_with_qualifiers():
    tools = make_tools()
    for text, key in (
            ('What time is it Tokyo?', 'Asia/Tokyo'),
            ('What time is Tokyo?', 'Asia/Tokyo'),
            ('Tokyo time?', 'Asia/Tokyo'),
            ('What is the time in Tokyo Japan?', 'Asia/Tokyo'),
            ('What time is it in Paris, France?', 'Europe/Paris'),
            ('What time is it in New York City?', 'America/New_York')):
        name, result = tools.dispatch(text)
        assert name == 'get_time', text
        assert result['requested_timezone'] == key, text


def test_multiple_distinct_timezones_are_refused():
    tools = make_tools()
    name, result = tools.dispatch('What time is it in Tokyo and London?')
    assert name == 'tool_error'
    assert result['error'] == 'multiple_timezones'
    assert tools.toolbox.calls == []


def test_weather_handles_contractions_tags_adjectives_and_possessives():
    tools = make_tools()
    for text, place in (
            ("How's the weather in London?", 'london'),
            ("It's raining in London, isn't it?", 'london'),
            ("What's the weather in London like, nice?", 'london'),
            ("London's weather?", 'london'),
            ("What's the weather like in London today?", 'london')):
        name, _ = tools.dispatch(text)
        assert name == 'get_weather', text
    assert [call[1] for call in tools.toolbox.calls] == ['london'] * 5


def test_weather_keeps_country_qualifiers_for_geocoding():
    tools = make_tools()
    name, _ = tools.dispatch("What's the weather in London, England?")
    assert name == 'get_weather'
    assert tools.toolbox.calls == [('get_weather', 'london, england')]


def test_recall_query_handles_punctuation_unicode_morphology_and_generic_words():
    tools = make_tools()
    name, _ = tools.dispatch('Do you remember the café meetings?')
    assert name == 'recall'
    assert tools.toolbox.calls[-1] == ('recall', 'café meetings')
    tools.dispatch('What do you remember about the Zürich workshop?')
    assert tools.toolbox.calls[-1] == ('recall', 'zürich workshop')
    tools.dispatch('Could you remind me where I parked the car?')
    assert tools.toolbox.calls[-1] == ('recall', 'parked car')


def test_polite_remember_with_a_question_mark_is_saved():
    tools = make_tools()
    name, result = tools.dispatch(
        'Can you remember that I parked in bay 12?')
    assert name == 'remember'
    assert tools.toolbox.calls == [('remember', 'I parked in bay 12.')]
    assert result['saved'] is True


def test_wh_questions_about_memory_are_recall_not_save():
    tools = make_tools()
    for text, query in (
            ('Do you remember where I parked?', 'parked'),
            ('Can you recall what I said about the reactor?', 'reactor'),
            ('What do you remember about my birthday?', 'birthday')):
        assert tools.dispatch(text)[0] == 'recall', text
        assert tools.toolbox.calls[-1] == ('recall', query)
    assert not any(call[0] == 'remember' for call in tools.toolbox.calls)
