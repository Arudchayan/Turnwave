"""Keyword routing and underneath-client construction. No network."""

import pytest

from agent import AgentError
from turn_router import (
    UNDERNEATH_FAILURE_NOTICE,
    UNDERNEATH_NOTICE,
    build_underneath_client,
    failure_notice,
    needs_underneath,
    underneath_notice,
)


@pytest.mark.parametrize('text', [
    'How are you, sir?',
    'Give me a status report.',
    'What time is it?',
    'Remember that the workshop is quiet.',
    '',
])
def test_ordinary_turns_stay_on_the_voice(text):
    assert needs_underneath(text) is False


@pytest.mark.parametrize('text', [
    'Search the web for the reactor status.',
    'Look this up for me.',
    'Who won the match last night?',
    'Write a function that adds two numbers.',
    'Please debug this crash.',
    'I need a harder answer.',
])
def test_search_and_harder_turns_leave_the_voice(text):
    assert needs_underneath(text) is True


def test_research_is_not_a_web_search():
    assert needs_underneath('I need to research the workshop notes.') is False


def test_missing_underneath_notice_is_plain():
    assert UNDERNEATH_NOTICE == 'No underneath model is configured.'
    assert underneath_notice(None) == UNDERNEATH_NOTICE
    client = type('Unconfigured', (), {
        'respond': lambda self, *args, **kwargs: None,
        'configuration_error': 'Set OPENCODE_ZEN_API_KEY to use cloud conversation.',
    })()
    notice = underneath_notice(client)
    assert notice == UNDERNEATH_NOTICE
    assert 'OPENCODE' not in notice
    assert 'myself' not in notice.lower()
    assert 'myself' not in UNDERNEATH_NOTICE.lower()


def test_failure_notice_names_the_miss_without_a_secret():
    notice = failure_notice(AgentError('Custom Endpoint returned HTTP 500.'))
    assert notice.startswith('The underneath model did not answer')
    assert 'HTTP 500' in notice
    assert 'will not invent' in notice
    assert 'myself' not in notice.lower()
    assert failure_notice(RuntimeError('x' * 400)) == UNDERNEATH_FAILURE_NOTICE
    assert 'will not invent' in UNDERNEATH_FAILURE_NOTICE
    assert 'myself' not in UNDERNEATH_FAILURE_NOTICE.lower()


def test_build_underneath_client_is_absent_until_named():
    assert build_underneath_client({}) is None
    assert build_underneath_client({'LOCALVOICE_UNDERNEATH': 'none'}) is None


def test_custom_underneath_is_local_and_does_not_require_a_key():
    client = build_underneath_client({
        'LOCALVOICE_UNDERNEATH': 'custom',
        'LOCALVOICE_CUSTOM_ENDPOINT': 'http://127.0.0.1:8081/v1/chat/completions',
        'LOCALVOICE_SEARCH': 'none',
    })
    assert client.provider == 'custom'
    assert client.model == 'local-model'
    assert client.configuration_error is None
    assert client.custom_endpoint == 'http://127.0.0.1:8081/v1/chat/completions'


def test_named_provider_without_a_key_stays_unconfigured():
    client = build_underneath_client({
        'LOCALVOICE_UNDERNEATH': 'opencode-zen',
        'LOCALVOICE_SEARCH': 'none',
    })
    assert client.provider == 'zen'
    assert client.configuration_error
    assert 'OPENCODE_ZEN_API_KEY' in client.configuration_error


def test_unknown_underneath_is_rejected():
    with pytest.raises(ValueError, match='LOCALVOICE_UNDERNEATH'):
        build_underneath_client({'LOCALVOICE_UNDERNEATH': 'remote-gpu'})
