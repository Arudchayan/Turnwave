"""Test modular boundaries and re-export compatibility for app decomposition."""
import inspect
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import app
import http_handler
import turn_job
import voice_factory
from assistant_archive import AssistantArchiveMixin
from assistant_devices import AssistantDeviceMixin
from assistant_jarvis import AssistantJarvisMixin
from assistant_duplex import AssistantDuplexMixin
from assistant_turn import AssistantTurnMixin
from assistant_settings import AssistantSettingsMixin
from assistant_execution import AssistantExecutionMixin
from client import Turn


def test_turn_job_direct_import_and_reexport():
    from turn_job import Job, _JarvisUnavailable
    from app import Job as AppJob, _JarvisUnavailable as AppJarvisUnavailable

    assert Job is turn_job.Job
    assert _JarvisUnavailable is turn_job._JarvisUnavailable
    assert AppJob is turn_job.Job
    assert AppJarvisUnavailable is turn_job._JarvisUnavailable
    assert app.Job is turn_job.Job
    assert app._JarvisUnavailable is turn_job._JarvisUnavailable

    assert issubclass(_JarvisUnavailable, RuntimeError)

    job = Job()
    assert isinstance(job.turn, Turn)
    assert job.first is True
    assert job.wav == b''
    assert job.chunks.maxsize == 128


def test_http_handler_direct_import_and_reexport():
    from http_handler import Handler, UI_PORT
    from app import Handler as AppHandler, UI_PORT as AppUIPort

    assert Handler is http_handler.Handler
    assert UI_PORT == http_handler.UI_PORT
    assert AppHandler is http_handler.Handler
    assert AppUIPort == http_handler.UI_PORT
    assert app.Handler is http_handler.Handler
    assert app.UI_PORT == http_handler.UI_PORT

    assert issubclass(Handler, BaseHTTPRequestHandler)
    assert UI_PORT == 8100


def test_voice_factory_direct_import_and_reexport():
    from voice_factory import (
        create_voice_clients,
        provenance_backend_url,
        voice_context_endpoint,
        configured_voice_variants,
        voice_context_endpoints,
    )
    from app import (
        create_voice_clients as app_create_voice_clients,
        provenance_backend_url as app_provenance_backend_url,
        voice_context_endpoint as app_voice_context_endpoint,
        configured_voice_variants as app_configured_voice_variants,
        voice_context_endpoints as app_voice_context_endpoints,
    )

    assert create_voice_clients is voice_factory.create_voice_clients
    assert provenance_backend_url is voice_factory.provenance_backend_url
    assert voice_context_endpoint is voice_factory.voice_context_endpoint
    assert configured_voice_variants is voice_factory.configured_voice_variants
    assert voice_context_endpoints is voice_factory.voice_context_endpoints

    assert app_create_voice_clients is voice_factory.create_voice_clients
    assert app_provenance_backend_url is voice_factory.provenance_backend_url
    assert app_voice_context_endpoint is voice_factory.voice_context_endpoint
    assert app_configured_voice_variants is voice_factory.configured_voice_variants
    assert app_voice_context_endpoints is voice_factory.voice_context_endpoints

    assert app.create_voice_clients is voice_factory.create_voice_clients
    assert app.provenance_backend_url is voice_factory.provenance_backend_url
    assert app.voice_context_endpoint is voice_factory.voice_context_endpoint
    assert app.configured_voice_variants is voice_factory.configured_voice_variants
    assert app.voice_context_endpoints is voice_factory.voice_context_endpoints

    assert callable(create_voice_clients)
    assert callable(provenance_backend_url)
    assert callable(voice_context_endpoint)
    assert callable(configured_voice_variants)
    assert callable(voice_context_endpoints)


def test_assistant_mixins_direct_import_and_reexport():
    from assistant_archive import AssistantArchiveMixin as DirectArchiveMixin
    from assistant_devices import AssistantDeviceMixin as DirectDeviceMixin
    from assistant_jarvis import AssistantJarvisMixin as DirectJarvisMixin
    from assistant_duplex import AssistantDuplexMixin as DirectDuplexMixin
    from assistant_turn import AssistantTurnMixin as DirectTurnMixin
    from assistant_settings import AssistantSettingsMixin as DirectSettingsMixin
    from assistant_execution import AssistantExecutionMixin as DirectExecutionMixin
    from app import (
        AssistantArchiveMixin as AppArchiveMixin,
        AssistantDeviceMixin as AppDeviceMixin,
        AssistantJarvisMixin as AppJarvisMixin,
        AssistantDuplexMixin as AppDuplexMixin,
        AssistantTurnMixin as AppTurnMixin,
        AssistantSettingsMixin as AppSettingsMixin,
        AssistantExecutionMixin as AppExecutionMixin,
    )

    assert DirectArchiveMixin is AssistantArchiveMixin
    assert DirectDeviceMixin is AssistantDeviceMixin
    assert DirectJarvisMixin is AssistantJarvisMixin
    assert DirectDuplexMixin is AssistantDuplexMixin
    assert DirectTurnMixin is AssistantTurnMixin
    assert DirectSettingsMixin is AssistantSettingsMixin
    assert DirectExecutionMixin is AssistantExecutionMixin

    assert AppArchiveMixin is AssistantArchiveMixin
    assert AppDeviceMixin is AssistantDeviceMixin
    assert AppJarvisMixin is AssistantJarvisMixin
    assert AppDuplexMixin is AssistantDuplexMixin
    assert AppTurnMixin is AssistantTurnMixin
    assert AppSettingsMixin is AssistantSettingsMixin
    assert AppExecutionMixin is AssistantExecutionMixin

    assert app.AssistantArchiveMixin is AssistantArchiveMixin
    assert app.AssistantDeviceMixin is AssistantDeviceMixin
    assert app.AssistantJarvisMixin is AssistantJarvisMixin
    assert app.AssistantDuplexMixin is AssistantDuplexMixin
    assert app.AssistantTurnMixin is AssistantTurnMixin
    assert app.AssistantSettingsMixin is AssistantSettingsMixin
    assert app.AssistantExecutionMixin is AssistantExecutionMixin

    assert inspect.isclass(AssistantArchiveMixin)
    assert inspect.isclass(AssistantDeviceMixin)
    assert inspect.isclass(AssistantJarvisMixin)
    assert inspect.isclass(AssistantDuplexMixin)
    assert inspect.isclass(AssistantTurnMixin)
    assert inspect.isclass(AssistantSettingsMixin)
    assert inspect.isclass(AssistantExecutionMixin)

    assert issubclass(app.Assistant, AssistantArchiveMixin)
    assert issubclass(app.Assistant, AssistantDeviceMixin)
    assert issubclass(app.Assistant, AssistantJarvisMixin)
    assert issubclass(app.Assistant, AssistantDuplexMixin)
    assert issubclass(app.Assistant, AssistantTurnMixin)
    assert issubclass(app.Assistant, AssistantSettingsMixin)
    assert issubclass(app.Assistant, AssistantExecutionMixin)
    assert issubclass(app.Assistant, (AssistantDuplexMixin, AssistantTurnMixin))
    assert issubclass(
        app.Assistant,
        (
            AssistantArchiveMixin,
            AssistantDeviceMixin,
            AssistantJarvisMixin,
            AssistantDuplexMixin,
            AssistantTurnMixin,
            AssistantSettingsMixin,
            AssistantExecutionMixin,
        ),
    )


def test_app_source_line_count_below_1050():
    app_file = Path(app.__file__).resolve()
    lines = app_file.read_text(encoding='utf-8').splitlines()
    assert len(lines) < 1050, f"src/app.py has {len(lines)} lines, which exceeds the 1,050 line limit"


def test_all_expected_app_exports_present():
    from app import (
        Assistant,
        AssistantArchiveMixin,
        AssistantDeviceMixin,
        AssistantJarvisMixin,
        AssistantDuplexMixin,
        AssistantTurnMixin,
        AssistantSettingsMixin,
        AssistantExecutionMixin,
        Job,
        Handler,
        UI_PORT,
        _JarvisUnavailable,
        create_voice_clients,
        provenance_backend_url,
        voice_context_endpoint,
        configured_voice_variants,
        voice_context_endpoints,
        main,
    )

    assert inspect.isclass(Assistant)
    assert inspect.isclass(AssistantArchiveMixin)
    assert inspect.isclass(AssistantDeviceMixin)
    assert inspect.isclass(AssistantJarvisMixin)
    assert inspect.isclass(AssistantDuplexMixin)
    assert inspect.isclass(AssistantTurnMixin)
    assert inspect.isclass(AssistantSettingsMixin)
    assert inspect.isclass(AssistantExecutionMixin)
    assert inspect.isclass(Job)
    assert inspect.isclass(Handler)
    assert isinstance(UI_PORT, int)
    assert inspect.isclass(_JarvisUnavailable)
    assert callable(create_voice_clients)
    assert callable(provenance_backend_url)
    assert callable(voice_context_endpoint)
    assert callable(configured_voice_variants)
    assert callable(voice_context_endpoints)
    assert callable(main)


def test_assistant_state_contains_thermal_governor_and_profile():
    from app import Assistant
    from test_realtime import FakeMic, FakePlayer, FakeClient

    assistant = Assistant(mic=FakeMic(), player=FakePlayer(), client=FakeClient())
    try:
        st = assistant.state()
        assert "thermal_governor" in st
        assert isinstance(st["thermal_governor"], dict)
        assert "profile" in st
        assert st["profile"] == "bare"
    finally:
        assistant.close()


def test_run_local_turn_thermal_token_scaling():
    from app import Assistant, Job
    from test_realtime import FakeMic, FakePlayer, FakeClient
    from client import Turn

    assistant = Assistant(mic=FakeMic(), player=FakePlayer(), client=FakeClient())
    try:
        # Hot zone snapshot: 88.0°C >= 85.0°C (backoff_c)
        assistant._last_health_snapshot = {"gpu_temp_c": 88.0}
        job = Job(wav=b"\x00" * 3200)
        turn = Turn()
        assert getattr(turn, "max_tokens", None) is None

        received = []
        assistant._run_local_turn(job, turn, lambda audio: received.append(audio))

        # Hot zone scales the fake client's chat_turn default of 512 (no max_output_tokens
        # or max_new_tokens attributes) by 0.5 -> 256
        assert turn.max_tokens == 256

        # Nominal snapshot: max_tokens should remain untouched if unset
        assistant._last_health_snapshot = {"temp_c": 65.0}
        turn_nominal = Turn()
        assistant._run_local_turn(job, turn_nominal, lambda audio: received.append(audio))
        assert getattr(turn_nominal, "max_tokens", None) is None

        # None snapshot: max_tokens remains untouched if unset
        assistant._last_health_snapshot = None
        turn_none = Turn()
        assistant._run_local_turn(job, turn_none, lambda audio: received.append(audio))
        assert getattr(turn_none, "max_tokens", None) is None

        # Explicit initial max_tokens: scaled under thermal pressure
        assistant._last_health_snapshot = {"gpu_temp_c": 88.0}
        turn_explicit = Turn()
        turn_explicit.max_tokens = 200
        assistant._run_local_turn(job, turn_explicit, lambda audio: received.append(audio))
        assert turn_explicit.max_tokens == 100
    finally:
        assistant.close()
