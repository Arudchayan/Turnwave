"""Factory functions for creating voice clients and resolving voice endpoints."""
import inspect
import os
from urllib.parse import urlsplit

from client import ServerClient
from session_archive import sanitize_url


def create_voice_clients(backend, transport, asr_url=None, agent_enabled=False, variant_config=None):
    """Select the explicitly requested voice transport without opening devices."""
    if backend not in ('lfm2', 'lfm3'):
        raise ValueError('LOCALVOICE_BACKEND must be lfm2 or lfm3')
    extra_kwargs = {}
    if 'LOCALVOICE_ROLLING_CONTEXT' not in os.environ and 'LOCALVOICE_PROFILE' in os.environ:
        from config import TurnwaveConfig
        extra_kwargs['rolling_context'] = TurnwaveConfig.from_env().server.rolling_context
    if transport == 'realtime':
        if agent_enabled or asr_url:
            raise ValueError('The experimental realtime transport supports local conversation only; '
                             'use LOCALVOICE_BACKEND=lfm3 for agent or separate ASR mode')
        from realtime_client import RealtimeClient
        rt_kwargs = {}
        if 'rolling_context' in extra_kwargs and 'rolling_context' in inspect.signature(RealtimeClient.__init__).parameters:
            rt_kwargs['rolling_context'] = extra_kwargs['rolling_context']
        return RealtimeClient(**rt_kwargs), None
    if transport != 'http':
        raise ValueError('LOCALVOICE_TRANSPORT must be http or realtime')
    if backend == 'lfm3':
        from lfm3_client import LFM3Client
        client_type = LFM3Client
    else:
        client_type = ServerClient
    base = variant_config.endpoints['standard'] if variant_config else os.getenv('LOCALVOICE_SERVER', 'http://localhost:8080')
    c_kwargs = {}
    if 'rolling_context' in extra_kwargs and 'rolling_context' in inspect.signature(client_type.__init__).parameters:
        c_kwargs['rolling_context'] = extra_kwargs['rolling_context']
    return client_type(base, **c_kwargs), client_type(asr_url, **c_kwargs) if asr_url else None


def provenance_backend_url():
    """Backend URL for provenance, without credentials or secret query."""
    return sanitize_url(os.getenv('LOCALVOICE_SERVER', 'http://127.0.0.1:8080'))


def voice_context_endpoint():
    """Identify the HTTP server whose context the chosen transport owns."""
    if os.getenv('LOCALVOICE_TRANSPORT', 'http').strip().lower() != 'realtime':
        return os.getenv('LOCALVOICE_SERVER', 'http://127.0.0.1:8080')
    parsed = urlsplit(os.getenv('LOCALVOICE_REALTIME', 'ws://127.0.0.1:8080/v1/realtime'))
    if parsed.scheme not in ('ws', 'wss') or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError('LOCALVOICE_REALTIME must be a WebSocket URL without credentials')
    return ('https://' if parsed.scheme == 'wss' else 'http://') + parsed.netloc


def configured_voice_variants():
    research_url = os.getenv('LOCALVOICE_LFM3_RESEARCH_SERVER', '').strip()
    if not research_url:
        return None
    if (os.getenv('LOCALVOICE_BACKEND', 'lfm3').strip().lower() != 'lfm3'
            or os.getenv('LOCALVOICE_TRANSPORT', 'http').strip().lower() != 'http'
            or os.getenv('LOCALVOICE_ASR_SERVER')):
        raise ValueError('Voice variant switching requires LFM3 HTTP mode without a separate ASR server')
    from lfm3_variants import VoiceVariants
    return VoiceVariants(
        voice_context_endpoint(), research_url,
        os.getenv('LOCALVOICE_LFM3_STANDARD_MODEL_ID', 'LFM3-Omni-2B-Q4_K_M.gguf'),
        os.getenv('LOCALVOICE_LFM3_RESEARCH_MODEL_ID', 'research-q4.gguf'))


def voice_context_endpoints(variant_config=None):
    from backend_session import canonical_base
    endpoints = {canonical_base(voice_context_endpoint())}
    if variant_config is not None:
        endpoints = set(variant_config.endpoints.values())
    if os.getenv('LOCALVOICE_ASR_SERVER'):
        endpoints.add(canonical_base(os.environ['LOCALVOICE_ASR_SERVER']))
    return endpoints
