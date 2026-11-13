"""Runtime settings and persona mutation mixin for Assistant."""
import math
import os
import sys
import time


def _app():
    return sys.modules.get('app')


def _normalize_voice_variant(variant):
    mod = _app()
    fn = getattr(mod, '_normalize_voice_variant', None)
    if callable(fn):
        return fn(variant)
    if variant not in ('standard', 'research'):
        raise ValueError('Choose standard or research')
    return variant


def _normalize_agent_mode(mode):
    mod = _app()
    fn = getattr(mod, '_normalize_agent_mode', None)
    if callable(fn):
        return fn(mode)
    if not isinstance(mode, str):
        raise ValueError('Invalid agent mode')
    mode = mode.strip().lower()
    if mode not in ('local', 'opencode-go', 'opencode-zen', 'go', 'zen', 'custom'):
        raise ValueError('Unsupported agent mode')
    return mode


def _normalize_search_provider(provider):
    mod = _app()
    fn = getattr(mod, '_normalize_search_provider', None)
    if callable(fn):
        return fn(provider)
    if provider not in ('none', 'ddg', 'bing', 'brave'):
        raise ValueError('Unsupported search provider')
    return provider


def _normalize_persona(persona):
    mod = _app()
    fn = getattr(mod, '_normalize_persona', None)
    if callable(fn):
        return fn(persona)
    if not isinstance(persona, str) or not persona.strip():
        raise ValueError('Invalid persona')
    return persona


class AssistantSettingsMixin:
    """Runtime settings, pause timing, cloud agents, and persona mutation methods."""

    def clear_memory(self):
        """Erase explicitly saved memories without resetting the conversation.

        ``/api/reset`` deliberately keeps memory; this is the separate,
        user-requested erase action for cloud and local JARVIS stores.
        """
        with self._lock:
            self._require_idle_settings()
            clear_fn = getattr(self.client, "clear_rolling_context", None)
            if callable(clear_fn):
                clear_fn()
            results = []
            targets = []
            if self.agent is not None:
                targets.append(self.agent)
            if (self._saved_agent is not None
                    and self._saved_agent is not self.agent):
                targets.append(self._saved_agent)
            for target in targets:
                clear = getattr(target, 'clear_memory', None)
                if callable(clear):
                    try:
                        results.append(clear())
                    except Exception as exc:
                        results.append({'saved': False, 'error': str(exc)})
            tools = getattr(self.jarvis, 'tools', None) if self.jarvis is not None else None
            toolbox = getattr(tools, 'toolbox', None)
            clear = getattr(toolbox, 'clear_memory', None)
            if callable(clear):
                try:
                    results.append(clear())
                except Exception as exc:
                    results.append({'saved': False, 'error': str(exc)})
            ok = bool(all((not isinstance(result, dict)) or result.get('saved', True)
                          for result in results))
            self.diagnostics.event('memory_cleared', ok=ok,
                                   targets=len(results))
            return {'ok': ok, 'results': results}

    def toggle_mic(self):
        with self._lock:
            self.set_mic_enabled(not self.mic_on)

    def set_end_silence(self, milliseconds):
        with self._lock:
            if self.status == 'recording':
                raise RuntimeError('Finish speaking before changing the pause')
            if (isinstance(milliseconds, bool) or not isinstance(milliseconds, int)
                    or not 320 <= milliseconds <= 2200):
                raise ValueError('Pause must be between 320 and 2200 milliseconds')
            floor = 0
            if self.eot is not None:
                floor = max(int(getattr(self.eot, 'first_query_ms', 0) or 0),
                            int(getattr(self.eot, 'min_commit_ms', 0) or 0))
            upper = max(2000, floor)
            cap = min(max(milliseconds, floor), upper)
            # Frontend endpoints are whole 32 ms frames. Compute the actual
            # frame endpoint once and expose that same value to both the
            # frontend and the completion policy.
            chunks = max(1, round(cap / 32))
            if chunks * 32 < floor:
                chunks = max(1, math.ceil(floor / 32))
            if chunks * 32 > upper:
                chunks = max(1, math.floor(upper / 32))
                if chunks * 32 < floor:
                    chunks = max(1, math.ceil(floor / 32))
            actual = chunks * 32
            try:
                self.front.set_end_silence(actual)
            except ValueError:
                self.front.end_chunks = chunks
            if self.eot is not None:
                self.eot.timeout_ms = actual
            self._end_silence_ms = actual
            self.diagnostics.event('pause_changed', requested_ms=milliseconds,
                                   end_silence_ms=actual,
                                   eot_timeout_ms=(self.eot.timeout_ms
                                                   if self.eot is not None else None))
            return actual

    def _require_idle_settings(self):
        if self.status == 'recording' or self._active is not None or self._pending_jobs:
            raise RuntimeError('Wait until the current conversation turn finishes before changing settings.')

    def _invalidate_voice_model(self, message):
        with self._lock:
            clear_fn = getattr(self.client, "clear_rolling_context", None)
            if callable(clear_fn):
                clear_fn()
            self._voice_model_id = None
            self._voice_variant_error = message

    def set_voice_variant(self, variant):
        if self.variant_config is None:
            raise ValueError('Configure a research voice server to enable model switching')
        variant = _normalize_voice_variant(variant)
        with self._lock:
            self._require_idle_settings()
            if self.session_archive is not None:
                raise RuntimeError('Model switching is unavailable during a recorded session.')
            if self.status in ('starting', 'error') or self._audio_warmup is not None:
                raise RuntimeError('Wait for audio startup to finish before switching models.')
            # Verify and prepare the new client before disturbing conversation.
            try:
                model_id = self.variant_config.verify(variant)
            except ValueError as exc:
                if self._voice_variant == variant:
                    self._voice_model_id = None
                    self._voice_variant_error = str(exc)
                raise
            if self._voice_variant == variant and self._voice_model_id == model_id:
                return {'ok': True, 'voice_variant': variant, 'reported_model_id': model_id}
            from lfm3_client import LFM3Client
            from lfm3_variants import GuardedVoiceClient
            candidate = LFM3Client(self.variant_config.endpoints[variant], timeout=self.client.timeout)
            if getattr(self.client, '_custom_voice_params', False):
                candidate.set_voice_params(**self._voice_params)
            candidate = GuardedVoiceClient(candidate, self.variant_config, variant, model_id,
                                           self._invalidate_voice_model)
            previous = self.client
            try:
                self.reset()
            except Exception:
                candidate.close()
                raise
            self.client = candidate
            # Drop any cached cover rendered by the previous model voice.
            if self.jarvis is not None:
                invalidate = getattr(self.jarvis, 'invalidate_cover', None)
                if callable(invalidate):
                    invalidate()
            self._voice_variant, self._voice_model_id = variant, model_id
            self._voice_variant_error = None
            self._server_ok = True
            try:
                previous.close()
            except Exception:
                pass
            self.diagnostics.event('voice_variant_changed', variant=variant, reported_model_id=model_id)
            return {'ok': True, 'voice_variant': variant, 'reported_model_id': model_id}

    def set_agent_mode(self, mode, model=None):
        mode = _normalize_agent_mode(mode)
        if model is not None and (not isinstance(model, str) or not model.strip() or len(model) > 100):
            raise ValueError('Invalid model name')
        if mode != 'local' and not callable(getattr(self.client, 'asr_text', None)):
            raise ValueError('This voice transport supports local conversation only; restart with HTTP transport to use a cloud agent')
        with self._lock:
            self._require_idle_settings()
            target_provider = ('custom' if mode == 'custom' else 'zen' if mode in ('opencode-zen', 'zen') else 'go')
            target_model = (model.strip() if model else
                            getattr(self._saved_agent, 'model', None) if self._saved_agent is not None and
                            getattr(self._saved_agent, 'provider', 'go') == target_provider else None)
            target_model = target_model or os.getenv('LOCALVOICE_AGENT_MODEL', '').strip() or ('local-model' if target_provider == 'custom' else 'kimi-k3')
            if mode == 'local' and self.agent is None:
                return {'ok': True, 'agent_mode': False}
            if (mode != 'local' and self.agent is not None and
                    getattr(self.agent, 'provider', 'go') == target_provider and
                    getattr(self.agent, 'model', None) == target_model):
                return {'ok': True, 'agent_mode': True, 'provider': getattr(self.agent, 'label', None), 'model': target_model}
            self.reset()
            self._local_recovery_wav = b''
            self._local_recovery_reply = ''
            if mode == 'local':
                self.agent = None
                self._agent_sources = []
                self._agent_search_warning = None
                self.diagnostics.event('agent_mode_changed', agent_mode=False, provider=None, model=None)
                return {'ok': True, 'agent_mode': False}
            provider = ('custom' if mode == 'custom'
                        else 'zen' if mode in ('opencode-zen', 'zen') else 'go')
            same_provider = (self._saved_agent is not None and
                             getattr(self._saved_agent, 'provider', 'go') == provider)
            saved_model = getattr(self._saved_agent, 'model', None) if same_provider else None
            default_model = 'local-model' if provider == 'custom' else 'kimi-k3'
            desired_model = ((model.strip() if model else None) or saved_model or
                             os.getenv('LOCALVOICE_AGENT_MODEL', '').strip() or default_model)
            if same_provider:
                if saved_model and getattr(self._saved_agent, 'expert_model', None) == saved_model:
                    self._saved_agent.expert_model = desired_model
                self._saved_agent.model = desired_model
                self.agent = self._saved_agent
            else:
                from agent import AgentClient
                key_name = ('LOCALVOICE_CUSTOM_API_KEY' if provider == 'custom'
                            else 'OPENCODE_ZEN_API_KEY' if provider == 'zen' else 'OPENCODE_GO_API_KEY')
                search_key = os.getenv('BRAVE_SEARCH_API_KEY')
                previous = self.agent or self._saved_agent
                search_provider = (getattr(previous, 'search_provider', None) or
                                   os.getenv('LOCALVOICE_SEARCH', '').strip().lower() or
                                   ('brave' if search_key else 'ddg'))
                mem_path = self.trace_path.parent / 'agent_memory.json' if self.trace_path is not None else None
                prev_persona = getattr(self.agent or self._saved_agent, 'persona', 'jarvis') or 'jarvis'
                self._saved_agent = AgentClient(
                    os.getenv(key_name), provider=provider, model=desired_model,
                    search_key=search_key, search_provider=search_provider,
                    local_tools=True, persona=prev_persona, memory_path=mem_path)
                self.agent = self._saved_agent
            self.diagnostics.event('agent_mode_changed', agent_mode=True,
                                   provider=getattr(self.agent, 'label', None),
                                   model=getattr(self.agent, 'model', None))
            return {'ok': True, 'agent_mode': True, 'provider': getattr(self.agent, 'label', None),
                    'model': getattr(self.agent, 'model', None)}

    def set_search_provider(self, provider):
        provider = _normalize_search_provider(provider)
        with self._lock:
            self._require_idle_settings()
            if self.agent is None:
                raise ValueError('Select a cloud agent before configuring web search')
            if provider == 'brave' and not getattr(self.agent, '_search_key', None):
                raise ValueError('Brave search requires BRAVE_SEARCH_API_KEY in the app environment')
            if getattr(self.agent, 'search_provider', None) != provider:
                self.interrupt('search provider change', announce=False)
                self.agent.search_provider = provider
                self.agent.search_enabled = provider != 'none'
                self._agent_sources = []
                self._agent_search_warning = None
                self.diagnostics.event('search_provider_changed', provider=provider)
            return {'ok': True, 'search_provider': provider, 'search_enabled': provider != 'none'}

    def set_persona(self, persona):
        persona = _normalize_persona(persona)
        with self._lock:
            target = self.agent or self._saved_agent
            if target is None or not hasattr(target, 'set_persona'):
                raise ValueError('Voice persona requires an active cloud agent')
            selected = target.set_persona(persona)
            self.diagnostics.event('persona_changed', persona=selected)
            return {'ok': True, 'persona': selected}

    def set_voice_params(self, params):
        if not isinstance(params, dict) or not params:
            raise ValueError('Expected voice parameters')
        allowed = {'temperature', 'top_k', 'top_p', 'min_p', 'repeat_penalty', 'voice'}
        if 'lang' in params:
            raise ValueError('Voice language is not configurable for the local voice server')
        if not set(params) <= allowed:
            raise ValueError('Unsupported voice parameter')
        updated = dict(self._voice_params)
        if 'temperature' in params:
            val = float(params['temperature'])
            if isinstance(params['temperature'], bool) or not math.isfinite(val) or not 0.0 <= val <= 2.0:
                raise ValueError('Temperature must be between 0.0 and 2.0')
            updated['temperature'] = round(val, 3)
        if 'top_k' in params:
            val = params['top_k']
            if isinstance(val, bool) or not isinstance(val, int) or not 1 <= val <= 200:
                raise ValueError('top_k must be an integer between 1 and 200')
            updated['top_k'] = val
        if 'top_p' in params:
            val = float(params['top_p'])
            if isinstance(params['top_p'], bool) or not math.isfinite(val) or not 0.05 <= val <= 1.0:
                raise ValueError('top_p must be between 0.05 and 1.0')
            updated['top_p'] = round(val, 3)
        if 'min_p' in params:
            val = float(params['min_p'])
            if isinstance(params['min_p'], bool) or not math.isfinite(val) or not 0.0 <= val <= 1.0:
                raise ValueError('min_p must be between 0.0 and 1.0')
            updated['min_p'] = round(val, 3)
        if 'repeat_penalty' in params:
            val = float(params['repeat_penalty'])
            if isinstance(params['repeat_penalty'], bool) or not math.isfinite(val) or not 0.8 <= val <= 2.0:
                raise ValueError('repeat_penalty must be between 0.8 and 2.0')
            updated['repeat_penalty'] = round(val, 3)
        if 'voice' in params:
            val = params['voice']
            if not isinstance(val, str) or len(val.strip()) > 64 or any(ord(c) < 32 for c in val):
                raise ValueError('Invalid voice identifier')
            updated['voice'] = val.strip()
        with self._lock:
            self._voice_params = updated
            if hasattr(self.client, 'set_voice_params'):
                self.client.set_voice_params(**updated)
            self.diagnostics.event('voice_params_changed', **updated)
            return {'ok': True, 'voice_params': dict(self._voice_params)}
