"""Thermal token cap scales from the client's real default token budget."""
from assistant_turn import AssistantTurnMixin
from assistant_devices import AssistantDeviceMixin


class _Turn:
    max_tokens = None


class _Base(AssistantTurnMixin, AssistantDeviceMixin):
    _thermal_max_tokens = AssistantDeviceMixin._thermal_max_tokens

    def __init__(self, client, zone='warm', scale=0.75):
        self.client = client
        self._last_health_snapshot = {'zone': zone}
        self._zone = zone
        self._scale = scale

    def thermal_advice(self, snap=None):
        if self._zone == 'normal':
            return {'zone': 'normal', 'max_tokens_scale': 1.0}
        return {'zone': self._zone, 'max_tokens_scale': self._scale}


class _ChatTurn512:
    def chat_turn(self, wav, turn, first, max_tokens=512, on_audio=None):
        pass


class _MaxOutput1024(_ChatTurn512):
    max_output_tokens = 1024


class _Kwargs:
    def chat_turn(self, wav, turn, first, **kwargs):
        pass


def test_default_512_from_chat_turn_signature_gives_384():
    app = _Base(_ChatTurn512())
    turn = _Turn()
    assert app._apply_thermal_token_cap(turn) == 384
    assert turn.max_tokens == 384


def test_max_output_tokens_attribute_gives_768():
    app = _Base(_MaxOutput1024())
    turn = _Turn()
    assert app._apply_thermal_token_cap(turn) == 768
    assert turn.max_tokens == 768


def test_kwargs_without_default_falls_back_to_512_giving_384():
    app = _Base(_Kwargs())
    turn = _Turn()
    assert app._apply_thermal_token_cap(turn) == 384
    assert turn.max_tokens == 384


def test_normal_zone_leaves_max_tokens_unset():
    app = _Base(_ChatTurn512(), zone='normal', scale=1.0)
    turn = _Turn()
    app._apply_thermal_token_cap(turn)
    assert turn.max_tokens is None


def test_existing_turn_max_tokens_is_still_scaled_and_not_replaced_by_default():
    app = _Base(_MaxOutput1024())
    turn = _Turn()
    turn.max_tokens = 200
    assert app._apply_thermal_token_cap(turn) == 150
    assert turn.max_tokens == 150
