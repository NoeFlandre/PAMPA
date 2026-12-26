import inspect

import pytest
from fakes import FakeHub
from pampa_common.hub import Hub

from pampa_photos import hub

PAIRS = [(hub.HubApi, Hub), (hub.HubFs, Hub)]


def _methods(protocol: type) -> list[str]:
    return [
        name
        for name, value in vars(protocol).items()
        if inspect.isfunction(value) and not name.startswith("_")
    ]


def _params(function) -> list[str]:
    return [name for name in inspect.signature(function).parameters if name != "self"]


@pytest.mark.parametrize(("protocol", "real"), PAIRS)
def test_every_protocol_method_exists_on_the_real_client(protocol, real):
    for name in _methods(protocol):
        assert inspect.isfunction(getattr(real, name, None)), f"{real.__name__}.{name} is missing"


@pytest.mark.parametrize(("protocol", "real"), PAIRS)
def test_the_real_method_accepts_every_parameter_the_protocol_passes(protocol, real):
    for name in _methods(protocol):
        real_params = inspect.signature(getattr(real, name)).parameters
        takes_any_keyword = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in real_params.values())
        for param in _params(getattr(protocol, name)):
            assert param in real_params or takes_any_keyword, f"{real.__name__}.{name} has no {param}"


def test_the_fake_hub_has_the_same_methods_and_parameters_as_the_protocols():
    for protocol in (hub.HubApi, hub.HubFs):
        for name in _methods(protocol):
            assert _params(getattr(FakeHub, name)) == _params(getattr(protocol, name)), name
