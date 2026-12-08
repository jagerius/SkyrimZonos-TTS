"""E2.T3.M2 — tests for :mod:`skyrimzonos.textprep` and its app hook.

Unit tests cover the frozen higgs3 regex semantics (60-char content cap,
line-break and bracket exclusion, space collapse) plus the ``pass`` debug
mode; the app-level tests drive the real ``generate_audio`` against
FakeEngine to prove stripping happens BEFORE the engine request and that an
empty-after-strip line is rejected as an ``empty text`` validation error.
"""
from __future__ import annotations

import pytest

from fake_engine import FakeEngine
from skyrimzonos import app as app_module
from skyrimzonos import textprep
from test_generate_flow import make_args


@pytest.fixture
def wired_engine(monkeypatch):
    """FakeEngine na żywym porcie, podpięty do singletona; sprzątanie jak w E1."""
    engine = FakeEngine()
    engine.start()
    monkeypatch.setattr(app_module, "_jobs", 0)
    monkeypatch.setattr(app_module, "_last_error", None)
    app_module.set_engine_client(None)
    monkeypatch.setenv("SZ_ENGINE__URL", f"http://127.0.0.1:{engine.port}")
    try:
        yield engine
    finally:
        app_module.set_engine_client(None)
        engine.stop()


def test_strip_removes_bracket_tag_and_collapses_spaces() -> None:
    """`[happy-0.5]` znika, a luki po nim zwijają się do pojedynczej spacji."""
    assert textprep.prepare_text("Witaj [happy-0.5]  swiecie") == "Witaj swiecie"
    assert textprep.prepare_text("[angry-1.0] Uwaga!") == "Uwaga!"


def test_strip_keeps_plain_parentheses_and_short_brackets() -> None:
    """Zwykłe nawiasy okrągłe nie są tagami i zostają nietknięte."""
    assert textprep.prepare_text("Czekaj (chwila) [smile-0.2] tu") == "Czekaj (chwila) tu"


def test_strip_tag_content_limit_is_exactly_sixty_chars() -> None:
    """Treść do 60 znaków (włącznie) znika; 61 znaków to już nie tag — zostaje."""
    tag_ok = "[" + "b" * 60 + "]"  # exactly 60 content chars — a tag
    tag_long = "[" + "d" * 61 + "]"  # 61 content chars — over the cap, not a tag
    assert textprep.prepare_text(f"x {tag_ok} y") == "x y"
    assert textprep.prepare_text(f"x {tag_long} y") == f"x {tag_long} y"


def test_strip_never_crosses_a_newline() -> None:
    """Klasa [^\\]\\n] pilnuje, że tag nie może obejmować złamania wiersza."""
    multiline = "[zly\ntozly]"
    assert textprep.prepare_text(multiline) == multiline


def test_pass_mode_is_identity_even_with_tags() -> None:
    """Debug mode 'pass': tekst dochodzi do silnika dokładnie jak go wysłano."""
    raw = "Witaj [happy-0.5]  swiecie "
    assert textprep.prepare_text(raw, handling=textprep.PASS) == raw


def test_unknown_handling_raises_value_error() -> None:
    with pytest.raises(ValueError, match="tag_handling"):
        textprep.prepare_text("tekst", handling="wytnij")


def test_handling_for_maps_the_config_bool() -> None:
    """TekstConfig.strip_bracket_tags (bool) mapuje się na tryb strip/pass."""
    assert textprep.handling_for(True) == textprep.STRIP
    assert textprep.handling_for(False) == textprep.PASS


def test_tags_never_reach_the_engine(wired_engine) -> None:
    """Silnik musi zobaczyć tekst JUŻ bez tagów — to warunek całego epicka."""
    audio, echoed = app_module.generate_audio(
        *make_args("[happy-0.5]  powitaj (swiecie)", 7)
    )
    assert echoed == 7
    assert audio is not None
    body = wired_engine.last_generate_body
    assert body is not None, "POST /v2/generate w ogole nie dotarl do silnika"
    assert body["text"] == "powitaj (swiecie)"


def test_empty_after_strip_is_an_empty_text_validation_error(wired_engine) -> None:
    """Sama etykieta [happy-0.5] to pusta kwestia: (None, seed) + 'empty text'."""
    audio, echoed = app_module.generate_audio(*make_args("[happy-0.5] [smile-0.1]", 7))
    assert audio is None
    assert echoed == 7
    assert wired_engine.last_generate_body is None, "walidacja musi byc PRZED silnikiem"
    assert app_module._last_error is not None
    assert "empty text" in app_module._last_error
    assert app_module._jobs == 0  # ksiegowanie /health domkniete


def test_ping_wins_on_original_not_stripped_form(wired_engine) -> None:
    """Regula z E2.T3.M2: wykrywanie pinga liczy ORYGINAL, nie forme po strip.

    ``ping[happy-0.5]`` to NIE slowo kluczowe — po strip zostaje zwyczajny
    tekst ``ping``, ktory musi pojechac do silnika (POST /v2/generate),
    a nie zostac obsluzony dyskowa cisza. Surowy ``ping`` (cisza z dysku)
    jest juz pokryty w test_contract_sse.py i tu swiadomie nie jest dublowany.
    """
    audio, echoed = app_module.generate_audio(*make_args("ping[happy-0.5]", 7))
    assert echoed == 7
    body = wired_engine.last_generate_body
    assert body is not None, "ping[happy-0.5] nie moze byc obsluzony dyskowa cisza"
    assert body["text"] == "ping", "do silnika ma trafic tekst PO strip, czyli 'ping'"
    assert audio is not None, "normalna generacja musi zwrocic plik"
