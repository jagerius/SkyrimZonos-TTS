"""Tests for the frozen 29-slot api_inputs table and build_app (E1.T3.M1).

The slot table is a naming contract with the SkyrimNet client: positions,
types, labels, defaults and visibility must never drift.
"""

from __future__ import annotations

import gradio as gr
import pytest

from skyrimzonos import app as app_module
from skyrimzonos import slots

#: Contract order: (component class, exact label) — frozen, 1:1 with the
#: ecosystem reference table (higgs3 wrapper / original Zonos).
EXPECTED_SLOTS: list[tuple[type[gr.Component], str]] = [
    (gr.Textbox, "Model"),  # 0
    (gr.Textbox, "Text"),  # 1
    (gr.Textbox, "Language"),  # 2
    (gr.File, "Speaker Audio"),  # 3
    (gr.File, "Prefix Audio"),  # 4
    (gr.Slider, "Happiness"),  # 5
    (gr.Slider, "Sadness"),  # 6
    (gr.Slider, "Disgust"),  # 7
    (gr.Slider, "Fear"),  # 8
    (gr.Slider, "Surprise"),  # 9
    (gr.Slider, "Anger"),  # 10
    (gr.Slider, "Other"),  # 11
    (gr.Slider, "Neutral"),  # 12
    (gr.Slider, "VQ Score"),  # 13
    (gr.Slider, "Fmax (Hz)"),  # 14
    (gr.Slider, "Pitch Std"),  # 15
    (gr.Slider, "Speaking Rate"),  # 16
    (gr.Slider, "DNSMOS Overall"),  # 17
    (gr.Checkbox, "Denoise Speaker"),  # 18
    (gr.Slider, "CFG Scale"),  # 19
    (gr.Slider, "Top P"),  # 20
    (gr.Slider, "Top K"),  # 21
    (gr.Slider, "Repetition Penalty"),  # 22
    (gr.Slider, "Temperature"),  # 23
    (gr.Number, "Text Chunk Size"),  # 24
    (gr.Textbox, "Text Chunk Mode"),  # 25
    (gr.Number, "Seed"),  # 26
    (gr.Checkbox, "Randomize Seed"),  # 27
    (gr.Textbox, "Unconditional Keys"),  # 28
]

#: Indices of slots that are hidden (visible=False); all others visible.
INVISIBLE_SLOTS = {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 27, 28}


@pytest.fixture(scope="module")
def demo() -> gr.Blocks:
    """Single Interface build shared by the tests (construction is slow-ish)."""
    return app_module.build_app()


def test_api_inputs_has_29_slots() -> None:
    components = slots.api_inputs()
    assert len(components) == slots.SLOT_COUNT == 29


def test_api_inputs_types_and_labels_match_contract() -> None:
    components = slots.api_inputs()
    assert len(EXPECTED_SLOTS) == len(components)
    for index, (component, (expected_cls, expected_label)) in enumerate(
        zip(components, EXPECTED_SLOTS)
    ):
        assert isinstance(component, expected_cls), f"slot {index} type drift"
        assert component.label == expected_label, f"slot {index} label drift"


def test_api_inputs_visibility_frozen() -> None:
    for index, component in enumerate(slots.api_inputs()):
        expected_visible = index not in INVISIBLE_SLOTS
        assert bool(component.visible) is expected_visible, f"slot {index} visibility drift"


def test_api_inputs_key_defaults_frozen() -> None:
    components = slots.api_inputs()
    assert components[0].value == "zonos3"
    assert components[2].value == "en-us"
    assert components[5].value == 0.05
    assert components[12].value == 0.2
    for index, value, step in [(20, 0.8, 0.01), (21, 30, 1), (22, 1.1, 0.01), (23, 0.8, 0.05)]:
        slider = components[index]
        assert isinstance(slider, gr.Slider)
        assert slider.value == value and slider.step == step
    assert int(components[24].value) == 1024
    assert components[25].value == "default"
    assert int(components[26].value) == 123
    assert components[18].value is True
    assert components[27].value is False
    assert components[28].value == "[]"


def test_api_inputs_returns_fresh_instances() -> None:
    first = slots.api_inputs()
    second = slots.api_inputs()
    assert first[0] is not second[0]


def test_build_app_constructs_without_exception(demo: gr.Blocks) -> None:
    assert isinstance(demo, gr.Interface)
    assert demo.title == "SkyrimZonos TTS (ZONOS3-Mini)"
    # Gradio 5 needs an explicit api_name for /gradio_api/call/...
    assert demo.api_name == "generate_audio"


def test_queue_enabled(demo: gr.Blocks) -> None:
    # In gradio 5.38.2 `enable_queue` defaults to True in Blocks.__init__;
    # the real marker that .queue() ran is the queueing.Queue instance it
    # assigns to `self._queue` (see gradio/blocks.py:2473).
    assert demo.enable_queue is True
    assert getattr(demo, "_queue", None) is not None


#: E4.U4: the wrapper folds seeds into the engine's uint32 interval before
#: echoing, so -1 comes back folded as 2**32-1 = 4294967295 (the value the
#: engine used). Pre-E4.U4 this test pinned the raw echo — changed
#: deliberately with the card.
@pytest.mark.parametrize(
    "seed, expected",
    [(42, 42), ("42", 42), (0, 0), (-1, 2**32 - 1)],
)
def test_seed_echo(seed: int | str, expected: int) -> None:
    args = [None] * 26 + [seed, None, None]
    assert len(args) == slots.SLOT_COUNT
    audio, echoed = app_module.generate_audio(*args)
    assert audio is None
    assert echoed == expected


@pytest.mark.parametrize("bad_seed", [None, "", "abc"])
def test_seed_falls_back_to_default(bad_seed: object) -> None:
    args = [None] * 26 + [bad_seed, None, None]
    assert app_module.generate_audio(*args)[1] == 123
