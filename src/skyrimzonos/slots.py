"""Frozen Gradio slot table for the Zonos-compatible TTS API.

The table is a 1:1 copy of the ecosystem contract (higgs3 wrapper, verified
against the original Zonos app). Order, types, labels, defaults and
visibility are FROZEN — SkyrimNet addresses slots positionally and debugs by
these exact names, so any change here silently breaks the game-side client.

The only deliberate deviation from the reference higgs3 wrapper is slot 0:
``value="zonos3"`` instead of the wrapper's ``value="higgs"``, because this
project serves the real ZONOS3-Mini engine (per the frozen task table).
"""

from __future__ import annotations

import gradio as gr

#: Number of positional slots in the contract (frozen; do not change).
SLOT_COUNT = 29


def api_inputs() -> list[gr.Component]:
    """Return a fresh list of the 29 input components, in contract order.

    Fresh instances are built on every call so that independently
    constructed ``gr.Interface`` apps never share block state.
    """
    return [
        gr.Textbox(label="Model", value="zonos3"),  # 0
        gr.Textbox(label="Text"),  # 1
        gr.Textbox(label="Language", value="en-us"),  # 2
        gr.File(label="Speaker Audio"),  # 3
        gr.File(label="Prefix Audio", visible=False),  # 4
        gr.Slider(minimum=0, maximum=1, value=0.05, label="Happiness", visible=False),  # 5
        gr.Slider(minimum=0, maximum=1, value=0.05, label="Sadness", visible=False),  # 6
        gr.Slider(minimum=0, maximum=1, value=0.05, label="Disgust", visible=False),  # 7
        gr.Slider(minimum=0, maximum=1, value=0.05, label="Fear", visible=False),  # 8
        gr.Slider(minimum=0, maximum=1, value=0.05, label="Surprise", visible=False),  # 9
        gr.Slider(minimum=0, maximum=1, value=0.05, label="Anger", visible=False),  # 10
        gr.Slider(minimum=0, maximum=1, value=0.05, label="Other", visible=False),  # 11
        gr.Slider(minimum=0, maximum=1, value=0.2, label="Neutral", visible=False),  # 12
        gr.Slider(minimum=0.5, maximum=1.0, value=0.7, label="VQ Score", visible=False),  # 13
        gr.Slider(minimum=20000, maximum=25000, value=24000, label="Fmax (Hz)", visible=False),  # 14
        gr.Slider(minimum=20, maximum=150, value=45, label="Pitch Std", visible=False),  # 15
        gr.Slider(minimum=0, maximum=50, value=14.6, label="Speaking Rate", visible=False),  # 16
        gr.Slider(minimum=1, maximum=5, value=4, label="DNSMOS Overall", visible=False),  # 17
        gr.Checkbox(value=True, label="Denoise Speaker", visible=False),  # 18
        gr.Slider(minimum=1, maximum=10, value=3, label="CFG Scale", visible=False),  # 19
        gr.Slider(minimum=0.1, maximum=1.0, value=0.8, step=0.01, label="Top P"),  # 20
        gr.Slider(minimum=0, maximum=100, value=30, step=1, label="Top K"),  # 21
        gr.Slider(minimum=1.0, maximum=2.0, value=1.1, step=0.01, label="Repetition Penalty"),  # 22
        gr.Slider(minimum=0.05, maximum=2.0, value=0.8, step=0.05, label="Temperature"),  # 23
        gr.Number(value=1024, label="Text Chunk Size"),  # 24
        gr.Textbox(value="default", label="Text Chunk Mode"),  # 25
        gr.Number(value=123, label="Seed"),  # 26
        gr.Checkbox(value=False, label="Randomize Seed", visible=False),  # 27
        gr.Textbox(value="[]", label="Unconditional Keys", visible=False),  # 28
    ]
