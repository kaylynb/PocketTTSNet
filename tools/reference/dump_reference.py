"""Dump reference tensors from upstream pocket-tts so the C# port can be checked against it.

Run with the Python of an upstream pocket-tts checkout (https://github.com/kyutai-labs/pocket-tts),
for example:

    cd <pocket-tts>; uv sync --extra audio
    <pocket-tts>/.venv/Scripts/python tools/reference/dump_reference.py --out artifacts/reference

Writes, per language:
    <lang>/text.json             tokenizer, prepare_text_prompt and chunking cases
    <lang>/generate.safetensors  one chunk generated from a predefined voice: tokens, the noise
                                 of every step and the step outputs (latents, EOS logits, backbone)
                                 plus the Mimi decoding of those latents
    <lang>/encode.safetensors    a voice prompt encoded from audio and the flow LM state it gives
    <lang>/teacher_force.safetensors  a multi-chunk generation with teacher_force_previous_chunk,
                                       at temperature 0 so it is deterministic
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from pocket_tts import TTSModel
from pocket_tts.data.audio import audio_read
from pocket_tts.data.audio_utils import convert_audio, end_on_pause
from pocket_tts.models.text_chunking import prepare_text_prompt, split_into_best_sentences
from pocket_tts.modules.stateful_module import increment_steps, init_states

TEXT_CASES = [
    "Hello world.",
    "hello world",
    "Hello world. I am Kyutai's Pocket TTS. I'm fast enough to run on small CPUs. I hope you'll like me.",
    "Dr. Miller paid $822.95, i.e. a lot; then he left at 4 p.m. for www.kyutai.org!",
    "\u201cStop.\u201d she said. \u2018Really?\u2019 (quietly.) Then: nothing\u2026",
    'He said "go home." Then he left. "Why?" she asked',
    "Unfortunately, given the connection of the alloy with the Overlord's Edict of Storms, the blood "
    "will need to come from a ruler. Royal blood. Enough to fill a tub. And what with Kyros' forces "
    "reaping the Tiers of their rulers, it's a component in short supply.",
    "One, two, three, four, five, six, seven, eight, nine, ten, eleven, twelve, thirteen, fourteen, "
    "fifteen, sixteen, seventeen, eighteen, nineteen, twenty, twenty-one, twenty-two, twenty-three, "
    "twenty-four, twenty-five, twenty-six, twenty-seven, twenty-eight, twenty-nine, thirty, thirty-one",
    "Caf\u00e9 cr\u00e8me \u2014 na\u00efve fa\u00e7ade \u2013 r\u00e9sum\u00e9; \u00fcber \u00e9t\u00e9 \u00e0 Paris",
    "Emoji \U0001f600 and symbols \u00a9 \u20ac 100 \u00b1 5",
    "  multiple   spaces\nand\r\nnewlines  ",
    "I counted to 3. 14 people were there.",
    "It is 3.14. Or 3,14 with a comma, and 1,000 things",
]

GENERATE_TEXT = "Hello world. I am Kyutai's Pocket TTS."


def tensor_dict_of_state(state: dict[str, dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    out = {}
    for module, values in state.items():
        for key, value in values.items():
            out[f"state/{module}/{key}"] = value.detach().clone().contiguous()
    return out


def dump_text(model: TTSModel, out_dir: Path, max_tokens: int):
    tokenizer = model.flow_lm.conditioner.tokenizer
    cases = []
    for text in TEXT_CASES:
        prepared, frames_after_eos = prepare_text_prompt(
            text,
            model.pad_with_spaces_for_short_inputs,
            model.remove_semicolons,
            model.append_terminal_punctuation,
            model.capitalize_first_letter,
            model.replace_characters,
        )
        ids = tokenizer.encode(text)
        cases.append(
            dict(
                text=text,
                ids=ids,
                decoded=tokenizer.decode(ids),
                pieces=[tokenizer.decode([i]) for i in ids],
                prepared=prepared,
                prepared_ids=tokenizer.encode(prepared),
                frames_after_eos_guess=frames_after_eos,
                chunks=split_into_best_sentences(
                    tokenizer,
                    text,
                    max_tokens,
                    model.pad_with_spaces_for_short_inputs,
                    remove_semicolons=model.remove_semicolons,
                    append_terminal_punctuation=model.append_terminal_punctuation,
                    capitalize_first_letter=model.capitalize_first_letter,
                    replace_characters=model.replace_characters,
                ),
                chunks_small=split_into_best_sentences(
                    tokenizer,
                    text,
                    12,
                    model.pad_with_spaces_for_short_inputs,
                    remove_semicolons=model.remove_semicolons,
                    append_terminal_punctuation=model.append_terminal_punctuation,
                    capitalize_first_letter=model.capitalize_first_letter,
                    replace_characters=model.replace_characters,
                ),
            )
        )
    (out_dir / "text.json").write_text(
        json.dumps(dict(max_tokens=max_tokens, cases=cases), ensure_ascii=False, indent=1),
        encoding="utf-8",
    )


class NoiseRecorder:
    """Records every tensor torch.nn.init.normal_ fills, in call order."""

    def __init__(self):
        self.calls: list[torch.Tensor] = []
        self._orig = torch.nn.init.normal_

    def __enter__(self):
        def normal_(tensor, mean=0.0, std=1.0, generator=None):
            result = self._orig(tensor, mean=mean, std=std, generator=generator)
            self.calls.append(tensor.detach().clone())
            return result

        torch.nn.init.normal_ = normal_
        return self

    def __exit__(self, *exc):
        torch.nn.init.normal_ = self._orig


@torch.no_grad()
def dump_generate(model: TTSModel, voice: str, out_dir: Path, seed: int):
    torch.manual_seed(seed)
    voice_state = model.get_state_for_audio_prompt(voice)
    state = {m: {k: v.clone() for k, v in d.items()} for m, d in voice_state.items()}

    text, frames_after_eos = prepare_text_prompt(
        GENERATE_TEXT,
        model.pad_with_spaces_for_short_inputs,
        model.remove_semicolons,
        model.append_terminal_punctuation,
        model.capitalize_first_letter,
        model.replace_characters,
    )
    frames_after_eos += 2
    tokens = model.flow_lm.conditioner.prepare(text)
    max_gen_len = model._estimate_max_gen_len(tokens.shape[1])
    current_end = model._flow_lm_current_end(state)
    model._expand_kv_cache(state, sequence_length=current_end + tokens.shape[1] + max_gen_len)

    eos_logits: list[torch.Tensor] = []
    backbone: list[torch.Tensor] = []
    def record_eos(mod, inp, out):
        backbone.append(inp[0].detach().clone())
        eos_logits.append(out.detach().clone())

    hook_eos = model.flow_lm.out_eos.register_forward_hook(record_eos)
    inputs, latents, noises = [], [], []
    with NoiseRecorder() as rec:
        model._run_flow_lm_and_increment_step(model_state=state, text_tokens=tokens)
        prompt_noise_calls = len(rec.calls)
        backbone.clear()
        eos_logits.clear()
        backbone_input = torch.full((1, 1, model.flow_lm.ldim), float("nan"))
        eos_step = None
        for step in range(max_gen_len):
            next_latent, is_eos = model._run_flow_lm_and_increment_step(
                model_state=state, backbone_input_latents=backbone_input
            )
            if is_eos.item() and eos_step is None and step >= model._MIN_FRAMES_BEFORE_EOS:
                eos_step = step
            if eos_step is not None and step >= eos_step + frames_after_eos:
                break
            inputs.append(backbone_input.reshape(-1).clone())
            latents.append(next_latent.reshape(-1).clone())
            backbone_input = next_latent
        noises = rec.calls[prompt_noise_calls:]
    hook_eos.remove()
    n = len(latents)

    lat = torch.stack(latents)  # [n, ldim]
    mimi_steps = int(model.mimi.encoder_frame_rate / model.mimi.frame_rate)
    mimi_state = init_states(model.mimi, batch_size=1, sequence_length=n * mimi_steps)
    mimi_in = lat[None] * model.flow_lm.emb_std + model.flow_lm.emb_mean
    audio = model.mimi.decode_from_latent(mimi_in, mimi_state)[0, 0]
    increment_steps(model.mimi, mimi_state, increment=mimi_steps * n)
    # Frame by frame with a fresh state, as the streaming decoder does.
    mimi_state = init_states(model.mimi, batch_size=1, sequence_length=n * mimi_steps)
    streamed = []
    for i in range(n):
        streamed.append(model.mimi.decode_from_latent(mimi_in[:, i : i + 1], mimi_state)[0, 0])
        increment_steps(model.mimi, mimi_state, increment=mimi_steps)
    fade = torch.linspace(0, 1, model.config.mimi.sample_rate // 200)
    full = model.generate_audio(voice_state, GENERATE_TEXT)  # different noise, shape/sanity only

    tensors = {
        "tokens": tokens[0].to(torch.int64),
        "inputs": torch.stack(inputs),
        "latents": lat,
        "noise": torch.stack([x.reshape(-1) for x in noises[:n]]),
        "eos_logits": torch.cat([x.reshape(-1) for x in eos_logits[:n]]),
        "backbone": torch.stack([x.reshape(-1) for x in backbone[:n]]),
        "audio": audio.contiguous(),
        "audio_streamed": torch.cat(streamed).contiguous(),
        "fade_in": fade,
        "meta/frames_after_eos": torch.tensor([frames_after_eos]),
        "meta/max_gen_len": torch.tensor([max_gen_len]),
        "meta/eos_step": torch.tensor([-1 if eos_step is None else eos_step]),
        "meta/temp": torch.tensor([model.temp]),
        "meta/eos_threshold": torch.tensor([model.eos_threshold]),
        "meta/full_len": torch.tensor([full.shape[-1]]),
    }
    tensors.update(tensor_dict_of_state(voice_state))
    save_file(tensors, out_dir / "generate.safetensors", metadata=dict(text=text, voice=voice))
    print(f"generate: {tokens.shape[1]} tokens, {n} frames, eos at {eos_step}")


@torch.no_grad()
def dump_encode(model: TTSModel, audio_path: Path, out_dir: Path):
    audio, sr = audio_read(audio_path)
    audio = convert_audio(audio, sr, model.config.mimi.sample_rate, 1)
    raw = audio[0].clone()
    audio = end_on_pause(audio, model.config.mimi.sample_rate)
    latent = model.mimi.encode_to_latent(audio.unsqueeze(0))  # [1, T, C]
    cond = model._encode_audio(audio.unsqueeze(0))
    prompt = cond
    if model.flow_lm.insert_bos_before_voice:
        prompt = torch.cat([model.flow_lm.bos_before_voice, prompt], dim=1)
    state = init_states(model.flow_lm, batch_size=1, sequence_length=prompt.shape[1])
    model._run_flow_lm_and_increment_step(model_state=state, audio_conditioning=prompt)
    tensors = {
        "audio_raw": raw.contiguous(),
        "audio": audio[0].contiguous(),
        "latent": latent[0].contiguous(),
        "conditioning": cond[0].contiguous(),
    }
    tensors.update(tensor_dict_of_state(state))
    save_file(tensors, out_dir / "encode.safetensors")
    print(f"encode: {raw.shape[-1]} samples -> {latent.shape[1]} frames")


@torch.no_grad()
def dump_teacher_force(model: TTSModel, voice: str, out_dir: Path, text: str, max_tokens: int):
    # Temperature 0 makes the noise exactly zero, so this is deterministic without replaying RNG.
    previous_temp = model.temp
    model.temp = 0.0
    try:
        voice_state = model.get_state_for_audio_prompt(voice)
        chunks = list(
            model.generate_audio_stream(
                model_state=voice_state,
                text_to_generate=text,
                max_tokens=max_tokens,
                teacher_force_previous_chunk=True,
            )
        )
        audio = torch.cat(chunks, dim=0)
    finally:
        model.temp = previous_temp
    save_file(
        {"audio": audio.contiguous()},
        out_dir / "teacher_force.safetensors",
        metadata={"text": text, "max_tokens": str(max_tokens)},
    )
    print(f"teacher_force: {audio.numel()} samples")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("artifacts/reference"))
    parser.add_argument("--language", action="append")
    parser.add_argument("--voice", default="alba")
    parser.add_argument("--audio", type=Path, default=Path("reference_sample.wav"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for language in args.language or ["english_2026-10"]:
        out_dir = args.out / language
        out_dir.mkdir(parents=True, exist_ok=True)
        model = TTSModel.load_model(language=language)
        print(f"{language}: voice cloning={model.has_voice_cloning}")
        dump_text(model, out_dir, max_tokens=50)
        dump_generate(model, args.voice, out_dir, args.seed)
        if args.audio.exists():
            dump_encode(model, args.audio, out_dir)
        dump_teacher_force(model, args.voice, out_dir, TEXT_CASES[2], max_tokens=12)


if __name__ == "__main__":
    main()
