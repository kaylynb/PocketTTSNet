# PocketTTSNet

Pure C# port of [Kyutai Pocket TTS](https://github.com/kyutai-labs/pocket-tts) v4. It runs on the CPU on Linux and Windows and has no native dependencies: it loads the upstream safetensors weights and YAML configs and runs the flow LM and the Mimi codec with its own SIMD kernels (`System.Numerics.Tensors`).

FFmpeg is only needed to read audio prompts (voice cloning) and to encode Vorbis.

# Usage

Use [Mise](https://mise.jdx.dev/) if .NET is not installed.

```sh
dotnet run --project PocketTTSNet.Cli -c Release -- generate --text "Hello world." --voice alba
dotnet run --project PocketTTSNet.Cli -c Release -- generate --language french_24l
dotnet run --project PocketTTSNet.Cli -c Release -- generate --quantize --text "Hello world." --voice alba
dotnet run --project PocketTTSNet.Cli -c Release -- export-voice my_voice.wav my_voice.safetensors
dotnet run --project PocketTTSNet.Cli -c Release -- list-voices
```

Tasks (`genref`, `test`, `bench`, `api`, `format`) live in [tasks.cs](tasks.cs): `dotnet run tasks.cs -- <task>`, or `mise run <task>`.

## Models and voices

Models are selected with `--language` and use the same configs as upstream (embedded from `pocket_tts/config`): `english` (the default, same as `english_2026-10`), `english_7m_2026-10`, `french_24l`, ... Weights and tokenizers are downloaded from Hugging Face into the Hugging Face cache (`~/.cache/huggingface/hub`, or `HF_HOME`/`HF_HUB_CACHE`), so files downloaded by the Python package are reused.

`--voice` takes a predefined voice name (`alba`, `marius`, ...), a voice-state `.safetensors` written by `export-voice` (ours or upstream's), or an audio file to clone.

Voice cloning needs the weights in the gated [kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts) repository: accept its terms and set `HF_TOKEN` (or run `hf auth login`). Without access, the public weights are used and only predefined voices and exported voice states work, as with upstream.

## Performance

Generation (flow LM) and decoding (Mimi) run on separate threads, and the matrix kernels use all cores by default (`--threads`, `TtsSettings:Threads`, or `TtsModel.MaxThreads`). The flow LM weights stay in bfloat16, their format in the checkpoints, which halves the memory traffic of each step without changing the results (`LoadOptions.Bf16Weights`, on by default; weights that are not exactly bfloat16, or CPUs without the AVX2/FMA kernel, use float32). On a Ryzen 9 7950X the default English model runs at about 5x real time on one thread and 8-12x with all threads; upstream PyTorch runs at about 4x on the same machine.

`--quantize` (CLI), `TtsSettings:Quantize` (API), or `new LoadOptions { Quantize = true }` applies upstream's int8 dynamic quantization to the flow LM transformer's attention and feed-forward layers: int8 weights with one scale per output channel, and activations quantized per row on each call. On the same machine the flow LM step drops from about 11 ms to 4.6 ms on one thread (3.7 ms to 2.4 ms on all cores), and the quantized layers take a quarter of their float32 memory (half of bfloat16). Once the flow LM is this fast, Mimi decoding (about 10 ms per frame on one thread) is usually the bottleneck, so end-to-end gains are smaller. The output is slightly different from the unquantized model, as with upstream, and `export-voice` stays unquantized so exported voices are valid for any load.

## Projects

- `PocketTTSNet` - Core library: model, kernels, tokenizer, text chunking
- `PocketTTSNet.Api` - Simple OpenAI compatible API endpoint
- `PocketTTSNet.Audio` - Audio decoding and encoding (FFmpeg)
- `PocketTTSNet.Benchmarks` - [BenchmarkDotNet](https://benchmarkdotnet.org/) benchmarks
- `PocketTTSNet.Cli` - CLI to generate audio and export voices
- `PocketTTSNet.Tests` - Unit tests and parity tests against upstream

## Parity with upstream

The parity tests compare the port with tensors dumped from upstream PyTorch: tokenization, chunking, the flow LM step by step, generation with upstream's noise replayed, Mimi decoding and voice encoding. To regenerate the reference data (`artifacts/reference`), run [tools/reference/dump_reference.py](tools/reference/dump_reference.py) with the Python of an upstream checkout:

```sh
cd <pocket-tts>; uv sync --extra audio
<pocket-tts>/.venv/Scripts/python tools/reference/dump_reference.py --out artifacts/reference
```

The tests that need it are skipped when it is missing. Audio is not bit-identical with upstream: the noise comes from a different random generator, as with upstream's own Rust port.
