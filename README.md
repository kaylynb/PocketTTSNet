# PocketTTSNet

.NET + ONNX port of [Kyutai Pocket TTS](https://github.com/kyutai-labs/pocket-tts). Runs on Linux and Windows.

Has not been updated to use v2 PocketTTS models.

# Usage

Use [Mise](https://mise.jdx.dev/) if .NET not installed.

ONNX models are created using [PocketTTS ONNX Export](https://github.com/KevinAHM/pocket-tts-onnx-export/tree/main). Available at [hf:KevinAHM/pocket-tts-onnx](https://huggingface.co/KevinAHM/pocket-tts-onnx).

Place `.onnx` models and `tokenizer.model` from [hf:kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts) in `models` directory.

## Projects

- `PocketTTSNet` - Core library and TTS engine
- `PocketTTSNet.API` - Extremely simple OpenAI compatible API endpoint
- `PocketTTSNet.Audio` - Audio conversion and processing
- `PocketTTSNet.Benchmarks` - Basic [BenchmarkDotNet](https://benchmarkdotnet.org/) benchmark
- `PocketTTSNet.Cli` - Basic CLI tool to generate audio and voice files
- `PocketTTSNet.Util` - Utility to save/load voice embeddings
