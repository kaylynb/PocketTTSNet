using System.CommandLine;
using System.Diagnostics;
using Microsoft.Extensions.Logging;
using PocketTTSNet;
using PocketTTSNet.Audio;

namespace PocketTTSNet.Cli;

static class Program
{
	static readonly Option<string> LanguageOption = new("--language")
	{
		Description =
			"Model to load, e.g. 'english' (same as 'english_2026-10'), 'french_24l', 'english_7m_2026-10'.",
		DefaultValueFactory = _ => "english",
	};

	static readonly Option<string?> ConfigOption = new("--config")
	{
		Description = "Path to a custom YAML model config instead of --language.",
	};

	static readonly Option<bool> QuantizeOption = new("--quantize")
	{
		Description =
			"Apply int8 quantization to the flow LM (less memory, faster, slightly different output)",
	};

	static readonly Option<bool> QuietOption = new("--quiet", "-q")
	{
		Description = "Disable logging output",
	};

	static readonly Option<int> ThreadsOption = new("--threads")
	{
		Description = "Threads for the tensor kernels (0 = all cores).",
		DefaultValueFactory = _ => 0,
	};

	static readonly Option<string?> TextOption = new("--text")
	{
		Description = "Text to generate. Defaults to a sample text for the language.",
	};

	static readonly Option<string?> VoiceOption = new("--voice")
	{
		Description =
			"A predefined voice name (e.g. 'alba'), a voice-state .safetensors, or an audio file to clone "
			+ "(local, hf:// or URL). Defaults to the language's voice.",
	};

	static readonly Option<string> OutputOption = new("--output-path", "--output")
	{
		Description = "Output path for the generated audio (.wav or .ogg)",
		DefaultValueFactory = _ => "tts_output.wav",
	};

	static readonly Option<float?> TemperatureOption = new("--temperature")
	{
		Description = "Sampling temperature. Defaults to the model's (0.3).",
	};

	static readonly Option<float?> EosThresholdOption = new("--eos-threshold")
	{
		Description = "EOS threshold. Defaults to the model's (-4.0).",
	};

	static readonly Option<int?> FramesAfterEosOption = new("--frames-after-eos")
	{
		Description = "Frames to generate after EOS. Defaults to a guess from the text length.",
	};

	static readonly Option<int> DecodeStepsOption = new("--sampler-decode-steps")
	{
		Description = "Steps of the sampler head.",
		DefaultValueFactory = _ => 1,
	};

	static readonly Option<int?> MaxTokensOption = new("--max-tokens")
	{
		Description =
			"Maximum number of tokens per chunk. Defaults to 50, or 25 with --teacher-force-previous-chunk.",
	};

	static readonly Option<bool> TeacherForceOption = new("--teacher-force-previous-chunk")
	{
		Description =
			"Generate each chunk of long text as the continuation of the previous chunk instead of starting fresh from the voice prompt",
	};

	static readonly Option<bool> TruncateOption = new("--truncate")
	{
		Description = "Cut voice audio prompts to the first 30 seconds before encoding",
	};

	static readonly Option<float?> NoiseClampOption = new("--noise-clamp")
	{
		Description = "Noise clamp value",
	};

	static readonly Option<int?> SeedOption = new("--seed") { Description = "Random seed" };

	static readonly Argument<string> AudioArgument = new("audio")
	{
		Description = "Audio file to clone (local, hf:// or URL).",
	};

	static readonly Argument<string> VoiceOutputArgument = new("output")
	{
		Description = "Path of the voice-state .safetensors to write.",
	};

	static async Task<int> Main(string[] args)
	{
		var root = new RootCommand("Kyutai Pocket TTS, pure C#");

		var generate = new Command("generate", "Generate speech from text")
		{
			TextOption,
			VoiceOption,
			OutputOption,
			LanguageOption,
			ConfigOption,
			TemperatureOption,
			EosThresholdOption,
			FramesAfterEosOption,
			DecodeStepsOption,
			MaxTokensOption,
			TeacherForceOption,
			NoiseClampOption,
			SeedOption,
			ThreadsOption,
			QuantizeOption,
			TruncateOption,
			QuietOption,
		};
		generate.SetAction((parse, ct) => RunAsync(parse, ct, GenerateAsync));

		var exportVoice = new Command(
			"export-voice",
			"Encode an audio prompt into a voice-state .safetensors"
		)
		{
			AudioArgument,
			VoiceOutputArgument,
			LanguageOption,
			ConfigOption,
			ThreadsOption,
			QuietOption,
		};
		exportVoice.SetAction((parse, ct) => RunAsync(parse, ct, ExportVoiceAsync));

		var listVoices = new Command("list-voices", "List the predefined voices and models");
		listVoices.SetAction(_ =>
		{
			Console.WriteLine("Voices: " + string.Join(", ", Voices.PredefinedOrigins.Keys));
			Console.WriteLine("Models: " + string.Join(", ", ModelConfig.AvailableLanguages));
		});

		root.Add(generate);
		root.Add(exportVoice);
		root.Add(listVoices);
		return await root.Parse(args).InvokeAsync();
	}

	static async Task<int> RunAsync(
		ParseResult parse,
		CancellationToken ct,
		Func<ParseResult, ILogger, CancellationToken, Task> action
	)
	{
		using var loggerFactory = LoggerFactory.Create(b =>
			b.SetMinimumLevel(parse.GetValue(QuietOption) ? LogLevel.Warning : LogLevel.Information)
				.AddSimpleConsole(o => o.SingleLine = true)
		);
		var logger = loggerFactory.CreateLogger("pocket-tts");
		try
		{
			await action(parse, logger, ct);
			return 0;
		}
		catch (OperationCanceledException)
		{
			return 130;
		}
		catch (Exception ex)
		{
			Console.Error.WriteLine($"[ERROR] {ex.Message}");
			return 1;
		}
	}

	static async Task<TtsModel> LoadModelAsync(
		ParseResult parse,
		ILogger logger,
		CancellationToken ct,
		bool quantize
	)
	{
		TtsModel.MaxThreads = parse.GetValue(ThreadsOption);
		var configPath = parse.GetValue(ConfigOption);
		var config =
			configPath != null
				? ModelConfig.FromFile(configPath)
				: ModelConfig.FromLanguage(parse.GetValue(LanguageOption)!);
		logger.LogInformation("Loading model {Model}...", configPath ?? config.Language);
		return await TtsModel.LoadAsync(
			config,
			new LoadOptions { Quantize = quantize },
			logger: logger,
			ct: ct
		);
	}

	static async Task GenerateAsync(ParseResult parse, ILogger logger, CancellationToken ct)
	{
		var model = await LoadModelAsync(parse, logger, ct, parse.GetValue(QuantizeOption));
		var language = model.Config.Language;
		var voiceName = parse.GetValue(VoiceOption) ?? DefaultVoice(model);
		var text = parse.GetValue(TextOption) ?? Voices.DefaultTextFor(language);
		var output = parse.GetValue(OutputOption)!;

		var voice = await model.LoadVoiceAsync(
			voiceName,
			LoadAudio,
			truncate: parse.GetValue(TruncateOption),
			ct: ct
		);
		var options = new GenerationOptions
		{
			Temperature = parse.GetValue(TemperatureOption),
			EosThreshold = parse.GetValue(EosThresholdOption),
			FramesAfterEos = parse.GetValue(FramesAfterEosOption),
			DecodeSteps = parse.GetValue(DecodeStepsOption),
			MaxTokensPerChunk = parse.GetValue(MaxTokensOption),
			TeacherForcePreviousChunk = parse.GetValue(TeacherForceOption),
			NoiseClamp = parse.GetValue(NoiseClampOption),
			Seed = parse.GetValue(SeedOption),
		};

		logger.LogInformation("Generating with voice {Voice}: \"{Text}\"", voiceName, text);
		var sw = Stopwatch.StartNew();
		long samples = 0;
		async IAsyncEnumerable<float[]> Counting()
		{
			await foreach (var chunk in model.GenerateAsync(text, voice, options, ct))
			{
				samples += chunk.Length;
				yield return chunk;
			}
		}
		var format = output.EndsWith(".ogg", StringComparison.OrdinalIgnoreCase)
			? AudioFormat.Vorbis
			: AudioFormat.Wav;
		await AudioIo.SaveAsync(output, Counting(), format, ct);
		var seconds = (double)samples / model.SampleRate;
		logger.LogInformation(
			"Generated {Audio:F2} s of audio in {Elapsed:F2} s ({Rtf:F2}x real time), saved to {Output}",
			seconds,
			sw.Elapsed.TotalSeconds,
			seconds / sw.Elapsed.TotalSeconds,
			output
		);
	}

	static async Task ExportVoiceAsync(ParseResult parse, ILogger logger, CancellationToken ct)
	{
		// Like upstream, export with full-precision weights so the state is valid for any load.
		var model = await LoadModelAsync(parse, logger, ct, quantize: false);
		var audio = parse.GetValue(AudioArgument)!;
		var output = parse.GetValue(VoiceOutputArgument)!;
		var voice = await model.LoadVoiceAsync(audio, LoadAudio, truncate: true, ct: ct);
		voice.Save(output);
		logger.LogInformation(
			"Voice state ({Length} positions) saved to {Output}",
			voice.Length,
			output
		);
	}

	static string DefaultVoice(TtsModel model) =>
		model.Config.Language != null
			? Voices.DefaultVoiceFor(model.Config.Language)
			: Voices.PredefinedOrigins[Voices.DefaultVoiceFallback];

	static float[] LoadAudio(string path) => AudioIo.LoadAndResample(path);
}
