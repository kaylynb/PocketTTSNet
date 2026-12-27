using System.CommandLine;
using Microsoft.Extensions.Logging;

namespace PocketTTSNet.Cli;

class Program
{
	static readonly Option<string> TextOption = new("--text")
	{
		Description = "Text to synthesize",
		Required = true,
	};

	static readonly Option<string> VoiceOption = new("--voice")
	{
		Description =
			"Voice to use: a predefined name (e.g. 'alba'), a .safetensors path, "
			+ "or a WAV/audio path to live-encode",
		Required = true,
	};

	static readonly Option<string?> BundleDirOption = new("--bundle-dir")
	{
		Description =
			"Directory containing per-language v2 ONNX bundles (with onnx/<language>/bundle.json). "
			+ "Defaults to the kyutai layout under the bundled models, "
			+ "or set POCKETTTS_BUNDLE_DIR.",
	};

	static readonly Option<string> LanguageOption = new("--language")
	{
		Description = "Bundle/language to load (default 'english' → 'english_2026-04')",
		DefaultValueFactory = _ => "english",
	};

	static readonly Option<string> PrecisionOption = new("--precision")
	{
		Description = "Model precision to load when available ('int8' or 'fp32')",
		DefaultValueFactory = _ => "int8",
	};

	static readonly Option<int?> SeedOption = new("--seed") { Description = "Random seed" };

	static readonly Option<float> TemperatureOption = new("--temperature")
	{
		Description = "Sampling temperature",
		DefaultValueFactory = _ => 0.7f,
	};

	static readonly Option<int> LsdStepsOption = new("--lsd-steps")
	{
		Description = "Flow integration sub-steps",
		DefaultValueFactory = _ => 1,
	};

	static readonly Option<string> OutputOption = new("--output")
	{
		Description = "Output WAV path",
		DefaultValueFactory = _ => "output.wav",
	};

	static readonly Option<string> InputAudioOption = new("--input")
	{
		Description = "Path to input audio file (for export-voice)",
		Required = true,
	};

	static readonly Option<string> OutputVoiceOption = new("--output")
	{
		Description = "Path to output .safetensors voice file (for export-voice)",
		Required = true,
	};

	static PocketTtsConfig CreateConfig(
		string? bundleDir,
		string language,
		string precision,
		float temperature = 0.7f,
		int lsdSteps = 1
	)
	{
		bundleDir ??= Environment.GetEnvironmentVariable("POCKETTTS_BUNDLE_DIR");
		var config = new PocketTtsConfig
		{
			Temperature = temperature,
			LsdSteps = lsdSteps,
			Precision = precision,
			Language = language,
		};
		if (!string.IsNullOrEmpty(bundleDir))
		{
			config.BundleRoot = Path.GetFullPath(bundleDir);
			// VoiceRoot defaults to BundleRoot; mirrors HF kyutai/pocket-tts layout when mirrored.
			config.VoiceRoot = config.BundleRoot;
		}
		return config;
	}

	static ILoggerFactory CreateLoggerFactory() =>
		LoggerFactory.Create(b => b.SetMinimumLevel(LogLevel.Information).AddConsole());

	static void RunWithErrorHandling(Action action)
	{
		try
		{
			action();
		}
		catch (Exception ex)
		{
			Console.Error.WriteLine($"[ERROR] {ex.Message}");
			Environment.Exit(1);
		}
	}

	static async Task RunWithErrorHandlingAsync(Func<Task> action)
	{
		try
		{
			await action();
		}
		catch (Exception ex)
		{
			Console.Error.WriteLine($"[ERROR] {ex.Message}");
			Environment.Exit(1);
		}
	}

	static async Task<int> Main(string[] args)
	{
		var rootCommand = new RootCommand("PocketTts v2 - ONNX CLI");

		// --- Generate Command ---
		var generateCommand = new Command("generate", "Generate speech from text")
		{
			TextOption,
			VoiceOption,
			OutputOption,
			BundleDirOption,
			LanguageOption,
			PrecisionOption,
			TemperatureOption,
			LsdStepsOption,
			SeedOption,
		};

		generateCommand.SetAction(parseResult =>
			RunWithErrorHandlingAsync(async () =>
			{
				var config = CreateConfig(
					parseResult.GetValue(BundleDirOption),
					parseResult.GetValue(LanguageOption)!,
					parseResult.GetValue(PrecisionOption)!,
					parseResult.GetValue(TemperatureOption),
					parseResult.GetValue(LsdStepsOption)
				);
				using var loggerFactory = CreateLoggerFactory();
				using var app = new PocketTtsApp(config, loggerFactory);
				using var voiceState = app.LoadVoice(parseResult.GetValue(VoiceOption)!);
				await app.GenerateToFile(
					parseResult.GetValue(TextOption)!,
					voiceState,
					parseResult.GetValue(OutputOption)!,
					parseResult.GetValue(SeedOption)
				);
			})
		);

		// --- Export-Voice Command ---
		var exportCommand = new Command(
			"export-voice",
			"Live-encode an audio reference into a .safetensors voice file"
		)
		{
			InputAudioOption,
			OutputVoiceOption,
			BundleDirOption,
			LanguageOption,
			PrecisionOption,
		};

		exportCommand.SetAction(parseResult =>
			RunWithErrorHandling(() =>
			{
				var config = CreateConfig(
					parseResult.GetValue(BundleDirOption),
					parseResult.GetValue(LanguageOption)!,
					parseResult.GetValue(PrecisionOption)!
				);
				using var loggerFactory = CreateLoggerFactory();
				using var app = new PocketTtsApp(config, loggerFactory);
				app.ExportVoice(
					parseResult.GetValue(InputAudioOption)!,
					parseResult.GetValue(OutputVoiceOption)!
				);
			})
		);

		rootCommand.Add(generateCommand);
		rootCommand.Add(exportCommand);

		return await rootCommand.Parse(args).InvokeAsync();
	}
}
