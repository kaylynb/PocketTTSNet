using System.CommandLine;
using Microsoft.Extensions.Logging;

namespace PocketTTSNet.Cli;

class Program
{
	// Shared options
	static readonly Option<string> TextOption = new("--text")
	{
		Description = "Text to synthesize",
		Required = true,
	};

	static readonly Option<string> VoiceOption = new("--voice")
	{
		Description = "Path to voice prompt WAV or cached .voice file",
		Required = true,
	};

	static readonly Option<string?> ModelDirOption = new("--model-dir")
	{
		Description = "Path to model directory",
	};

	static readonly Option<int?> SeedOption = new("--seed") { Description = "Random seed" };

	static readonly Option<float> TemperatureOption = new("--temperature")
	{
		Description = "Generation temperature",
		DefaultValueFactory = _ => 0.7f,
	};

	static readonly Option<string> OutputOption = new("--output")
	{
		Description = "Output WAV path",
		DefaultValueFactory = _ => "output.wav",
	};

	static readonly Option<string> InputAudioOption = new("--input")
	{
		Description = "Path to input audio file",
		Required = true,
	};

	static readonly Option<string> OutputVoiceOption = new("--output")
	{
		Description = "Path to output .voice file",
		Required = true,
	};

	static PocketTtsConfig CreateConfig(string? modelDir, float temperature = 0.7f)
	{
		var config = new PocketTtsConfig { Temperature = temperature };
		if (modelDir != null)
			config.ModelRoot = Path.GetFullPath(modelDir);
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
			Console.WriteLine($"[ERROR] {ex.Message}");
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
			Console.WriteLine($"[ERROR] {ex.Message}");
			Environment.Exit(1);
		}
	}

	static async Task<int> Main(string[] args)
	{
		var rootCommand = new RootCommand("PocketTts - Lightweight TTS CLI");

		// --- Generate Command ---
		var generateCommand = new Command("generate", "Generate speech from text")
		{
			TextOption,
			VoiceOption,
			OutputOption,
			ModelDirOption,
			TemperatureOption,
			SeedOption,
		};

		generateCommand.SetAction(parseResult =>
			RunWithErrorHandlingAsync(async () =>
			{
				var config = CreateConfig(
					parseResult.GetValue(ModelDirOption),
					parseResult.GetValue(TemperatureOption)
				);
				using var loggerFactory = CreateLoggerFactory();
				using var app = new PocketTtsApp(config, loggerFactory);

				await app.GenerateToFile(
					parseResult.GetValue(TextOption)!,
					parseResult.GetValue(VoiceOption)!,
					parseResult.GetValue(OutputOption)!,
					parseResult.GetValue(SeedOption)
				);
			})
		);

		// --- Export-Voice Command ---
		var exportCommand = new Command("export-voice", "Export a WAV file to a cached .voice file")
		{
			InputAudioOption,
			OutputVoiceOption,
			ModelDirOption,
		};

		exportCommand.SetAction(parseResult =>
			RunWithErrorHandling(() =>
			{
				var config = CreateConfig(parseResult.GetValue(ModelDirOption));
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
