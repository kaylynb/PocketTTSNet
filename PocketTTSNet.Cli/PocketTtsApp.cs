using System.Diagnostics;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.ML.OnnxRuntime.Tensors;
using PocketTTSNet;
using PocketTTSNet.Audio;

namespace PocketTTSNet.Cli;

public sealed class PocketTtsApp : IDisposable
{
	private readonly PocketTtsConfig _config;
	private readonly ILoggerFactory _loggerFactory;
	private readonly ILogger<PocketTtsApp> _logger;
	private TtsEngine? _engine;
	private bool _isDisposed;

	public PocketTtsApp(PocketTtsConfig config, ILoggerFactory? loggerFactory = null)
	{
		ArgumentNullException.ThrowIfNull(config);
		_config = config;
		_loggerFactory = loggerFactory ?? new NullLoggerFactory();
		_logger = _loggerFactory.CreateLogger<PocketTtsApp>();
		_config.Validate();
	}

	private TtsEngine Engine =>
		_engine ??= new TtsEngine(_config, logger: _loggerFactory.CreateLogger<TtsEngine>());

	public void SetAudioLoader() => Engine.SetAudioLoader(path => AudioIo.LoadAndResample(path));

	/// <summary>
	/// Load a voice from a predefined name, a <c>.safetensors</c> path, or an audio file
	/// (live-encode). Caller owns the returned state; dispose after generation completes.
	/// </summary>
	public IoBindingState LoadVoice(string voiceSpec)
	{
		ArgumentException.ThrowIfNullOrWhiteSpace(voiceSpec);
		// Ensure the audio loader is wired so the live-encode path can decode WAV files. This
		// is idempotent — repeated calls just overwrite the delegate.
		SetAudioLoader();
		_logger.LogInformation(
			"Loading voice '{Voice}' (language={Lang})...",
			voiceSpec,
			_config.Language
		);
		return Engine.VoiceLoader.Load(voiceSpec);
	}

	public async Task GenerateToFile(
		string text,
		IoBindingState voiceState,
		string outputPath,
		int? seed = null,
		int maxFrames = 0
	)
	{
		ArgumentException.ThrowIfNullOrWhiteSpace(text);
		ArgumentException.ThrowIfNullOrWhiteSpace(outputPath);
		ArgumentNullException.ThrowIfNull(voiceState);

		_logger.LogInformation("PocketTts v2 - GenerateToFile");
		_logger.LogInformation("Bundle: {BundlePath}", _config.BundlePath ?? _config.ModelRoot);
		_logger.LogInformation(
			"Language: {Lang} Precision: {Precision}",
			_config.Language,
			_config.Precision
		);
		_logger.LogInformation("Input Text: \"{Text}\"", text);
		_logger.LogInformation("Generating (streaming to file)...");

		var sw = Stopwatch.StartNew();
		long sampleCount = 0;

		async IAsyncEnumerable<float[]> CountingStream()
		{
			await foreach (var chunk in Engine.Generate(text, voiceState, maxFrames, seed))
			{
				sampleCount += chunk.Length;
				yield return chunk;
			}
		}

		await AudioIo.SaveAsync(outputPath, CountingStream());
		sw.Stop();

		_logger.LogInformation(
			"Generated {SampleCount} samples in {Duration:F2}s",
			sampleCount,
			sw.Elapsed.TotalSeconds
		);
		_logger.LogInformation("Saved to {OutputPath}", outputPath);
	}

	/// <summary>
	/// Live-encode <paramref name="inputAudioPath"/> into a complete v2 voice prompt state
	/// (post-conditioning KV cache) and persist it to a <c>.safetensors</c> file at
	/// <paramref name="outputVoicePath"/>. The output is consumable by <see cref="LoadVoice"/>
	/// via the <c>.safetensors</c> path.
	/// </summary>
	public void ExportVoice(string inputAudioPath, string outputVoicePath)
	{
		ArgumentException.ThrowIfNullOrWhiteSpace(inputAudioPath);
		ArgumentException.ThrowIfNullOrWhiteSpace(outputVoicePath);

		SetAudioLoader();
		_logger.LogInformation("Live-encoding voice from {Input}...", inputAudioPath);
		var audio = AudioIo.LoadAndResample(inputAudioPath);
		using var voiceState = Engine.VoiceLoader.LiveEncodeFromSamples(audio);

		SafeTensorsVoiceWriter.Write(outputVoicePath, voiceState, _config.FlowLmStateManifest);
		_logger.LogInformation("Voice exported to {Path}", outputVoicePath);
	}

	public void Dispose()
	{
		if (_isDisposed)
			return;

		_engine?.Dispose();
		_engine = null;
		_loggerFactory.Dispose();
		_isDisposed = true;
	}
}
