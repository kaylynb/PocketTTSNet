using System.Diagnostics;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using PocketTTSNet.Audio;
using PocketTTSNet.Util;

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

	/// <summary>
	/// Load voice embeddings from a .voice cache file or generate from audio file.
	/// </summary>
	private float[] LoadVoiceEmbeddings(string voicePath)
	{
		if (voicePath.EndsWith(".voice", StringComparison.OrdinalIgnoreCase))
		{
			_logger.LogInformation("Loading cached voice from {Path}...", voicePath);
			return VoiceState.Load(voicePath).Embeddings;
		}

		_logger.LogInformation("Extracting embeddings from {Path}...", voicePath);
		var audio = AudioIo.LoadAndResample(voicePath);
		return Engine.EncodeVoice(audio);
	}

	private async IAsyncEnumerable<float[]> GenerateStream(
		string text,
		string voicePath,
		int? seed = null,
		int maxFrames = 500
	)
	{
		ArgumentException.ThrowIfNullOrWhiteSpace(text);
		ArgumentException.ThrowIfNullOrWhiteSpace(voicePath);

		_logger.LogInformation("Generating (streaming)...");
		var voiceEmbeddings = LoadVoiceEmbeddings(voicePath);

		await foreach (var chunk in Engine.Generate(text, voiceEmbeddings, maxFrames, seed))
		{
			yield return chunk;
		}
	}

	public async Task GenerateToFile(
		string text,
		string voicePath,
		string outputPath,
		int? seed = null,
		int maxFrames = 500
	)
	{
		ArgumentException.ThrowIfNullOrWhiteSpace(text);
		ArgumentException.ThrowIfNullOrWhiteSpace(voicePath);
		ArgumentException.ThrowIfNullOrWhiteSpace(outputPath);

		_logger.LogInformation("PocketTts v1.0 - GenerateToFile");
		_logger.LogInformation("Models: {ModelRoot}", _config.ModelRoot);
		_logger.LogInformation("Input Text: \"{Text}\"", text);
		_logger.LogInformation("Voice: {VoicePath}", voicePath);
		_logger.LogInformation("Generating (streaming to file)...");

		var sw = Stopwatch.StartNew();
		long sampleCount = 0;

		async IAsyncEnumerable<float[]> CountingStream()
		{
			await foreach (var chunk in GenerateStream(text, voicePath, seed, maxFrames))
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

	public void ExportVoice(string inputAudioPath, string outputVoicePath)
	{
		ArgumentException.ThrowIfNullOrWhiteSpace(inputAudioPath);
		ArgumentException.ThrowIfNullOrWhiteSpace(outputVoicePath);

		_logger.LogInformation("Extracting embeddings from {Path}...", inputAudioPath);
		var audio = AudioIo.LoadAndResample(inputAudioPath);
		var embeddings = Engine.EncodeVoice(audio);

		var frames = embeddings.Length / ModelConstants.EmbeddingDim;
		var state = new VoiceState(embeddings, frames);
		state.Save(outputVoicePath);

		_logger.LogInformation(
			"Voice exported successfully to {OutputPath} ({Frames} frames).",
			outputVoicePath,
			frames
		);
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
