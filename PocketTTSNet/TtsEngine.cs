using System.Runtime.CompilerServices;
using System.Threading.Channels;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace PocketTTSNet;

public sealed class TtsEngine : IDisposable
{
	private readonly PocketTtsConfig _config;
	private readonly ILogger<TtsEngine> _logger;
	private readonly SessionOptions _sessionOptions;
	private bool _disposed;
	private const int FrameSize = 1920;

	// Session Properties
	private InferenceSession TextConditioner { get; }
	private InferenceSession MimiEncoder { get; }
	private InferenceSession FlowMain { get; }
	private InferenceSession FlowStep { get; }
	private InferenceSession MimiDecoder { get; }

	// Pipeline Components
	private PocketTokenizer Tokenizer { get; }
	private TextChunker Chunker { get; }

	public TtsEngine(PocketTtsConfig config, ILogger<TtsEngine>? logger = null)
	{
		_config = config;
		_logger = logger ?? NullLogger<TtsEngine>.Instance;
		_config.Validate();

		Tokenizer = new PocketTokenizer(config.TokenizerPath);
		Chunker = new TextChunker(Tokenizer, config.MaxChunkTokens);

		_logger.LogInformation("Loading ONNX models...");

		var baseOptions = new SessionOptions
		{
			GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
			ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
			IntraOpNumThreads = 1,
			InterOpNumThreads = 1,
		};

		var decoderOptions = new SessionOptions
		{
			GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
			ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
			IntraOpNumThreads = 2,
			InterOpNumThreads = 1,
		};

		TextConditioner = new InferenceSession(config.TextConditionerPath, baseOptions);
		MimiEncoder = new InferenceSession(config.MimiEncoderPath, baseOptions);
		FlowMain = new InferenceSession(config.FlowMainPath, baseOptions);
		FlowStep = new InferenceSession(config.FlowStepPath, baseOptions);
		MimiDecoder = new InferenceSession(config.MimiDecoderPath, decoderOptions);

		_sessionOptions = baseOptions;

		_logger.LogInformation("All models loaded.");
	}

	/// <summary>
	/// Encodes raw audio samples into voice embeddings.
	/// Audio should be mono, 24kHz sample rate.
	/// </summary>
	public float[] EncodeVoice(float[] audioSamples)
	{
		var padded = PadToFrameSize(audioSamples);
		var tensor = new DenseTensor<float>(padded, [1, 1, padded.Length]);

		NamedOnnxValue[] inputs = [NamedOnnxValue.CreateFromTensor("audio", tensor)];

		using var results = MimiEncoder.Run(inputs);

		return [.. results[0].AsTensor<float>()];
	}

	private static float[] PadToFrameSize(float[] audio, int frameSize = FrameSize)
	{
		var remainder = audio.Length % frameSize;
		if (remainder == 0)
			return audio;

		var padLength = frameSize - remainder;
		var padded = new float[audio.Length + padLength];
		audio.CopyTo(padded, 0);
		return padded;
	}

	public async IAsyncEnumerable<float[]> Generate(
		string text,
		float[] voiceEmbeddings,
		int maxFrames = 500,
		int? seed = null,
		[EnumeratorCancellation] CancellationToken cancellationToken = default
	)
	{
		foreach (var tokens in Chunker.ChunkText(text))
		{
			await foreach (
				var chunk in GenerateFromTokens(
						tokens,
						voiceEmbeddings,
						maxFrames,
						seed,
						cancellationToken
					)
					.ConfigureAwait(false)
			)
			{
				yield return chunk;
			}
		}
	}

	private async IAsyncEnumerable<float[]> GenerateFromTokens(
		long[] tokens,
		float[] voiceEmbeddings,
		int maxFrames = 500,
		int? seed = null,
		[EnumeratorCancellation] CancellationToken cancellationToken = default
	)
	{
		var actualSeed = seed ?? Random.Shared.Next();
		_logger.LogInformation("Generating with seed {Seed}", actualSeed);

		// Per-chunk frames_after_eos heuristic mirroring pocket_tts_onnx.py:
		//   guess = words <= 4 ? 3 : 1
		//   effective_frames_after_eos = model_recommended ?? (guess + 2)
		// The manifest-recommended path is handled inside the runner; here we provide
		// the guess+2 fallback when no explicit / manifest value applies.
		int? framesAfterEos = null;
		if (_config.ModelRecommendedFramesAfterEos is null)
		{
			var chunkText = Tokenizer.Decode(tokens);
			var wordCount = chunkText.Split(
				[' '],
				StringSplitOptions.RemoveEmptyEntries
			).Length;
			var guess = wordCount <= 4 ? 3 : 1;
			framesAfterEos = guess + 2;
		}

		using var runner = new FlowLmRunner(
			FlowMain,
			FlowStep,
			TextConditioner,
			_config,
			actualSeed
		);
		using var mimiRunner = new MimiRunner(MimiDecoder, _config);

		using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);

		var latentsChannel = Channel.CreateBounded<float[]>(
			new BoundedChannelOptions(50)
			{
				SingleReader = true,
				SingleWriter = true,
				FullMode = BoundedChannelFullMode.Wait,
			}
		);

		var producerTask = Task.Run(
			async () =>
			{
				try
				{
					foreach (
						var latent in runner.GenerateLatents(
							tokens,
							voiceEmbeddings,
							maxFrames,
							framesAfterEos,
							linkedCts.Token
						)
					)
					{
						await latentsChannel
							.Writer.WriteAsync(latent, linkedCts.Token)
							.ConfigureAwait(false);
					}
					latentsChannel.Writer.TryComplete();
				}
				catch (OperationCanceledException)
				{
					latentsChannel.Writer.TryComplete();
				}
				catch (Exception ex)
				{
					latentsChannel.Writer.TryComplete(ex);
				}
			},
			linkedCts.Token
		);

		try
		{
			await foreach (
				var audioChunk in mimiRunner
					.Decode(
						latentsChannel.Reader.ReadAllAsync(linkedCts.Token),
						_config.DecodeChunkSize,
						cancellationToken: linkedCts.Token
					)
					.ConfigureAwait(false)
			)
			{
				yield return audioChunk;
			}
		}
		finally
		{
			linkedCts.Cancel();
			latentsChannel.Writer.TryComplete();

			// Drain any pending items so a blocked WriteAsync can unblock and observe cancellation.
			while (latentsChannel.Reader.TryRead(out _)) { }

			try
			{
				await producerTask.ConfigureAwait(false);
			}
			catch (OperationCanceledException) { }
			catch (ChannelClosedException) { }
		}
	}

	public void Dispose()
	{
		if (_disposed)
			return;

		MimiDecoder.Dispose();
		FlowStep.Dispose();
		FlowMain.Dispose();
		MimiEncoder.Dispose();
		TextConditioner.Dispose();
		_sessionOptions.Dispose();

		_disposed = true;
	}
}
