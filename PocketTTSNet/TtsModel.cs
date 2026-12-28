using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Threading.Channels;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using PocketTTSNet.Modules;
using PocketTTSNet.Text;

namespace PocketTTSNet;

/// <summary>How a model is loaded.</summary>
public sealed record LoadOptions
{
	/// <summary>
	/// Dynamic int8 quantization of the flow LM transformer (attention and feed-forward layers),
	/// as upstream's <c>--quantize</c>: int8 weights with per-channel scales, activations quantized
	/// per row on each step. A quarter of the float32 memory for those layers and faster steps;
	/// output differs slightly from the unquantized model.
	/// </summary>
	public bool Quantize { get; init; }

	/// <summary>
	/// Keep flow LM weights that are bfloat16 in the checkpoints in that format instead of
	/// float32: identical results, half the memory and memory traffic (CPUs with AVX2 and FMA).
	/// </summary>
	public bool Bf16Weights { get; init; } = true;
}

/// <summary>Sampling options of one generation. Unset values come from the model config.</summary>
public sealed record GenerationOptions
{
	/// <summary>Sampling temperature (variance of the noise). Defaults to the config's (0.3).</summary>
	public float? Temperature { get; init; }

	/// <summary>EOS logit threshold. Defaults to the config's (-4).</summary>
	public float? EosThreshold { get; init; }

	/// <summary>Frames generated after EOS. Defaults to the config's, else a guess from the text length.</summary>
	public int? FramesAfterEos { get; init; }

	/// <summary>Steps of the sampler head (LSD / flow matching).</summary>
	public int DecodeSteps { get; init; } = 1;

	/// <summary>
	/// Long texts are generated in chunks of at most this many tokens. Defaults to 50, or 25
	/// when <see cref="TeacherForcePreviousChunk"/> is set.
	/// </summary>
	public int? MaxTokensPerChunk { get; init; }

	/// <summary>
	/// Generates each chunk after the first as a continuation of the previous chunk: it is
	/// conditioned on the previous chunk's text and generated latents (teacher-forced), and its
	/// audio decoder is warmed up on the end of the previous chunk. Defaults to false.
	/// </summary>
	public bool TeacherForcePreviousChunk { get; init; }

	/// <summary>Truncates the noise to [-clamp, clamp] when set.</summary>
	public float? NoiseClamp { get; init; }

	/// <summary>Seed of the default noise source.</summary>
	public int? Seed { get; init; }

	/// <summary>Replaces the default noise source.</summary>
	public INoiseSource? Noise { get; init; }
}

/// <summary>
/// Kyutai Pocket TTS in pure C#: the flow LM and the Mimi codec, loaded from the upstream
/// safetensors and configs. Thread-safe: concurrent generations each use their own state.
/// </summary>
public sealed class TtsModel
{
	private const double TokensPerSecondEstimate = 3.0;
	private const double GenSecondsPadding = 2.0;
	private const int MinFramesBeforeEos = 6;
	private const int MaxTokensPerChunkDefault = 50;
	private const int MaxTokensPerChunkTeacherForced = 25;
	private const int DecoderWarmupFrames = 12;
	private const double MaxVoicePromptSeconds = 30.0;

	private readonly ILogger _logger;
	internal FlowLmModel FlowLm { get; }
	internal MimiModel Mimi { get; }
	private readonly int[] _cacheIndices;

	public ModelConfig Config { get; }
	public ITextTokenizer Tokenizer { get; }
	public TextOptions TextOptions { get; }
	public int SampleRate => Mimi.SampleRate;
	public int FrameSize => Mimi.FrameSize;

	/// <summary>False when only the weights without voice cloning could be loaded.</summary>
	public bool HasVoiceCloning { get; }

	/// <summary>The options the model was loaded with.</summary>
	public LoadOptions Options { get; }

	/// <summary>Threads used by the matrix kernels, process-wide; 0 means all cores.</summary>
	public static int MaxThreads
	{
		get => Numerics.Gemm.MaxThreads;
		set => Numerics.Gemm.MaxThreads = value;
	}

	private TtsModel(
		ModelConfig config,
		SafeTensors weights,
		ITextTokenizer tokenizer,
		bool hasVoiceCloning,
		LoadOptions options,
		ILogger? logger
	)
	{
		_logger = logger ?? NullLogger.Instance;
		Config = config;
		Options = options;
		Tokenizer = tokenizer;
		TextOptions = TextOptions.FromConfig(config);
		HasVoiceCloning = hasVoiceCloning;
		if (tokenizer.VocabSize != config.FlowLm.LookupTable.NBins)
			throw new InvalidDataException(
				$"Tokenizer has vocab size {tokenizer.VocabSize} but n_bins is {config.FlowLm.LookupTable.NBins}."
			);
		var store = new WeightStore(weights);
		Mimi = new MimiModel(store.Sub("mimi"), config.Mimi);
		var speakerDim = config.Mimi.InnerDim ?? config.Mimi.Seanet.Dimension;
		FlowLm = new FlowLmModel(
			store
				.Sub("flow_lm")
				.WithFormat(options.Bf16Weights ? WeightFormat.Bf16 : WeightFormat.Float32),
			config.FlowLm,
			config.Mimi.Quantizer.Dimension,
			speakerDim,
			options.Quantize
		);
		store.AssertAllUsed();
		var probe = FlowLm.CreateState();
		var caches = FlowLm.Caches(probe).ToList();
		_cacheIndices = [.. caches.Select(c => Array.IndexOf(probe.States, c))];
	}

	/// <summary>Builds a model from local files.</summary>
	public static TtsModel Load(
		ModelConfig config,
		string weightsPath,
		string tokenizerPath,
		bool hasVoiceCloning = true,
		ILogger? logger = null,
		LoadOptions? options = null
	)
	{
		var sw = Stopwatch.StartNew();
		using var weights = SafeTensors.Load(weightsPath);
		var tokenizer = TextTokenizers.Load(tokenizerPath, config.FlowLm.LookupTable.Tokenizer);
		var model = new TtsModel(
			config,
			weights,
			tokenizer,
			hasVoiceCloning,
			options ?? new LoadOptions(),
			logger
		);
		model._logger.LogInformation(
			"Loaded model in {Ms} ms{Quantized}",
			sw.ElapsedMilliseconds,
			model.Options.Quantize ? " (int8 quantized)" : ""
		);
		return model;
	}

	/// <summary>
	/// Loads a released model by language (see <see cref="ModelConfig.AvailableLanguages"/>),
	/// downloading weights and tokenizer as needed. The weights with voice cloning are gated on
	/// Hugging Face; without access, the public weights are used and voice cloning is disabled.
	/// </summary>
	public static Task<TtsModel> LoadAsync(
		string language = "english",
		LoadOptions? options = null,
		ModelStore? store = null,
		ILogger? logger = null,
		CancellationToken ct = default
	) => LoadAsync(ModelConfig.FromLanguage(language), options, store, logger, ct);

	public static async Task<TtsModel> LoadAsync(
		ModelConfig config,
		LoadOptions? options = null,
		ModelStore? store = null,
		ILogger? logger = null,
		CancellationToken ct = default
	)
	{
		store ??= new ModelStore();
		logger ??= NullLogger.Instance;
		if (config.WeightsPath == null)
			throw new InvalidDataException("The config has no weights_path.");
		string weights;
		var hasVoiceCloning = true;
		try
		{
			weights = await store.ResolveAsync(config.WeightsPath, ct).ConfigureAwait(false);
		}
		catch (ModelAccessException) when (config.WeightsPathWithoutVoiceCloning != null)
		{
			logger.LogWarning(
				"No access to the weights with voice cloning ({Path}); using the ones without. Accept the terms at "
					+ "https://huggingface.co/kyutai/pocket-tts and set HF_TOKEN to clone voices from audio.",
				config.WeightsPath
			);
			hasVoiceCloning = false;
			weights = await store
				.ResolveAsync(config.WeightsPathWithoutVoiceCloning, ct)
				.ConfigureAwait(false);
		}
		var tokenizer = await store
			.ResolveAsync(config.FlowLm.LookupTable.TokenizerPath, ct)
			.ConfigureAwait(false);
		return await Task.Run(
				() => Load(config, weights, tokenizer, hasVoiceCloning, logger, options),
				ct
			)
			.ConfigureAwait(false);
	}

	// ----------------------------------------------------------------------------------------
	// Voices

	/// <summary>Reads a voice state written by <see cref="VoiceState.Save"/> or upstream <c>export-voice</c>.</summary>
	public VoiceState ImportVoice(string path)
	{
		using var file = SafeTensors.Load(path);
		return VoiceState.Load(file, FlowLm.CreateState(), _cacheIndices, path);
	}

	/// <summary>
	/// Builds a voice state from mono audio at <see cref="SampleRate"/>: the prompt is cut to end
	/// on a short pause, encoded with Mimi and fed to the flow LM. With <paramref name="truncate"/>,
	/// only the first 30 seconds of audio are used.
	/// </summary>
	public VoiceState CreateVoice(ReadOnlySpan<float> audio, bool truncate = false)
	{
		if (!HasVoiceCloning)
			throw new InvalidOperationException(
				"Voice cloning needs the gated weights (https://huggingface.co/kyutai/pocket-tts): accept the terms "
					+ "and set HF_TOKEN, or use a predefined voice."
			);
		return CreateVoiceUnchecked(audio, truncate);
	}

	internal VoiceState CreateVoiceUnchecked(ReadOnlySpan<float> audio, bool truncate = false)
	{
		var sw = Stopwatch.StartNew();
		var prompt = truncate
			? AudioPrompt.Truncate(audio, SampleRate, MaxVoicePromptSeconds)
			: audio;
		if (prompt.Length < audio.Length)
			_logger.LogInformation(
				"Audio truncated to the first {Seconds} seconds ({Samples} samples)",
				MaxVoicePromptSeconds,
				prompt.Length
			);
		prompt = AudioPrompt.EndOnPause(prompt, SampleRate);
		var latents = Mimi.Encode(prompt, out var frames);
		var state = PromptVoiceLatents(latents, frames);
		_logger.LogInformation(
			"Encoded a {Frames}-frame voice prompt in {Ms} ms",
			frames,
			sw.ElapsedMilliseconds
		);
		return state;
	}

	internal VoiceState PromptVoiceLatents(ReadOnlySpan<float> latents, int frames)
	{
		var state = FlowLm.CreateState();
		using var cond = FlowLm.VoiceConditioning(latents, frames);
		FlowLm.Prompt(cond, state);
		return new VoiceState(state, _cacheIndices);
	}

	/// <summary>
	/// Resolves a voice: a predefined name (<see cref="Voices.PredefinedOrigins"/>), a voice-state
	/// <c>.safetensors</c> (local, <c>hf://</c> or URL), or an audio file to clone, decoded to mono
	/// at <see cref="SampleRate"/> by <paramref name="audioLoader"/>.
	/// </summary>
	public async Task<VoiceState> LoadVoiceAsync(
		string voice,
		Func<string, float[]>? audioLoader = null,
		bool truncate = false,
		ModelStore? store = null,
		CancellationToken ct = default
	)
	{
		store ??= new ModelStore();
		if (Voices.IsPredefined(voice) && !File.Exists(voice))
		{
			if (Config.Language == null)
				throw new InvalidOperationException(
					"Predefined voices need a model loaded by language; pass an audio file instead."
				);
			var path = await store
				.ResolveAsync(Voices.PredefinedVoiceSource(Config.Language, voice), ct)
				.ConfigureAwait(false);
			return ImportVoice(path);
		}
		if (ModelStore.PathOf(voice).EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
			return ImportVoice(await store.ResolveAsync(voice, ct).ConfigureAwait(false));
		if (audioLoader == null)
			throw new InvalidOperationException(
				$"No audio loader to read the voice prompt '{voice}'."
			);
		if (!HasVoiceCloning)
			throw new InvalidOperationException(
				"Voice cloning needs the gated weights (https://huggingface.co/kyutai/pocket-tts): accept the terms "
					+ $"and set HF_TOKEN, or use a predefined voice ({string.Join(", ", Voices.PredefinedOrigins.Keys)})."
			);
		var local = await store.ResolveAsync(voice, ct).ConfigureAwait(false);
		var audio = audioLoader(local);
		return await Task.Run(() => CreateVoice(audio, truncate), ct).ConfigureAwait(false);
	}

	// ----------------------------------------------------------------------------------------
	// Generation

	/// <summary>Splits text into the chunks generated one at a time.</summary>
	public List<string> SplitText(string text, int maxTokens = MaxTokensPerChunkDefault) =>
		TextChunking.SplitIntoBestSentences(Tokenizer, text, maxTokens, TextOptions);

	/// <summary>Generates the whole audio of <paramref name="text"/>.</summary>
	public float[] Generate(
		string text,
		VoiceState voice,
		GenerationOptions? options = null,
		CancellationToken ct = default
	)
	{
		var chunks = new List<float[]>();
		foreach (var chunk in GenerateStream(text, voice, options, ct))
			chunks.Add(chunk);
		return [.. chunks.SelectMany(c => c)];
	}

	/// <summary>Streams the audio of <paramref name="text"/> as it is decoded.</summary>
	public async IAsyncEnumerable<float[]> GenerateAsync(
		string text,
		VoiceState voice,
		GenerationOptions? options = null,
		[EnumeratorCancellation] CancellationToken ct = default
	)
	{
		options ??= new GenerationOptions();
		var noise = options.Noise ?? new GaussianNoise(options.Seed);
		var maxTokens = options.MaxTokensPerChunk
			?? (
				options.TeacherForcePreviousChunk
					? MaxTokensPerChunkTeacherForced
					: MaxTokensPerChunkDefault
			);
		string? previousChunk = null;
		List<float[]>? previousLatents = null;
		foreach (var chunk in SplitText(text, maxTokens))
		{
			var forced =
				options.TeacherForcePreviousChunk
				&& previousChunk != null
				&& previousLatents is { Count: > 0 }
					? previousLatents
					: null;
			var textToPrepare = forced != null ? $"{previousChunk} {chunk}" : chunk;
			var (prepared, _) = TextChunking.PrepareTextPrompt(textToPrepare, TextOptions);
			// The EOS delay guess depends on the current chunk only.
			var (_, guess) = TextChunking.PrepareTextPrompt(chunk, TextOptions);
			var framesAfterEos = options.FramesAfterEos
				?? Config.ModelRecommendedFramesAfterEos
				?? guess + 2;
			List<float[]>? generated = options.TeacherForcePreviousChunk ? [] : null;
			await foreach (
				var audio in GenerateChunkAsync(
						prepared,
						voice,
						options,
						noise,
						framesAfterEos,
						forced,
						generated,
						ct
					)
					.ConfigureAwait(false)
			)
				yield return audio;
			if (options.TeacherForcePreviousChunk)
			{
				previousChunk = chunk;
				previousLatents = generated;
			}
		}
	}

	/// <summary>Synchronous <see cref="GenerateAsync"/>.</summary>
	public IEnumerable<float[]> GenerateStream(
		string text,
		VoiceState voice,
		GenerationOptions? options = null,
		CancellationToken ct = default
	)
	{
		var enumerator = GenerateAsync(text, voice, options, ct).GetAsyncEnumerator(ct);
		try
		{
			while (enumerator.MoveNextAsync().AsTask().GetAwaiter().GetResult())
				yield return enumerator.Current;
		}
		finally
		{
			enumerator.DisposeAsync().AsTask().GetAwaiter().GetResult();
		}
	}

	internal int EstimateMaxGenLen(int tokenCount) =>
		(int)
			Math.Ceiling(
				(tokenCount / TokensPerSecondEstimate + GenSecondsPadding) * Mimi.FrameRate
			);

	private async IAsyncEnumerable<float[]> GenerateChunkAsync(
		string prepared,
		VoiceState voice,
		GenerationOptions options,
		INoiseSource noise,
		int framesAfterEos,
		IReadOnlyList<float[]>? forcedLatents,
		List<float[]>? generatedLatents,
		[EnumeratorCancellation] CancellationToken ct
	)
	{
		var latents = Channel.CreateUnbounded<float[]>(
			new UnboundedChannelOptions { SingleReader = true, SingleWriter = true }
		);
		var audio = Channel.CreateUnbounded<float[]>(
			new UnboundedChannelOptions { SingleReader = true, SingleWriter = true }
		);
		using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
		var token = cts.Token;

		var generator = Task.Run(
			() =>
			{
				try
				{
					GenerateLatents(
						prepared,
						voice,
						options,
						noise,
						framesAfterEos,
						latents.Writer,
						token,
						forcedLatents,
						generatedLatents
					);
					latents.Writer.TryComplete();
				}
				catch (Exception e)
				{
					latents.Writer.TryComplete(e);
				}
			},
			token
		);
		var decoder = Task.Run(
			async () =>
			{
				try
				{
					await DecodeLatentsAsync(latents.Reader, audio.Writer, token, forcedLatents)
						.ConfigureAwait(false);
					audio.Writer.TryComplete();
				}
				catch (Exception e)
				{
					audio.Writer.TryComplete(e);
				}
			},
			token
		);

		try
		{
			await foreach (var chunk in audio.Reader.ReadAllAsync(ct).ConfigureAwait(false))
				yield return chunk;
		}
		finally
		{
			cts.Cancel();
			try
			{
				await Task.WhenAll(generator, decoder).ConfigureAwait(false);
			}
			catch (OperationCanceledException) { }
		}
	}

	internal void GenerateLatents(
		string prepared,
		VoiceState voice,
		GenerationOptions options,
		INoiseSource noise,
		int framesAfterEos,
		ChannelWriter<float[]> output,
		CancellationToken ct,
		IReadOnlyList<float[]>? forcedLatents = null,
		List<float[]>? generatedLatents = null
	)
	{
		var temperature = options.Temperature ?? Config.DefaultTemperature;
		var eosThreshold = options.EosThreshold ?? Config.DefaultEosThreshold;
		var state = voice.CloneState();
		var tokens = Tokenizer.Encode(prepared);
		var maxGenLen = EstimateMaxGenLen(tokens.Count);
		var nForced = forcedLatents?.Count ?? 0;

		var sw = Stopwatch.StartNew();
		using (var cond = FlowLm.EmbedTokens(tokens))
			FlowLm.Prompt(cond, state, nForced > 0 ? forcedLatents : null);
		_logger.LogDebug(
			"Prompted {Tokens} tokens and {Forced} forced frames in {Ms} ms",
			tokens.Count,
			nForced,
			sw.ElapsedMilliseconds
		);

		var std = MathF.Sqrt(temperature);
		var latent = new float[FlowLm.LatentDim];
		if (nForced > 0)
			forcedLatents![nForced - 1].CopyTo(latent, 0);
		else
			Array.Fill(latent, float.NaN);
		int? eosStep = null;
		var step = 0;
		sw.Restart();
		for (; step < maxGenLen; step++)
		{
			ct.ThrowIfCancellationRequested();
			var backbone = FlowLm.Step(latent, state, out var eosLogit);
			if (eosLogit > eosThreshold && eosStep == null && step >= MinFramesBeforeEos)
				eosStep = step;
			if (eosStep != null && step >= eosStep + framesAfterEos)
				break;
			var z = new float[FlowLm.LatentDim];
			FillNoise(noise, z, std, options.NoiseClamp);
			latent = FlowLm.Sample(backbone, z, options.DecodeSteps);
			generatedLatents?.Add(latent);
			output.TryWrite(latent);
		}
		if (eosStep == null)
			_logger.LogWarning(
				"Maximum generation length reached without EOS, this very often indicates an error."
			);
		if (step > 0)
			_logger.LogDebug(
				"Generated {Steps} frames, {Ms:F1} ms per frame",
				step,
				sw.Elapsed.TotalMilliseconds / step
			);
	}

	private static void FillNoise(INoiseSource noise, float[] z, float std, float? clamp)
	{
		noise.Fill(z, std);
		if (clamp is not { } c)
			return;
		// Truncated normal: redraw out-of-range values.
		Span<float> one = stackalloc float[1];
		for (var i = 0; i < z.Length; i++)
		{
			while (z[i] < -c || z[i] > c)
			{
				noise.Fill(one, std);
				z[i] = one[0];
			}
		}
	}

	internal async Task DecodeLatentsAsync(
		ChannelReader<float[]> latents,
		ChannelWriter<float[]> audio,
		CancellationToken ct,
		IReadOnlyList<float[]>? warmupLatents = null
	)
	{
		var state = Mimi.CreateDecoderState();
		var fadeIn = SampleRate / 200;
		var first = true;
		if (warmupLatents is { Count: > 0 })
		{
			// Continue the previous chunk's decoder state without emitting the warmup audio.
			var start = Math.Max(0, warmupLatents.Count - DecoderWarmupFrames);
			var warmup = new List<float[]>(warmupLatents.Count - start);
			for (var i = start; i < warmupLatents.Count; i++)
				warmup.Add(warmupLatents[i]);
			var warmInput = DenormalizeLatents(warmup);
			ct.ThrowIfCancellationRequested();
			Mimi.Decode(warmInput, warmup.Count, state);
			first = false;
		}
		var batch = new List<float[]>();
		while (await latents.WaitToReadAsync(ct).ConfigureAwait(false))
		{
			batch.Clear();
			while (latents.TryRead(out var l))
				batch.Add(l);
			if (batch.Count == 0)
				continue;
			var input = DenormalizeLatents(batch);
			var samples = Mimi.Decode(input, batch.Count, state);
			if (first)
			{
				ApplyFadeIn(samples, fadeIn);
				first = false;
			}
			audio.TryWrite(samples);
		}
	}

	internal float[] DenormalizeLatents(IReadOnlyList<float[]> latents)
	{
		var ldim = FlowLm.LatentDim;
		var input = new float[latents.Count * ldim];
		for (var i = 0; i < latents.Count; i++)
		for (var d = 0; d < ldim; d++)
			input[i * ldim + d] = latents[i][d] * FlowLm.EmbStd[d] + FlowLm.EmbMean[d];
		return input;
	}

	/// <summary>Multiplies the first samples by <c>linspace(0, 1, n)</c>, as upstream does on a fresh decoder state.</summary>
	internal static void ApplyFadeIn(float[] samples, int n)
	{
		var count = Math.Min(n, samples.Length);
		for (var i = 0; i < count; i++)
			samples[i] *= n == 1 ? 0f : (float)i / (n - 1);
	}
}
