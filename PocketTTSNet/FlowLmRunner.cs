using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace PocketTTSNet;

public sealed class FlowLmRunner(
	InferenceSession mainSession,
	InferenceSession stepSession,
	InferenceSession textConditionerSession,
	PocketTtsConfig config,
	int? seed = null
) : IDisposable
{
	private static readonly string[] MainInputNames = ["sequence", "text_embeddings"];
	private static readonly string[] MainOutputNames = ["conditioning", "eos_logit"];
	private static readonly string[] FlowInputNames = ["c", "s", "t", "x"];

	private readonly Random _rng = seed.HasValue ? new Random(seed.Value) : new Random();
	private readonly RunOptions _runOptions = new();

	private IoBindingState? _state;
	private string[]? _flowOutputNames;
	private bool _disposed;

	// Buffer Pools
	private readonly OrtValueBuffer<float> _sBuffer = new();
	private readonly OrtValueBuffer<float> _tBuffer = new();
	private readonly OrtValueBuffer<float> _xBuffer = new();

	/// <summary>
	/// Token-constants pulled from the active bundle (or sensible v1 fallbacks when no bundle).
	/// </summary>
	private int LatentDim => config.LatentDim;

	private int ConditioningDim => config.ConditioningDim;

	/// <summary>
	/// Generate latents for a single text chunk, starting from a voice-state whose KV cache is
	/// already populated (either by <see cref="VoiceLoader"/> pre-baked import or live-encode
	/// conditioning). The text-conditioning pass runs in-place on the cloned state, then the AR
	/// loop yields one latent frame at a time until EOS+post-EOS or <paramref name="maxFrames"/>.
	/// </summary>
	/// <param name="voiceState">Ready flow-LM state (caller-owned; cloned per chunk by
	/// <see cref="TtsEngine"/>). The runner does NOT take ownership — caller disposes via
	/// <c>using</c>.</param>
	public IEnumerable<float[]> GenerateLatents(
		long[] tokenIds,
		IoBindingState voiceState,
		int maxFrames,
		int? framesAfterEos = null,
		CancellationToken cancellationToken = default
	)
	{
		_state = voiceState;

		// Text conditioning pass: empty sequence + text embeddings. Mutates state in place.
		{
			using var embeddings = GenerateTextEmbeddings(textConditionerSession, tokenIds);
			FeedConditioning(embeddings[0].AsTensor<float>());
		}

		var currLatent = new float[LatentDim];
		Array.Fill(currLatent, float.NaN);

		int? eosStep = null;

		InitBufferPools();

		var effectiveMaxFrames =
			maxFrames > 0 ? maxFrames : EstimateMaxFrames(tokenIds.Length);
		var effectiveFramesAfterEos = ResolveFramesAfterEos(framesAfterEos);

		var totalNoiseCount = effectiveMaxFrames * LatentDim;
		var allNoise = new float[totalNoiseCount];
		PreGenerateNoise(allNoise, config.Temperature);

		for (var step = 0; step < effectiveMaxFrames; ++step)
		{
			cancellationToken.ThrowIfCancellationRequested();
			var results = RunMainSession(currLatent, _state!);

			// Positional output reads: result[0] = conditioning, result[1] = eos_logit.
			var eosLogit = results[1].GetTensorDataAsSpan<float>()[0];

			if (eosLogit > config.EosThreshold && eosStep == null)
				eosStep = step;

			if (eosStep != null && step >= eosStep + effectiveFramesAfterEos)
			{
				yield break;
			}

			var noiseOffset = step * LatentDim;
			Array.Copy(allNoise, noiseOffset, _xBuffer.Buffer, 0, LatentDim);

			RunFlowStep(results[0]);

			var latent = new float[LatentDim];
			Array.Copy(_xBuffer.Buffer, latent, LatentDim);

			yield return latent;
			currLatent = latent;
		}
	}

	/// <summary>
	/// Run the voice-conditioning pass: empty sequence + voice embeddings (BOS-prepended per
	/// <see cref="PocketTtsConfig.InsertBosBeforeVoice"/>) → returns a fresh
	/// <see cref="IoBindingState"/> whose KV cache is populated with voice context. Used by
	/// <see cref="VoiceLoader.LiveEncodeFromEmbeddings(float[])"/>; not invoked per chunk.
	/// </summary>
	public IoBindingState ConditionWithVoice(float[] voiceEmbeddings)
	{
		var state = CreateFreshFlowState();
		var prepared = PrepareVoiceEmbeddings(voiceEmbeddings);
		FeedConditioning(
			new DenseTensor<float>(prepared, [1, prepared.Length / ConditioningDim, ConditioningDim])
		);
		return state;
	}

	private IoBindingState CreateFreshFlowState() =>
		config.FlowLmStateManifest.Count > 0
			? new IoBindingState(mainSession, config.FlowLmStateManifest)
			: new IoBindingState(mainSession);

	/// <summary>
	/// Prepend the BOS-before-voice latent to voice embeddings when the bundle configures
	/// <c>insert_bos_before_voice</c>. Mirrors <c>pocket_tts_onnx.py:269-270</c>:
	/// <c>embeddings = np.concatenate([self.bos_before_voice, embeddings], axis=1)</c>.
	/// </summary>
	private float[] PrepareVoiceEmbeddings(float[] voiceEmbeddings)
	{
		if (!config.InsertBosBeforeVoice || config.BosBeforeVoiceData is not { } bos)
			return voiceEmbeddings;

		if (voiceEmbeddings.Length % ConditioningDim != 0)
			throw new InvalidOperationException(
				$"Voice embeddings length {voiceEmbeddings.Length} not a multiple of conditioning dim {ConditioningDim}."
			);
		if (bos.Length != ConditioningDim)
			throw new InvalidOperationException(
				$"bos_before_voice.npy has {bos.Length} floats, expected {ConditioningDim}."
			);

		var voiceFrames = voiceEmbeddings.Length / ConditioningDim;
		var combined = new float[(voiceFrames + 1) * ConditioningDim];
		Array.Copy(bos, 0, combined, 0, ConditioningDim);
		Array.Copy(voiceEmbeddings, 0, combined, ConditioningDim, voiceEmbeddings.Length);
		return combined;
	}

	/// <summary>
	/// Manifest-recommended frames-after-EOS wins; otherwise fall back to a guess-based heuristic
	/// (guess + 2) computed from per-chunk word count. Mirrors
	/// <c>pocket_tts_onnx.py:</c> <c>frames_after_eos or (model_recommended_frames_after_eos or (guess + 2))</c>.
	/// The guess itself is supplied by the caller via <paramref name="framesAfterEos"/> (computed
	/// from the chunk's word count by <see cref="TtsEngine"/>).
	/// </summary>
	private int ResolveFramesAfterEos(int? framesAfterEos) =>
		framesAfterEos
		?? config.ModelRecommendedFramesAfterEos
		?? config.PostEosFrames;

	/// <summary>
	/// Estimate max generation length when no explicit limit is given.
	/// Mirrors <c>_estimate_max_gen_len</c>: <c>ceil((tokens/3.0 + 2.0) * frame_rate)</c>.
	/// </summary>
	private int EstimateMaxFrames(int tokenCount)
	{
		var genLenSec = tokenCount / 3.0 + 2.0;
		return (int)Math.Ceiling(genLenSec * config.FrameRate);
	}

	private static IReadOnlyList<OrtValue> RunMainSession(
		float[] currLatent,
		IoBindingState state
	)
	{
		using var seqInput = OrtValue.CreateTensorValueFromMemory<float>(
			OrtMemoryInfo.DefaultInstance,
			currLatent,
			[1, 1, ModelConstants.LatentDim]
		);
		using var textInput = OrtValue.CreateTensorValueFromMemory<float>(
			OrtMemoryInfo.DefaultInstance,
			new float[1],
			[1, 0, ModelConstants.EmbeddingDim]
		);

		OrtValue[] inputValues = [seqInput, textInput];

		var results = state.Run(MainInputNames, inputValues, MainOutputNames);

		return results;
	}

	private void RunFlowStep(OrtValue conditioning)
	{
		OrtValue[] flowInputValues = [conditioning, _sBuffer.Value, _tBuffer.Value, _xBuffer.Value];
		var flowOutputNames = _flowOutputNames ??= [.. stepSession.OutputMetadata.Keys];
		var dt = 1.0f / config.LsdSteps;

		for (var i = 0; i < config.LsdSteps; ++i)
		{
			_sBuffer.Buffer[0] = (float)i / config.LsdSteps;
			_tBuffer.Buffer[0] = (float)(i + 1) / config.LsdSteps;

			using var flowResults = stepSession.Run(
				_runOptions,
				FlowInputNames,
				flowInputValues,
				flowOutputNames
			);

			var flowOut = flowResults[0].GetTensorDataAsSpan<float>();

			for (var k = 0; k < LatentDim; ++k)
			{
				_xBuffer.Buffer[k] += flowOut[k] * dt;
			}
		}
	}

	private void FeedConditioning(Tensor<float> embeddings)
	{
		var embeddingTensor = embeddings switch
		{
			DenseTensor<float> x => x,
			_ => embeddings.ToDenseTensor(),
		};

		using var embInput = OrtValue.CreateTensorValueFromMemory(
			OrtMemoryInfo.DefaultInstance,
			embeddingTensor.Buffer,
			[.. embeddingTensor.Dimensions]
		);

		using var seqInput = OrtValue.CreateTensorValueFromMemory<float>(
			OrtMemoryInfo.DefaultInstance,
			new float[1],
			[1, 0, LatentDim]
		);

		string[] inputNames = ["text_embeddings", "sequence"];
		OrtValue[] inputValues = [embInput, seqInput];

		_state!.Run(inputNames, inputValues, []);
	}

	private void InitBufferPools()
	{
		_sBuffer.UpdateShape([1, 1]);
		_tBuffer.UpdateShape([1, 1]);
		_xBuffer.UpdateShape([1, LatentDim]);
	}

	private void PreGenerateNoise(float[] buffer, float temperature)
	{
		if (temperature <= 0)
			return;

		var stdDev = (float)Math.Sqrt(temperature);

		// Box-Muller transform
		for (var i = 0; i < buffer.Length; i += 2)
		{
			var u1 = 1.0 - _rng.NextDouble();
			var u2 = 1.0 - _rng.NextDouble();
			var radius = Math.Sqrt(-2.0 * Math.Log(u1));
			var theta = 2.0 * Math.PI * u2;

			buffer[i] = (float)(radius * Math.Cos(theta)) * stdDev;
			if (i + 1 < buffer.Length)
			{
				buffer[i + 1] = (float)(radius * Math.Sin(theta)) * stdDev;
			}
		}
	}

	public void Dispose()
	{
		if (_disposed)
			return;

		_runOptions.Dispose();
		// Note: _state is caller-owned (the cloned chunk state); we do NOT dispose it here.
		// Caller's using-block disposes it.
		_state = null;

		_sBuffer.Dispose();
		_tBuffer.Dispose();
		_xBuffer.Dispose();

		_disposed = true;
	}

	private static IDisposableReadOnlyCollection<DisposableNamedOnnxValue> GenerateTextEmbeddings(
		InferenceSession session,
		long[] tokenIds
	)
	{
		var tensor = new DenseTensor<long>(tokenIds, [1, tokenIds.Length]);

		NamedOnnxValue[] inputs = [NamedOnnxValue.CreateFromTensor("token_ids", tensor)];

		return session.Run(inputs);
	}
}