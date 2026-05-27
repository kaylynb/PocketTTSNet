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

	public IEnumerable<float[]> GenerateLatents(
		long[] tokenIds,
		float[] voiceEmbeddings,
		int maxFrames,
		CancellationToken cancellationToken = default
	)
	{
		var state = InitializeState();

		if (voiceEmbeddings.Length > 0)
		{
			FeedConditioning(
				new DenseTensor<float>(
					voiceEmbeddings,
					[
						1,
						voiceEmbeddings.Length / ModelConstants.EmbeddingDim,
						ModelConstants.EmbeddingDim,
					]
				),
				state
			);
		}

		{
			using var embeddings = GenerateTextEmbeddings(textConditionerSession, tokenIds);

			FeedConditioning(embeddings[0].AsTensor<float>(), state);
		}

		var currLatent = new float[ModelConstants.LatentDim];
		Array.Fill(currLatent, float.NaN);

		int? eosStep = null;

		// Pre-allocate pools
		InitBufferPools();

		// Pre-generate noise for all frames
		var totalNoiseCount = maxFrames * ModelConstants.LatentDim;
		var allNoise = new float[totalNoiseCount];
		PreGenerateNoise(allNoise, config.Temperature);

		for (var step = 0; step < maxFrames; ++step)
		{
			cancellationToken.ThrowIfCancellationRequested();
			var results = RunMainSession(currLatent, state);

			var eosLogit = results[1].GetTensorDataAsSpan<float>()[0];

			if (eosLogit > config.EosThreshold && eosStep == null)
				eosStep = step;

			if (eosStep != null && step >= eosStep + config.PostEosFrames)
			{
				yield break;
			}

			// Slice noise for this frame
			var noiseOffset = step * ModelConstants.LatentDim;
			Array.Copy(allNoise, noiseOffset, _xBuffer.Buffer, 0, ModelConstants.LatentDim);

			RunFlowStep(results[0]);

			// Copy refined latent for next AR step and yield
			var latent = new float[ModelConstants.LatentDim];
			Array.Copy(_xBuffer.Buffer, latent, ModelConstants.LatentDim);

			yield return latent;
			currLatent = latent;
		}
	}

	private static IReadOnlyList<OrtValue> RunMainSession(float[] currLatent, IoBindingState state)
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

	private IoBindingState InitializeState()
	{
		_state?.Dispose();
		_state = new IoBindingState(mainSession);
		return _state;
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

			for (var k = 0; k < ModelConstants.LatentDim; ++k)
			{
				_xBuffer.Buffer[k] += flowOut[k] * dt;
			}
		}
	}

	private static void FeedConditioning(Tensor<float> embeddings, IoBindingState state)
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
			[1, 0, ModelConstants.LatentDim]
		);

		string[] inputNames = ["text_embeddings", "sequence"];
		OrtValue[] inputValues = [embInput, seqInput];

		state.Run(inputNames, inputValues, []);
	}

	private void InitBufferPools()
	{
		_sBuffer.UpdateShape([1, 1]);
		_tBuffer.UpdateShape([1, 1]);
		_xBuffer.UpdateShape([1, ModelConstants.LatentDim]);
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
		_state?.Dispose();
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
