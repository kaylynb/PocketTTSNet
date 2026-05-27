using System.Runtime.CompilerServices;
using Microsoft.ML.OnnxRuntime;

namespace PocketTTSNet;

public sealed class MimiRunner(InferenceSession decoderSession) : IDisposable
{
	private readonly IoBindingState _state = new(decoderSession);
	private bool _disposed;

	private readonly OrtValueBuffer<float> _latentBuffer = new();

	public async IAsyncEnumerable<float[]> Decode(
		IAsyncEnumerable<float[]> latents,
		int chunkSize,
		[EnumeratorCancellation] CancellationToken cancellationToken = default
	)
	{
		_state.Reset();
		List<float[]> buffer = [];

		await foreach (
			var frame in latents.WithCancellation(cancellationToken).ConfigureAwait(false)
		)
		{
			buffer.Add(frame);

			if (buffer.Count >= chunkSize)
			{
				yield return DecodeChunk(buffer);
				buffer.Clear();
			}
		}

		if (buffer.Count > 0)
			yield return DecodeChunk(buffer);
	}

	private float[] DecodeChunk(List<float[]> frames)
	{
		var numFrames = frames.Count;
		long[] dims = [1, numFrames, ModelConstants.LatentDim];
		_latentBuffer.UpdateShape(dims, exactSize: false);

		for (var i = 0; i < numFrames; ++i)
			Array.Copy(
				frames[i],
				0,
				_latentBuffer.Buffer,
				i * ModelConstants.LatentDim,
				ModelConstants.LatentDim
			);

		string[] inputNames = ["latent"];
		OrtValue[] inputValues = [_latentBuffer.Value];
		string[] outputNames = ["audio_frame"];

		var results = _state.Run(inputNames, inputValues, outputNames);
		var audioChunk = results[0].GetTensorDataAsSpan<float>().ToArray();

		return audioChunk;
	}

	public void Dispose()
	{
		if (!_disposed)
		{
			_state.Dispose();
			_latentBuffer.Dispose();

			_disposed = true;
		}
	}
}
