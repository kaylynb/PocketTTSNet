using System.Reflection;
using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace PocketTTSNet;

/// <summary>
/// Writes a flow-LM <see cref="IoBindingState"/> to a compact <c>.safetensors</c> voice file
/// using the same flat-key schema that HuggingFace <c>kyutai/pocket-tts</c> ships for
/// predefined voices. <see cref="VoiceLoader"/> can re-import the output via
/// <see cref="IoBindingState.ImportFromSafetensors"/>.
/// </summary>
/// <remarks>
/// <para>
/// Each transformer layer contributes three entries to the manifest: <c>cache</c>, <c>current_end</c>,
/// and <c>step</c>. The on-disk format omits <c>step</c> (the reader derives it from
/// <c>current_end.shape[0]</c> via <c>_derive_step</c>) and truncates <c>cache</c> from the
/// manifest's fixed <c>[2, 1, 1000, 16, 64]</c> capacity to the populated prefix
/// <c>[2, 1, N, 16, 64]</c>, where <c>N</c> is the layer's current step. <c>current_end</c>
/// is written as a length-<c>N</c> float32 zeros array — its content is irrelevant; only its
/// length matters for step derivation.
/// </para>
/// <para>
/// For a ~6s voice reference (N≈126) this produces a ~6 MB file vs the ~50 MB that writing the
/// full manifest-shape caches would yield — an 8× reduction, plus round-trip compatibility
/// with the HF alba/azelma/etc. voice files.
/// </para>
/// </remarks>
public static class SafeTensorsVoiceWriter
{
	public static void Write(
		string path,
		IoBindingState state,
		IReadOnlyList<StateEntry> flowLmStateManifest
	)
	{
		ArgumentNullException.ThrowIfNull(path);
		ArgumentNullException.ThrowIfNull(state);
		ArgumentNullException.ThrowIfNull(flowLmStateManifest);

		// Clone first to materialize the live state (which lives in _lastResults OrtValues, not
		// in the still-manifest-initialized _stateBuffers) into the clone's buffers.
		using var materialized = state.Clone();

		// Pass 1: read each module's step value to know how many frames are populated.
		var stepPerModule = new Dictionary<string, long>();
		foreach (var entry in flowLmStateManifest)
		{
			if (entry.Key != "step")
				continue;
			var stepBuf = ReadTypedBuffer<long>(materialized, entry);
			if (stepBuf is { Length: > 0 })
				stepPerModule[entry.Module] = stepBuf[0];
		}

		// Pass 2: write cache (truncated) and current_end (length marker) per module.
		var tensors = new Dictionary<string, SafeTensorData>();
		foreach (var entry in flowLmStateManifest)
		{
			switch (entry.Key)
			{
				case "step":
					// Omitted on disk; derived from current_end.shape[0] on read.
					continue;

				case "current_end":
				{
					var n = (int)stepPerModule.GetValueOrDefault(entry.Module, 0);
					if (n == 0)
						continue;
					tensors[entry.Path] = new SafeTensorData("F32", [n], new byte[n * 4]);
					continue;
				}

				case "cache":
				{
					var n = (int)stepPerModule.GetValueOrDefault(entry.Module, 0);
					if (n == 0)
						continue;
					var fullBuf = ReadTypedBuffer<float>(materialized, entry);
					if (fullBuf == null)
						continue;

					// Source layout: [2, 1, 1000, 16, 64] C-order. Strides:
					//   batch stride = 1000 * 16 * 64 = 1024000
					//   frame stride = 16 * 64 = 1024
					// Truncate to [2, 1, N, 16, 64]: copy N frames per batch.
					var frameSize = entry.Shape[3] * entry.Shape[4]; // 16 * 64 = 1024
					var batchStride = entry.Shape[2] * frameSize; // 1000 * 1024 = 1024000
					var truncBatchStride = n * frameSize; // N * 1024
					var truncCount = entry.Shape[0] * truncBatchStride; // 2 * N * 1024
					var truncBytes = new byte[truncCount * sizeof(float)];

					for (var batch = 0; batch < entry.Shape[0]; ++batch)
					{
						var srcOffset = batch * batchStride;
						var dstOffset = batch * truncBatchStride;
						Buffer.BlockCopy(
							fullBuf,
							srcOffset * sizeof(float),
							truncBytes,
							dstOffset * sizeof(float),
							truncBatchStride * sizeof(float)
						);
					}

					var truncShape = new int[]
					{
						entry.Shape[0],
						entry.Shape[1],
						n,
						entry.Shape[3],
						entry.Shape[4],
					};
					tensors[entry.Path] = new SafeTensorData("F32", truncShape, truncBytes);
					continue;
				}
			}
		}

		SafeTensors.Save(path, tensors);
	}

	private static T[]? ReadTypedBuffer<T>(IoBindingState state, StateEntry entry)
		where T : unmanaged
	{
		var bf =
			typeof(IoBindingState)
				.GetField("_stateBuffers", BindingFlags.NonPublic | BindingFlags.Instance)!
				.GetValue(state) as Dictionary<string, IOrtValueBuffer>;
		if (bf == null || !bf.TryGetValue(entry.InputName, out var buffer))
			return null;
		if (buffer is not OrtValueBuffer<T> typed)
			return null;
		return typed.Buffer;
	}
}
