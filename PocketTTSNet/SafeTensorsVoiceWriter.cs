using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace PocketTTSNet;

/// <summary>
/// Writes a flow-LM <see cref="IoBindingState"/> back to a <c>.safetensors</c> file using the
/// flat <c>{module}/{key}</c> key schema that <see cref="VoiceLoader"/> can re-import. Inverse
/// of <see cref="IoBindingState.ImportFromSafetensors"/>.
/// </summary>
public static class SafeTensorsVoiceWriter
{
	/// <summary>
	/// Persist every manifest-listed state buffer to <paramref name="path"/> under
	/// <c>{module}/{key}</c> flat names. Buffers whose dtype isn't float32/int64/bool are
	/// skipped; manifest entries with empty shapes (e.g. <c>[0]</c>) are written as length-0
	/// tensors so the round-trip is exact.
	/// </summary>
	public static void Write(
		string path,
		IoBindingState state,
		IReadOnlyList<StateEntry> flowLmStateManifest
	)
	{
		ArgumentNullException.ThrowIfNull(path);
		ArgumentNullException.ThrowIfNull(state);
		ArgumentNullException.ThrowIfNull(flowLmStateManifest);

		var tensors = new Dictionary<string, SafeTensorData>();
		// Use Clone() to materialize the effective (post-run) state into the clone's buffers:
		// after a conditioning pass the live state lives in _lastResults OrtValues, while the
		// source's _stateBuffers are still manifest-initialized (NaN/empty). Clone's first run
		// is fed by its buffers, so reading the clone guarantees the on-disk serialisation sees
		// the populated voice state, not the sentinel fills.
		using var materialized = state.Clone();
		foreach (var entry in flowLmStateManifest)
		{
			var (dtype, bytes) = ReadStateBuffer(materialized, entry);
			if (bytes == null)
				continue;

			tensors[entry.Path] = new SafeTensorData(dtype, [.. entry.Shape], bytes);
		}

		SafeTensors.Save(path, tensors);
	}

	private static (string dtype, byte[]? bytes) ReadStateBuffer(IoBindingState state, StateEntry entry)
	{
		var bf = typeof(IoBindingState)
			.GetField(
				"_stateBuffers",
				System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance
			)!
			.GetValue(state) as System.Collections.Generic.Dictionary<string, IOrtValueBuffer>;
		if (bf == null || !bf.TryGetValue(entry.InputName, out var buffer))
			return (entry.Dtype, null);

		return entry.ElementType switch
		{
			TensorElementType.Float =>
				("F32", ToBytes(((OrtValueBuffer<float>)buffer).Buffer)),
			TensorElementType.Int64 =>
				("I64", ToBytes(((OrtValueBuffer<long>)buffer).Buffer)),
			TensorElementType.Bool =>
				("BOOL", BoolToBytes(((OrtValueBuffer<bool>)buffer).Buffer)),
			_ => (entry.Dtype, null),
		};
	}

	private static byte[] ToBytes<T>(T[] buffer)
		where T : unmanaged
	{
		var bytes = new byte[buffer.Length * Marshal.SizeOf<T>()];
		Buffer.BlockCopy(buffer, 0, bytes, 0, bytes.Length);
		return bytes;
	}

	private static byte[] BoolToBytes(bool[] buffer)
	{
		var bytes = new byte[buffer.Length];
		for (var i = 0; i < buffer.Length; ++i)
			bytes[i] = buffer[i] ? (byte)1 : (byte)0;
		return bytes;
	}
}