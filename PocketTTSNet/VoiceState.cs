using PocketTTSNet.Modules;

namespace PocketTTSNet;

/// <summary>
/// The flow LM state after a voice prompt: what generation starts from. Immutable once built;
/// every generation works on its own copy, so one voice can serve concurrent requests.
/// Saved and loaded in upstream's voice-state safetensors format (<c>export-voice</c>).
/// </summary>
public sealed class VoiceState
{
	internal StreamState State { get; }
	private readonly int[] _cacheIndices;

	internal VoiceState(StreamState state, int[] cacheIndices)
	{
		State = state;
		_cacheIndices = cacheIndices;
	}

	/// <summary>Number of positions (BOS and voice frames) held.</summary>
	public int Length => Cache(0).Offset;

	internal KvCache Cache(int layer) => State.Get<KvCache>(_cacheIndices[layer]);

	internal StreamState CloneState() => State.Clone();

	/// <summary>Writes the state as <c>transformer.layers.{i}.self_attn/{cache,offset,pad}</c>.</summary>
	public void Save(string path)
	{
		var tensors = new Dictionary<string, SafeTensorData>();
		for (var i = 0; i < _cacheIndices.Length; i++)
		{
			var cache = Cache(i);
			var t = cache.Count;
			var stride = cache.Heads * cache.HeadDim;
			var data = new byte[2 * t * stride * sizeof(float)];
			Buffer.BlockCopy(cache.Keys, 0, data, 0, t * stride * sizeof(float));
			Buffer.BlockCopy(
				cache.Values,
				0,
				data,
				t * stride * sizeof(float),
				t * stride * sizeof(float)
			);
			var prefix = $"transformer.layers.{i}.self_attn";
			tensors[$"{prefix}/cache"] = new SafeTensorData(
				"F32",
				[2, 1, t, cache.Heads, cache.HeadDim],
				data
			);
			tensors[$"{prefix}/offset"] = new SafeTensorData(
				"I64",
				[1],
				BitConverter.GetBytes((long)cache.Offset)
			);
			tensors[$"{prefix}/pad"] = new SafeTensorData("I64", [1], BitConverter.GetBytes(0L));
		}
		SafeTensors.Save(path, tensors);
	}

	internal static VoiceState Load(
		SafeTensors file,
		StreamState fresh,
		int[] cacheIndices,
		string source
	)
	{
		var error =
			$"{source} is not a voice state of this model (a voice state only works with the model that exported it, re-export it)";
		var expected = Enumerable
			.Range(0, cacheIndices.Length)
			.Select(i => $"transformer.layers.{i}.self_attn")
			.ToHashSet();
		var modules = file.Keys.Select(k => k[..Math.Max(0, k.LastIndexOf('/'))]).ToHashSet();
		if (!modules.SetEquals(expected))
			throw new InvalidDataException(error);
		for (var i = 0; i < cacheIndices.Length; i++)
		{
			var prefix = $"transformer.layers.{i}.self_attn";
			var cache = fresh.Get<KvCache>(cacheIndices[i]);
			var shape = file.Entries[$"{prefix}/cache"].Shape;
			if (
				shape.Length != 5
				|| shape[0] != 2
				|| shape[1] != 1
				|| shape[3] != cache.Heads
				|| shape[4] != cache.HeadDim
			)
				throw new InvalidDataException(
					$"{error}: {prefix}/cache has shape [{string.Join(", ", shape)}]."
				);
			var t = shape[2];
			var offset = t;
			if (file.Contains($"{prefix}/offset"))
				offset = (int)file.ReadInt64($"{prefix}/offset")[0];
			if (offset > t)
				throw new InvalidDataException(
					$"{error}: offset {offset} exceeds the {t} cached positions."
				);
			var data = file.ReadAsFloat32($"{prefix}/cache");
			var half = t * cache.Heads * cache.HeadDim;
			cache.Load(data.AsSpan(0, half), data.AsSpan(half, half), offset);
		}
		return new VoiceState(fresh, cacheIndices);
	}
}
