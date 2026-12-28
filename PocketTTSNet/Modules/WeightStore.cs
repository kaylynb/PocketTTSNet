namespace PocketTTSNet.Modules;

/// <summary>
/// Weights of a model loaded from safetensors, converted to float32. Lookups are by the module
/// paths of the upstream PyTorch model; <see cref="AssertAllUsed"/> checks that loading was strict.
/// </summary>
internal sealed class WeightStore
{
	private readonly SafeTensors _file;
	private readonly HashSet<string> _used = [];
	private readonly string _prefix;
	private readonly WeightStore? _root;

	/// <summary>How linear layers under this store keep their weights.</summary>
	public WeightFormat Format { get; private init; }

	public WeightStore(SafeTensors file)
		: this(file, "", null) { }

	private WeightStore(SafeTensors file, string prefix, WeightStore? root)
	{
		_file = file;
		_prefix = prefix;
		_root = root;
	}

	private HashSet<string> Used => _root?._used ?? _used;

	public WeightStore Sub(string name) =>
		new(_file, _prefix + name + ".", _root ?? this) { Format = Format };

	public WeightStore WithFormat(WeightFormat format) =>
		new(_file, _prefix, _root ?? this) { Format = format };

	public bool Has(string name) => _file.Contains(_prefix + name);

	public int[] Shape(string name) => _file.Entries[_prefix + name].Shape;

	public float[] Get(string name, params int[] expectedShape)
	{
		var key = _prefix + name;
		if (!_file.Contains(key))
			throw new InvalidDataException($"Missing weight '{key}'.");
		var shape = _file.Entries[key].Shape;
		if (expectedShape.Length > 0 && !shape.SequenceEqual(expectedShape))
			throw new InvalidDataException(
				$"Weight '{key}' has shape [{string.Join(", ", shape)}], expected [{string.Join(", ", expectedShape)}]."
			);
		Used.Add(key);
		return _file.ReadAsFloat32(key);
	}

	public float[]? GetOptional(string name, params int[] expectedShape) =>
		Has(name) ? Get(name, expectedShape) : null;

	/// <summary>Throws when the file holds weights that no module consumed.</summary>
	public void AssertAllUsed(Func<string, bool>? ignore = null)
	{
		var unused = _file
			.Keys.Where(k => k.StartsWith(_prefix, StringComparison.Ordinal))
			.Where(k => !Used.Contains(k) && !(ignore?.Invoke(k) ?? false))
			.Order()
			.ToList();
		if (unused.Count > 0)
			throw new InvalidDataException(
				$"{unused.Count} weights were not used, e.g. {string.Join(", ", unused.Take(5))}. "
					+ "The config probably does not match the weights."
			);
	}
}

/// <summary>Storage of linear layer weights.</summary>
internal enum WeightFormat
{
	/// <summary>float32.</summary>
	Float32,

	/// <summary>bfloat16 when the weights are exactly bfloat16 and the CPU has the kernel, else float32.</summary>
	Bf16,

	/// <summary>int8 with per-channel scales and dynamically quantized activations.</summary>
	Int8,
}
