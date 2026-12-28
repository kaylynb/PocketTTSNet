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

	/// <summary>
	/// Linear layers under this store keep weights that are exactly bfloat16 in that format when
	/// the CPU supports the bf16 kernel (see <see cref="Numerics.GemmBf16"/>).
	/// </summary>
	public bool PreferBf16 { get; private init; }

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
		new(_file, _prefix + name + ".", _root ?? this) { PreferBf16 = PreferBf16 };

	public WeightStore WithBf16(bool enabled = true) =>
		new(_file, _prefix, _root ?? this) { PreferBf16 = enabled };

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
