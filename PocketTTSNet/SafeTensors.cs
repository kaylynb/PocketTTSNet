using System.Text.Json;
using System.Text.Json.Serialization;

namespace PocketTTSNet;

/// <summary>
/// Minimal <c>.safetensors</c> reader/writer (flat <c>{module}/{key}</c> keys,
/// little-endian raw tensor data). Used for v2 voice prompt-state files. No external dependency.
/// </summary>
public sealed class SafeTensors : IDisposable
{
	private readonly Stream? _stream;
	private readonly Dictionary<string, SafeTensorEntry> _entries = [];
	private readonly byte[]? _ownedData;

	/// <summary>The <c>__metadata__</c> string map of the header, empty when absent.</summary>
	public IReadOnlyDictionary<string, string> Metadata { get; private init; } =
		new Dictionary<string, string>();

	public IReadOnlyDictionary<string, SafeTensorEntry> Entries => _entries;
	public IEnumerable<string> Keys => _entries.Keys;

	private SafeTensors(Stream stream, Dictionary<string, SafeTensorEntry> entries)
	{
		_stream = stream;
		_entries = entries;
	}

	private SafeTensors(byte[] data, Dictionary<string, SafeTensorEntry> entries)
	{
		_ownedData = data;
		_entries = entries;
	}

	/// <summary>Open and parse a safetensors file, memory-mapping the tensor data.</summary>
	public static SafeTensors Load(string path)
	{
		ArgumentNullException.ThrowIfNull(path);
		if (!File.Exists(path))
			throw new FileNotFoundException($"Safetensors file not found: {path}", path);

		var fs = File.OpenRead(path);
		try
		{
			return Parse(fs, ownedData: null);
		}
		catch
		{
			fs.Dispose();
			throw;
		}
	}

	/// <summary>Parse a safetensors payload from a seekable stream (e.g. a downloaded blob).</summary>
	public static SafeTensors Load(Stream stream)
	{
		ArgumentNullException.ThrowIfNull(stream);
		if (!stream.CanSeek)
			throw new ArgumentException("Stream must be seekable.", nameof(stream));

		// Materialize into memory; safetensors voice files are tiny.
		using var ms = new MemoryStream();
		stream.CopyTo(ms);
		var data = ms.ToArray();
		return Parse(new MemoryStream(data, writable: false), data);
	}

	private static SafeTensors Parse(Stream stream, byte[]? ownedData)
	{
		using var reader = new BinaryReader(stream, System.Text.Encoding.ASCII, leaveOpen: true);

		var headerLen = reader.ReadUInt64();
		if (headerLen > int.MaxValue)
			throw new InvalidDataException($"Safetensors header too large: {headerLen}");

		var headerBytes = reader.ReadBytes((int)headerLen);
		using var header = JsonDocument.Parse(headerBytes);

		var entries = new Dictionary<string, SafeTensorEntry>();
		Dictionary<string, string>? metadata = null;
		long dataStart = 8 + (long)headerLen;

		foreach (var property in header.RootElement.EnumerateObject())
		{
			var name = property.Name;
			var metaJson = property.Value;
			if (name == "__metadata__")
			{
				metadata = [];
				foreach (var m in metaJson.EnumerateObject())
					metadata[m.Name] = m.Value.GetString() ?? "";
				continue;
			}
			var dtype = "";
			int[] shape = [];
			long[] dataOffsets = new long[2];

			foreach (var prop in metaJson.EnumerateObject())
			{
				if (prop.NameEquals("dtype"))
					dtype = prop.Value.GetString() ?? "";
				else if (prop.NameEquals("shape"))
				{
					shape = prop.Value.EnumerateArray().Select(e => e.GetInt32()).ToArray();
				}
				else if (prop.NameEquals("data_offsets"))
				{
					var i = 0;
					foreach (var v in prop.Value.EnumerateArray())
						dataOffsets[i++] = v.GetInt64();
				}
			}

			var elemSize = SafeTensors.ElementSize(dtype);
			long count = 1;
			foreach (var d in shape)
				count *= d;

			long byteStart = dataStart + dataOffsets[0];
			long byteEnd = dataStart + dataOffsets[1];
			long byteLen = byteEnd - byteStart;

			if (byteLen != count * elemSize)
				throw new InvalidDataException(
					$"Safetensors tensor '{name}' has inconsistent size: shape={string.Join(',', shape)} dtype={dtype} bytes={byteLen}."
				);

			entries[name] = new SafeTensorEntry(name, dtype, shape, byteStart, (int)byteLen);
		}

		var result =
			ownedData != null
				? new SafeTensors(ownedData, entries)
				: new SafeTensors(stream, entries);
		return metadata != null ? new SafeTensors(result, metadata) : result;
	}

	private SafeTensors(SafeTensors other, Dictionary<string, string> metadata)
	{
		_stream = other._stream;
		_ownedData = other._ownedData;
		_entries = other._entries;
		Metadata = metadata;
	}

	public bool Contains(string name) => _entries.ContainsKey(name);

	/// <summary>Read a floating-point tensor (F32, F16, BF16 or F64) as float32.</summary>
	public float[] ReadAsFloat32(string name)
	{
		var e = GetEntryOrThrow(name);
		var bytes = ReadBytes(name);
		switch (e.Dtype)
		{
			case "F32":
			{
				var floats = new float[bytes.Length / 4];
				Buffer.BlockCopy(bytes, 0, floats, 0, bytes.Length);
				return floats;
			}
			case "BF16":
			{
				var floats = new float[bytes.Length / 2];
				for (var i = 0; i < floats.Length; i++)
				{
					var bits = (uint)(bytes[2 * i] | (bytes[2 * i + 1] << 8)) << 16;
					floats[i] = BitConverter.UInt32BitsToSingle(bits);
				}
				return floats;
			}
			case "F16":
			{
				var floats = new float[bytes.Length / 2];
				for (var i = 0; i < floats.Length; i++)
					floats[i] = (float)BitConverter.ToHalf(bytes, 2 * i);
				return floats;
			}
			case "F64":
			{
				var floats = new float[bytes.Length / 8];
				for (var i = 0; i < floats.Length; i++)
					floats[i] = (float)BitConverter.ToDouble(bytes, 8 * i);
				return floats;
			}
			default:
				throw new InvalidOperationException(
					$"Tensor '{name}' has dtype {e.Dtype}, expected a floating-point type."
				);
		}
	}

	/// <summary>Read a tensor's raw bytes.</summary>
	public byte[] ReadBytes(string name)
	{
		var e = GetEntryOrThrow(name);
		var data = new byte[e.ByteLength];

		if (_ownedData != null)
		{
			Array.Copy(_ownedData, (int)e.ByteOffset, data, 0, e.ByteLength);
			return data;
		}

		_stream!.Position = e.ByteOffset;
		_stream.ReadExactly(data);
		return data;
	}

	/// <summary>Read a float32 tensor as a flat array.</summary>
	public float[] ReadFloat32(string name)
	{
		var e = GetEntryOrThrow(name);
		if (e.Dtype != "F32")
			throw new InvalidOperationException(
				$"Tensor '{name}' has dtype {e.Dtype}, expected F32."
			);
		var bytes = ReadBytes(name);
		var floats = new float[bytes.Length / 4];
		Buffer.BlockCopy(bytes, 0, floats, 0, bytes.Length);
		return floats;
	}

	/// <summary>Read an int64 tensor as a flat array.</summary>
	public long[] ReadInt64(string name)
	{
		var e = GetEntryOrThrow(name);
		if (e.Dtype != "I64")
			throw new InvalidOperationException(
				$"Tensor '{name}' has dtype {e.Dtype}, expected I64."
			);
		var bytes = ReadBytes(name);
		var values = new long[bytes.Length / 8];
		Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
		return values;
	}

	/// <summary>Read a bool tensor as a flat array.</summary>
	public bool[] ReadBool(string name)
	{
		var e = GetEntryOrThrow(name);
		if (e.Dtype != "BOOL" && e.Dtype != "U8")
			throw new InvalidOperationException(
				$"Tensor '{name}' has dtype {e.Dtype}, expected BOOL."
			);
		var bytes = ReadBytes(name);
		var values = new bool[bytes.Length];
		for (var i = 0; i < bytes.Length; ++i)
			values[i] = bytes[i] != 0;
		return values;
	}

	private SafeTensorEntry GetEntryOrThrow(string name) =>
		_entries.TryGetValue(name, out var e)
			? e
			: throw new KeyNotFoundException($"Safetensors tensor '{name}' not found.");

	/// <summary>Split a flat <c>module/key</c> name into its module and key parts.</summary>
	public static (string module, string key) SplitPath(string flatName)
	{
		var idx = flatName.IndexOf('/');
		return idx <= 0 ? ("", flatName) : (flatName[..idx], flatName[(idx + 1)..]);
	}

	/// <summary>Element size in bytes for a safetensors dtype token.</summary>
	public static int ElementSize(string dtype) =>
		dtype switch
		{
			"F32" => 4,
			"F16" or "BF16" => 2,
			"I64" => 8,
			"I32" => 4,
			"I16" => 2,
			"I8" => 1,
			"U8" => 1,
			"BOOL" => 1,
			"F64" => 8,
			_ => throw new NotSupportedException($"Unsupported safetensors dtype '{dtype}'."),
		};

	/// <summary>Write tensors to a safetensors file. Used by <c>export-voice</c>.</summary>
	public static void Save(string path, IReadOnlyDictionary<string, SafeTensorData> tensors)
	{
		ArgumentNullException.ThrowIfNull(path);
		ArgumentNullException.ThrowIfNull(tensors);

		using var fs = File.Create(path);
		using var writer = new BinaryWriter(fs, System.Text.Encoding.UTF8);

		var header = new MemoryStream();
		var dataList = new List<byte[]>();
		long cursor = 0;

		using (var json = new Utf8JsonWriter(header))
		{
			json.WriteStartObject();
			foreach (var (name, t) in tensors)
			{
				var elemSize = ElementSize(t.Dtype);
				long count = 1;
				foreach (var d in t.Shape)
					count *= d;
				if (t.Data.Length != count * elemSize)
					throw new InvalidOperationException(
						$"Tensor '{name}' data length {t.Data.Length} != shape {string.Join(',', t.Shape)} * elemSize {elemSize}."
					);

				long start = cursor;
				long end = start + t.Data.Length;
				cursor = end;

				json.WriteStartObject(name);
				json.WriteString("dtype", t.Dtype);
				json.WriteStartArray("shape");
				foreach (var d in t.Shape)
					json.WriteNumberValue(d);
				json.WriteEndArray();
				json.WriteStartArray("data_offsets");
				json.WriteNumberValue(start);
				json.WriteNumberValue(end);
				json.WriteEndArray();
				json.WriteEndObject();
				dataList.Add(t.Data);
			}
			json.WriteEndObject();
		}

		// The header is padded with spaces to a multiple of 8 bytes, as the reference writer does.
		while (header.Length % 8 != 0)
			header.WriteByte((byte)' ');
		var headerBytes = header.ToArray();
		writer.Write((ulong)headerBytes.Length);
		writer.Write(headerBytes);
		foreach (var bytes in dataList)
			writer.Write(bytes);
	}

	public void Dispose()
	{
		_stream?.Dispose();
	}
}

public sealed record SafeTensorEntry(
	string Name,
	string Dtype,
	int[] Shape,
	long ByteOffset,
	int ByteLength
);

/// <summary>Raw tensor payload to write via <see cref="SafeTensors.Save"/>.</summary>
public sealed record SafeTensorData(string Dtype, int[] Shape, byte[] Data);
