using System.Text;
using System.Text.RegularExpressions;

namespace PocketTTSNet;

/// <summary>
/// Minimal NumPy <c>.npy</c> reader (little-endian, contiguous C-order) used for
/// <c>bos_before_voice.npy</c>. No external dependency.
/// </summary>
public sealed class NpyReader
{
	public int[] Shape { get; }
	public string Dtype { get; }
	public byte[] RawData { get; }

	private NpyReader(int[] shape, string dtype, byte[] rawData)
	{
		Shape = shape;
		Dtype = dtype;
		RawData = rawData;
	}

	public static NpyReader Load(string path)
	{
		ArgumentNullException.ThrowIfNull(path);
		using var stream = File.OpenRead(path);
		return Load(stream);
	}

	public static NpyReader Load(Stream stream)
	{
		using var reader = new BinaryReader(stream, Encoding.ASCII, leaveOpen: true);

		// 6-byte magic + 2 version bytes
		Span<byte> magic = stackalloc byte[6];
		if (reader.Read(magic) != 6 || !magic.SequenceEqual([(byte)0x93, .. "NUMPY"u8]))
			throw new InvalidDataException("Not a NumPy .npy file (bad magic).");

		var major = reader.ReadByte();
		_ = reader.ReadByte(); // minor version

		// Header length: 2 bytes for v1, 4 bytes for v2
		int headerLen = major switch
		{
			1 => reader.ReadUInt16(),
			2 => (int)reader.ReadUInt32(),
			_ => throw new InvalidDataException($"Unsupported .npy version {major}."),
		};

		var header = Encoding.ASCII.GetString(reader.ReadBytes(headerLen));
		var (shape, dtype) = ParseHeader(header);

		var dataLength = checked((int)(stream.Length - stream.Position));
		var data = new byte[dataLength];
		stream.ReadExactly(data);

		return new NpyReader(shape, dtype, data);
	}

	/// <summary>Parses a Python dict literal header like <c>{'descr': '&lt;f4', 'fortran_order': False, 'shape': (1, 1, 1024), }</c></summary>
	private static (int[] shape, string dtype) ParseHeader(string header)
	{
		var dtypeMatch = Regex.Match(header, @"['""]descr['""]\s*:\s*['""]([^'""]+)['""]");
		var shapeMatch = Regex.Match(header, @"['""]shape['""]\s*:\s*\(([^)]*)\)");

		if (!dtypeMatch.Success || !shapeMatch.Success)
			throw new InvalidDataException($"Unparseable .npy header: {header}");

		var dtype = dtypeMatch.Groups[1].Value.Trim();

		var shapeText = shapeMatch.Groups[1].Value.Trim();
		int[] shape =
			shapeText.Length == 0
				? []
				: shapeText.Split(',').Select(s => int.Parse(s.Trim())).ToArray();

		return (shape, dtype);
	}

	/// <summary>Loads as a flat <see cref="float"/> array (assumes dtype is float32 little-endian).</summary>
	public float[] AsFloat32()
	{
		if (!Dtype.StartsWith("<f4") && Dtype != "<f4" && Dtype != "f4")
			throw new InvalidOperationException(
				$".npy dtype is {Dtype}, expected little-endian float32."
			);

		var floats = new float[checked(RawData.Length / 4)];
		Buffer.BlockCopy(RawData, 0, floats, 0, RawData.Length);
		return floats;
	}
}
