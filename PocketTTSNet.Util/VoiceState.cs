using System.Runtime.InteropServices;
using PocketTTSNet;

namespace PocketTTSNet.Util;

/// <summary>
/// Represents cached voice embeddings that can be serialized to/from .voice files.
/// </summary>
public sealed record VoiceState(float[] Embeddings, int Frames)
{
	public void Save(string path)
	{
		using var fs = new FileStream(path, FileMode.Create, FileAccess.Write);
		using var writer = new BinaryWriter(fs);

		writer.Write((byte)'P');
		writer.Write((byte)'V');
		writer.Write((byte)'O');
		writer.Write((byte)'C');
		writer.Write(1);
		writer.Write(Frames);

		fs.Write(MemoryMarshal.AsBytes<float>(Embeddings.AsSpan()));
	}

	public static VoiceState Load(string path)
	{
		using var fs = new FileStream(path, FileMode.Open, FileAccess.Read);
		using var reader = new BinaryReader(fs);

		Span<byte> magic = stackalloc byte[4];
		reader.Read(magic);
		if (!magic.SequenceEqual("PVOC"u8))
			throw new InvalidOperationException("Invalid voice cache file format.");

		var version = reader.ReadInt32();
		if (version != 1)
			throw new InvalidOperationException("Unsupported voice cache version.");

		var frames = reader.ReadInt32();
		float[] embeddings = new float[frames * ModelConstants.EmbeddingDim];

		fs.ReadExactly(MemoryMarshal.AsBytes<float>(embeddings.AsSpan()));

		return new VoiceState(embeddings, frames);
	}
}
