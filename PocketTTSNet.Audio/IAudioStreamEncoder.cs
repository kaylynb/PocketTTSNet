namespace PocketTTSNet.Audio;

/// <summary>
/// Streams encoded audio from raw float[] chunks into an output stream.
/// Designed for non-seekable streams (HTTP response bodies, pipes, etc.)
/// </summary>
public interface IAudioStreamEncoder
{
	/// <summary>
	/// MIME content type for the encoded audio (e.g. "audio/wav", "audio/ogg; codecs=opus").
	/// </summary>
	string ContentType { get; }

	/// <summary>
	/// Encodes audio chunks and writes the encoded stream to <paramref name="output"/>.
	/// Each chunk is a segment of mono float32 PCM samples normalized to [-1, 1].
	/// </summary>
	Task EncodeAsync(
		IAsyncEnumerable<float[]> chunks,
		Stream output,
		CancellationToken ct = default
	);
}
