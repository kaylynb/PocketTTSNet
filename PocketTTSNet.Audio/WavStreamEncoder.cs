using FFMpegCore;
using FFMpegCore.Pipes;

namespace PocketTTSNet.Audio;

/// <summary>
/// Encodes float[] audio chunks to WAV format via FFMpeg pipe.
/// </summary>
public sealed class WavStreamEncoder : IAudioStreamEncoder
{
	public string ContentType => "audio/wav";

	public async Task EncodeAsync(
		IAsyncEnumerable<float[]> chunks,
		Stream output,
		CancellationToken ct = default
	)
	{
		var source = new AudioChunkPipeSource(chunks);
		var sink = new StreamPipeSink(output);

		await FFMpegArguments
			.FromPipeInput(source)
			.OutputToPipe(sink, options => options.WithAudioCodec("pcm_s16le").ForceFormat("wav"))
			.ProcessAsynchronously(throwOnError: true);
	}
}
