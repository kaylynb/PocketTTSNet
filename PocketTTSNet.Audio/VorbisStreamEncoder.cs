using FFMpegCore;
using FFMpegCore.Pipes;

namespace PocketTTSNet.Audio;

/// <summary>
/// Encodes float[] audio chunks to Ogg/Opus format via FFMpeg pipe.
/// </summary>
public sealed class VorbisStreamEncoder : IAudioStreamEncoder
{
	public int Bitrate
	{
		get => field;
		init => field = value > 0 ? value : throw new ArgumentOutOfRangeException(nameof(value));
	} = 64;

	public string ContentType => "audio/ogg";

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
			.OutputToPipe(
				sink,
				options =>
					options.WithAudioCodec("libvorbis").WithAudioBitrate(Bitrate).ForceFormat("ogg")
			)
			.ProcessAsynchronously(throwOnError: true);
	}
}
