using System.Buffers;
using System.Runtime.InteropServices;
using FFMpegCore.Pipes;

namespace PocketTTSNet.Audio;

/// <summary>
/// Custom <see cref="IPipeSource"/> that streams <see cref="IEnumerable{T}"/> of float[]
/// audio chunks as raw f32le PCM into ffmpeg's stdin pipe.
/// </summary>
internal sealed class AudioChunkPipeSource(
	IAsyncEnumerable<float[]> chunks,
	int sampleRate = ModelConstants.SampleRate
) : IPipeSource
{
	public string GetStreamArguments()
	{
		return $"-f f32le -ar {sampleRate} -ac 1";
	}

	public async Task WriteAsync(Stream outputStream, CancellationToken cancellationToken)
	{
		await foreach (
			var chunk in chunks.WithCancellation(cancellationToken).ConfigureAwait(false)
		)
		{
			if (chunk.Length == 0)
				continue;

			var bytes = MemoryMarshal.AsBytes(chunk.AsSpan());
			var buffer = ArrayPool<byte>.Shared.Rent(bytes.Length);
			try
			{
				bytes.CopyTo(buffer);
				await outputStream.WriteAsync(buffer.AsMemory(0, bytes.Length), cancellationToken);
			}
			finally
			{
				ArrayPool<byte>.Shared.Return(buffer);
			}
		}
	}
}
