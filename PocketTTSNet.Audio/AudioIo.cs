using FFMpegCore;
using FFMpegCore.Pipes;

namespace PocketTTSNet.Audio;

public static class AudioIo
{
	public static float[] LoadAndResample(
		string path,
		int targetSampleRate = ModelConstants.SampleRate
	)
	{
		if (!File.Exists(path))
			throw new FileNotFoundException($"Audio file not found at {path}");

		var inputStream = new MemoryStream();
		var sink = new StreamPipeSink(inputStream) { Format = "f32le" };

		FFMpegArguments
			.FromFileInput(path)
			.OutputToPipe(
				sink,
				options =>
					options.WithCustomArgument($"-ar {targetSampleRate} -ac 1").ForceFormat("f32le")
			)
			.ProcessSynchronously();

		var bytes = inputStream.ToArray();
		var floatArray = new float[bytes.Length / 4];
		Buffer.BlockCopy(bytes, 0, floatArray, 0, bytes.Length);

		return floatArray;
	}

	/// <summary>
	/// Creates an encoder for the specified audio format.
	/// </summary>
	public static IAudioStreamEncoder CreateEncoder(AudioFormat format) =>
		format switch
		{
			AudioFormat.Wav => new WavStreamEncoder(),
			AudioFormat.Vorbis => new VorbisStreamEncoder(),
			_ => throw new ArgumentOutOfRangeException(
				nameof(format),
				format,
				"Unsupported audio format"
			),
		};

	/// <summary>
	/// Encode audio chunks to a file in the specified format.
	/// </summary>
	public static async Task SaveAsync(
		string path,
		IAsyncEnumerable<float[]> chunks,
		AudioFormat format = AudioFormat.Wav,
		CancellationToken ct = default
	)
	{
		ArgumentException.ThrowIfNullOrWhiteSpace(path);
		ArgumentNullException.ThrowIfNull(chunks);

		var fullPath = Path.GetFullPath(path);
		var directory = Path.GetDirectoryName(fullPath);
		if (!string.IsNullOrEmpty(directory))
			Directory.CreateDirectory(directory);

		var encoder = CreateEncoder(format);

		try
		{
			await using var stream = File.Create(fullPath);
			await encoder.EncodeAsync(chunks, stream, ct);
		}
		catch
		{
			try
			{
				if (File.Exists(fullPath))
					File.Delete(fullPath);
			}
			catch
			{
				// Best-effort cleanup; if deletion fails, the original exception is rethrown.
			}
			throw;
		}
	}
}
