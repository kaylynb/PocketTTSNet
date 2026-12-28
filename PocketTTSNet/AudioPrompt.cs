namespace PocketTTSNet;

/// <summary>Voice prompt preparation (<c>pocket_tts/data/audio_utils.py</c>).</summary>
public static class AudioPrompt
{
	/// <summary>Limits audio to its first <paramref name="maxSeconds"/> seconds.</summary>
	public static ReadOnlySpan<float> Truncate(
		ReadOnlySpan<float> wav,
		int sampleRate,
		double maxSeconds = 30.0
	)
	{
		var max = (int)Math.Min(wav.Length, Math.Max(0.0, maxSeconds) * sampleRate);
		return max >= wav.Length ? wav : wav[..max];
	}

	/// <summary>
	/// Ends a voice prompt on exactly <paramref name="pauseSec"/> of silence: trailing frames more
	/// than <paramref name="floorDb"/> below the loudest 20 ms frame are cut, the last
	/// <paramref name="fadeSec"/> of what remains is faded out, and the pause is appended.
	/// </summary>
	public static float[] EndOnPause(
		ReadOnlySpan<float> wav,
		int sampleRate,
		double pauseSec = 0.08,
		double fadeSec = 0.02,
		double floorDb = 35.0
	)
	{
		var frame = Math.Max(1, (int)(0.02 * sampleRate));
		var n = wav.Length / frame;
		if (n == 0)
			return wav.ToArray();
		var rmsCount = n + (n * frame < wav.Length ? 1 : 0);
		var db = new float[rmsCount];
		for (var f = 0; f < rmsCount; f++)
		{
			var start = f * frame;
			var len = Math.Min(frame, wav.Length - start);
			var sum = 0.0f;
			for (var i = 0; i < len; i++)
				sum += wav[start + i] * wav[start + i];
			var rms = MathF.Sqrt(sum / len);
			db[f] = 20 * MathF.Log10(rms + 1e-12f);
		}
		var max = db.Max();
		var lastLoud = -1;
		for (var f = 0; f < rmsCount; f++)
			if (db[f] > max - floorDb)
				lastLoud = f;
		var end = Math.Min((lastLoud + 1) * frame, wav.Length);
		var pause = (int)(pauseSec * sampleRate);
		var result = new float[end + pause];
		wav[..end].CopyTo(result);
		var fade = Math.Min((int)(fadeSec * sampleRate), end);
		for (var i = 0; i < fade; i++)
		{
			var gain = fade == 1 ? 1f : 1f - (float)i / (fade - 1);
			result[end - fade + i] *= gain;
		}
		return result;
	}
}
