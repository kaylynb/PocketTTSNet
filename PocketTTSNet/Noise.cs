namespace PocketTTSNet;

/// <summary>Draws the Gaussian noise the sampler head starts from.</summary>
public interface INoiseSource
{
	/// <summary>Fills <paramref name="destination"/> with N(0, std²) samples.</summary>
	void Fill(Span<float> destination, float std);
}

/// <summary>Seeded Gaussian noise (Box–Muller over <see cref="Random"/>).</summary>
public sealed class GaussianNoise(int? seed = null) : INoiseSource
{
	private readonly Random _random = seed is { } s ? new Random(s) : new Random();
	private double? _spare;

	public void Fill(Span<float> destination, float std)
	{
		for (var i = 0; i < destination.Length; i++)
			destination[i] = (float)(Next() * std);
	}

	private double Next()
	{
		if (_spare is { } spare)
		{
			_spare = null;
			return spare;
		}
		double u,
			v,
			s;
		do
		{
			u = _random.NextDouble() * 2 - 1;
			v = _random.NextDouble() * 2 - 1;
			s = u * u + v * v;
		} while (s >= 1 || s == 0);
		var factor = Math.Sqrt(-2.0 * Math.Log(s) / s);
		_spare = v * factor;
		return u * factor;
	}
}
