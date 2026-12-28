using PocketTTSNet.Numerics;

namespace PocketTTSNet.Tests;

public class NumericsTests
{
	[Theory]
	[InlineData(1, 1, 1)]
	[InlineData(1, 7, 5)]
	[InlineData(3, 33, 9)]
	[InlineData(2, 64, 4)]
	[InlineData(17, 130, 67)]
	[InlineData(64, 512, 300)]
	[InlineData(1, 1024, 4096)]
	public void MatMulTransBMatchesNaive(int m, int k, int n)
	{
		var rnd = new Random(m * 1000 + k * 10 + n);
		var a = Enumerable.Range(0, m * k).Select(_ => (float)rnd.NextDouble() - 0.5f).ToArray();
		var b = Enumerable.Range(0, n * k).Select(_ => (float)rnd.NextDouble() - 0.5f).ToArray();
		var bias = Enumerable.Range(0, n).Select(_ => (float)rnd.NextDouble()).ToArray();
		var c = new float[m * n];
		Gemm.MatMulTransB(a, m, k, b, n, c, bias);
		for (var i = 0; i < m; i++)
		for (var j = 0; j < n; j++)
		{
			double expected = bias[j];
			for (var p = 0; p < k; p++)
				expected += (double)a[i * k + p] * b[j * k + p];
			Assert.True(
				Math.Abs(expected - c[i * n + j]) < 1e-3,
				$"c[{i},{j}] = {c[i * n + j]}, expected {expected}"
			);
		}
	}

	[Fact]
	public void LayerNormAndActivations()
	{
		float[] x = [1, 2, 3, 4];
		var y = new float[4];
		Ops.LayerNorm(x, y, 1, 4, default, default, 0);
		Assert.Equal(0f, y.Sum(), 5);
		Assert.Equal(1f, y.Select(v => v * v).Average(), 4);

		float[] e = [-1, 0, 2];
		Ops.Elu(e, e);
		Assert.Equal(MathF.Exp(-1) - 1, e[0], 6);
		Assert.Equal(0f, e[1]);
		Assert.Equal(2f, e[2]);

		float[] s = [-2, 0, 3];
		Ops.Silu(s, s);
		Assert.Equal(-2f / (1 + MathF.Exp(2)), s[0], 6);
		Assert.Equal(3f / (1 + MathF.Exp(-3)), s[2], 6);
	}

	[Fact]
	public void SoftmaxIsStableForLargeLogits()
	{
		float[] x = [1000f, 1001f, 999f];
		Ops.SoftmaxInPlace(x);
		Assert.All(x, v => Assert.False(float.IsNaN(v)));
		Assert.Equal(1f, x.Sum(), 5);
		Assert.True(x[1] > x[0] && x[0] > x[2]);
	}

	[Fact]
	public void EndOnPauseCutsTrailingSilenceAndAppendsPause()
	{
		const int sr = 1000;
		var wav = new float[2000];
		for (var i = 0; i < 1000; i++)
			wav[i] = MathF.Sin(i * 0.3f);
		var result = AudioPrompt.EndOnPause(wav, sr);
		Assert.Equal(1000 + 80, result.Length);
		Assert.Equal(0f, result[^1]);
		Assert.Equal(0f, result[999]);
	}
}
