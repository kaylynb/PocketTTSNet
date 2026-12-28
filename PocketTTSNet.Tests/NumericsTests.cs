using PocketTTSNet.Numerics;
using TUnit.Assertions.Enums;
using TUnit.Core;

namespace PocketTTSNet.Tests;

public class NumericsTests
{
	private const string Int8ParallelKey = "GemmInt8";

	[Test]
	[Arguments(1, 1, 1)]
	[Arguments(1, 7, 5)]
	[Arguments(3, 33, 9)]
	[Arguments(2, 64, 4)]
	[Arguments(17, 130, 67)]
	[Arguments(64, 512, 300)]
	[Arguments(1, 1024, 4096)]
	public async Task MatMulTransBMatchesNaive(int m, int k, int n)
	{
		var rnd = new Random(m * 1000 + k * 10 + n);
		var a = Enumerable.Range(0, m * k).Select(_ => (float)rnd.NextDouble() - 0.5f).ToArray();
		var b = Enumerable.Range(0, n * k).Select(_ => (float)rnd.NextDouble() - 0.5f).ToArray();
		var bias = Enumerable.Range(0, n).Select(_ => (float)rnd.NextDouble()).ToArray();
		var c = new float[m * n];
		Gemm.MatMulTransB(a, m, k, b, n, c, bias);
		double worst = 0,
			worstExpected = 0,
			worstActual = 0;
		int worstI = 0,
			worstJ = 0;
		for (var i = 0; i < m; i++)
		for (var j = 0; j < n; j++)
		{
			double expected = bias[j];
			for (var p = 0; p < k; p++)
				expected += (double)a[i * k + p] * b[j * k + p];
			var diff = Math.Abs(expected - c[i * n + j]);
			if (diff > worst)
			{
				worst = diff;
				worstI = i;
				worstJ = j;
				worstExpected = expected;
				worstActual = c[i * n + j];
			}
		}
		await Assert
			.That(worst)
			.IsLessThan(1e-3)
			.Because($"c[{worstI},{worstJ}] = {worstActual}, expected {worstExpected}");
	}

	[Test]
	public async Task LayerNormAndActivations()
	{
		float[] x = [1, 2, 3, 4];
		var y = new float[4];
		Ops.LayerNorm(x, y, 1, 4, default, default, 0);
		await Assert.That(y.Sum()).IsEqualTo(0f).Within(1e-5f);
		await Assert.That(y.Select(v => v * v).Average()).IsEqualTo(1f).Within(1e-4f);

		float[] e = [-1, 0, 2];
		Ops.Elu(e, e);
		await Assert.That(e[0]).IsEqualTo(MathF.Exp(-1) - 1).Within(1e-6f);
		await Assert.That(e[1]).IsEqualTo(0f);
		await Assert.That(e[2]).IsEqualTo(2f);

		float[] s = [-2, 0, 3];
		Ops.Silu(s, s);
		await Assert.That(s[0]).IsEqualTo(-2f / (1 + MathF.Exp(2))).Within(1e-6f);
		await Assert.That(s[2]).IsEqualTo(3f / (1 + MathF.Exp(-3))).Within(1e-6f);
	}

	[Test]
	public async Task SoftmaxIsStableForLargeLogits()
	{
		float[] x = [1000f, 1001f, 999f];
		Ops.SoftmaxInPlace(x);
		await Assert.That(x).All(v => !float.IsNaN(v));
		await Assert.That(x.Sum()).IsEqualTo(1f).Within(1e-5f);
		await Assert.That(x[1] > x[0] && x[0] > x[2]).IsTrue();
	}

	[Test]
	public async Task EndOnPauseCutsTrailingSilenceAndAppendsPause()
	{
		const int sr = 1000;
		var wav = new float[2000];
		for (var i = 0; i < 1000; i++)
			wav[i] = MathF.Sin(i * 0.3f);
		var result = AudioPrompt.EndOnPause(wav, sr);
		await Assert.That(result.Length).IsEqualTo(1000 + 80);
		await Assert.That(result[^1]).IsEqualTo(0f);
		await Assert.That(result[999]).IsEqualTo(0f);
	}

	[Test]
	public async Task TruncateKeepsOnlyTheFirstThirtySeconds()
	{
		var wav = Enumerable.Repeat(1f, 1000).ToArray();
		var truncated = AudioPrompt.Truncate(wav, sampleRate: 10, maxSeconds: 30).ToArray();
		await Assert.That(truncated.Length).IsEqualTo(300);
		var shortWav = new float[100];
		await Assert
			.That(AudioPrompt.Truncate(shortWav, sampleRate: 10, maxSeconds: 30).Length)
			.IsEqualTo(100);
	}

	[Test]
	[Arguments(1, 1024, 64, true)]
	[Arguments(3, 37, 9, true)]
	[Arguments(130, 224, 67, true)]
	[Arguments(1, 1024, 64, false)]
	[Arguments(3, 37, 9, false)]
	[NotInParallel(Int8ParallelKey)]
	public async Task Int8MatMulIsCloseToFloat(int m, int k, int n, bool avx2)
	{
		var previous = GemmInt8.UseAvx2;
		GemmInt8.UseAvx2 = avx2 && previous;
		try
		{
			var rnd = new Random(m * 7 + k + n);
			var a = Enumerable
				.Range(0, m * k)
				.Select(_ => (float)(rnd.NextDouble() * 2 - 1))
				.ToArray();
			var b = Enumerable
				.Range(0, n * k)
				.Select(_ => (float)(rnd.NextDouble() * 2 - 1) * 0.05f)
				.ToArray();
			var bias = Enumerable.Range(0, n).Select(_ => (float)rnd.NextDouble()).ToArray();
			var expected = new float[m * n];
			Gemm.MatMulTransB(a, m, k, b, n, expected, bias);
			var (q, scales) = GemmInt8.QuantizeRows(b, n, k);
			var actual = new float[m * n];
			GemmInt8.MatMulTransB(a, m, k, q, scales, n, actual, bias);
			// Error of int8 rounding on both operands: a few percent of the output's spread.
			var spread = expected.Select(v => Math.Abs(v)).Max();
			var limit = 0.03f * spread + 1e-4f;
			for (var i = 0; i < expected.Length; i++)
			{
				var diff = MathF.Abs(expected[i] - actual[i]);
				await Assert
					.That(diff)
					.IsLessThan(limit)
					.Because($"[{i}] {actual[i]} vs {expected[i]}");
			}
		}
		finally
		{
			GemmInt8.UseAvx2 = previous;
		}
	}

	[Test]
	public async Task Int8QuantizationRoundTrips()
	{
		float[] w = [0.5f, -1f, 0.25f, 0f, 0f, 0f];
		var (q, scales) = GemmInt8.QuantizeRows(w, 2, 3);
		await Assert
			.That(q.Select(v => (int)v))
			.IsEquivalentTo([64, -127, 32, 0, 0, 0], CollectionOrdering.Matching);
		await Assert.That(scales[0]).IsEqualTo(1f / 127.5f).Within(1e-6f);
		await Assert.That(scales[1]).IsEqualTo(0f);
	}

	[Test]
	[Arguments(18, 1024, 1024, true)]
	[Arguments(18, 224, 672, false)]
	[Arguments(3, 37, 9, true)]
	[NotInParallel(Int8ParallelKey)]
	public async Task Int8MatMulMatchesIntegerAccumulation(int m, int k, int n, bool avx2)
	{
		var previous = GemmInt8.UseAvx2;
		GemmInt8.UseAvx2 = avx2 && previous;
		try
		{
			var rnd = new Random(m * 10000 + k * 10 + n);
			var a = Enumerable
				.Range(0, m * k)
				.Select(_ => (float)(rnd.NextDouble() * 2 - 1))
				.ToArray();
			var b = Enumerable
				.Range(0, n * k)
				.Select(_ => (float)(rnd.NextDouble() * 2 - 1))
				.ToArray();
			var bias = Enumerable.Range(0, n).Select(_ => (float)rnd.NextDouble()).ToArray();
			var (qb, sb) = GemmInt8.QuantizeRows(b, n, k);
			var (qa, sa) = GemmInt8.QuantizeRows(a, m, k);
			var actual = new float[m * n];
			GemmInt8.MatMulTransB(a, m, k, qb, sb, n, actual, bias);
			for (var i = 0; i < m; i++)
			for (var j = 0; j < n; j++)
			{
				var dot = 0;
				for (var p = 0; p < k; p++)
					dot += qa[i * k + p] * qb[j * k + p];
				var expected = dot * sa[i] * sb[j] + bias[j];
				await Assert.That(actual[i * n + j]).IsEqualTo(expected).Because($"[{i},{j}]");
			}
		}
		finally
		{
			GemmInt8.UseAvx2 = previous;
		}
	}
}
