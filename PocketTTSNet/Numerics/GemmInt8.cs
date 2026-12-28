using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace PocketTTSNet.Numerics;

/// <summary>
/// Dynamic int8 matrix multiply, as upstream's <c>--quantize</c> (torchao
/// <c>Int8DynamicActivationInt8WeightConfig</c>): weights are int8 with one symmetric scale per
/// output channel, activations are quantized to int8 per row on each call, products are summed
/// in int32 and scaled back to float.
/// </summary>
internal static unsafe class GemmInt8
{
	private const long ParallelThreshold = 1 << 18;

	/// <summary>Uses the AVX2 kernel when available; tests turn it off to check the portable one.</summary>
	internal static bool UseAvx2 { get; set; } = Avx2.IsSupported;

	/// <summary>Quantizes <c>[n, k]</c> weights: int8 values and one scale per row.</summary>
	public static (sbyte[] Values, float[] Scales) QuantizeRows(ReadOnlySpan<float> w, int n, int k)
	{
		var values = new sbyte[n * k];
		var scales = new float[n];
		for (var r = 0; r < n; r++)
			scales[r] = QuantizeRow(w.Slice(r * k, k), values.AsSpan(r * k, k));
		return (values, scales);
	}

	private static float QuantizeRow<T>(ReadOnlySpan<float> x, Span<T> q)
		where T : struct
	{
		var max = 0f;
		foreach (var v in x)
			max = MathF.Max(max, MathF.Abs(v));
		// Same mapping as torchao's symmetric int8 quantization: scale is max / ((127 - -128) / 2),
		// the range is the full int8 [-128, 127], ties round to even, and values are scaled by the
		// float32 reciprocal of the scale.
		var scale = max / 127.5f;
		if (scale <= 0f)
		{
			q.Clear();
			return 0f;
		}
		var inv = 1f / scale;
		for (var i = 0; i < x.Length; i++)
		{
			var v = (int)Math.Clamp(MathF.Round(x[i] * inv), -128f, 127f);
			if (typeof(T) == typeof(sbyte))
				Unsafe.As<T, sbyte>(ref q[i]) = (sbyte)v;
			else
				Unsafe.As<T, short>(ref q[i]) = (short)v;
		}
		return scale;
	}

	/// <summary><c>C[m, n] = A[m, k] · B[n, k]^T (+ bias)</c> with <c>B</c> quantized by <see cref="QuantizeRows"/>.</summary>
	public static void MatMulTransB(
		ReadOnlySpan<float> a,
		int m,
		int k,
		ReadOnlySpan<sbyte> b,
		ReadOnlySpan<float> bScales,
		int n,
		Span<float> c,
		ReadOnlySpan<float> bias = default
	)
	{
		if (
			a.Length < (long)m * k
			|| b.Length < (long)n * k
			|| c.Length < (long)m * n
			|| bScales.Length < n
		)
			throw new ArgumentException("Matrix sizes do not match the spans.");
		if (m == 0 || n == 0)
			return;

		// Activations go to int16 (holding int8 values), the operand width of the multiply-add.
		var qa = ArrayPool<short>.Shared.Rent(m * k);
		var aScales = ArrayPool<float>.Shared.Rent(m);
		try
		{
			for (var r = 0; r < m; r++)
				aScales[r] = QuantizeRow(a.Slice(r * k, k), qa.AsSpan(r * k, k));

			var useAvx2 = UseAvx2;
			fixed (short* pa = qa)
			fixed (float* psa = aScales)
			fixed (sbyte* pb = b)
			fixed (float* psb = bScales)
			fixed (float* pc = c)
			fixed (float* pbias = bias)
			{
				var args = new Args(
					pa,
					psa,
					pb,
					psb,
					pc,
					bias.IsEmpty ? null : pbias,
					m,
					n,
					k,
					useAvx2
				);
				var threads = Gemm.MaxThreads > 0 ? Gemm.MaxThreads : Environment.ProcessorCount;
				if ((long)m * n * k < ParallelThreshold || threads == 1)
				{
					Kernel(args, 0, n);
					return;
				}
				var block = Math.Max(16, (n + threads * 4 - 1) / (threads * 4));
				block = (block + 3) & ~3;
				var blocks = (n + block - 1) / block;
				Parallel.For(
					0,
					blocks,
					new ParallelOptions { MaxDegreeOfParallelism = threads },
					i => Kernel(args, i * block, Math.Min(n, (i + 1) * block))
				);
			}
		}
		finally
		{
			ArrayPool<short>.Shared.Return(qa);
			ArrayPool<float>.Shared.Return(aScales);
		}
	}

	private readonly struct Args(
		short* a,
		float* aScales,
		sbyte* b,
		float* bScales,
		float* c,
		float* bias,
		int m,
		int n,
		int k,
		bool useAvx2
	)
	{
		public readonly short* A = a;
		public readonly float* AScales = aScales;
		public readonly sbyte* B = b;
		public readonly float* BScales = bScales;
		public readonly float* C = c;
		public readonly float* Bias = bias;
		public readonly int M = m;
		public readonly int N = n;
		public readonly int K = k;
		public readonly bool UseAvx2 = useAvx2;
	}

	private static void Kernel(Args p, int n0, int n1)
	{
		var k = p.K;
		Span<int> acc = stackalloc int[4];
		for (var i = 0; i < p.M; i++)
		{
			var ai = p.A + (long)i * k;
			var ci = p.C + (long)i * p.N;
			var sa = p.AScales[i];
			var j = n0;
			if (p.UseAvx2)
			{
				for (; j + 3 < n1; j += 4)
				{
					Dot1x4Avx2(ai, p.B + (long)j * k, k, acc);
					for (var q = 0; q < 4; q++)
						ci[j + q] =
							acc[q] * sa * p.BScales[j + q] + (p.Bias != null ? p.Bias[j + q] : 0f);
				}
			}
			for (; j < n1; j++)
			{
				var dot = p.UseAvx2
					? DotAvx2(ai, p.B + (long)j * k, k)
					: DotPortable(ai, p.B + (long)j * k, k);
				ci[j] = dot * sa * p.BScales[j] + (p.Bias != null ? p.Bias[j] : 0f);
			}
		}
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	private static Vector256<short> LoadWeights(sbyte* p) =>
		Avx2.ConvertToVector256Int16(Sse2.LoadVector128(p));

	private static void Dot1x4Avx2(short* a, sbyte* b, int k, Span<int> result)
	{
		var b0 = b;
		var b1 = b + k;
		var b2 = b1 + k;
		var b3 = b2 + k;
		Vector256<int> s0 = default,
			s1 = default,
			s2 = default,
			s3 = default;
		var p = 0;
		for (; p + 16 <= k; p += 16)
		{
			var x = Avx.LoadVector256(a + p);
			s0 = Avx2.Add(s0, Avx2.MultiplyAddAdjacent(x, LoadWeights(b0 + p)));
			s1 = Avx2.Add(s1, Avx2.MultiplyAddAdjacent(x, LoadWeights(b1 + p)));
			s2 = Avx2.Add(s2, Avx2.MultiplyAddAdjacent(x, LoadWeights(b2 + p)));
			s3 = Avx2.Add(s3, Avx2.MultiplyAddAdjacent(x, LoadWeights(b3 + p)));
		}
		int r0 = Vector256.Sum(s0),
			r1 = Vector256.Sum(s1),
			r2 = Vector256.Sum(s2),
			r3 = Vector256.Sum(s3);
		for (; p < k; p++)
		{
			int x = a[p];
			r0 += x * b0[p];
			r1 += x * b1[p];
			r2 += x * b2[p];
			r3 += x * b3[p];
		}
		result[0] = r0;
		result[1] = r1;
		result[2] = r2;
		result[3] = r3;
	}

	private static int DotAvx2(short* a, sbyte* b, int k)
	{
		Vector256<int> s = default;
		var p = 0;
		for (; p + 16 <= k; p += 16)
			s = Avx2.Add(s, Avx2.MultiplyAddAdjacent(Avx.LoadVector256(a + p), LoadWeights(b + p)));
		var r = Vector256.Sum(s);
		for (; p < k; p++)
			r += a[p] * b[p];
		return r;
	}

	/// <summary>Cross-platform path (NEON on ARM): products of int8 values fit in int16.</summary>
	internal static int DotPortable(short* a, sbyte* b, int k)
	{
		var s = Vector128<int>.Zero;
		var p = 0;
		for (; p + 16 <= k; p += 16)
		{
			var w = Vector128.Load(b + p);
			var lo = Vector128.Load(a + p) * Vector128.WidenLower(w);
			var hi = Vector128.Load(a + p + 8) * Vector128.WidenUpper(w);
			s +=
				Vector128.WidenLower(lo)
				+ Vector128.WidenUpper(lo)
				+ Vector128.WidenLower(hi)
				+ Vector128.WidenUpper(hi);
		}
		var r = Vector128.Sum(s);
		for (; p < k; p++)
			r += a[p] * b[p];
		return r;
	}
}
