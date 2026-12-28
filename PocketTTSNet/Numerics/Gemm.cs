using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace PocketTTSNet.Numerics;

/// <summary>
/// Single-precision matrix multiply, <c>C[m, n] = sum_k A[m, k] * B[n, k] (+ bias[n])</c>: both
/// operands are row-major with the reduction axis contiguous, which is the layout of PyTorch
/// <c>nn.Linear</c> weights (<c>[out, in]</c>), so a linear layer is <c>MatMulTransB(x, W)</c>.
/// </summary>
internal static unsafe class Gemm
{
	// Below this many multiply-adds the work stays on the calling thread.
	private const long ParallelThreshold = 1 << 18;

	/// <summary>Threads used by the kernels; 0 means <see cref="Environment.ProcessorCount"/>.</summary>
	public static int MaxThreads { get; set; }

	private static int EffectiveThreads =>
		MaxThreads > 0 ? MaxThreads : Math.Max(1, Environment.ProcessorCount);

	public static void MatMulTransB(
		ReadOnlySpan<float> a,
		int m,
		int k,
		ReadOnlySpan<float> b,
		int n,
		Span<float> c,
		ReadOnlySpan<float> bias = default
	)
	{
		if (a.Length < (long)m * k || b.Length < (long)n * k || c.Length < (long)m * n)
			throw new ArgumentException("Matrix sizes do not match the spans.");
		if (!bias.IsEmpty && bias.Length < n)
			throw new ArgumentException("Bias is shorter than n.");
		if (m == 0 || n == 0)
			return;

		fixed (float* pa = a)
		fixed (float* pb = b)
		fixed (float* pc = c)
		fixed (float* pbias = bias)
		{
			Run(pa, k, pb, k, pc, n, m, n, k, bias.IsEmpty ? null : pbias);
		}
	}

	private static void Run(
		float* a,
		int lda,
		float* b,
		int ldb,
		float* c,
		int ldc,
		int m,
		int n,
		int k,
		float* bias
	)
	{
		var work = (long)m * n * k;
		var threads = EffectiveThreads;
		if (work < ParallelThreshold || threads == 1)
		{
			Kernel(a, lda, b, ldb, c, ldc, 0, m, 0, n, k, bias);
			return;
		}

		// Split the larger output dimension; for a linear layer on few rows that is n, so each
		// thread streams its own slice of the weight matrix.
		var pa = (nint)a;
		var pb = (nint)b;
		var pc = (nint)c;
		var pbias = (nint)bias;
		if (n >= m)
		{
			var block = Math.Max(16, (n + threads * 4 - 1) / (threads * 4));
			block = (block + 3) & ~3;
			var blocks = (n + block - 1) / block;
			Parallel.For(0, blocks, new ParallelOptions { MaxDegreeOfParallelism = threads }, i =>
			{
				var n0 = i * block;
				var n1 = Math.Min(n, n0 + block);
				Kernel(
					(float*)pa,
					lda,
					(float*)pb,
					ldb,
					(float*)pc,
					ldc,
					0,
					m,
					n0,
					n1,
					k,
					(float*)pbias
				);
			});
		}
		else
		{
			var block = Math.Max(4, (m + threads * 4 - 1) / (threads * 4));
			block = (block + 1) & ~1;
			var blocks = (m + block - 1) / block;
			Parallel.For(0, blocks, new ParallelOptions { MaxDegreeOfParallelism = threads }, i =>
			{
				var m0 = i * block;
				var m1 = Math.Min(m, m0 + block);
				Kernel(
					(float*)pa,
					lda,
					(float*)pb,
					ldb,
					(float*)pc,
					ldc,
					m0,
					m1,
					0,
					n,
					k,
					(float*)pbias
				);
			});
		}
	}

	private static void Kernel(
		float* a,
		int lda,
		float* b,
		int ldb,
		float* c,
		int ldc,
		int m0,
		int m1,
		int n0,
		int n1,
		int k,
		float* bias
	)
	{
		// Tile n so that the 4-row panels of B being reused across the rows of A stay in cache.
		const int NTile = 64;
		for (var nt = n0; nt < n1; nt += NTile)
		{
			var ntEnd = Math.Min(n1, nt + NTile);
			var i = m0;
			for (; i + 1 < m1; i += 2)
			{
				var a0 = a + (long)i * lda;
				var a1 = a0 + lda;
				var c0 = c + (long)i * ldc;
				var c1 = c0 + ldc;
				var j = nt;
				for (; j + 3 < ntEnd; j += 4)
				{
					var bj = b + (long)j * ldb;
					Dot2x4(
						a0,
						a1,
						bj,
						ldb,
						k,
						out var r00,
						out var r01,
						out var r02,
						out var r03,
						out var r10,
						out var r11,
						out var r12,
						out var r13
					);
					if (bias != null)
					{
						r00 += bias[j];
						r01 += bias[j + 1];
						r02 += bias[j + 2];
						r03 += bias[j + 3];
						r10 += bias[j];
						r11 += bias[j + 1];
						r12 += bias[j + 2];
						r13 += bias[j + 3];
					}
					c0[j] = r00;
					c0[j + 1] = r01;
					c0[j + 2] = r02;
					c0[j + 3] = r03;
					c1[j] = r10;
					c1[j + 1] = r11;
					c1[j + 2] = r12;
					c1[j + 3] = r13;
				}
				for (; j < ntEnd; j++)
				{
					var bj = b + (long)j * ldb;
					var bv = bias != null ? bias[j] : 0f;
					c0[j] = Dot(a0, bj, k) + bv;
					c1[j] = Dot(a1, bj, k) + bv;
				}
			}
			for (; i < m1; i++)
			{
				var a0 = a + (long)i * lda;
				var c0 = c + (long)i * ldc;
				var j = nt;
				for (; j + 3 < ntEnd; j += 4)
				{
					var bj = b + (long)j * ldb;
					Dot1x4(a0, bj, ldb, k, out var r0, out var r1, out var r2, out var r3);
					if (bias != null)
					{
						r0 += bias[j];
						r1 += bias[j + 1];
						r2 += bias[j + 2];
						r3 += bias[j + 3];
					}
					c0[j] = r0;
					c0[j + 1] = r1;
					c0[j + 2] = r2;
					c0[j + 3] = r3;
				}
				for (; j < ntEnd; j++)
				{
					c0[j] = Dot(a0, b + (long)j * ldb, k) + (bias != null ? bias[j] : 0f);
				}
			}
		}
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	private static Vector<float> Load(float* p) => Unsafe.ReadUnaligned<Vector<float>>(p);

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	private static Vector<float> Fma(Vector<float> x, Vector<float> y, Vector<float> acc)
	{
		// Vector.FusedMultiplyAdd is not accelerated for Vector<T>; use the hardware instruction of
		// the width Vector<T> has on this machine, else a separate multiply and add.
		if (System.Runtime.Intrinsics.X86.Fma.IsSupported && Vector<float>.Count == 8)
			return System
				.Runtime.Intrinsics.X86.Fma.MultiplyAdd(
					x.AsVector256(),
					y.AsVector256(),
					acc.AsVector256()
				)
				.AsVector();
		if (System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported && Vector<float>.Count == 4)
			return System
				.Runtime.Intrinsics.Arm.AdvSimd.FusedMultiplyAdd(
					acc.AsVector128(),
					x.AsVector128(),
					y.AsVector128()
				)
				.AsVector();
		return acc + x * y;
	}

	public static float Dot(float* x, float* y, int k)
	{
		var w = Vector<float>.Count;
		var acc0 = Vector<float>.Zero;
		var acc1 = Vector<float>.Zero;
		var p = 0;
		for (; p + 2 * w <= k; p += 2 * w)
		{
			acc0 = Fma(Load(x + p), Load(y + p), acc0);
			acc1 = Fma(Load(x + p + w), Load(y + p + w), acc1);
		}
		for (; p + w <= k; p += w)
			acc0 = Fma(Load(x + p), Load(y + p), acc0);
		var sum = Vector.Sum(acc0 + acc1);
		for (; p < k; p++)
			sum += x[p] * y[p];
		return sum;
	}

	private static void Dot1x4(
		float* a,
		float* b,
		int ldb,
		int k,
		out float r0,
		out float r1,
		out float r2,
		out float r3
	)
	{
		var w = Vector<float>.Count;
		var b0 = b;
		var b1 = b + ldb;
		var b2 = b1 + ldb;
		var b3 = b2 + ldb;
		Vector<float> s0 = default,
			s1 = default,
			s2 = default,
			s3 = default;
		var p = 0;
		for (; p + w <= k; p += w)
		{
			var av = Load(a + p);
			s0 = Fma(av, Load(b0 + p), s0);
			s1 = Fma(av, Load(b1 + p), s1);
			s2 = Fma(av, Load(b2 + p), s2);
			s3 = Fma(av, Load(b3 + p), s3);
		}
		r0 = Vector.Sum(s0);
		r1 = Vector.Sum(s1);
		r2 = Vector.Sum(s2);
		r3 = Vector.Sum(s3);
		for (; p < k; p++)
		{
			var av = a[p];
			r0 += av * b0[p];
			r1 += av * b1[p];
			r2 += av * b2[p];
			r3 += av * b3[p];
		}
	}

	private static void Dot2x4(
		float* a0,
		float* a1,
		float* b,
		int ldb,
		int k,
		out float r00,
		out float r01,
		out float r02,
		out float r03,
		out float r10,
		out float r11,
		out float r12,
		out float r13
	)
	{
		var w = Vector<float>.Count;
		var b0 = b;
		var b1 = b + ldb;
		var b2 = b1 + ldb;
		var b3 = b2 + ldb;
		Vector<float> s00 = default,
			s01 = default,
			s02 = default,
			s03 = default;
		Vector<float> s10 = default,
			s11 = default,
			s12 = default,
			s13 = default;
		var p = 0;
		for (; p + w <= k; p += w)
		{
			var x0 = Load(a0 + p);
			var x1 = Load(a1 + p);
			var y = Load(b0 + p);
			s00 = Fma(x0, y, s00);
			s10 = Fma(x1, y, s10);
			y = Load(b1 + p);
			s01 = Fma(x0, y, s01);
			s11 = Fma(x1, y, s11);
			y = Load(b2 + p);
			s02 = Fma(x0, y, s02);
			s12 = Fma(x1, y, s12);
			y = Load(b3 + p);
			s03 = Fma(x0, y, s03);
			s13 = Fma(x1, y, s13);
		}
		r00 = Vector.Sum(s00);
		r01 = Vector.Sum(s01);
		r02 = Vector.Sum(s02);
		r03 = Vector.Sum(s03);
		r10 = Vector.Sum(s10);
		r11 = Vector.Sum(s11);
		r12 = Vector.Sum(s12);
		r13 = Vector.Sum(s13);
		for (; p < k; p++)
		{
			var x0 = a0[p];
			var x1 = a1[p];
			r00 += x0 * b0[p];
			r01 += x0 * b1[p];
			r02 += x0 * b2[p];
			r03 += x0 * b3[p];
			r10 += x1 * b0[p];
			r11 += x1 * b1[p];
			r12 += x1 * b2[p];
			r13 += x1 * b3[p];
		}
	}
}
