using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace PocketTTSNet.Numerics;

/// <summary>
/// <see cref="Gemm.MatMulTransB"/> with <c>B</c> stored as bfloat16, the format of the released
/// weights: same results as the float32 weights loaded from them, half the memory traffic,
/// which is what bounds a generation step. Needs AVX2 and FMA; see <see cref="IsSupported"/>.
/// </summary>
internal static unsafe class GemmBf16
{
	private const long ParallelThreshold = 1 << 18;

	public static bool IsSupported => Avx2.IsSupported && Fma.IsSupported;

	/// <summary>Packs float32 values that are exactly bfloat16 (as weights read from bf16 are); null otherwise.</summary>
	public static ushort[]? TryFromFloat32(ReadOnlySpan<float> values)
	{
		var result = new ushort[values.Length];
		for (var i = 0; i < values.Length; i++)
		{
			var bits = BitConverter.SingleToUInt32Bits(values[i]);
			if ((bits & 0xFFFF) != 0)
				return null;
			result[i] = (ushort)(bits >> 16);
		}
		return result;
	}

	public static void MatMulTransB(
		ReadOnlySpan<float> a,
		int m,
		int k,
		ReadOnlySpan<ushort> b,
		int n,
		Span<float> c,
		ReadOnlySpan<float> bias = default
	)
	{
		if (a.Length < (long)m * k || b.Length < (long)n * k || c.Length < (long)m * n)
			throw new ArgumentException("Matrix sizes do not match the spans.");
		if (m == 0 || n == 0)
			return;
		fixed (float* pa = a)
		fixed (ushort* pb = b)
		fixed (float* pc = c)
		fixed (float* pbias = bias)
		{
			var biasPtr = bias.IsEmpty ? null : pbias;
			var threads = Gemm.MaxThreads > 0 ? Gemm.MaxThreads : Environment.ProcessorCount;
			if ((long)m * n * k < ParallelThreshold || threads == 1)
			{
				Kernel(pa, pb, pc, m, n, 0, n, k, biasPtr);
				return;
			}
			var block = Math.Max(16, (n + threads * 4 - 1) / (threads * 4));
			block = (block + 3) & ~3;
			var blocks = (n + block - 1) / block;
			nint ia = (nint)pa,
				ib = (nint)pb,
				ic = (nint)pc,
				ibias = (nint)biasPtr;
			Parallel.For(0, blocks, new ParallelOptions { MaxDegreeOfParallelism = threads }, i =>
				Kernel(
					(float*)ia,
					(ushort*)ib,
					(float*)ic,
					m,
					n,
					i * block,
					Math.Min(n, (i + 1) * block),
					k,
					(float*)ibias
				)
			);
		}
	}

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	private static Vector256<float> Load(ushort* p) =>
		Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int32(Sse2.LoadVector128(p)), 16).AsSingle();

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	private static float Widen(ushort v) => BitConverter.UInt32BitsToSingle((uint)v << 16);

	private static void Kernel(
		float* a,
		ushort* b,
		float* c,
		int m,
		int ldc,
		int n0,
		int n1,
		int k,
		float* bias
	)
	{
		const int NTile = 64;
		for (var nt = n0; nt < n1; nt += NTile)
		{
			var ntEnd = Math.Min(n1, nt + NTile);
			var i = 0;
			for (; i + 1 < m; i += 2)
			{
				var a0 = a + (long)i * k;
				var a1 = a0 + k;
				var c0 = c + (long)i * ldc;
				var c1 = c0 + ldc;
				for (var j = nt; j < ntEnd; j++)
				{
					Dot2(a0, a1, b + (long)j * k, k, out var r0, out var r1);
					var bv = bias != null ? bias[j] : 0f;
					c0[j] = r0 + bv;
					c1[j] = r1 + bv;
				}
			}
			for (; i < m; i++)
			{
				var a0 = a + (long)i * k;
				var c0 = c + (long)i * ldc;
				var j = nt;
				for (; j + 3 < ntEnd; j += 4)
				{
					Dot1x4(a0, b + (long)j * k, k, out var r0, out var r1, out var r2, out var r3);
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
					Dot2(a0, a0, b + (long)j * k, k, out var r0, out _);
					c0[j] = r0 + (bias != null ? bias[j] : 0f);
				}
			}
		}
	}

	private static void Dot2(float* a0, float* a1, ushort* b, int k, out float r0, out float r1)
	{
		Vector256<float> s0 = default,
			s1 = default,
			t0 = default,
			t1 = default;
		var p = 0;
		for (; p + 16 <= k; p += 16)
		{
			var y = Load(b + p);
			var z = Load(b + p + 8);
			s0 = Fma.MultiplyAdd(Avx.LoadVector256(a0 + p), y, s0);
			s1 = Fma.MultiplyAdd(Avx.LoadVector256(a1 + p), y, s1);
			t0 = Fma.MultiplyAdd(Avx.LoadVector256(a0 + p + 8), z, t0);
			t1 = Fma.MultiplyAdd(Avx.LoadVector256(a1 + p + 8), z, t1);
		}
		for (; p + 8 <= k; p += 8)
		{
			var y = Load(b + p);
			s0 = Fma.MultiplyAdd(Avx.LoadVector256(a0 + p), y, s0);
			s1 = Fma.MultiplyAdd(Avx.LoadVector256(a1 + p), y, s1);
		}
		r0 = Vector256.Sum(s0 + t0);
		r1 = Vector256.Sum(s1 + t1);
		for (; p < k; p++)
		{
			var y = Widen(b[p]);
			r0 += a0[p] * y;
			r1 += a1[p] * y;
		}
	}

	private static void Dot1x4(
		float* a,
		ushort* b,
		int k,
		out float r0,
		out float r1,
		out float r2,
		out float r3
	)
	{
		var b0 = b;
		var b1 = b + k;
		var b2 = b1 + k;
		var b3 = b2 + k;
		Vector256<float> s0 = default,
			s1 = default,
			s2 = default,
			s3 = default;
		var p = 0;
		for (; p + 8 <= k; p += 8)
		{
			var x = Avx.LoadVector256(a + p);
			s0 = Fma.MultiplyAdd(x, Load(b0 + p), s0);
			s1 = Fma.MultiplyAdd(x, Load(b1 + p), s1);
			s2 = Fma.MultiplyAdd(x, Load(b2 + p), s2);
			s3 = Fma.MultiplyAdd(x, Load(b3 + p), s3);
		}
		r0 = Vector256.Sum(s0);
		r1 = Vector256.Sum(s1);
		r2 = Vector256.Sum(s2);
		r3 = Vector256.Sum(s3);
		for (; p < k; p++)
		{
			var x = a[p];
			r0 += x * Widen(b0[p]);
			r1 += x * Widen(b1[p]);
			r2 += x * Widen(b2[p]);
			r3 += x * Widen(b3[p]);
		}
	}
}
