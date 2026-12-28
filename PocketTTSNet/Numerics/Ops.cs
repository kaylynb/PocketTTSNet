using System.Numerics.Tensors;

namespace PocketTTSNet.Numerics;

/// <summary>Element-wise and row-wise kernels on row-major <c>float</c> buffers.</summary>
internal static class Ops
{
	/// <summary>LayerNorm over the last axis (biased variance), as <c>nn.LayerNorm</c>.</summary>
	public static void LayerNorm(
		ReadOnlySpan<float> x,
		Span<float> y,
		int rows,
		int cols,
		ReadOnlySpan<float> weight,
		ReadOnlySpan<float> bias,
		float eps
	)
	{
		for (var r = 0; r < rows; r++)
		{
			var xr = x.Slice(r * cols, cols);
			var yr = y.Slice(r * cols, cols);
			var mean = TensorPrimitives.Sum(xr) / cols;
			var variance = 0.0f;
			for (var i = 0; i < cols; i++)
			{
				var d = xr[i] - mean;
				variance += d * d;
			}
			variance /= cols;
			var inv = 1.0f / MathF.Sqrt(variance + eps);
			for (var i = 0; i < cols; i++)
			{
				var v = (xr[i] - mean) * inv;
				if (!weight.IsEmpty)
					v = v * weight[i] + bias[i];
				yr[i] = v;
			}
		}
	}

	/// <summary>
	/// The flow head's RMSNorm, which despite its name divides by the square root of the
	/// unbiased variance (<c>x.var(dim=-1)</c>) plus eps.
	/// </summary>
	public static void VarianceNorm(
		Span<float> x,
		int rows,
		int cols,
		ReadOnlySpan<float> alpha,
		float eps
	)
	{
		for (var r = 0; r < rows; r++)
		{
			var xr = x.Slice(r * cols, cols);
			var mean = TensorPrimitives.Sum(xr) / cols;
			var variance = 0.0f;
			for (var i = 0; i < cols; i++)
			{
				var d = xr[i] - mean;
				variance += d * d;
			}
			variance /= cols - 1;
			var inv = 1.0f / MathF.Sqrt(variance + eps);
			for (var i = 0; i < cols; i++)
				xr[i] = xr[i] * alpha[i] * inv;
		}
	}

	/// <summary>GELU, tanh approximation, in place.</summary>
	public static void GeluTanh(Span<float> x)
	{
		const float c = 0.7978845608028654f; // sqrt(2 / pi)
		for (var i = 0; i < x.Length; i++)
		{
			var v = x[i];
			x[i] = 0.5f * v * (1.0f + MathF.Tanh(c * (v + 0.044715f * v * v * v)));
		}
	}

	/// <summary>SiLU (x * sigmoid(x)) from <paramref name="x"/> into <paramref name="y"/>; may alias.</summary>
	public static void Silu(ReadOnlySpan<float> x, Span<float> y)
	{
		for (var i = 0; i < x.Length; i++)
		{
			var v = x[i];
			y[i] = v / (1.0f + MathF.Exp(-v));
		}
	}

	/// <summary>ELU with alpha = 1 from <paramref name="x"/> into <paramref name="y"/>; may alias.</summary>
	public static void Elu(ReadOnlySpan<float> x, Span<float> y)
	{
		const int Chunk = 256;
		Span<float> tmp = stackalloc float[Chunk];
		for (var start = 0; start < x.Length; start += Chunk)
		{
			var len = Math.Min(Chunk, x.Length - start);
			var xs = x.Slice(start, len);
			var t = tmp[..len];
			TensorPrimitives.Min(xs, 0f, t);
			TensorPrimitives.Exp(t, t);
			var ys = y.Slice(start, len);
			for (var i = 0; i < len; i++)
				ys[i] = xs[i] > 0 ? xs[i] : t[i] - 1.0f;
		}
	}

	/// <summary>Softmax in place, shifted by the maximum so large logits do not overflow.</summary>
	public static void SoftmaxInPlace(Span<float> x)
	{
		var max = TensorPrimitives.Max(x);
		TensorPrimitives.Subtract(x, max, x);
		TensorPrimitives.Exp(x, x);
		var sum = TensorPrimitives.Sum(x);
		TensorPrimitives.Divide(x, sum, x);
	}

	/// <summary>Transpose a <c>[rows, cols]</c> matrix into <c>[cols, rows]</c>.</summary>
	public static void Transpose(ReadOnlySpan<float> x, Span<float> y, int rows, int cols)
	{
		const int Block = 32;
		for (var r0 = 0; r0 < rows; r0 += Block)
		{
			var r1 = Math.Min(rows, r0 + Block);
			for (var c0 = 0; c0 < cols; c0 += Block)
			{
				var c1 = Math.Min(cols, c0 + Block);
				for (var r = r0; r < r1; r++)
				for (var c = c0; c < c1; c++)
					y[c * rows + r] = x[r * cols + c];
			}
		}
	}
}
