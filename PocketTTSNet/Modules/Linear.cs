using PocketTTSNet.Numerics;

namespace PocketTTSNet.Modules;

/// <summary><c>nn.Linear</c>: <c>y = x W^T + b</c> with <c>W</c> of shape <c>[Out, In]</c>.</summary>
internal sealed class Linear
{
	public int In { get; }
	public int Out { get; }
	private readonly float[]? _weight;
	private readonly ushort[]? _weightBf16;
	private readonly float[]? _bias;

	public Linear(WeightStore w, int inFeatures, int outFeatures, bool bias)
	{
		In = inFeatures;
		Out = outFeatures;
		var weight = w.Get("weight", outFeatures, inFeatures);
		if (w.PreferBf16 && GemmBf16.IsSupported)
			_weightBf16 = GemmBf16.TryFromFloat32(weight);
		if (_weightBf16 == null)
			_weight = weight;
		_bias = bias ? w.Get("bias", outFeatures) : null;
	}

	/// <summary>Wraps an existing <c>[Out, In]</c> weight.</summary>
	public Linear(float[] weight, int inFeatures, int outFeatures, float[]? bias = null)
	{
		In = inFeatures;
		Out = outFeatures;
		_weight = weight;
		_bias = bias;
	}

	public void Forward(ReadOnlySpan<float> x, int rows, Span<float> y)
	{
		if (_weightBf16 != null)
			GemmBf16.MatMulTransB(x, rows, In, _weightBf16, Out, y, _bias);
		else
			Gemm.MatMulTransB(x, rows, In, _weight, Out, y, _bias);
	}

	public Mat Forward(Mat x)
	{
		var y = Mat.Rent(x.Rows, Out);
		Forward(x.Span, x.Rows, y.Span);
		return y;
	}
}

/// <summary>Layer normalization over the last axis, optionally with an affine transform.</summary>
internal sealed class LayerNorm
{
	private readonly int _dim;
	private readonly float _eps;
	private readonly float[]? _weight;
	private readonly float[]? _bias;

	public LayerNorm(WeightStore? w, int dim, float eps, bool affine = true)
	{
		_dim = dim;
		_eps = eps;
		if (affine)
		{
			ArgumentNullException.ThrowIfNull(w);
			_weight = w.Get("weight", dim);
			_bias = w.Get("bias", dim);
		}
	}

	public void Forward(ReadOnlySpan<float> x, Span<float> y, int rows) =>
		Ops.LayerNorm(x, y, rows, _dim, _weight, _bias, _eps);

	public Mat Forward(Mat x)
	{
		var y = Mat.Rent(x.Rows, x.Cols);
		Forward(x.Span, y.Span, x.Rows);
		return y;
	}
}
