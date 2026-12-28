using System.Numerics.Tensors;
using PocketTTSNet.Numerics;

namespace PocketTTSNet.Modules;

/// <summary>A layer of a SEANet stack: input and output are <c>[channels, time]</c>.</summary>
internal interface ISeqLayer
{
	Mat Forward(Mat x, StreamState state);
}

internal sealed class EluLayer : ISeqLayer
{
	public Mat Forward(Mat x, StreamState state)
	{
		var y = Mat.Rent(x.Rows, x.Cols);
		Ops.Elu(x.Span, y.Span);
		return y;
	}
}

internal sealed class ConvState(float[] previous) : IStreamingState
{
	public float[] Previous { get; } = previous;
	public bool First { get; set; } = true;

	public IStreamingState Clone() => new ConvState((float[])Previous.Clone()) { First = First };
}

/// <summary>
/// Causal streaming <c>Conv1d</c> (groups = 1). The state keeps the last
/// <c>effective_kernel - stride</c> input steps, zeros at the start (or the first input step
/// repeated with <c>replicate</c> padding), so a stream gives the same output however it is cut.
/// </summary>
internal sealed class StreamingConv1d : ISeqLayer
{
	private readonly int _in;
	private readonly int _out;
	private readonly int _kernel;
	private readonly int _stride;
	private readonly int _dilation;
	private readonly bool _replicate;
	private readonly float[] _weight; // [out, in * kernel]
	private readonly float[]? _bias;
	private readonly int _stateIndex;
	private readonly int _history;

	public StreamingConv1d(
		WeightStore w,
		StateLayout layout,
		int inChannels,
		int outChannels,
		int kernelSize,
		int stride = 1,
		int dilation = 1,
		bool bias = true,
		string padMode = "constant"
	)
	{
		if (padMode is not ("constant" or "replicate"))
			throw new NotSupportedException($"Unsupported pad mode '{padMode}'.");
		_in = inChannels;
		_out = outChannels;
		_kernel = kernelSize;
		_stride = stride;
		_dilation = dilation;
		_replicate = padMode == "replicate";
		_weight = w.Get("conv.weight", outChannels, inChannels, kernelSize);
		_bias = bias ? w.Get("conv.bias", outChannels) : null;
		_history = (kernelSize - 1) * dilation + 1 - stride;
		var history = _history;
		_stateIndex = layout.Add(() => new ConvState(new float[inChannels * Math.Max(0, history)]));
	}

	public Mat Forward(Mat x, StreamState stateSet)
	{
		var t = x.Cols;
		if (x.Rows != _in)
			throw new ArgumentException($"Conv expects {_in} channels, got {x.Rows}.");
		if (t == 0 || t % _stride != 0)
			throw new ArgumentException("Steps must be a positive multiple of the stride.");
		var state = stateSet.Get<ConvState>(_stateIndex);
		var tp = _history;
		var total = tp + t;
		using var xcat = Mat.Rent(_in, total);
		for (var c = 0; c < _in; c++)
		{
			var row = xcat.Row(c);
			if (tp > 0)
			{
				var prev = state.Previous.AsSpan(c * tp, tp);
				if (_replicate && state.First)
					prev.Fill(x.Row(c)[0]);
				prev.CopyTo(row);
			}
			x.Row(c).CopyTo(row[tp..]);
		}
		if (tp > 0)
		{
			for (var c = 0; c < _in; c++)
				xcat.Row(c).Slice(total - tp, tp).CopyTo(state.Previous.AsSpan(c * tp, tp));
			if (_replicate)
				state.First = false;
		}

		var tout = (total - ((_kernel - 1) * _dilation + 1)) / _stride + 1;
		var y = Mat.Rent(_out, tout);
		var ck = _in * _kernel;
		if (_kernel == 1 && _stride == 1)
		{
			using var xt = xcat.Transposed();
			Gemm.MatMulTransB(_weight, _out, ck, xt.Span, tout, y.Span);
		}
		else
		{
			using var cols = Mat.Rent(tout, ck);
			var src = xcat.Array;
			var dst = cols.Array;
			for (var o = 0; o < tout; o++)
			{
				var drow = o * ck;
				var start = o * _stride;
				for (var c = 0; c < _in; c++)
				{
					var srow = c * total + start;
					var d = drow + c * _kernel;
					for (var k = 0; k < _kernel; k++)
						dst[d + k] = src[srow + k * _dilation];
				}
			}
			Gemm.MatMulTransB(_weight, _out, ck, cols.Span, tout, y.Span);
		}
		if (_bias != null)
			for (var o = 0; o < _out; o++)
				TensorPrimitives.Add(y.Row(o), _bias[o], y.Row(o));
		return y;
	}
}

internal sealed class ConvTrState(float[] partial) : IStreamingState
{
	public float[] Partial { get; } = partial;

	public IStreamingState Clone() => new ConvTrState((float[])Partial.Clone());
}

/// <summary>
/// Streaming <c>ConvTranspose1d</c>: the overlapping <c>kernel - stride</c> tail of each call is
/// held back (without bias) and added to the head of the next one.
/// </summary>
internal sealed class StreamingConvTranspose1d : ISeqLayer
{
	private readonly int _in;
	private readonly int _out;
	private readonly int _kernel;
	private readonly int _stride;
	private readonly int _groups;
	private readonly float[] _weight; // groups == 1: [out * kernel, in]; else torch layout [in, out / groups, kernel]
	private readonly float[]? _bias;
	private readonly int _stateIndex;

	public StreamingConvTranspose1d(
		WeightStore w,
		StateLayout layout,
		int inChannels,
		int outChannels,
		int kernelSize,
		int stride,
		int groups = 1,
		bool bias = true
	)
	{
		_in = inChannels;
		_out = outChannels;
		_kernel = kernelSize;
		_stride = stride;
		_groups = groups;
		var raw = w.Get("convtr.weight", inChannels, outChannels / groups, kernelSize);
		if (groups == 1)
		{
			// [in, out, k] -> [out * k, in] so the product is one GEMM.
			_weight = new float[raw.Length];
			for (var i = 0; i < inChannels; i++)
			for (var o = 0; o < outChannels; o++)
			for (var k = 0; k < kernelSize; k++)
				_weight[(o * kernelSize + k) * inChannels + i] = raw[
					(i * outChannels + o) * kernelSize + k
				];
		}
		else
		{
			_weight = raw;
		}
		_bias = bias ? w.Get("convtr.bias", outChannels) : null;
		var pt = kernelSize - stride;
		_stateIndex = layout.Add(() => new ConvTrState(new float[outChannels * pt]));
	}

	public Mat Forward(Mat x, StreamState stateSet)
	{
		var t = x.Cols;
		var full = (t - 1) * _stride + _kernel;
		using var y = Mat.Rent(_out, full, clear: true);
		if (_groups == 1)
		{
			using var xt = x.Transposed(); // [t, in]
			using var z = Mat.Rent(_out * _kernel, t);
			Gemm.MatMulTransB(_weight, _out * _kernel, _in, xt.Span, t, z.Span);
			for (var o = 0; o < _out; o++)
			{
				var yr = y.Row(o);
				for (var k = 0; k < _kernel; k++)
				{
					var zr = z.Row(o * _kernel + k);
					for (var i = 0; i < t; i++)
						yr[i * _stride + k] += zr[i];
				}
			}
		}
		else
		{
			var inPerGroup = _in / _groups;
			var outPerGroup = _out / _groups;
			for (var g = 0; g < _groups; g++)
			for (var ii = 0; ii < inPerGroup; ii++)
			{
				var ci = g * inPerGroup + ii;
				var xr = x.Row(ci);
				for (var oo = 0; oo < outPerGroup; oo++)
				{
					var yr = y.Row(g * outPerGroup + oo);
					var wk = _weight.AsSpan((ci * outPerGroup + oo) * _kernel, _kernel);
					for (var i = 0; i < t; i++)
					{
						var xv = xr[i];
						var dst = yr.Slice(i * _stride, _kernel);
						for (var k = 0; k < _kernel; k++)
							dst[k] += xv * wk[k];
					}
				}
			}
		}
		if (_bias != null)
			for (var o = 0; o < _out; o++)
				TensorPrimitives.Add(y.Row(o), _bias[o], y.Row(o));

		var state = stateSet.Get<ConvTrState>(_stateIndex);
		var pt = _kernel - _stride;
		var outLen = full - pt;
		var result = Mat.Rent(_out, outLen);
		for (var o = 0; o < _out; o++)
		{
			var yr = y.Row(o);
			if (pt > 0)
			{
				var partial = state.Partial.AsSpan(o * pt, pt);
				TensorPrimitives.Add(yr[..pt], partial, yr[..pt]);
				var tail = yr.Slice(full - pt, pt);
				if (_bias != null)
					TensorPrimitives.Subtract(tail, _bias[o], partial);
				else
					tail.CopyTo(partial);
			}
			yr[..outLen].CopyTo(result.Row(o));
		}
		return result;
	}
}
