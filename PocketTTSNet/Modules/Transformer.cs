using System.Numerics.Tensors;
using PocketTTSNet.Numerics;

namespace PocketTTSNet.Modules;

/// <summary>
/// Key/value cache of one attention layer. Holds the positions <c>[Start, Offset)</c>; with a
/// finite context window the positions no query can reach any more are dropped.
/// </summary>
internal sealed class KvCache : IStreamingState
{
	public int Heads { get; }
	public int HeadDim { get; }
	public int? Context { get; }

	/// <summary>Absolute position of the next write, which is also the RoPE offset.</summary>
	public int Offset { get; set; }

	/// <summary>Absolute position of the first entry held.</summary>
	public int Start { get; private set; }

	public float[] Keys { get; private set; }
	public float[] Values { get; private set; }

	public int Count => Offset - Start;
	private int Stride => Heads * HeadDim;

	public KvCache(int heads, int headDim, int? context, int capacity = 64)
	{
		Heads = heads;
		HeadDim = headDim;
		Context = context;
		Keys = new float[Math.Max(1, capacity) * heads * headDim];
		Values = new float[Keys.Length];
	}

	public IStreamingState Clone()
	{
		var copy = new KvCache(Heads, HeadDim, Context, Math.Max(1, Count))
		{
			Offset = Offset,
			Start = Start,
		};
		Keys.AsSpan(0, Count * Stride).CopyTo(copy.Keys);
		Values.AsSpan(0, Count * Stride).CopyTo(copy.Values);
		return copy;
	}

	/// <summary>Appends <paramref name="t"/> positions of keys and values, <c>[t, heads, headDim]</c>.</summary>
	public void Append(ReadOnlySpan<float> k, ReadOnlySpan<float> v, int t)
	{
		if (Context is { } context)
		{
			// The first query of this call is at Offset: keys before Offset - context + 1 are dead.
			var keepFrom = Math.Max(Start, Offset - context + 1);
			var drop = keepFrom - Start;
			if (drop > 0 && drop >= Count / 2)
			{
				var keep = Count - drop;
				Keys.AsSpan(drop * Stride, keep * Stride).CopyTo(Keys);
				Values.AsSpan(drop * Stride, keep * Stride).CopyTo(Values);
				Start = keepFrom;
			}
		}
		var needed = (Count + t) * Stride;
		if (needed > Keys.Length)
		{
			var size = Math.Max(needed, Keys.Length * 2);
			var keys = new float[size];
			var values = new float[size];
			Keys.AsSpan(0, Count * Stride).CopyTo(keys);
			Values.AsSpan(0, Count * Stride).CopyTo(values);
			Keys = keys;
			Values = values;
		}
		k[..(t * Stride)].CopyTo(Keys.AsSpan(Count * Stride));
		v[..(t * Stride)].CopyTo(Values.AsSpan(Count * Stride));
	}

	/// <summary>Replaces the content: positions <c>[0, offset)</c> from <c>[2, offset, heads, headDim]</c>.</summary>
	public void Load(ReadOnlySpan<float> keys, ReadOnlySpan<float> values, int offset)
	{
		Start = 0;
		Offset = 0;
		Keys = new float[Math.Max(1, offset + 64) * Stride];
		Values = new float[Keys.Length];
		keys[..(offset * Stride)].CopyTo(Keys);
		values[..(offset * Stride)].CopyTo(Values);
		Offset = offset;
	}
}

internal static class Rope
{
	/// <summary>
	/// Rotates interleaved pairs <c>(2i, 2i + 1)</c> of each head of <paramref name="x"/>
	/// (<c>[t, heads, headDim]</c>, stride <paramref name="rowStride"/>) by position.
	/// </summary>
	public static void Apply(
		Span<float> x,
		int t,
		int heads,
		int headDim,
		int rowStride,
		int offset,
		float maxPeriod
	)
	{
		var half = headDim / 2;
		var scale = (float)(-Math.Log(maxPeriod) * 2 / headDim);
		Span<float> cos = stackalloc float[half];
		Span<float> sin = stackalloc float[half];
		for (var i = 0; i < t; i++)
		{
			var pos = (float)(offset + i);
			for (var d = 0; d < half; d++)
			{
				var angle = MathF.Exp(d * scale) * pos;
				cos[d] = MathF.Cos(angle);
				sin[d] = MathF.Sin(angle);
			}
			var row = x.Slice(i * rowStride, heads * headDim);
			for (var h = 0; h < heads; h++)
			{
				var head = row.Slice(h * headDim, headDim);
				for (var d = 0; d < half; d++)
				{
					var re = head[2 * d];
					var im = head[2 * d + 1];
					head[2 * d] = re * cos[d] - im * sin[d];
					head[2 * d + 1] = re * sin[d] + im * cos[d];
				}
			}
		}
	}
}

/// <summary>Streaming multi-head (optionally grouped-query) self-attention with RoPE.</summary>
internal sealed class StreamingAttention
{
	private readonly int _embed;
	private readonly int _heads;
	private readonly int _kvHeads;
	private readonly int _headDim;
	private readonly int _attnDim;
	private readonly int? _context;
	private readonly float _maxPeriod;
	private readonly Linear _inProj;
	private readonly Linear _outProj;
	private readonly int _stateIndex;

	public StreamingAttention(
		WeightStore w,
		StateLayout layout,
		int embedDim,
		int numHeads,
		int? context,
		float maxPeriod,
		int? attnDim = null,
		int? numKvHeads = null
	)
	{
		_embed = embedDim;
		_heads = numHeads;
		_attnDim = attnDim ?? embedDim;
		_kvHeads = numKvHeads ?? numHeads;
		_headDim = _attnDim / numHeads;
		_context = context;
		_maxPeriod = maxPeriod;
		var kvDim = _headDim * _kvHeads;
		_inProj = new Linear(w.Sub("in_proj"), embedDim, _attnDim + 2 * kvDim, bias: false);
		_outProj = new Linear(w.Sub("out_proj"), _attnDim, embedDim, bias: false);
		var kvHeads = _kvHeads;
		var headDim = _headDim;
		_stateIndex = layout.Add(() => new KvCache(kvHeads, headDim, context));
	}

	public int StateIndex => _stateIndex;
	public int KvHeads => _kvHeads;
	public int HeadDim => _headDim;

	public Mat Forward(Mat x, StreamState stateSet)
	{
		var t = x.Rows;
		var cache = stateSet.Get<KvCache>(_stateIndex);
		var kvDim = _headDim * _kvHeads;
		var projDim = _attnDim + 2 * kvDim;
		using var proj = _inProj.Forward(x);
		var offset = cache.Offset;
		var ps = proj.Span;
		Rope.Apply(ps, t, _heads, _headDim, projDim, offset, _maxPeriod);
		Rope.Apply(ps[_attnDim..], t, _kvHeads, _headDim, projDim, offset, _maxPeriod);

		using var k = Mat.Rent(t, kvDim);
		using var v = Mat.Rent(t, kvDim);
		for (var i = 0; i < t; i++)
		{
			ps.Slice(i * projDim + _attnDim, kvDim).CopyTo(k.Row(i));
			ps.Slice(i * projDim + _attnDim + kvDim, kvDim).CopyTo(v.Row(i));
		}
		cache.Append(k.Span, v.Span, t);
		cache.Offset = offset + t;

		using var attn = Mat.Rent(t, _attnDim);
		var keys = cache.Keys;
		var values = cache.Values;
		var start = cache.Start;
		var count = cache.Count;
		var group = _heads / _kvHeads;
		var scale = 1.0f / MathF.Sqrt(_headDim);
		var projArray = proj.Array;
		var attnArray = attn.Array;

		void Head(int index)
		{
			var h = index % _heads;
			var i = index / _heads;
			var kvh = h / group;
			var pos = offset + i;
			var first = _context is { } c ? Math.Max(start, pos - c + 1) : start;
			var last = pos; // inclusive
			var n = last - first + 1;
			var q = projArray.AsSpan(i * projDim + h * _headDim, _headDim);
			var scores = n <= 1024 ? stackalloc float[n] : new float[n];
			var stride = _kvHeads * _headDim;
			for (var j = 0; j < n; j++)
			{
				var kp = (first - start + j) * stride + kvh * _headDim;
				scores[j] = TensorPrimitives.Dot(q, keys.AsSpan(kp, _headDim)) * scale;
			}
			Ops.SoftmaxInPlace(scores);
			var o = attnArray.AsSpan(i * _attnDim + h * _headDim, _headDim);
			o.Clear();
			for (var j = 0; j < n; j++)
			{
				var vp = (first - start + j) * stride + kvh * _headDim;
				TensorPrimitives.MultiplyAdd(values.AsSpan(vp, _headDim), scores[j], o, o);
			}
		}

		var jobs = t * _heads;
		var threads = Gemm.MaxThreads > 0 ? Gemm.MaxThreads : Environment.ProcessorCount;
		if (threads > 1 && (long)jobs * count * _headDim > 1 << 20)
			Parallel.For(0, jobs, new ParallelOptions { MaxDegreeOfParallelism = threads }, Head);
		else
			for (var j = 0; j < jobs; j++)
				Head(j);

		return _outProj.Forward(attn);
	}
}

internal sealed class TransformerLayer
{
	private readonly StreamingAttention _attn;
	private readonly LayerNorm _norm1;
	private readonly LayerNorm _norm2;
	private readonly Linear _linear1;
	private readonly Linear _linear2;
	private readonly float[]? _scale1;
	private readonly float[]? _scale2;

	public StreamingAttention Attention => _attn;

	public TransformerLayer(
		WeightStore w,
		StateLayout layout,
		int dModel,
		int numHeads,
		int dimFeedforward,
		int? context,
		float maxPeriod,
		bool layerScale,
		int? attnDim,
		int? numKvHeads
	)
	{
		_attn = new StreamingAttention(
			w.Sub("self_attn"),
			layout,
			dModel,
			numHeads,
			context,
			maxPeriod,
			attnDim,
			numKvHeads
		);
		_norm1 = new LayerNorm(w.Sub("norm1"), dModel, 1e-5f);
		_norm2 = new LayerNorm(w.Sub("norm2"), dModel, 1e-5f);
		_linear1 = new Linear(w.Sub("linear1"), dModel, dimFeedforward, bias: false);
		_linear2 = new Linear(w.Sub("linear2"), dimFeedforward, dModel, bias: false);
		if (layerScale)
		{
			_scale1 = w.Get("layer_scale_1.scale", dModel);
			_scale2 = w.Get("layer_scale_2.scale", dModel);
		}
	}

	/// <summary>In place on <paramref name="x"/> (<c>[t, dModel]</c>).</summary>
	public void Forward(Mat x, StreamState state)
	{
		using (var h = _norm1.Forward(x))
		using (var update = _attn.Forward(h, state))
			AddScaled(x, update, _scale1);
		using (var h = _norm2.Forward(x))
		using (var hidden = _linear1.Forward(h))
		{
			Ops.GeluTanh(hidden.Span);
			using var update = _linear2.Forward(hidden);
			AddScaled(x, update, _scale2);
		}
	}

	private static void AddScaled(Mat x, Mat update, float[]? scale)
	{
		if (scale == null)
		{
			TensorPrimitives.Add(x.Span, update.Span, x.Span);
			return;
		}
		for (var r = 0; r < x.Rows; r++)
			TensorPrimitives.MultiplyAdd(update.Row(r), scale, x.Row(r), x.Row(r));
	}
}

internal sealed class StreamingTransformer
{
	public TransformerLayer[] Layers { get; }

	public StreamingTransformer(
		WeightStore w,
		StateLayout layout,
		int dModel,
		int numHeads,
		int numLayers,
		int dimFeedforward,
		int? context,
		float maxPeriod,
		bool layerScale,
		int? attnDim = null,
		int? numKvHeads = null
	)
	{
		Layers = new TransformerLayer[numLayers];
		for (var i = 0; i < numLayers; i++)
			Layers[i] = new TransformerLayer(
				w.Sub($"layers.{i}"),
				layout,
				dModel,
				numHeads,
				dimFeedforward,
				context,
				maxPeriod,
				layerScale,
				attnDim,
				numKvHeads
			);
	}

	public void Forward(Mat x, StreamState state)
	{
		foreach (var layer in Layers)
			layer.Forward(x, state);
	}
}

/// <summary>Mimi's transformer: <c>[channels, time]</c> in and out, with optional projections.</summary>
internal sealed class ProjectedTransformer
{
	private readonly StreamingTransformer _transformer;
	private readonly Linear? _inputProj;
	private readonly Linear? _outputProj;
	public int OutputDimension { get; }

	public ProjectedTransformer(WeightStore w, StateLayout layout, MimiTransformerConfig c)
	{
		_transformer = new StreamingTransformer(
			w.Sub("transformer"),
			layout,
			c.DModel,
			c.NumHeads,
			c.NumLayers,
			c.DimFeedforward,
			c.Context,
			(float)c.MaxPeriod,
			layerScale: true
		);
		if (c.DModel != c.InputDimension)
			_inputProj = new Linear(w.Sub("input_proj"), c.InputDimension, c.DModel, bias: false);
		var output = c.OutputDimensions[0];
		OutputDimension = output;
		if (output != c.DModel)
			_outputProj = new Linear(w.Sub("output_projs.0"), c.DModel, output, bias: false);
	}

	public Mat Forward(Mat x, StreamState state)
	{
		var h = x.Transposed();
		if (_inputProj != null)
		{
			var p = _inputProj.Forward(h);
			h.Dispose();
			h = p;
		}
		_transformer.Forward(h, state);
		if (_outputProj != null)
		{
			var p = _outputProj.Forward(h);
			h.Dispose();
			h = p;
		}
		var y = h.Transposed();
		h.Dispose();
		return y;
	}
}
