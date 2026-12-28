using System.Numerics.Tensors;
using PocketTTSNet.Numerics;

namespace PocketTTSNet.Modules;

/// <summary>Sinusoidal timestep embedding followed by an MLP (<c>TimestepEmbedder</c>).</summary>
internal sealed class TimestepEmbedder
{
	private readonly float[] _freqs;
	private readonly Linear _mlp0;
	private readonly Linear _mlp2;
	private readonly float[] _alpha;
	private readonly int _hidden;

	public TimestepEmbedder(WeightStore w, int hidden)
	{
		_hidden = hidden;
		_freqs = w.Get("freqs");
		_mlp0 = new Linear(w.Sub("mlp.0"), 2 * _freqs.Length, hidden, bias: true);
		_mlp2 = new Linear(w.Sub("mlp.2"), hidden, hidden, bias: true);
		_alpha = w.Get("mlp.3.alpha", hidden);
	}

	public float[] Forward(float t)
	{
		var half = _freqs.Length;
		var emb = new float[2 * half];
		for (var i = 0; i < half; i++)
		{
			var arg = t * _freqs[i];
			emb[i] = MathF.Cos(arg);
			emb[half + i] = MathF.Sin(arg);
		}
		var h = new float[_hidden];
		_mlp0.Forward(emb, 1, h);
		Ops.Silu(h, h);
		var y = new float[_hidden];
		_mlp2.Forward(h, 1, y);
		Ops.VarianceNorm(y, 1, _hidden, _alpha, 1e-5f);
		return y;
	}
}

/// <summary>The sampler head (<c>SimpleMLPAdaLN</c>): maps noise to a latent, conditioned on the backbone.</summary>
internal sealed class FlowNet
{
	private readonly int _channels;
	private readonly int _latentDim;
	private readonly TimestepEmbedder[] _timeEmbed;
	private readonly Linear _condEmbed;
	private readonly Linear _inputProj;
	private readonly ResBlock[] _resBlocks;
	private readonly Linear _finalAdaLn;
	private readonly Linear _finalLinear;
	private readonly Dictionary<(int, float), float[]> _timeCache = [];
	private readonly Lock _timeLock = new();

	public int NumTimeConds => _timeEmbed.Length;

	public FlowNet(
		WeightStore w,
		int latentDim,
		int modelChannels,
		int condChannels,
		int depth,
		int numTimeConds
	)
	{
		_channels = modelChannels;
		_latentDim = latentDim;
		_timeEmbed =
		[
			.. Enumerable
				.Range(0, numTimeConds)
				.Select(i => new TimestepEmbedder(w.Sub($"time_embed.{i}"), modelChannels)),
		];
		_condEmbed = new Linear(w.Sub("cond_embed"), condChannels, modelChannels, bias: true);
		_inputProj = new Linear(w.Sub("input_proj"), latentDim, modelChannels, bias: true);
		_resBlocks =
		[
			.. Enumerable
				.Range(0, depth)
				.Select(i => new ResBlock(w.Sub($"res_blocks.{i}"), modelChannels)),
		];
		_finalAdaLn = new Linear(
			w.Sub("final_layer.adaLN_modulation.1"),
			modelChannels,
			2 * modelChannels,
			bias: true
		);
		_finalLinear = new Linear(
			w.Sub("final_layer.linear"),
			modelChannels,
			latentDim,
			bias: true
		);
	}

	private float[] TimeEmbedding(int index, float t)
	{
		lock (_timeLock)
		{
			if (!_timeCache.TryGetValue((index, t), out var e))
				_timeCache[(index, t)] = e = _timeEmbed[index].Forward(t);
			return e;
		}
	}

	/// <summary>One evaluation of the head on a single row.</summary>
	public float[] Forward(
		ReadOnlySpan<float> cond,
		ReadOnlySpan<float> times,
		ReadOnlySpan<float> x
	)
	{
		var c = _channels;
		var h = new float[c];
		_inputProj.Forward(x, 1, h);
		var y = new float[c];
		_condEmbed.Forward(cond, 1, y);
		if (times.Length > 0)
		{
			var sum = new float[c];
			for (var i = 0; i < times.Length; i++)
				TensorPrimitives.Add(sum, TimeEmbedding(i, times[i]), sum);
			TensorPrimitives.Divide(sum, times.Length, sum);
			TensorPrimitives.Add(y, sum, y);
		}
		var siluY = new float[c];
		Ops.Silu(y, siluY);
		foreach (var block in _resBlocks)
			block.Forward(h, siluY);

		var mod = new float[2 * c];
		_finalAdaLn.Forward(siluY, 1, mod);
		var n = new float[c];
		Ops.LayerNorm(h, n, 1, c, default, default, 1e-6f);
		Modulate(n, mod.AsSpan(0, c), mod.AsSpan(c, c));
		var output = new float[_latentDim];
		_finalLinear.Forward(n, 1, output);
		return output;
	}

	private static void Modulate(
		Span<float> x,
		ReadOnlySpan<float> shift,
		ReadOnlySpan<float> scale
	)
	{
		for (var i = 0; i < x.Length; i++)
			x[i] = x[i] * (1 + scale[i]) + shift[i];
	}

	private sealed class ResBlock
	{
		private readonly int _c;
		private readonly float[] _lnWeight;
		private readonly float[] _lnBias;
		private readonly Linear _mlp0;
		private readonly Linear _mlp2;
		private readonly Linear _adaLn;

		public ResBlock(WeightStore w, int channels)
		{
			_c = channels;
			_lnWeight = w.Get("in_ln.weight", channels);
			_lnBias = w.Get("in_ln.bias", channels);
			_mlp0 = new Linear(w.Sub("mlp.0"), channels, channels, bias: true);
			_mlp2 = new Linear(w.Sub("mlp.2"), channels, channels, bias: true);
			_adaLn = new Linear(w.Sub("adaLN_modulation.1"), channels, 3 * channels, bias: true);
		}

		public void Forward(Span<float> x, ReadOnlySpan<float> siluY)
		{
			var c = _c;
			var mod = new float[3 * c];
			_adaLn.Forward(siluY, 1, mod);
			var h = new float[c];
			Ops.LayerNorm(x, h, 1, c, _lnWeight, _lnBias, 1e-6f);
			Modulate(h, mod.AsSpan(0, c), mod.AsSpan(c, c));
			var h2 = new float[c];
			_mlp0.Forward(h, 1, h2);
			Ops.Silu(h2, h2);
			_mlp2.Forward(h2, 1, h);
			TensorPrimitives.MultiplyAdd(h, mod.AsSpan(2 * c, c), x, x);
		}
	}
}

/// <summary>The flow language model (<c>pocket_tts/models/flow_lm.py</c>).</summary>
internal sealed class FlowLmModel
{
	private readonly FlowLmConfig _config;
	private readonly StateLayout _layout = new();
	private readonly StreamingTransformer _transformer;
	private readonly Linear _inputLinear;
	private readonly LayerNorm _outNorm;
	private readonly Linear? _zProj;
	private readonly Linear _outEos;
	private readonly float[] _embedTable;
	private readonly Linear? _embedProj;
	private readonly int _embedWidth;
	private readonly FlowNet _flowNet;

	public int Dim { get; }
	public int LatentDim { get; }
	public int OutDim { get; }
	public float[] EmbStd { get; }
	public float[] EmbMean { get; }
	public float[] BosEmb { get; }
	public float[]? BosBeforeVoice { get; }
	public float[] SpeakerProj { get; } // [Dim, mimi inner dim]
	public int SpeakerProjIn { get; }
	public string FlowType => _config.Flow.Type;
	public int NumTokens { get; }

	public FlowLmModel(
		WeightStore w,
		FlowLmConfig config,
		int latentDim,
		int speakerDim,
		bool quantize = false
	)
	{
		_config = config;
		var t = config.Transformer;
		Dim = t.DModel;
		LatentDim = latentDim;
		var ff = t.DimFeedforward ?? t.DModel * t.HiddenScale;
		// Upstream's --quantize covers the attention and feed-forward layers of the backbone only.
		var transformerWeights = w.Sub("transformer");
		if (quantize)
			transformerWeights = transformerWeights.WithFormat(WeightFormat.Int8);
		_transformer = new StreamingTransformer(
			transformerWeights,
			_layout,
			t.DModel,
			t.NumHeads,
			t.NumLayers,
			ff,
			context: null,
			maxPeriod: t.MaxPeriod,
			layerScale: false,
			attnDim: t.AttnDim,
			numKvHeads: t.NumKvHeads
		);
		_inputLinear = new Linear(w.Sub("input_linear"), latentDim, Dim, bias: false);
		_outNorm = new LayerNorm(w.Sub("out_norm"), Dim, 1e-5f);
		OutDim = config.ZDim ?? Dim;
		if (config.ZDim is { } z)
			_zProj = new Linear(w.Sub("z_proj"), Dim, z, bias: false);
		_outEos = new Linear(w.Sub("out_eos"), OutDim, 1, bias: true);

		var lut = config.LookupTable;
		NumTokens = lut.NBins + 1;
		_embedWidth = lut.Rank ?? lut.Dim;
		_embedTable = w.Get("conditioner.embed.weight", NumTokens, _embedWidth);
		if (lut.Rank is { } rank)
			_embedProj = new Linear(w.Sub("conditioner.proj"), rank, lut.Dim, bias: false);
		if (lut.Dim != Dim)
			throw new NotSupportedException("The lookup table width must equal d_model.");

		EmbStd = w.Get("emb_std", latentDim);
		EmbMean = w.Get("emb_mean", latentDim);
		BosEmb = w.Get("bos_emb", latentDim);
		if (config.InsertBosBeforeVoice)
			BosBeforeVoice = w.Get("bos_before_voice", 1, 1, Dim);
		SpeakerProjIn = speakerDim;
		SpeakerProj = w.Get("speaker_proj_weight", Dim, speakerDim);

		var numTimeConds = config.Flow.Type switch
		{
			"lsd" => 2,
			"flow_matching" => 1,
			"drifting" or "pointwise" => 0,
			_ => throw new NotSupportedException($"Unknown flow type '{config.Flow.Type}'."),
		};
		_flowNet = new FlowNet(
			w.Sub("flow_net"),
			latentDim,
			config.Flow.Dim,
			OutDim,
			config.Flow.Depth,
			numTimeConds
		);
	}

	public StreamState CreateState() => _layout.Create();

	public IEnumerable<KvCache> Caches(StreamState state) =>
		_transformer.Layers.Select(l => state.Get<KvCache>(l.Attention.StateIndex));

	public int Offset(StreamState state) => Caches(state).First().Offset;

	/// <summary>Text tokens to <c>[t, Dim]</c> conditioning.</summary>
	public Mat EmbedTokens(IReadOnlyList<int> tokens)
	{
		using var e = Mat.Rent(tokens.Count, _embedWidth);
		for (var i = 0; i < tokens.Count; i++)
		{
			var id = tokens[i];
			if ((uint)id >= (uint)NumTokens)
				throw new ArgumentOutOfRangeException(
					nameof(tokens),
					$"Token {id} is outside the table."
				);
			_embedTable.AsSpan(id * _embedWidth, _embedWidth).CopyTo(e.Row(i));
		}
		return _embedProj != null ? _embedProj.Forward(e) : Mat.From(e.Span, e.Rows, e.Cols);
	}

	/// <summary>Voice latents <c>[t, speakerDim]</c> to <c>[t (+1 BOS), Dim]</c> conditioning.</summary>
	public Mat VoiceConditioning(ReadOnlySpan<float> latents, int frames)
	{
		var bos = BosBeforeVoice != null ? 1 : 0;
		var cond = Mat.Rent(frames + bos, Dim);
		if (BosBeforeVoice != null)
			BosBeforeVoice.CopyTo(cond.Row(0));
		Gemm.MatMulTransB(
			latents,
			frames,
			SpeakerProjIn,
			SpeakerProj,
			Dim,
			cond.Span[(bos * Dim)..]
		);
		return cond;
	}

	/// <summary>
	/// Feeds conditioning (text or voice) through the backbone, filling the KV caches. With
	/// <paramref name="forcedLatents"/>, also prefills BOS followed by all but the last of those
	/// latent frames after the conditioning, as upstream's teacher forcing does.
	/// </summary>
	public void Prompt(
		Mat conditioning,
		StreamState state,
		IReadOnlyList<float[]>? forcedLatents = null
	)
	{
		var n = forcedLatents?.Count ?? 0;
		if (n == 0)
		{
			using var x = Mat.From(conditioning.Span, conditioning.Rows, conditioning.Cols);
			_transformer.Forward(x, state);
			return;
		}
		using var seq = Mat.Rent(conditioning.Rows + n, Dim);
		conditioning.Span.CopyTo(seq.Span[..conditioning.Span.Length]);
		for (var i = 0; i < n; i++)
		{
			var input = i == 0 ? BosEmb : forcedLatents![i - 1];
			_inputLinear.Forward(input, 1, seq.Row(conditioning.Rows + i));
		}
		_transformer.Forward(seq, state);
	}

	/// <summary>
	/// Runs one backbone step on <paramref name="latent"/> (NaN = BOS) and returns the output
	/// fed to the heads, <c>[OutDim]</c>, and the EOS logit.
	/// </summary>
	public float[] Step(ReadOnlySpan<float> latent, StreamState state, out float eosLogit)
	{
		var input = new float[LatentDim];
		for (var i = 0; i < LatentDim; i++)
			input[i] = float.IsNaN(latent[i]) ? BosEmb[i] : latent[i];
		using var x = Mat.Rent(1, Dim);
		_inputLinear.Forward(input, 1, x.Span);
		_transformer.Forward(x, state);
		var normed = new float[Dim];
		_outNorm.Forward(x.Span, normed, 1);
		var output = normed;
		if (_zProj != null)
		{
			output = new float[OutDim];
			_zProj.Forward(normed, 1, output);
		}
		Span<float> eos = stackalloc float[1];
		_outEos.Forward(output, 1, eos);
		eosLogit = eos[0];
		return output;
	}

	/// <summary>Turns noise into a latent with the sampler head.</summary>
	public float[] Sample(ReadOnlySpan<float> backbone, float[] noise, int decodeSteps)
	{
		switch (FlowType)
		{
			case "lsd":
			{
				var current = (float[])noise.Clone();
				Span<float> times = stackalloc float[2];
				for (var i = 0; i < decodeSteps; i++)
				{
					times[0] = (float)i / decodeSteps;
					times[1] = (float)(i + 1) / decodeSteps;
					var flow = _flowNet.Forward(backbone, times, current);
					TensorPrimitives.MultiplyAdd(flow, 1.0f / decodeSteps, current, current);
				}
				return current;
			}
			case "flow_matching":
			{
				var current = (float[])noise.Clone();
				Span<float> times = stackalloc float[1];
				for (var i = 0; i < decodeSteps; i++)
				{
					times[0] = (float)i / decodeSteps;
					var flow = _flowNet.Forward(backbone, times, current);
					TensorPrimitives.MultiplyAdd(flow, 1.0f / decodeSteps, current, current);
				}
				return current;
			}
			case "drifting":
				return _flowNet.Forward(backbone, [], noise);
			case "pointwise":
			{
				var flow = _flowNet.Forward(backbone, [], noise);
				TensorPrimitives.Add(flow, noise, flow);
				return flow;
			}
			default:
				throw new NotSupportedException($"Unknown flow type '{FlowType}'.");
		}
	}
}
