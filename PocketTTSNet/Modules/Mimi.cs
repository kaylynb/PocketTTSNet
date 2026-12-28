using PocketTTSNet.Numerics;

namespace PocketTTSNet.Modules;

/// <summary>
/// The Mimi codec (<c>pocket_tts/models/mimi.py</c>): the encoder turns a voice prompt into
/// latents, the streaming decoder turns latents back into 24 kHz audio.
/// </summary>
internal sealed class MimiModel
{
	private readonly MimiConfig _config;
	private readonly SeaNetEncoder _encoder;
	private readonly SeaNetDecoder _decoder;
	private readonly ProjectedTransformer _encoderTransformer;
	private readonly ProjectedTransformer _decoderTransformer;
	private readonly float[] _quantizerProj; // [outputDim, dim]
	private readonly int _latentDim;
	private readonly int _quantizerOut;
	private readonly StreamingConv1d? _downsample;
	private readonly StreamingConvTranspose1d? _upsample;

	private readonly StateLayout _encoderLayout = new();
	private readonly StateLayout _decoderLayout = new();

	public int SampleRate => _config.SampleRate;
	public double FrameRate => _config.FrameRate;
	public int FrameSize => (int)(_config.SampleRate / _config.FrameRate);
	public double EncoderFrameRate { get; }
	public int StepsPerLatent => (int)(EncoderFrameRate / _config.FrameRate);
	public int LatentDim => _latentDim;

	public MimiModel(WeightStore w, MimiConfig config)
	{
		_config = config;
		var decoderSeanet = config.DecoderSeanet ?? config.Seanet;
		_encoder = new SeaNetEncoder(w.Sub("encoder"), _encoderLayout, config.Seanet);
		_decoder = new SeaNetDecoder(w.Sub("decoder"), _decoderLayout, decoderSeanet);
		_encoderTransformer = new ProjectedTransformer(
			w.Sub("encoder_transformer"),
			_encoderLayout,
			config.Transformer
		);
		_decoderTransformer = new ProjectedTransformer(
			w.Sub("decoder_transformer"),
			_decoderLayout,
			config.DecoderTransformer ?? config.Transformer
		);
		_latentDim = config.Quantizer.Dimension;
		_quantizerOut = config.Quantizer.OutputDimension;
		_quantizerProj = w.Get("quantizer.output_proj.weight", _quantizerOut, _latentDim, 1);

		EncoderFrameRate = (double)config.SampleRate / _encoder.HopLength;
		if (EncoderFrameRate != config.FrameRate)
		{
			var stride = EncoderFrameRate / config.FrameRate;
			if (stride != Math.Floor(stride))
				throw new NotSupportedException(
					$"Only integer strides are supported, got {stride}."
				);
			var s = (int)stride;
			_downsample = new StreamingConv1d(
				w.Sub("downsample.conv"),
				_encoderLayout,
				_encoder.Dimension,
				config.InnerDim ?? _encoder.Dimension,
				2 * s,
				stride: s,
				bias: false,
				padMode: "replicate"
			);
			_upsample = new StreamingConvTranspose1d(
				w.Sub("upsample.convtr"),
				_decoderLayout,
				config.OuterDim ?? _decoder.Dimension,
				_decoder.Dimension,
				2 * s,
				s,
				groups: _decoder.Dimension,
				bias: false
			);
		}
	}

	public StreamState CreateDecoderState() => _decoderLayout.Create();

	/// <summary>
	/// Decodes <c>[t, latentDim]</c> latents (already denormalized) into <c>t * FrameSize</c>
	/// samples, continuing the stream in <paramref name="state"/>.
	/// </summary>
	public float[] Decode(ReadOnlySpan<float> latents, int t, StreamState state)
	{
		using var lat = Mat.From(latents, t, _latentDim);
		using var emb = Mat.Rent(_quantizerOut, t);
		Gemm.MatMulTransB(_quantizerProj, _quantizerOut, _latentDim, lat.Span, t, emb.Span);
		using var up =
			_upsample != null
				? _upsample.Forward(emb, state)
				: Mat.From(emb.Span, emb.Rows, emb.Cols);
		using var h = _decoderTransformer.Forward(up, state);
		using var audio = _decoder.Forward(h, state);
		return audio.Row(0).ToArray();
	}

	/// <summary>Encodes mono audio at <see cref="SampleRate"/> into <c>[frames, latentDim]</c> latents.</summary>
	public float[] Encode(ReadOnlySpan<float> audio, out int frames)
	{
		var frameSize = FrameSize;
		var padded = (audio.Length + frameSize - 1) / frameSize * frameSize;
		if (padded == 0)
			throw new ArgumentException("Audio prompt is empty.");
		var state = _encoderLayout.Create();
		using var x = Mat.Rent(1, padded, clear: true);
		audio.CopyTo(x.Span);
		using var e = _encoder.Forward(x, state);
		using var h = _encoderTransformer.Forward(e, state);
		using var d =
			_downsample != null ? _downsample.Forward(h, state) : Mat.From(h.Span, h.Rows, h.Cols);
		frames = d.Cols;
		using var t = d.Transposed();
		return t.ToArray();
	}
}
