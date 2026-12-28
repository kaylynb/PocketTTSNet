namespace PocketTTSNet.Modules;

internal sealed class SeaNetResBlock : ISeqLayer
{
	private readonly ISeqLayer[] _block;

	public SeaNetResBlock(
		WeightStore w,
		StateLayout layout,
		int dim,
		int[] kernelSizes,
		int[] dilations,
		string padMode,
		int compress
	)
	{
		var hidden = dim / compress;
		var layers = new List<ISeqLayer>();
		for (var i = 0; i < kernelSizes.Length; i++)
		{
			var inCh = i == 0 ? dim : hidden;
			var outCh = i == kernelSizes.Length - 1 ? dim : hidden;
			layers.Add(new EluLayer());
			layers.Add(
				new StreamingConv1d(
					w.Sub($"block.{2 * i + 1}"),
					layout,
					inCh,
					outCh,
					kernelSizes[i],
					dilation: dilations[i],
					padMode: padMode
				)
			);
		}
		_block = [.. layers];
	}

	public Mat Forward(Mat x, StreamState state)
	{
		var v = Sequential.Run(_block, x, state, disposeInput: false);
		var span = v.Span;
		var xs = x.Span;
		for (var i = 0; i < span.Length; i++)
			span[i] += xs[i];
		return v;
	}
}

internal static class Sequential
{
	/// <summary>Runs the layers in order, disposing intermediate activations.</summary>
	public static Mat Run(
		IReadOnlyList<ISeqLayer> layers,
		Mat x,
		StreamState state,
		bool disposeInput
	)
	{
		var current = x;
		for (var i = 0; i < layers.Count; i++)
		{
			var next = layers[i].Forward(current, state);
			if (!ReferenceEquals(current, x) || disposeInput)
				current.Dispose();
			current = next;
		}
		return current;
	}
}

internal sealed class SeaNetEncoder
{
	private readonly List<ISeqLayer> _model = [];
	public int Dimension { get; }
	public int HopLength { get; }

	public SeaNetEncoder(WeightStore w, StateLayout layout, SeaNetConfig c)
	{
		Dimension = c.Dimension;
		HopLength = c.HopLength;
		var ratios = Enumerable.Reverse(c.Ratios).ToList();
		var idx = 0;
		var mult = 1;
		_model.Add(
			new StreamingConv1d(
				w.Sub($"model.{idx++}"),
				layout,
				c.Channels,
				mult * c.NFilters,
				c.KernelSize,
				padMode: c.PadMode
			)
		);
		foreach (var ratio in ratios)
		{
			for (var j = 0; j < c.NResidualLayers; j++)
				_model.Add(
					new SeaNetResBlock(
						w.Sub($"model.{idx++}"),
						layout,
						mult * c.NFilters,
						[c.ResidualKernelSize, 1],
						[(int)Math.Pow(c.DilationBase, j), 1],
						c.PadMode,
						c.Compress
					)
				);
			_model.Add(new EluLayer());
			idx++;
			_model.Add(
				new StreamingConv1d(
					w.Sub($"model.{idx++}"),
					layout,
					mult * c.NFilters,
					mult * c.NFilters * 2,
					ratio * 2,
					stride: ratio,
					padMode: c.PadMode
				)
			);
			mult *= 2;
		}
		_model.Add(new EluLayer());
		idx++;
		_model.Add(
			new StreamingConv1d(
				w.Sub($"model.{idx}"),
				layout,
				mult * c.NFilters,
				c.Dimension,
				c.LastKernelSize,
				padMode: c.PadMode
			)
		);
	}

	public Mat Forward(Mat x, StreamState state) =>
		Sequential.Run(_model, x, state, disposeInput: false);
}

internal sealed class SeaNetDecoder
{
	private readonly List<ISeqLayer> _model = [];
	public int Dimension { get; }

	public SeaNetDecoder(WeightStore w, StateLayout layout, SeaNetConfig c)
	{
		Dimension = c.Dimension;
		var mult = 1 << c.Ratios.Count;
		var idx = 0;
		_model.Add(
			new StreamingConv1d(
				w.Sub($"model.{idx++}"),
				layout,
				c.Dimension,
				mult * c.NFilters,
				c.KernelSize,
				padMode: c.PadMode
			)
		);
		foreach (var ratio in c.Ratios)
		{
			_model.Add(new EluLayer());
			idx++;
			_model.Add(
				new StreamingConvTranspose1d(
					w.Sub($"model.{idx++}"),
					layout,
					mult * c.NFilters,
					mult * c.NFilters / 2,
					ratio * 2,
					ratio
				)
			);
			for (var j = 0; j < c.NResidualLayers; j++)
				_model.Add(
					new SeaNetResBlock(
						w.Sub($"model.{idx++}"),
						layout,
						mult * c.NFilters / 2,
						[c.ResidualKernelSize, 1],
						[(int)Math.Pow(c.DilationBase, j), 1],
						c.PadMode,
						c.Compress
					)
				);
			mult /= 2;
		}
		_model.Add(new EluLayer());
		idx++;
		_model.Add(
			new StreamingConv1d(
				w.Sub($"model.{idx}"),
				layout,
				c.NFilters,
				c.Channels,
				c.LastKernelSize,
				padMode: c.PadMode
			)
		);
	}

	public Mat Forward(Mat x, StreamState state) =>
		Sequential.Run(_model, x, state, disposeInput: false);
}
