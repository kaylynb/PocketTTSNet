using BenchmarkDotNet.Attributes;

namespace PocketTTSNet.Benchmarks;

/// <summary>
/// End-to-end generation with the default English model and a predefined voice. Weights are
/// downloaded on first use. Fixed seed, so every iteration generates the same frames.
/// </summary>
[MemoryDiagnoser]
[SimpleJob(warmupCount: 1, iterationCount: 3)]
public class TtsGenerationBenchmark
{
	private TtsModel _model = null!;
	private VoiceState _voice = null!;

	[GlobalSetup]
	public void Setup()
	{
		_model = TtsModel.LoadAsync("english").GetAwaiter().GetResult();
		_voice = _model.LoadVoiceAsync("alba").GetAwaiter().GetResult();
	}

	[Benchmark]
	public int ShortSentence() => Generate("Hello, how are you today?");

	[Benchmark]
	public int MediumSentence() =>
		Generate("The quick brown fox jumps over the lazy dog near the riverbank.");

	[Benchmark]
	public int LongSentence() =>
		Generate(
			"Unfortunately, given the connection of the alloy with the Overlord's Edict of Storms, the blood will need to come from a ruler. Royal blood. Enough to fill a tub."
		);

	private int Generate(string text) =>
		_model.Generate(text, _voice, new GenerationOptions { Seed = 42 }).Length;
}

/// <summary>The two halves of a generation step, on their own.</summary>
[SimpleJob(warmupCount: 2, iterationCount: 5)]
public class StepBenchmark
{
	private TtsModel _model = null!;
	private VoiceState _voice = null!;
	private float[] _latents = null!;

	[GlobalSetup]
	public void Setup()
	{
		_model = TtsModel.LoadAsync("english").GetAwaiter().GetResult();
		_voice = _model.LoadVoiceAsync("alba").GetAwaiter().GetResult();
		var noise = new GaussianNoise(1);
		_latents = new float[25 * _model.FlowLm.LatentDim];
		noise.Fill(_latents, 0.5f);
	}

	/// <summary>25 flow LM steps (2 s of audio) from the voice state.</summary>
	[Benchmark]
	public float FlowLm25Frames()
	{
		var state = _voice.CloneState();
		var ldim = _model.FlowLm.LatentDim;
		var latent = new float[ldim];
		Array.Fill(latent, float.NaN);
		var noise = new GaussianNoise(2);
		float sum = 0;
		for (var i = 0; i < 25; i++)
		{
			var backbone = _model.FlowLm.Step(latent, state, out var eos);
			var z = new float[ldim];
			noise.Fill(z, 0.5f);
			latent = _model.FlowLm.Sample(backbone, z, 1);
			sum += eos;
		}
		return sum;
	}

	/// <summary>Mimi decoding of 25 frames (2 s of audio), one frame per call.</summary>
	[Benchmark]
	public int Mimi25Frames()
	{
		var state = _model.Mimi.CreateDecoderState();
		var ldim = _model.FlowLm.LatentDim;
		var total = 0;
		for (var i = 0; i < 25; i++)
			total += _model.Mimi.Decode(_latents.AsSpan(i * ldim, ldim), 1, state).Length;
		return total;
	}
}
