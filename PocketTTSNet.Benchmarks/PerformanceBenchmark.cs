using BenchmarkDotNet.Attributes;
using PocketTTSNet.Audio;

namespace PocketTTSNet.Benchmarks;

/// <summary>
/// E2E performance benchmarks for TTS generation.
/// Measures full pipeline performance for regression testing before/after refactors.
/// </summary>
[MemoryDiagnoser]
[SimpleJob(warmupCount: 1, iterationCount: 3)]
public class TtsGenerationBenchmark
{
	private const int BenchmarkSeed = 42;

	private TtsEngine _engine = null!;
	private float[] _voiceEmbeddings = null!;

	[GlobalSetup]
	public void Setup()
	{
		var modelRoot = Path.Combine(AppContext.BaseDirectory, "models");
		var voicePath = Path.Combine(AppContext.BaseDirectory, "reference_sample.wav");

		var config = new PocketTtsConfig { ModelRoot = modelRoot };
		_engine = new TtsEngine(config);
		_voiceEmbeddings = LoadVoiceEmbeddings(voicePath);
	}

	[GlobalCleanup]
	public void Cleanup()
	{
		_engine.Dispose();
	}

	[Benchmark]
	public Task<int> ShortSentence()
	{
		return Generate("Hello, how are you today?");
	}

	[Benchmark]
	public Task<int> MediumSentence()
	{
		return Generate("The quick brown fox jumps over the lazy dog near the riverbank.");
	}

	[Benchmark]
	public Task<int> LongSentence()
	{
		return Generate(
			"Unfortunately, given the connection of the alloy with the Overlord's Edict of Storms, the blood will need to come from a ruler. Royal blood. Enough to fill a tub."
		);
	}

	[Benchmark]
	public Task<int> VeryLongSentence()
	{
		return Generate(
			"Unfortunately, given the connection of the alloy with the Overlord's Edict of Storms, the blood will need to come from a ruler. Royal blood. Enough to fill a tub. The weight of the crown was nothing compared to the weight of the decision. He looked at the vial in his hand, the crimson liquid swirling within. It was the blood of his ancestors, the blood of kings, and it was the only thing that could save his kingdom. But could he bring himself to do it? Could he sacrifice his own blood for the sake of his people? He closed his eyes, took a deep breath, and made his choice."
		);
	}

	private async Task<int> Generate(string text)
	{
		int totalSamples = 0;
		await foreach (var chunk in _engine.Generate(text, _voiceEmbeddings, seed: BenchmarkSeed))
		{
			totalSamples += chunk.Length;
		}
		return totalSamples;
	}

	[Benchmark]
	public float[] LoadEmbeddings()
	{
		var voicePath = Path.Combine(AppContext.BaseDirectory, "reference_sample.wav");
		return LoadVoiceEmbeddings(voicePath);
	}

	private float[] LoadVoiceEmbeddings(string path)
	{
		var audio = AudioIo.LoadAndResample(path);
		return _engine.EncodeVoice(audio);
	}
}
