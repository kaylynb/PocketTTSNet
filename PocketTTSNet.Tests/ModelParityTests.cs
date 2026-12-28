using System.Threading.Channels;
using PocketTTSNet.Modules;
using TUnit.Assertions.Enums;
using TUnit.Core;

namespace PocketTTSNet.Tests;

/// <summary>The model against tensors dumped from upstream PyTorch with the same weights.</summary>
[NotInParallel("ModelParity")]
public class ModelParityTests
{
	private static VoiceState ReferenceVoice(TtsModel model, SafeTensors reference)
	{
		var layers = model.Config.FlowLm.Transformer.NumLayers;
		var state = model.FlowLm.CreateState();
		var caches = model.FlowLm.Caches(state).ToList();
		for (var i = 0; i < layers; i++)
		{
			var prefix = $"state/transformer.layers.{i}.self_attn";
			var data = reference.ReadAsFloat32($"{prefix}/cache");
			var offset = (int)reference.ReadInt64($"{prefix}/offset")[0];
			var t = reference.Entries[$"{prefix}/cache"].Shape[2];
			var half = t * caches[i].Heads * caches[i].HeadDim;
			caches[i].Load(data.AsSpan(0, half), data.AsSpan(half, half), offset);
		}
		var indices = caches.Select(c => Array.IndexOf(state.States, c)).ToArray();
		return new VoiceState(state, indices);
	}

	[Test]
	[MethodDataSource(typeof(Reference), nameof(Reference.LanguageData))]
	public async Task PredefinedVoiceMatchesReferenceState(string language, CancellationToken ct)
	{
		var model = await Reference.ModelAsync(language);
		using var reference = Reference.Open(language, "generate.safetensors");
		var voice = await model.LoadVoiceAsync("alba", ct: ct);
		var expected = ReferenceVoice(model, reference);
		await Assert.That(voice.Length).IsEqualTo(expected.Length);
		for (var i = 0; i < model.Config.FlowLm.Transformer.NumLayers; i++)
		{
			var a = voice.Cache(i);
			var b = expected.Cache(i);
			var n = a.Count * a.Heads * a.HeadDim;
			await Assert
				.That(a.Keys.AsSpan(0, n).ToArray())
				.IsEquivalentTo(b.Keys.AsSpan(0, n).ToArray(), CollectionOrdering.Matching);
		}
	}

	[Test]
	[MethodDataSource(typeof(Reference), nameof(Reference.LanguageData))]
	public async Task FlowLmStepsMatchWithTeacherForcing(string language)
	{
		var model = await Reference.ModelAsync(language);
		using var reference = Reference.Open(language, "generate.safetensors");
		var tokens = reference.ReadInt64("tokens").Select(t => (int)t).ToList();
		var encoded = model.Tokenizer.Encode(reference.Metadata["text"]);
		await Assert.That(encoded).IsEquivalentTo(tokens, CollectionOrdering.Matching);
		var inputs = reference.ReadAsFloat32("inputs");
		var latents = reference.ReadAsFloat32("latents");
		var noise = reference.ReadAsFloat32("noise");
		var eos = reference.ReadAsFloat32("eos_logits");
		var backbone = reference.ReadAsFloat32("backbone");
		var ldim = model.FlowLm.LatentDim;
		var outDim = model.FlowLm.OutDim;
		var steps = latents.Length / ldim;

		var state = ReferenceVoice(model, reference).CloneState();
		using (var cond = model.FlowLm.EmbedTokens(tokens))
			model.FlowLm.Prompt(cond, state);
		for (var s = 0; s < steps; s++)
		{
			var b = model.FlowLm.Step(Reference.Row(inputs, s, ldim), state, out var eosLogit);
			await Reference.AssertClose(
				Reference.Row(backbone, s, outDim),
				b,
				1e-4,
				$"backbone step {s}"
			);
			await Assert
				.That(Math.Abs(eos[s] - eosLogit) < 1e-3)
				.IsTrue()
				.Because($"eos step {s}: {eos[s]} vs {eosLogit}");
			var latent = model.FlowLm.Sample(
				Reference.Row(backbone, s, outDim),
				Reference.Row(noise, s, ldim),
				1
			);
			await Reference.AssertClose(
				Reference.Row(latents, s, ldim),
				latent,
				1e-4,
				$"latent step {s}"
			);
		}
	}

	[Test]
	[MethodDataSource(typeof(Reference), nameof(Reference.LanguageData))]
	public async Task FreeRunningGenerationMatchesWithReplayedNoise(string language)
	{
		var model = await Reference.ModelAsync(language);
		using var reference = Reference.Open(language, "generate.safetensors");
		var latents = reference.ReadAsFloat32("latents");
		var ldim = model.FlowLm.LatentDim;
		var voice = ReferenceVoice(model, reference);
		var channel = Channel.CreateUnbounded<float[]>();
		model.GenerateLatents(
			reference.Metadata["text"],
			voice,
			new GenerationOptions(),
			new ReplayNoise(reference.ReadAsFloat32("noise"), ldim),
			(int)reference.ReadInt64("meta/frames_after_eos")[0],
			channel.Writer,
			CancellationToken.None
		);
		channel.Writer.Complete();
		var produced = new List<float[]>();
		while (channel.Reader.TryRead(out var l))
			produced.Add(l);
		await Assert.That(produced.Count).IsEqualTo(latents.Length / ldim);
		await Reference.AssertClose(
			latents,
			produced.SelectMany(x => x).ToArray(),
			2e-3,
			"latents"
		);
	}

	[Test]
	[MethodDataSource(typeof(Reference), nameof(Reference.LanguageData))]
	public async Task MimiDecoderMatches(string language)
	{
		var model = await Reference.ModelAsync(language);
		using var reference = Reference.Open(language, "generate.safetensors");
		var latents = reference.ReadAsFloat32("latents");
		var ldim = model.FlowLm.LatentDim;
		var n = latents.Length / ldim;
		var input = model.DenormalizeLatents([
			.. Enumerable.Range(0, n).Select(i => Reference.Row(latents, i, ldim)),
		]);

		var all = model.Mimi.Decode(input, n, model.Mimi.CreateDecoderState());
		await Reference.AssertClose(
			reference.ReadAsFloat32("audio"),
			all,
			1e-3,
			"audio decoded at once"
		);

		var state = model.Mimi.CreateDecoderState();
		var streamed = new List<float>();
		for (var i = 0; i < n; i++)
			streamed.AddRange(model.Mimi.Decode(input.AsSpan(i * ldim, ldim), 1, state));
		await Reference.AssertClose(
			reference.ReadAsFloat32("audio_streamed"),
			streamed.ToArray(),
			1e-3,
			"audio decoded per frame"
		);
	}

	[Test]
	[MethodDataSource(typeof(Reference), nameof(Reference.LanguageData))]
	public async Task VoiceEncodingMatches(string language)
	{
		var model = await Reference.ModelAsync(language);
		using var reference = Reference.Open(language, "encode.safetensors");
		var raw = reference.ReadAsFloat32("audio_raw");
		var prompt = reference.ReadAsFloat32("audio");
		await Reference.AssertClose(
			prompt,
			AudioPrompt.EndOnPause(raw, model.SampleRate),
			1e-6,
			"end_on_pause"
		);

		var latent = model.Mimi.Encode(prompt, out var frames);
		await Reference.AssertClose(reference.ReadAsFloat32("latent"), latent, 1e-3, "mimi latent");

		var voice = model.PromptVoiceLatents(reference.ReadAsFloat32("latent"), frames);
		for (var i = 0; i < model.Config.FlowLm.Transformer.NumLayers; i++)
		{
			var prefix = $"state/transformer.layers.{i}.self_attn";
			var expected = reference.ReadAsFloat32($"{prefix}/cache");
			var cache = voice.Cache(i);
			var t = cache.Count;
			await Assert.That(t).IsEqualTo(reference.Entries[$"{prefix}/cache"].Shape[2]);
			var n = t * cache.Heads * cache.HeadDim;
			await Reference.AssertClose(
				expected.AsMemory(0, n),
				cache.Keys.AsMemory(0, n),
				1e-4,
				$"keys layer {i}"
			);
			await Reference.AssertClose(
				expected.AsMemory(n, n),
				cache.Values.AsMemory(0, n),
				1e-4,
				$"values layer {i}"
			);
		}
	}

	[Test]
	[MethodDataSource(typeof(Reference), nameof(Reference.LanguageData))]
	public async Task TeacherForcedChunksMatchReference(string language, CancellationToken ct)
	{
		var model = await Reference.ModelAsync(language);
		using var reference = Reference.Open(language, "teacher_force.safetensors");
		var voice = await model.LoadVoiceAsync("alba", ct: ct);
		var audio = model.Generate(
			reference.Metadata["text"],
			voice,
			new GenerationOptions
			{
				Temperature = 0f,
				MaxTokensPerChunk = 12,
				TeacherForcePreviousChunk = true,
			},
			ct
		);
		await Reference.AssertClose(
			reference.ReadAsFloat32("audio"),
			audio,
			5e-3,
			"teacher forced audio"
		);
	}

	[Test]
	[MethodDataSource(typeof(Reference), nameof(Reference.LanguageData))]
	public async Task VoiceStateRoundTrips(string language, CancellationToken ct)
	{
		var model = await Reference.ModelAsync(language);
		var voice = await model.LoadVoiceAsync("alba", ct: ct);
		var path = Path.Combine(Path.GetTempPath(), $"pocket-voice-{Guid.NewGuid():N}.safetensors");
		try
		{
			voice.Save(path);
			var loaded = model.ImportVoice(path);
			await Assert.That(loaded.Length).IsEqualTo(voice.Length);
			var a = voice.Cache(0);
			var b = loaded.Cache(0);
			var n = a.Count * a.Heads * a.HeadDim;
			await Assert
				.That(b.Values.AsSpan(0, n).ToArray())
				.IsEquivalentTo(a.Values.AsSpan(0, n).ToArray(), CollectionOrdering.Matching);
		}
		finally
		{
			File.Delete(path);
		}
	}

	private static readonly System.Collections.Concurrent.ConcurrentDictionary<
		string,
		Lazy<Task<TtsModel>>
	> Quantized = new();

	[Test]
	[MethodDataSource(typeof(Reference), nameof(Reference.LanguageData))]
	public async Task QuantizedFlowLmStaysCloseToReference(string language)
	{
		Reference.RequireFile(language, "generate.safetensors");
		var model = await Quantized
			.GetOrAdd(language, l => new Lazy<Task<TtsModel>>(() =>
				TtsModel.LoadAsync(l, new LoadOptions { Quantize = true })
			))
			.Value;
		using var reference = Reference.Open(language, "generate.safetensors");
		var tokens = reference.ReadInt64("tokens").Select(t => (int)t).ToList();
		var inputs = reference.ReadAsFloat32("inputs");
		var eos = reference.ReadAsFloat32("eos_logits");
		var backbone = reference.ReadAsFloat32("backbone");
		var ldim = model.FlowLm.LatentDim;
		var outDim = model.FlowLm.OutDim;
		var steps = inputs.Length / ldim;

		var state = ReferenceVoice(model, reference).CloneState();
		using (var cond = model.FlowLm.EmbedTokens(tokens))
			model.FlowLm.Prompt(cond, state);
		double worst = 0,
			worstEos = 0;
		for (var s = 0; s < steps; s++)
		{
			var b = model.FlowLm.Step(Reference.Row(inputs, s, ldim), state, out var eosLogit);
			worst = Math.Max(worst, Reference.RelativeError(Reference.Row(backbone, s, outDim), b));
			worstEos = Math.Max(worstEos, Math.Abs(eos[s] - eosLogit));
		}
		TestContext.Current?.Output.WriteLine(
			$"{language}: worst backbone error {worst:E2}, worst EOS logit error {worstEos:F3}"
		);
		// Int8 rounding compounds across layers and steps; upstream sees a similar drift from its
		// float32 model. A real regression shows up well above this (the EOS logits are sensitive).
		await Assert.That(worst).IsLessThan(0.1).Because($"backbone relative error {worst:E2}");
		await Assert.That(worstEos).IsLessThan(1.0).Because($"EOS logit error {worstEos:F3}");
	}
}
