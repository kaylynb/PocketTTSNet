using System.Threading.Channels;
using PocketTTSNet.Modules;

namespace PocketTTSNet.Tests;

/// <summary>The model against tensors dumped from upstream PyTorch with the same weights.</summary>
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

	[Theory]
	[MemberData(nameof(Reference.LanguageData), MemberType = typeof(Reference))]
	public async Task PredefinedVoiceMatchesReferenceState(string language)
	{
		var model = await Reference.ModelAsync(language);
		using var reference = Reference.Open(language, "generate.safetensors");
		var voice = await model.LoadVoiceAsync("alba", ct: TestContext.Current.CancellationToken);
		var expected = ReferenceVoice(model, reference);
		Assert.Equal(expected.Length, voice.Length);
		for (var i = 0; i < model.Config.FlowLm.Transformer.NumLayers; i++)
		{
			var a = voice.Cache(i);
			var b = expected.Cache(i);
			var n = a.Count * a.Heads * a.HeadDim;
			Assert.Equal(b.Keys.AsSpan(0, n).ToArray(), a.Keys.AsSpan(0, n).ToArray());
		}
	}

	[Theory]
	[MemberData(nameof(Reference.LanguageData), MemberType = typeof(Reference))]
	public async Task FlowLmStepsMatchWithTeacherForcing(string language)
	{
		var model = await Reference.ModelAsync(language);
		using var reference = Reference.Open(language, "generate.safetensors");
		var tokens = reference.ReadInt64("tokens").Select(t => (int)t).ToList();
		Assert.Equal(tokens, model.Tokenizer.Encode(reference.Metadata["text"]));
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
			Reference.AssertClose(
				Reference.Row(backbone, s, outDim),
				b,
				1e-4,
				$"backbone step {s}"
			);
			Assert.True(
				Math.Abs(eos[s] - eosLogit) < 1e-3,
				$"eos step {s}: {eos[s]} vs {eosLogit}"
			);
			var latent = model.FlowLm.Sample(
				Reference.Row(backbone, s, outDim),
				Reference.Row(noise, s, ldim),
				1
			);
			Reference.AssertClose(
				Reference.Row(latents, s, ldim),
				latent,
				1e-4,
				$"latent step {s}"
			);
		}
	}

	[Theory]
	[MemberData(nameof(Reference.LanguageData), MemberType = typeof(Reference))]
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
		Assert.Equal(latents.Length / ldim, produced.Count);
		Reference.AssertClose(latents, [.. produced.SelectMany(x => x)], 2e-3, "latents");
	}

	[Theory]
	[MemberData(nameof(Reference.LanguageData), MemberType = typeof(Reference))]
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
		Reference.AssertClose(reference.ReadAsFloat32("audio"), all, 1e-3, "audio decoded at once");

		var state = model.Mimi.CreateDecoderState();
		var streamed = new List<float>();
		for (var i = 0; i < n; i++)
			streamed.AddRange(model.Mimi.Decode(input.AsSpan(i * ldim, ldim), 1, state));
		Reference.AssertClose(
			reference.ReadAsFloat32("audio_streamed"),
			[.. streamed],
			1e-3,
			"audio decoded per frame"
		);
	}

	[Theory]
	[MemberData(nameof(Reference.LanguageData), MemberType = typeof(Reference))]
	public async Task VoiceEncodingMatches(string language)
	{
		var model = await Reference.ModelAsync(language);
		using var reference = Reference.Open(language, "encode.safetensors");
		var raw = reference.ReadAsFloat32("audio_raw");
		var prompt = reference.ReadAsFloat32("audio");
		Reference.AssertClose(
			prompt,
			AudioPrompt.EndOnPause(raw, model.SampleRate),
			1e-6,
			"end_on_pause"
		);

		var latent = model.Mimi.Encode(prompt, out var frames);
		Reference.AssertClose(reference.ReadAsFloat32("latent"), latent, 1e-3, "mimi latent");

		var voice = model.PromptVoiceLatents(reference.ReadAsFloat32("latent"), frames);
		for (var i = 0; i < model.Config.FlowLm.Transformer.NumLayers; i++)
		{
			var prefix = $"state/transformer.layers.{i}.self_attn";
			var expected = reference.ReadAsFloat32($"{prefix}/cache");
			var cache = voice.Cache(i);
			var t = cache.Count;
			Assert.Equal(reference.Entries[$"{prefix}/cache"].Shape[2], t);
			var n = t * cache.Heads * cache.HeadDim;
			Reference.AssertClose(
				expected.AsSpan(0, n),
				cache.Keys.AsSpan(0, n),
				1e-4,
				$"keys layer {i}"
			);
			Reference.AssertClose(
				expected.AsSpan(n, n),
				cache.Values.AsSpan(0, n),
				1e-4,
				$"values layer {i}"
			);
		}
	}

	[Theory]
	[MemberData(nameof(Reference.LanguageData), MemberType = typeof(Reference))]
	public async Task TeacherForcedChunksMatchReference(string language)
	{
		var model = await Reference.ModelAsync(language);
		using var reference = Reference.Open(language, "teacher_force.safetensors");
		var voice = await model.LoadVoiceAsync("alba", ct: TestContext.Current.CancellationToken);
		var audio = model.Generate(
			reference.Metadata["text"],
			voice,
			new GenerationOptions
			{
				Temperature = 0f,
				MaxTokensPerChunk = 12,
				TeacherForcePreviousChunk = true,
			},
			TestContext.Current.CancellationToken
		);
		Reference.AssertClose(
			reference.ReadAsFloat32("audio"),
			audio,
			5e-3,
			"teacher forced audio"
		);
	}

	[Theory]
	[MemberData(nameof(Reference.LanguageData), MemberType = typeof(Reference))]
	public async Task VoiceStateRoundTrips(string language)
	{
		var model = await Reference.ModelAsync(language);
		var voice = await model.LoadVoiceAsync("alba", ct: TestContext.Current.CancellationToken);
		var path = Path.Combine(Path.GetTempPath(), $"pocket-voice-{Guid.NewGuid():N}.safetensors");
		try
		{
			voice.Save(path);
			var loaded = model.ImportVoice(path);
			Assert.Equal(voice.Length, loaded.Length);
			var a = voice.Cache(0);
			var b = loaded.Cache(0);
			var n = a.Count * a.Heads * a.HeadDim;
			Assert.Equal(a.Values.AsSpan(0, n).ToArray(), b.Values.AsSpan(0, n).ToArray());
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

	[Theory]
	[MemberData(nameof(Reference.LanguageData), MemberType = typeof(Reference))]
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
		TestContext.Current.SendDiagnosticMessage(
			$"{language}: worst backbone error {worst:E2}, worst EOS logit error {worstEos:F3}"
		);
		// Int8 rounding compounds across layers and steps; upstream sees a similar drift from its
		// float32 model. A real regression shows up well above this (the EOS logits are sensitive).
		Assert.True(worst < 0.1, $"backbone relative error {worst:E2}");
		Assert.True(worstEos < 1.0, $"EOS logit error {worstEos:F3}");
	}
}
