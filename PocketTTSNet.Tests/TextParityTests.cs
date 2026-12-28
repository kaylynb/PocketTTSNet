using System.Text.Json;
using PocketTTSNet.Text;
using TUnit.Assertions;
using TUnit.Assertions.Enums;
using TUnit.Core;

namespace PocketTTSNet.Tests;

/// <summary>Tokenizer, prompt normalization and chunking against upstream's outputs.</summary>
public class TextParityTests
{
	private static ITextTokenizer LoadTokenizer(string language)
	{
		var config = ModelConfig.FromLanguage(language);
		var path = new ModelStore()
			.ResolveAsync(config.FlowLm.LookupTable.TokenizerPath)
			.GetAwaiter()
			.GetResult();
		return TextTokenizers.Load(path, config.FlowLm.LookupTable.Tokenizer);
	}

	private static List<JsonElement> Cases(string language)
	{
		using var doc = Reference.Json(language, "text.json");
		return [.. doc.RootElement.GetProperty("cases").EnumerateArray().Select(c => c.Clone())];
	}

	private static List<int> Ints(JsonElement e) =>
		[.. e.EnumerateArray().Select(x => x.GetInt32())];

	private static List<string> Strings(JsonElement e) =>
		[.. e.EnumerateArray().Select(x => x.GetString()!)];

	[Test]
	[MethodDataSource(typeof(Reference), nameof(Reference.LanguageData))]
	public async Task EncodeAndDecodeMatchUpstream(string language)
	{
		var cases = Cases(language);
		var tokenizer = LoadTokenizer(language);
		foreach (var c in cases)
		{
			var text = c.GetProperty("text").GetString()!;
			var ids = Ints(c.GetProperty("ids"));
			await Assert
				.That(tokenizer.Encode(text))
				.IsEquivalentTo(ids, CollectionOrdering.Matching);
			await Assert
				.That(tokenizer.Decode(ids))
				.IsEqualTo(c.GetProperty("decoded").GetString());
			await Assert
				.That(ids.Select(i => tokenizer.Decode([i])).ToList())
				.IsEquivalentTo(Strings(c.GetProperty("pieces")), CollectionOrdering.Matching);
		}
	}

	[Test]
	[MethodDataSource(typeof(Reference), nameof(Reference.LanguageData))]
	public async Task PrepareTextPromptMatchesUpstream(string language)
	{
		var options = TextOptions.FromConfig(ModelConfig.FromLanguage(language));
		foreach (var c in Cases(language))
		{
			var (prepared, frames) = TextChunking.PrepareTextPrompt(
				c.GetProperty("text").GetString()!,
				options
			);
			await Assert.That(prepared).IsEqualTo(c.GetProperty("prepared").GetString());
			await Assert.That(frames).IsEqualTo(c.GetProperty("frames_after_eos_guess").GetInt32());
		}
	}

	[Test]
	[MethodDataSource(typeof(Reference), nameof(Reference.LanguageData))]
	public async Task ChunkingMatchesUpstream(string language)
	{
		var cases = Cases(language);
		var tokenizer = LoadTokenizer(language);
		var options = TextOptions.FromConfig(ModelConfig.FromLanguage(language));
		foreach (var c in cases)
		{
			var text = c.GetProperty("text").GetString()!;
			await Assert
				.That(TextChunking.SplitIntoBestSentences(tokenizer, text, 50, options))
				.IsEquivalentTo(Strings(c.GetProperty("chunks")), CollectionOrdering.Matching);
			await Assert
				.That(TextChunking.SplitIntoBestSentences(tokenizer, text, 12, options))
				.IsEquivalentTo(
					Strings(c.GetProperty("chunks_small")),
					CollectionOrdering.Matching
				);
		}
	}

	[Test]
	public void EmptyPromptThrows()
	{
		Assert.Throws<ArgumentException>(() =>
			TextChunking.PrepareTextPrompt("   ", new TextOptions())
		);
	}

	[Test]
	[Arguments("hello", "Hello.")]
	[Arguments("\"hello,\" she said", "\"Hello,\" she said.")]
	[Arguments("wait,", "Wait.")]
	[Arguments("(really?)", "(Really?)")]
	[Arguments("one two three -", "One two three.")]
	public async Task TerminalPunctuationAndCapitalization(string input, string expected)
	{
		await Assert
			.That(TextChunking.PrepareTextPrompt(input, new TextOptions()).Text)
			.IsEqualTo(expected);
	}

	[Test]
	public async Task SemicolonsAndShortPadding()
	{
		var options = new TextOptions
		{
			RemoveSemicolons = true,
			PadWithSpacesForShortInputs = true,
		};
		await Assert
			.That(TextChunking.PrepareTextPrompt("a; b", options).Text)
			.IsEqualTo("        A, b.");
	}

	[Test]
	public async Task EveryEmbeddedConfigParses()
	{
		await Assert.That(ModelConfig.AvailableLanguages).IsNotEmpty();
		foreach (var language in ModelConfig.AvailableLanguages)
		{
			var config = ModelConfig.FromLanguage(language);
			await Assert.That(config.FlowLm.Transformer.DModel > 0).IsTrue().Because(language);
			await Assert.That(config.Mimi.Seanet.NFilters > 0).IsTrue().Because(language);
			await Assert
				.That(!string.IsNullOrEmpty(config.FlowLm.LookupTable.TokenizerPath))
				.IsTrue()
				.Because(language);
		}
	}
}
