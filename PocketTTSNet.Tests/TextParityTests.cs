using System.Text.Json;
using PocketTTSNet.Text;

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

	[Theory]
	[MemberData(nameof(Reference.LanguageData), MemberType = typeof(Reference))]
	public void EncodeAndDecodeMatchUpstream(string language)
	{
		var cases = Cases(language);
		var tokenizer = LoadTokenizer(language);
		foreach (var c in cases)
		{
			var text = c.GetProperty("text").GetString()!;
			var ids = Ints(c.GetProperty("ids"));
			Assert.Equal(ids, tokenizer.Encode(text));
			Assert.Equal(c.GetProperty("decoded").GetString(), tokenizer.Decode(ids));
			Assert.Equal(
				Strings(c.GetProperty("pieces")),
				ids.Select(i => tokenizer.Decode([i])).ToList()
			);
		}
	}

	[Theory]
	[MemberData(nameof(Reference.LanguageData), MemberType = typeof(Reference))]
	public void PrepareTextPromptMatchesUpstream(string language)
	{
		var options = TextOptions.FromConfig(ModelConfig.FromLanguage(language));
		foreach (var c in Cases(language))
		{
			var (prepared, frames) = TextChunking.PrepareTextPrompt(
				c.GetProperty("text").GetString()!,
				options
			);
			Assert.Equal(c.GetProperty("prepared").GetString(), prepared);
			Assert.Equal(c.GetProperty("frames_after_eos_guess").GetInt32(), frames);
		}
	}

	[Theory]
	[MemberData(nameof(Reference.LanguageData), MemberType = typeof(Reference))]
	public void ChunkingMatchesUpstream(string language)
	{
		var cases = Cases(language);
		var tokenizer = LoadTokenizer(language);
		var options = TextOptions.FromConfig(ModelConfig.FromLanguage(language));
		foreach (var c in cases)
		{
			var text = c.GetProperty("text").GetString()!;
			Assert.Equal(
				Strings(c.GetProperty("chunks")),
				TextChunking.SplitIntoBestSentences(tokenizer, text, 50, options)
			);
			Assert.Equal(
				Strings(c.GetProperty("chunks_small")),
				TextChunking.SplitIntoBestSentences(tokenizer, text, 12, options)
			);
		}
	}

	[Fact]
	public void EmptyPromptThrows()
	{
		Assert.Throws<ArgumentException>(() =>
			TextChunking.PrepareTextPrompt("   ", new TextOptions())
		);
	}

	[Theory]
	[InlineData("hello", "Hello.")]
	[InlineData("\"hello,\" she said", "\"Hello,\" she said.")]
	[InlineData("wait,", "Wait.")]
	[InlineData("(really?)", "(Really?)")]
	[InlineData("one two three -", "One two three.")]
	public void TerminalPunctuationAndCapitalization(string input, string expected)
	{
		Assert.Equal(expected, TextChunking.PrepareTextPrompt(input, new TextOptions()).Text);
	}

	[Fact]
	public void SemicolonsAndShortPadding()
	{
		var options = new TextOptions
		{
			RemoveSemicolons = true,
			PadWithSpacesForShortInputs = true,
		};
		Assert.Equal("        A, b.", TextChunking.PrepareTextPrompt("a; b", options).Text);
	}

	[Fact]
	public void EveryEmbeddedConfigParses()
	{
		Assert.NotEmpty(ModelConfig.AvailableLanguages);
		foreach (var language in ModelConfig.AvailableLanguages)
		{
			var config = ModelConfig.FromLanguage(language);
			Assert.True(config.FlowLm.Transformer.DModel > 0, language);
			Assert.True(config.Mimi.Seanet.NFilters > 0, language);
			Assert.False(string.IsNullOrEmpty(config.FlowLm.LookupTable.TokenizerPath), language);
		}
	}
}
