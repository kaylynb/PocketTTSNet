namespace PocketTTSNet.Tests;

public class TextPreprocessorTests
{
	[Fact]
	public void Normalize_DefaultFlags_MirrorsPrepareTextPrompt()
	{
		// Python only capitalizes the first character of the whole text (not each sentence).
		Assert.Equal("Hello world.", TextPreprocessor.Normalize("hello world"));
		Assert.Equal("Hello world.", TextPreprocessor.Normalize("  hello world  "));
		Assert.Equal(
			"Hello world. second sentence.",
			TextPreprocessor.Normalize("hello world. second sentence")
		);
	}

	[Fact]
	public void Normalize_CollapsesNewlinesAndDoubleSpaces()
	{
		Assert.Equal("Hello world again.", TextPreprocessor.Normalize("hello\nworld  again"));
	}

	[Fact]
	public void Normalize_CapitalizesFirstLetter()
	{
		Assert.Equal("Hello world.", TextPreprocessor.Normalize("hello world"));
		Assert.Equal("HELLO WORLD.", TextPreprocessor.Normalize("HELLO WORLD"));
	}

	[Fact]
	public void Normalize_EnsuresTrailingPunctuation()
	{
		Assert.Equal("Hello world.", TextPreprocessor.Normalize("Hello world"));
		Assert.Equal("Hello world!", TextPreprocessor.Normalize("Hello world!"));
		Assert.Equal("Hello world.", TextPreprocessor.Normalize("Hello world."));
		Assert.Equal("Test 1.", TextPreprocessor.Normalize("Test 1"));
	}

	[Fact]
	public void Normalize_WithRemoveSemicolons_ConvertsSemicolonsToCommas()
	{
		Assert.Equal(
			"Hello, world.",
			TextPreprocessor.Normalize("hello; world", removeSemicolons: true)
		);
	}

	[Fact]
	public void Normalize_WithoutRemoveSemicolons_PreservesSemicolons()
	{
		Assert.Equal("Hello; world.", TextPreprocessor.Normalize("hello; world"));
	}

	[Fact]
	public void Normalize_PadWithSpacesForShortInputs_Adds8SpacePrefixWhenFewWords()
	{
		// Padding kicks in only when normalized text has fewer than 5 words.
		Assert.Equal(
			"        Hello world.",
			TextPreprocessor.Normalize("hello world", padWithSpacesForShortInputs: true)
		);
	}

	[Fact]
	public void Normalize_PadWithSpacesForShortInputs_NoPaddingWhenManyWords()
	{
		Assert.Equal(
			"Hello there world how are.",
			TextPreprocessor.Normalize(
				"hello there world how are",
				padWithSpacesForShortInputs: true
			)
		);
	}

	[Fact]
	public void Normalize_EmptyOrWhitespace_ReturnsInputUnchanged()
	{
		// Whitespace-only inputs are returned as-is (no trim, no raise) so empty-handling is
		// delegate to upstream callers — matches v1 behavior.
		Assert.Equal("", TextPreprocessor.Normalize(""));
		Assert.Equal("   ", TextPreprocessor.Normalize("   "));
		Assert.Equal("\n\n", TextPreprocessor.Normalize("\n\n"));
	}
}
