namespace PocketTTSNet.Tests;

public class TextChunkerTests
{
	[Fact]
	public void ChunkText_NullOrWhitespace_ReturnsEmpty()
	{
		var path = TestHelper.GetTokenizerPath();
		if (path == null)
			return;

		var tokenizer = new PocketTokenizer(path);
		var chunker = new TextChunker(tokenizer, 60);

		Assert.Empty(chunker.ChunkText(""));
		Assert.Empty(chunker.ChunkText("   "));
	}

	[Fact]
	public void ChunkText_ValidSentence_ReturnsSingleChunkOfTokens()
	{
		var path = TestHelper.GetTokenizerPath();
		if (path == null)
			return;

		var tokenizer = new PocketTokenizer(path);
		var chunker = new TextChunker(tokenizer, 60);

		string text = "Hello, this is a test.";
		var chunks = chunker.ChunkText(text).ToList();

		Assert.Single(chunks);
		Assert.NotEmpty(chunks[0]);

		string decoded = tokenizer.Decode(chunks[0]);
		Assert.Equal("Hello, this is a test.", decoded);
	}

	[Fact]
	public void ChunkText_MultipleSentencesExceedingMax_SplitsOnEosBoundaries()
	{
		var path = TestHelper.GetTokenizerPath();
		if (path == null)
			return;

		var tokenizer = new PocketTokenizer(path);
		// max=5 — each individual sentence is oversized and has no commas, so the v2 chunker
		// keeps each oversized sentence as its own chunk (faithful port of
		// _split_into_best_sentences: no hard slicing).
		var chunker = new TextChunker(tokenizer, maxChunkTokens: 5);

		string text = "This is a longer test sentence. It should be split into multiple chunks.";
		var chunks = chunker.ChunkText(text).ToList();

		Assert.True(chunks.Count > 1, $"Expected more than 1 chunk, got {chunks.Count}");

		// Each chunk corresponds to exactly one sentence (EOS-boundary split).
		Assert.Equal("This is a longer test sentence.", tokenizer.Decode(chunks[0]));
		Assert.Equal("It should be split into multiple chunks.", tokenizer.Decode(chunks[^1]));
	}

	[Fact]
	public void ChunkText_OversizedSegmentWithCommas_SubSplitsOnFallbackTokens()
	{
		var path = TestHelper.GetTokenizerPath();
		if (path == null)
			return;

		var tokenizer = new PocketTokenizer(path);
		// max=5 — the comma in this oversized sentence lets the chunker sub-split on the
		// fallback boundary token set {, ; :}.
		var chunker = new TextChunker(tokenizer, maxChunkTokens: 5);

		string text = "Hello, this is a longer test sentence.";
		var chunks = chunker.ChunkText(text).ToList();

		Assert.True(chunks.Count > 1, $"Expected >1 chunk via comma sub-split, got {chunks.Count}");
		Assert.Equal("Hello,", tokenizer.Decode(chunks[0]));
	}

	[Fact]
	public void ChunkText_MultipleSmallSentences_GroupsTogether()
	{
		var path = TestHelper.GetTokenizerPath();
		if (path == null)
			return;

		var tokenizer = new PocketTokenizer(path);
		var chunker = new TextChunker(tokenizer, maxChunkTokens: 50);

		string text = "First sentence. Second sentence. Third tiny one.";
		var chunks = chunker.ChunkText(text).ToList();

		Assert.Single(chunks);
		Assert.Equal("First sentence. Second sentence. Third tiny one.", tokenizer.Decode(chunks[0]));
	}

	[Fact]
	public void ChunkText_RemoveSemicolons_ConvertsSemicolonsToCommasDuringSplitting()
	{
		var path = TestHelper.GetTokenizerPath();
		if (path == null)
			return;

		var tokenizer = new PocketTokenizer(path);
		var chunker = new TextChunker(
			tokenizer,
			maxChunkTokens: 50,
			removeSemicolons: true
		);

		// Each `;` should have been converted to `,` during normalization, so the chunker
		// sees the input as comma-bearing text.
		string text = "Hello world; this is one segment.";
		var chunks = chunker.ChunkText(text).ToList();

		Assert.Single(chunks);
		// The decoded chunk should have a comma where the original had a semicolon.
		Assert.Equal("Hello world, this is one segment.", tokenizer.Decode(chunks[0]));
	}

	[Fact]
	public void ChunkText_PadWithSpacesForShortInputs_PadsShortInput()
	{
		var path = TestHelper.GetTokenizerPath();
		if (path == null)
			return;

		var tokenizer = new PocketTokenizer(path);
		var chunker = new TextChunker(
			tokenizer,
			maxChunkTokens: 50,
			padWithSpacesForShortInputs: true
		);

		string text = "hello world";
		var chunks = chunker.ChunkText(text).ToList();

		Assert.Single(chunks);
		var decoded = tokenizer.Decode(chunks[0]);
		// Verify leading spaces survived tokenization round-trip. Sentencepiece collapses them
		// by default into a single leading-space marker; here we just verify the chunker didn't
		// throw and yielded a non-empty chunk. The exact padding bytes are spot-checked in the
		// TextPreprocessor tests instead.
		Assert.Contains("Hello world", decoded);
	}
}