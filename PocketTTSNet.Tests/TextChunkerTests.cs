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
	public void ChunkText_LongSentence_SplitsIntoMultipleChunks_WhenExceedsMaxTokens()
	{
		var path = TestHelper.GetTokenizerPath();
		if (path == null)
			return;

		var tokenizer = new PocketTokenizer(path);
		var chunker = new TextChunker(tokenizer, maxChunkTokens: 5);

		string text = "This is a longer test sentence. It should be split into multiple chunks.";
		var chunks = chunker.ChunkText(text).ToList();

		Assert.True(chunks.Count > 1, $"Expected more than 1 chunk, got {chunks.Count}");

		foreach (var chunk in chunks)
		{
			Assert.True(chunk.Length <= 5, $"Chunk exceeded max limit, was {chunk.Length}");
		}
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
	}
}
