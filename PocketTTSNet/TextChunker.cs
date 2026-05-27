using System.Text.RegularExpressions;

namespace PocketTTSNet;

/// <summary>
/// Responsible for preprocessing, normalizing, and splitting text into token chunks suitable for the TTS engine.
/// </summary>
public sealed partial class TextChunker
{
	private readonly PocketTokenizer _tokenizer;
	private readonly int _maxChunkTokens;

	[GeneratedRegex(@"[^.!?]+[.!?]+|[^.!?]+$")]
	private static partial Regex SentenceSplitRegex();

	public TextChunker(PocketTokenizer tokenizer, int maxChunkTokens)
	{
		ArgumentNullException.ThrowIfNull(tokenizer);
		_tokenizer = tokenizer;

		if (maxChunkTokens <= 0)
		{
			throw new ArgumentException(
				"MaxChunkTokens must be greater than 0",
				nameof(maxChunkTokens)
			);
		}
		_maxChunkTokens = maxChunkTokens;
	}

	/// <summary>
	/// Normalizes the text, splits it into smaller sentences if needed, and encodes them into tokens.
	/// </summary>
	public IEnumerable<long[]> ChunkText(string text)
	{
		var normalized = TextPreprocessor.Normalize(text);

		if (string.IsNullOrWhiteSpace(normalized))
		{
			yield break;
		}

		// 1. Split text logically by punctuation
		var matches = SentenceSplitRegex().Matches(normalized);
		var sentences = matches
			.Select(m => m.Value.Trim())
			.Where(s => !string.IsNullOrEmpty(s))
			.ToList();

		if (sentences.Count == 0)
		{
			yield break;
		}

		var currentChunk = "";

		foreach (var sentence in sentences)
		{
			// Encode sentence by itself to test size
			var sentenceTokens = _tokenizer.Encode(sentence);

			// Edge case: A single sentence is massive. Force split it by tokens later.
			if (sentenceTokens.Length > _maxChunkTokens)
			{
				// Yield current chunk if there's anything in it
				if (!string.IsNullOrEmpty(currentChunk))
				{
					yield return _tokenizer.Encode(currentChunk.Trim());
					currentChunk = "";
				}

				// Hard slice the massive token array
				foreach (var slice in SliceTokens(sentenceTokens, _maxChunkTokens))
				{
					yield return slice;
				}
				continue;
			}

			if (string.IsNullOrEmpty(currentChunk))
			{
				currentChunk = sentence;
				continue;
			}

			var combined = $"{currentChunk} {sentence}";
			var combinedTokens = _tokenizer.Encode(combined);

			if (combinedTokens.Length > _maxChunkTokens)
			{
				// Combined is too big. Flush current, and start new sentence.
				yield return _tokenizer.Encode(currentChunk.Trim());
				currentChunk = sentence;
			}
			else
			{
				// Room to spare, keep appending.
				currentChunk = combined;
			}
		}

		if (!string.IsNullOrEmpty(currentChunk))
		{
			yield return _tokenizer.Encode(currentChunk.Trim());
		}
	}

	private static IEnumerable<long[]> SliceTokens(long[] tokens, int maxTokens)
	{
		for (var i = 0; i < tokens.Length; i += maxTokens)
		{
			var count = Math.Min(maxTokens, tokens.Length - i);
			yield return tokens[i..(i + count)];
		}
	}
}
