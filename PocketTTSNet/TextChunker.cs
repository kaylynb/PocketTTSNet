namespace PocketTTSNet;

/// <summary>
/// Token-boundary chunker mirroring <c>pocket_tts_onnx.py:_split_into_best_sentences</c>.
/// Pre-normalizes the text, then splits by sentence-ending token IDs (<c>. ! ? ...</c>),
/// sub-splitting oversized segments on fallback token IDs (<c>, ; :</c>) when needed, then
/// greedily groups segments respecting <c>_maxChunkTokens</c>. Each returned chunk's tokens
/// are re-encoded from the chunk's re-prepared text so the same output as the Python pipeline.
/// </summary>
public sealed class TextChunker
{
	private readonly PocketTokenizer _tokenizer;
	private readonly int _maxChunkTokens;
	private readonly bool _removeSemicolons;
	private readonly bool _padWithSpacesForShortInputs;
	private HashSet<int>? _eosBoundaryTokens;
	private HashSet<int>? _fallbackBoundaryTokens;

	public TextChunker(
		PocketTokenizer tokenizer,
		int maxChunkTokens,
		bool removeSemicolons = false,
		bool padWithSpacesForShortInputs = false
	)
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
		_removeSemicolons = removeSemicolons;
		_padWithSpacesForShortInputs = padWithSpacesForShortInputs;
	}

	/// <summary>
	/// Chunk <paramref name="text"/> into token arrays, one per chunk. Mirrors
	/// <c>_split_into_best_sentences</c>.
	/// </summary>
	public IEnumerable<long[]> ChunkText(string text)
	{
		if (string.IsNullOrWhiteSpace(text))
			yield break;

		var prepared = TextPreprocessor.Normalize(
			text,
			_removeSemicolons,
			_padWithSpacesForShortInputs
		);
		if (string.IsNullOrWhiteSpace(prepared))
			yield break;

		var masterTokens = _tokenizer.Encode(prepared);

		_eosBoundaryTokens ??= BuildBoundarySet(".!...?");
		var boundaries = FindBoundaryIndices(masterTokens, _eosBoundaryTokens);
		var segments = SegmentsFromBoundaries(masterTokens, boundaries);

		_fallbackBoundaryTokens ??= BuildBoundarySet(",;:");
		var refined = RefineSegments(segments);

		foreach (var chunkTokens in GroupAndEncode(refined))
		{
			yield return chunkTokens;
		}
	}

	private HashSet<int> BuildBoundarySet(string text)
	{
		var ids = _tokenizer.Encode(text);
		// Mirror Python's `[1:]`: drop the leading-space marker that SentencePiece prepends
		// when the encoded string begins with whitespace or punctuation. Without this drop
		// the leading marker (260 for the english bundle) would enter the boundary set,
		// breaking every chunk's first token.
		if (ids.Length > 1)
			ids = ids[1..];
		else if (ids.Length == 1)
			ids = [];

		return [.. ids.Select(i => (int)i)];
	}

	/// <summary>
	/// Walk a token list collecting the indices that follow any boundary token, mirroring
	/// <c>_find_boundary_indices</c>. Always starts with 0 and ends with <c>tokens.Length</c>.
	/// </summary>
	private static List<int> FindBoundaryIndices(long[] tokens, HashSet<int> boundaries)
	{
		var indices = new List<int> { 0 };
		var previousWasBoundary = false;
		for (var i = 0; i < tokens.Length; ++i)
		{
			if (boundaries.Contains((int)tokens[i]))
			{
				previousWasBoundary = true;
			}
			else
			{
				if (previousWasBoundary)
					indices.Add(i);
				previousWasBoundary = false;
			}
		}
		indices.Add(tokens.Length);
		return indices;
	}

	private List<(int Count, string Text)> SegmentsFromBoundaries(
		long[] tokens,
		List<int> boundaries
	)
	{
		var segments = new List<(int Count, string Text)>();
		for (var i = 0; i < boundaries.Count - 1; ++i)
		{
			var start = boundaries[i];
			var end = boundaries[i + 1];
			var segmentText = _tokenizer.Decode(tokens[start..end]);
			segments.Add((end - start, segmentText));
		}
		return segments;
	}

	/// <summary>
	/// For oversized segments, re-tokenize the segment's text and sub-split on fallback
	/// boundaries (<c>, ; :</c>). Single-sub-segment results keep the original oversized text.
	/// </summary>
	private List<(int Count, string Text)> RefineSegments(
		List<(int Count, string Text)> segments
	)
	{
		var refined = new List<(int Count, string Text)>();
		foreach (var (count, segmentText) in segments)
		{
			if (count <= _maxChunkTokens)
			{
				refined.Add((count, segmentText));
				continue;
			}

			var subTokens = _tokenizer.Encode(segmentText.Trim());
			var subBoundaries = FindBoundaryIndices(subTokens, _fallbackBoundaryTokens!);
			var subSegments = SegmentsFromBoundaries(subTokens, subBoundaries);

			if (subSegments.Count > 1)
				refined.AddRange(subSegments);
			else
				refined.Add((count, segmentText));
		}
		return refined;
	}

	/// <summary>
	/// Greedily group segments into chunks while <c>currentCount + nextCount &lt;= max</c>;
	/// emit a chunk otherwise. Concatenate segment texts with a single space between them.
	/// Each emitted chunk is then re-prepared (so first-char/punctuation is re-normalized) and
	/// re-encoded for byte-exact alignment with the Python pipeline.
	/// </summary>
	private IEnumerable<long[]> GroupAndEncode(List<(int Count, string Text)> segments)
	{
		string? currentChunk = null;
		var currentCount = 0;

		foreach (var (count, segmentText) in segments)
		{
			if (currentChunk is null)
			{
				currentChunk = segmentText;
				currentCount = count;
				continue;
			}

			if (currentCount + count > _maxChunkTokens)
			{
				yield return EncodeChunk(currentChunk);
				currentChunk = segmentText;
				currentCount = count;
			}
			else
			{
				currentChunk += " " + segmentText;
				currentCount += count;
			}
		}

		if (currentChunk is not null)
			yield return EncodeChunk(currentChunk);
	}

	private long[] EncodeChunk(string chunk)
	{
		var prepared = TextPreprocessor.Normalize(
			chunk,
			_removeSemicolons,
			_padWithSpacesForShortInputs
		);
		return _tokenizer.Encode(prepared);
	}
}