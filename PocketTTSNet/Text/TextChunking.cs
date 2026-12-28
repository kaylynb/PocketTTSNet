using System.Text;
using System.Text.RegularExpressions;

namespace PocketTTSNet.Text;

/// <summary>Text normalization options, from the model config.</summary>
public sealed record TextOptions
{
	public bool PadWithSpacesForShortInputs { get; init; }
	public bool RemoveSemicolons { get; init; }
	public bool AppendTerminalPunctuation { get; init; } = true;
	public bool CapitalizeFirstLetter { get; init; } = true;
	public IReadOnlyDictionary<string, string> ReplaceCharacters { get; init; } =
		new Dictionary<string, string>();

	public static TextOptions FromConfig(ModelConfig config) =>
		new()
		{
			PadWithSpacesForShortInputs = config.PadWithSpacesForShortInputs,
			RemoveSemicolons = config.RemoveSemicolons,
			AppendTerminalPunctuation = config.AppendTerminalPunctuation,
			CapitalizeFirstLetter = config.CapitalizeFirstLetter,
			ReplaceCharacters = config.ReplaceCharacters,
		};
}

/// <summary>
/// Port of <c>pocket_tts/models/text_chunking.py</c>: prompt normalization and the splitting of
/// long texts into sentence-aligned chunks that fit the token budget.
/// </summary>
public static partial class TextChunking
{
	private const string TerminalPunctuation = ".!?\u2026";
	private const string WeakPunctuation = ",;:-\u2013\u2014";
	private const string Closers = "\"'\u201d\u2019)]\u00bb";
	private const string Openers = "\"'\u201c\u2018([\u00ab";
	private const string ClosersOrPartial = Closers + "\ufffd";
	private const int MaxCloserTokens = 8;

	private static readonly HashSet<string> Titles =
	[
		"Mr.",
		"Mrs.",
		"Ms.",
		"Dr.",
		"Prof.",
		"Rev.",
		"vs.",
		"e.g.",
		"i.e.",
	];

	[GeneratedRegex(@"\d[.,]\d+\W*$")]
	private static partial Regex EndsWithDecimalNumber();

	[GeneratedRegex(@"([.!?\u2026])\s*[,;:]")]
	private static partial Regex SentenceMarkThenComma();

	/// <summary>Port of <c>prepare_text_prompt</c>: the prompt text and the frames-after-EOS guess.</summary>
	public static (string Text, int FramesAfterEosGuess) PrepareTextPrompt(
		string text,
		TextOptions options
	)
	{
		text = PyStrip(text);
		if (options.ReplaceCharacters.Count > 0)
		{
			var sb = new StringBuilder(text.Length);
			foreach (var rune in text.EnumerateRunes())
			{
				var key = rune.ToString();
				sb.Append(options.ReplaceCharacters.TryGetValue(key, out var repl) ? repl : key);
			}
			text = string.Join(' ', PySplit(sb.ToString()));
			text = SentenceMarkThenComma().Replace(text, "$1");
		}
		if (text.Length == 0)
			throw new ArgumentException("Text prompt cannot be empty.");
		text = text.Replace('\n', ' ').Replace('\r', ' ').Replace("  ", " ");
		if (options.RemoveSemicolons)
			text = text.Replace(';', ',');
		var framesAfterEosGuess = PySplit(text).Count <= 4 ? 3 : 1;

		if (options.CapitalizeFirstLetter)
		{
			var start = 0;
			while (start < text.Length && Openers.Contains(text[start]))
				start++;
			if (start < text.Length)
			{
				var upper = char.ToUpperInvariant(text[start]);
				if (upper != text[start])
					text = string.Concat(
						text.AsSpan(0, start),
						upper.ToString(),
						text.AsSpan(start + 1)
					);
			}
		}

		if (options.AppendTerminalPunctuation)
			text = EnsureTerminalPunctuation(text);

		if (options.PadWithSpacesForShortInputs && PySplit(text).Count < 5)
			text = new string(' ', 8) + text;

		return (text, framesAfterEosGuess);
	}

	private static string EnsureTerminalPunctuation(string text)
	{
		var core = text.TrimEnd((Closers + " ").ToCharArray());
		var closers = PyStrip(text[core.Length..]);
		if (core.Length == 0 || TerminalPunctuation.Contains(core[^1]))
			return text;
		if (WeakPunctuation.Contains(core[^1]))
			return core.TrimEnd((WeakPunctuation + " ").ToCharArray()) + "." + closers;
		return text + ".";
	}

	/// <summary>Port of <c>split_into_best_sentences</c>.</summary>
	public static List<string> SplitIntoBestSentences(
		ITextTokenizer tokenizer,
		string textToGenerate,
		int maxTokens,
		TextOptions options
	)
	{
		textToGenerate = PyStrip(PrepareTextPrompt(textToGenerate, options).Text);
		var tokens = tokenizer.Encode(textToGenerate);

		var endOfSentence = MarkerTokens(tokenizer, [".", "!", "...", "?"]);
		var sentenceBoundaries = FindBoundaryIndices(
			tokens,
			endOfSentence,
			tokenizer,
			skipInnerPunctuation: true
		);
		var sentences = SegmentsFromBoundaries(tokens, sentenceBoundaries, tokenizer);

		var fallback = MarkerTokens(tokenizer, [",", ";", ":"]);
		var refined = new List<(int Tokens, string Text)>();
		foreach (var (count, text) in sentences)
		{
			if (count <= maxTokens)
			{
				refined.Add((count, text));
				continue;
			}
			var subTokens = tokenizer.Encode(PyStrip(text));
			var subBoundaries = FindBoundaryIndices(
				subTokens,
				fallback,
				tokenizer,
				skipInnerPunctuation: true
			);
			var subSegments = SegmentsFromBoundaries(subTokens, subBoundaries, tokenizer);
			if (subSegments.Count > 1)
				refined.AddRange(subSegments);
			else
				refined.Add((count, text));
		}

		// Never end a chunk on a decimal number: such a segment stays with the next one.
		var glued = new List<(int Tokens, string Text)>();
		foreach (var (count, text) in refined)
		{
			if (glued.Count > 0 && EndsWithDecimalNumber().IsMatch(glued[^1].Text))
			{
				var (prevCount, prevText) = glued[^1];
				glued[^1] = (prevCount + count, prevText.TrimEnd() + " " + PyStrip(text));
			}
			else
			{
				glued.Add((count, text));
			}
		}

		var chunks = new List<string>();
		var current = "";
		var currentCount = 0;
		foreach (var (count, sentence) in glued)
		{
			if (current.Length == 0)
			{
				current = sentence;
				currentCount = count;
				continue;
			}
			if (currentCount + count > maxTokens)
			{
				chunks.Add(PyStrip(current));
				current = sentence;
				currentCount = count;
			}
			else
			{
				current += " " + sentence;
				currentCount += count;
			}
		}
		if (current.Length > 0)
			chunks.Add(PyStrip(current));
		return chunks;
	}

	private static HashSet<int> MarkerTokens(ITextTokenizer tokenizer, string[] marks)
	{
		var result = new HashSet<int>();
		foreach (var mark in marks)
		foreach (var closer in new[] { "" }.Concat(Closers.Select(c => c.ToString())))
		{
			var piece = mark + closer;
			foreach (var t in tokenizer.Encode(piece))
				if (tokenizer.Decode([t]) == piece)
					result.Add(t);
		}
		return result;
	}

	private static List<int> FindBoundaryIndices(
		IReadOnlyList<int> tokens,
		HashSet<int> boundaryTokens,
		ITextTokenizer tokenizer,
		bool skipInnerPunctuation
	)
	{
		var indices = new List<int> { 0 };
		var previousWasBoundary = false;
		for (var idx = 0; idx < tokens.Count; idx++)
		{
			if (boundaryTokens.Contains(tokens[idx]))
			{
				previousWasBoundary = true;
				continue;
			}
			if (previousWasBoundary)
			{
				if (skipInnerPunctuation && IsInnerPunctuation(tokens, idx, tokenizer))
				{
					previousWasBoundary = false;
					continue;
				}
				var start = SkipClosers(tokens, idx, tokenizer);
				if (start < tokens.Count)
					indices.Add(start);
			}
			previousWasBoundary = false;
		}
		indices.Add(tokens.Count);
		return indices;
	}

	private static List<int> Slice(IReadOnlyList<int> tokens, int start, int end)
	{
		start = Math.Clamp(start, 0, tokens.Count);
		end = Math.Clamp(end, start, tokens.Count);
		var list = new List<int>(end - start);
		for (var i = start; i < end; i++)
			list.Add(tokens[i]);
		return list;
	}

	private static bool IsInnerPunctuation(
		IReadOnlyList<int> tokens,
		int segmentStart,
		ITextTokenizer tokenizer
	)
	{
		var after = tokenizer.Decode(Slice(tokens, segmentStart - 1, segmentStart + 1));
		var runes = after.EnumerateRunes().Take(2).ToList();
		if (runes.Count >= 2 && IsAlnum(runes[1]))
			return true;
		var windowStart = Math.Max(0, segmentStart - 6);
		var words = PySplit(tokenizer.Decode(Slice(tokens, windowStart, segmentStart)));
		return words.Count > 0
			&& Titles.Contains(words[^1])
			&& (words.Count > 1 || windowStart == 0);
	}

	private static bool IsAlnum(Rune r) => Rune.IsLetter(r) || Rune.IsNumber(r);

	private static int SkipClosers(
		IReadOnlyList<int> tokens,
		int segmentStart,
		ITextTokenizer tokenizer
	)
	{
		var punctuation = tokenizer.Decode(Slice(tokens, segmentStart - 1, segmentStart));
		var start = segmentStart;
		var stop = Math.Min(tokens.Count, segmentStart + MaxCloserTokens);
		for (var end = segmentStart + 1; end <= stop; end++)
		{
			var window = tokenizer.Decode(Slice(tokens, segmentStart - 1, end));
			var after = window.Length > punctuation.Length ? window[punctuation.Length..] : "";
			if (after.Length == 0 || after.Any(c => !ClosersOrPartial.Contains(c)))
				break;
			if (!after.Contains('\ufffd'))
				start = end;
		}
		return start;
	}

	private static List<(int Tokens, string Text)> SegmentsFromBoundaries(
		IReadOnlyList<int> tokens,
		List<int> boundaries,
		ITextTokenizer tokenizer
	)
	{
		var segments = new List<(int, string)>();
		for (var i = 0; i < boundaries.Count - 1; i++)
		{
			var start = boundaries[i];
			var end = boundaries[i + 1];
			segments.Add((end - start, tokenizer.Decode(Slice(tokens, start, end))));
		}
		return segments;
	}

	/// <summary>Python <c>str.strip()</c>: trims Unicode whitespace.</summary>
	internal static string PyStrip(string s) => s.Trim();

	/// <summary>Python <c>str.split()</c>: splits on runs of whitespace, dropping empty parts.</summary>
	internal static List<string> PySplit(string s)
	{
		var parts = new List<string>();
		var i = 0;
		while (i < s.Length)
		{
			while (i < s.Length && IsPyWhitespace(s[i]))
				i++;
			var start = i;
			while (i < s.Length && !IsPyWhitespace(s[i]))
				i++;
			if (i > start)
				parts.Add(s[start..i]);
		}
		return parts;
	}

	private static bool IsPyWhitespace(char c) =>
		char.IsWhiteSpace(c) || c is '\u001c' or '\u001d' or '\u001e' or '\u001f';
}
