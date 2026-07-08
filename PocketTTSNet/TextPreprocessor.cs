namespace PocketTTSNet;

/// <summary>
/// Mirrors <c>pocket_tts_onnx.py:_prepare_text_prompt</c> exactly:
/// strip → collapse newlines/double-spaces → optional <c>remove_semicolons</c> (;<c>,</c>) →
/// count words → capitalize first letter → ensure sentence-ending punctuation →
/// optional <c>pad_with_spaces_for_short_inputs</c> (8-space prefix when &lt;5 words).
/// </summary>
public static class TextPreprocessor
{
	public static string Normalize(
		string text,
		bool removeSemicolons = false,
		bool padWithSpacesForShortInputs = false
	)
	{
		if (string.IsNullOrWhiteSpace(text))
			return text;

		// Mirrors Python's strip() (not the regex collapse that v1 used).
		var stripped = text.Trim();

		// Newlines ↦ single space; carriage-returns ↦ single space.
		stripped = stripped.Replace("\n", " ").Replace("\r", " ");
		// Collapse double-spaces (single, non-iterative pass — see Python's replace("  ", " ")).
		stripped = stripped.Replace("  ", " ");

		if (removeSemicolons)
			stripped = stripped.Replace(";", ",");

		var numberOfWords = stripped.Split(
			[' '],
			StringSplitOptions.RemoveEmptyEntries
		).Length;

		if (stripped.Length == 0)
			return stripped;

		// Capitalize first letter.
		if (!char.IsUpper(stripped[0]))
			stripped = char.ToUpperInvariant(stripped[0]) + stripped[1..];

		// Ensure sentence-ending punctuation; Python checks `text[-1].isalnum()`.
		if (char.IsLetterOrDigit(stripped[^1]))
			stripped += ".";

		if (padWithSpacesForShortInputs)
		{
			// Recount after normalization (separators may have collapsed).
			var wordCount = stripped.Split(
				[' '],
				StringSplitOptions.RemoveEmptyEntries
			).Length;
			if (wordCount < 5)
				stripped = "        " + stripped;
		}

		return stripped;
	}
}