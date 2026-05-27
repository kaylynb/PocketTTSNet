using System.Text.RegularExpressions;

namespace PocketTTSNet;

public static partial class TextPreprocessor
{
	[GeneratedRegex(@"\s+")]
	private static partial Regex WhitespaceRegex();

	public static string Normalize(string text)
	{
		if (string.IsNullOrWhiteSpace(text))
			return text;

		text = WhitespaceRegex().Replace(text.Trim(), " ");

		if (text.Length > 0 && char.IsLetter(text[0]))
			text = char.ToUpperInvariant(text[0]) + text[1..];

		if (text.Length > 0 && !".!?".Contains(text[^1]))
			text += ".";

		return text;
	}
}
