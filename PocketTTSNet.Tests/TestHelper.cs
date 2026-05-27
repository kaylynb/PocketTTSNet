namespace PocketTTSNet.Tests;

internal static class TestHelper
{
	public static string? GetTokenizerPath()
	{
		var config = new PocketTtsConfig();
		string[] possiblePaths =
		[
			config.TokenizerPath,
			Path.Combine(
				AppContext.BaseDirectory,
				"..",
				"..",
				"..",
				"..",
				"PocketTTSNet.Cli",
				"models",
				"tokenizer.model"
			),
			Path.GetFullPath(
				Path.Combine(Environment.CurrentDirectory, "models", "tokenizer.model")
			),
		];

		return possiblePaths.FirstOrDefault(File.Exists);
	}
}
