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
			// v2 bundle location: english_2026-04 bundle ships its own tokenizer.model.
			"/var/home/kaylyn/nosnap/reference/hf/pocket-tts-onnx/onnx/english_2026-04/tokenizer.model",
		];

		return possiblePaths.FirstOrDefault(File.Exists);
	}

	public static string? GetBundleDir()
	{
		var candidate =
			"/var/home/kaylyn/nosnap/reference/hf/pocket-tts-onnx/onnx/english_2026-04";
		return Directory.Exists(candidate) ? candidate : null;
	}
}