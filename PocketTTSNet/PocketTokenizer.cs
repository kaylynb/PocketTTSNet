using Microsoft.ML.Tokenizers;

namespace PocketTTSNet;

public sealed class PocketTokenizer
{
	private readonly Tokenizer _tokenizer;

	public PocketTokenizer(string modelPath)
	{
		if (!File.Exists(modelPath))
			throw new FileNotFoundException($"Tokenizer model not found at {modelPath}");

		using var stream = File.OpenRead(modelPath);
		_tokenizer = SentencePieceTokenizer.Create(
			stream,
			addBeginningOfSentence: false,
			addEndOfSentence: false
		);
	}

	public long[] Encode(string text) => [.. _tokenizer.EncodeToIds(text).Select(id => (long)id)];

	public string Decode(long[] ids) => _tokenizer.Decode([.. ids.Select(id => (int)id)]);
}
