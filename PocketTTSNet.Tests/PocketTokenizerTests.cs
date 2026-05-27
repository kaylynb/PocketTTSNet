namespace PocketTTSNet.Tests;

public class PocketTokenizerTests
{
	[Fact]
	public void Constructor_FileNotFound_ThrowsFileNotFoundException()
	{
		// Arrange
		string invalidPath = "non_existent_model.model";

		// Act & Assert
		Assert.Throws<FileNotFoundException>(() => new PocketTokenizer(invalidPath));
	}

	[Fact]
	public void Constructor_InvalidModelFile_ThrowsException()
	{
		// Arrange
		string fakePath = Path.GetTempFileName();
		try
		{
			File.WriteAllText(fakePath, "not a real sentencepiece model");

			// Act & Assert
			Assert.ThrowsAny<Exception>(() => new PocketTokenizer(fakePath));
		}
		finally
		{
			File.Delete(fakePath);
		}
	}

	[Fact]
	public void EncodeAndDecode_RoundtripsSuccessfully()
	{
		var path = TestHelper.GetTokenizerPath();
		if (path == null)
			return;

		var tokenizer = new PocketTokenizer(path);
		string text = "Hello world";

		var tokens = tokenizer.Encode(text);
		Assert.NotEmpty(tokens);

		string decoded = tokenizer.Decode(tokens);
		Assert.Equal(text, decoded);
	}
}
