using System.Collections.Concurrent;
using System.Text.Json;
using TUnit.Assertions;
using TUnit.Core;

namespace PocketTTSNet.Tests;

/// <summary>
/// Reference tensors dumped from upstream pocket-tts by <c>tools/reference/dump_reference.py</c>
/// into <c>artifacts/reference/&lt;language&gt;</c>. Tests that need them are skipped when absent.
/// </summary>
internal static class Reference
{
	/// <summary>Models the parity tests run on: the default model and a small one.</summary>
	public static readonly string[] Languages = ["english_2026-10", "english_7m_2026-10"];

	public static IEnumerable<string> LanguageData() => Languages;

	private static readonly string? Root = Find();

	private static string? Find()
	{
		for (var d = new DirectoryInfo(AppContext.BaseDirectory); d != null; d = d.Parent)
		{
			var candidate = Path.Combine(d.FullName, "artifacts", "reference");
			if (Directory.Exists(candidate))
				return candidate;
		}
		return null;
	}

	public static string RequireFile(string language, string name)
	{
		var path = Root is null ? null : Path.Combine(Root, language, name);
		if (path is null || !File.Exists(path))
		{
			Skip.Test(
				$"Reference data {language}/{name} not found; run tools/reference/dump_reference.py --language {language}."
			);
			throw new InvalidOperationException("unreachable");
		}
		return path;
	}

	public static SafeTensors Open(string language, string name) =>
		SafeTensors.Load(RequireFile(language, name));

	public static JsonDocument Json(string language, string name) =>
		JsonDocument.Parse(File.ReadAllText(RequireFile(language, name)));

	private static readonly ConcurrentDictionary<string, Lazy<Task<TtsModel>>> Models = new();

	/// <summary>The model the reference was dumped with, loaded once per test run.</summary>
	public static Task<TtsModel> ModelAsync(string language)
	{
		RequireFile(language, "generate.safetensors");
		return Models
			.GetOrAdd(language, l => new Lazy<Task<TtsModel>>(() => TtsModel.LoadAsync(l)))
			.Value;
	}

	/// <summary>Largest absolute difference relative to the largest reference magnitude.</summary>
	public static double RelativeError(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
	{
		if (expected.Length != actual.Length)
			throw new ArgumentException(
				$"Lengths differ: expected {expected.Length}, actual {actual.Length}."
			);
		double maxDiff = 0,
			maxRef = 1e-12;
		for (var i = 0; i < expected.Length; i++)
		{
			maxDiff = Math.Max(maxDiff, Math.Abs(expected[i] - actual[i]));
			maxRef = Math.Max(maxRef, Math.Abs(expected[i]));
		}
		return maxDiff / maxRef;
	}

	public static async Task AssertClose(
		ReadOnlyMemory<float> expected,
		ReadOnlyMemory<float> actual,
		double tolerance,
		string what
	)
	{
		await Assert.That(actual.Length).IsEqualTo(expected.Length);
		var err = RelativeError(expected.Span, actual.Span);
		await Assert
			.That(err)
			.IsLessThanOrEqualTo(tolerance)
			.Because($"{what}: relative error {err:E3} > {tolerance:E1}");
	}

	public static float[] Row(float[] data, int row, int cols) =>
		data.AsSpan(row * cols, cols).ToArray();
}

/// <summary>Replays the noise upstream drew, one generation step per call.</summary>
internal sealed class ReplayNoise(float[] noise, int dim) : INoiseSource
{
	private int _step;

	public void Fill(Span<float> destination, float std)
	{
		// The reference noise already has the temperature's standard deviation.
		noise.AsSpan(_step * dim, dim).CopyTo(destination);
		_step++;
	}
}
