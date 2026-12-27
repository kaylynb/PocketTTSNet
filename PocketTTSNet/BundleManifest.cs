using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace PocketTTSNet;

/// <summary>
/// Mirrors <c>onnx_export/bundle_metadata.py</c>: the JSON manifest bundled with each
/// PocketTTS v2 ONNX bundle (<c>bundle.json</c>). Drives model constants, text flags and
/// state initialization for the .NET runtime so multiple languages (6l / 24l) work without
/// code changes.
/// </summary>
public sealed class BundleManifest
{
	[JsonPropertyName("schema_version")]
	public int SchemaVersion { get; set; }

	[JsonPropertyName("bundle_name")]
	public string BundleName { get; set; } = "";

	[JsonPropertyName("language")]
	public string Language { get; set; } = "";

	[JsonPropertyName("sample_rate")]
	public int SampleRate { get; set; }

	[JsonPropertyName("frame_rate")]
	public float FrameRate { get; set; }

	[JsonPropertyName("samples_per_frame")]
	public int SamplesPerFrame { get; set; }

	[JsonPropertyName("latent_dim")]
	public int LatentDim { get; set; }

	[JsonPropertyName("conditioning_dim")]
	public int ConditioningDim { get; set; }

	[JsonPropertyName("pad_with_spaces_for_short_inputs")]
	public bool PadWithSpacesForShortInputs { get; set; }

	[JsonPropertyName("remove_semicolons")]
	public bool RemoveSemicolons { get; set; }

	[JsonPropertyName("model_recommended_frames_after_eos")]
	public int? ModelRecommendedFramesAfterEos { get; set; }

	[JsonPropertyName("max_token_per_chunk")]
	public int MaxTokenPerChunk { get; set; }

	[JsonPropertyName("insert_bos_before_voice")]
	public bool InsertBosBeforeVoice { get; set; }

	[JsonPropertyName("tokenizer_file")]
	public string TokenizerFile { get; set; } = "";

	[JsonPropertyName("bos_before_voice_file")]
	public string? BosBeforeVoiceFile { get; set; }

	[JsonPropertyName("predefined_voices")]
	public IReadOnlyList<string> PredefinedVoices { get; set; } = [];

	[JsonPropertyName("flow_lm_state_manifest")]
	public IReadOnlyList<StateEntry> FlowLmStateManifest { get; set; } = [];

	[JsonPropertyName("mimi_state_manifest")]
	public IReadOnlyList<StateEntry> MimiStateManifest { get; set; } = [];

	public static BundleManifest Load(string path)
	{
		ArgumentNullException.ThrowIfNull(path);
		if (!File.Exists(path))
			throw new FileNotFoundException($"Bundle manifest not found: {path}", path);

		using var stream = File.OpenRead(path);
		return JsonSerializer.Deserialize<BundleManifest>(stream)
			?? throw new InvalidDataException($"Empty/invalid bundle manifest at {path}.");
	}
}

/// <summary>
/// One entry of a <see cref="BundleManifest"/> state manifest. The export pipeline emits
/// these for every stateful module onnx-input/output so the runtime can allocate and feed
/// the right tensor without introspecting ONNX metadata.
/// </summary>
public sealed class StateEntry
{
	[JsonPropertyName("index")]
	public int Index { get; set; }

	[JsonPropertyName("input_name")]
	public string InputName { get; set; } = "";

	[JsonPropertyName("output_name")]
	public string OutputName { get; set; } = "";

	[JsonPropertyName("module")]
	public string Module { get; set; } = "";

	[JsonPropertyName("key")]
	public string Key { get; set; } = "";

	[JsonPropertyName("path")]
	public string Path { get; set; } = "";

	[JsonPropertyName("dtype")]
	public string Dtype { get; set; } = "";

	[JsonPropertyName("shape")]
	public IReadOnlyList<int> Shape { get; set; } = [];

	[JsonPropertyName("fill")]
	public string Fill { get; set; } = "";

	/// <summary>ONNX <see cref="TensorElementType"/> for this entry's dtype string.</summary>
	public TensorElementType ElementType =>
		Dtype switch
		{
			"float32" => TensorElementType.Float,
			"float16" => TensorElementType.Float16,
			"int64" => TensorElementType.Int64,
			"bool" => TensorElementType.Bool,
			_ => throw new NotSupportedException($"Unsupported dtype '{Dtype}' in state manifest."),
		};

	/// <summary>Element size in bytes for this entry's dtype.</summary>
	public int ElementSize =>
		Dtype switch
		{
			"float32" => 4,
			"float16" => 2,
			"int64" => 8,
			"bool" => 1,
			_ => throw new NotSupportedException($"Unsupported dtype '{Dtype}' in state manifest."),
		};

	/// <summary>Total flat element count (product of <see cref="Shape"/>).</summary>
	public long ElementCount
	{
		get
		{
			long count = 1;
			foreach (var d in Shape)
				count *= d;
			return count;
		}
	}
}
