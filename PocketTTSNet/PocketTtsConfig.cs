using Microsoft.ML.OnnxRuntime;

namespace PocketTTSNet;

public sealed class PocketTtsConfig
{
	// --- Bundle-mode (v2) settings ---
	public string BundleRoot { get; set; } =
		@"/var/home/kaylyn/nosnap/reference/hf/pocket-tts-onnx/onnx";

	public string Language { get; set; } = "english";

	/// <summary>"int8" (preferred when present) or "fp32". Affects flow_lm_* and mimi_decoder only.</summary>
	public string Precision { get; set; } = "int8";

	/// <summary>Root directory under which predefined-voice <c>.safetensors</c> files are
	/// looked up as <c>languages/{language}/embeddings/{name}.safetensors</c>. Defaults to the
	/// bundle root (matches the HF kyutai/pocket-tts layout when mirrored locally).</summary>
	public string VoiceRoot { get; set; } =
		@"/var/home/kaylyn/nosnap/reference/hf/pocket-tts-onnx/onnx";

	public BundleManifest? Manifest { get; private set; }

	public string? BundlePath { get; private set; }

	/// <summary>Fetched & cached from <see cref="Manifest.BosBeforeVoiceFile"/> when available.</summary>
	public float[]? BosBeforeVoiceData { get; private set; }

	public bool IsBundleMode => Manifest != null;

	// --- Legacy v1 flat-layout setting (still honored when no bundle is resolvable) ---
	public string ModelRoot { get; set; } = Path.Combine(AppContext.BaseDirectory, "models");

	// --- Generation tunables ---
	public float Temperature
	{
		get => field;
		init =>
			field =
				value >= 0
					? value
					: throw new ArgumentOutOfRangeException(
						nameof(value),
						value,
						"Temperature must be >= 0."
					);
	} = 0.7f;

	public int LsdSteps
	{
		get => field;
		init =>
			field =
				value > 0
					? value
					: throw new ArgumentOutOfRangeException(
						nameof(value),
						value,
						"LsdSteps must be > 0."
					);
	} = 10;

	public float EosThreshold { get; set; } = -4.0f;

	/// <summary>Used only when <see cref="ModelRecommendedFramesAfterEos"/> is null.</summary>
	public int PostEosFrames
	{
		get => field;
		init =>
			field =
				value > 0
					? value
					: throw new ArgumentOutOfRangeException(
						nameof(value),
						value,
						"PostEosFrames must be > 0."
					);
	} = 6;

	public int MaxChunkTokens
	{
		get => field;
		init =>
			field =
				value > 0
					? value
					: throw new ArgumentOutOfRangeException(
						nameof(value),
						value,
						"MaxChunkTokens must be > 0."
					);
	} = 60;

	public int DecodeChunkSize
	{
		get => field;
		init =>
			field =
				value > 0
					? value
					: throw new ArgumentOutOfRangeException(
						nameof(value),
						value,
						"DecodeChunkSize must be > 0."
					);
	} = 10;

	// --- Resolved ONNX paths ---
	public string TextConditionerPath => ResolveModel("text_conditioner", usePrecision: false);

	public string MimiEncoderPath => ResolveModel("mimi_encoder", usePrecision: false);

	public string FlowMainPath => ResolveModel("flow_lm_main", usePrecision: true);

	public string FlowStepPath => ResolveModel("flow_lm_flow", usePrecision: true);

	public string MimiDecoderPath => ResolveModel("mimi_decoder", usePrecision: true);

	public string TokenizerPath =>
		IsBundleMode
			? Path.Combine(BundlePath!, Manifest!.TokenizerFile)
			: Path.Combine(ModelRoot, "tokenizer.model");

	public string? BosBeforeVoicePath =>
		IsBundleMode && Manifest!.BosBeforeVoiceFile is { } f
			? Path.Combine(BundlePath!, f)
			: null;

	// --- Manifest-driven model constants (fall back to hardcoded when no bundle) ---
	public int SampleRate =>
		IsBundleMode ? Manifest!.SampleRate : ModelConstants.SampleRate;

	public float FrameRate => IsBundleMode ? Manifest!.FrameRate : 12.5f;

	public int SamplesPerFrame =>
		IsBundleMode ? Manifest!.SamplesPerFrame : 1920;

	public int LatentDim =>
		IsBundleMode ? Manifest!.LatentDim : ModelConstants.LatentDim;

	public int ConditioningDim =>
		IsBundleMode ? Manifest!.ConditioningDim : ModelConstants.EmbeddingDim;

	public bool InsertBosBeforeVoice => IsBundleMode && Manifest!.InsertBosBeforeVoice;

	public bool RemoveSemicolons => IsBundleMode && Manifest!.RemoveSemicolons;

	public bool PadWithSpacesForShortInputs =>
		IsBundleMode && Manifest!.PadWithSpacesForShortInputs;

	public int? ModelRecommendedFramesAfterEos =>
		IsBundleMode ? Manifest!.ModelRecommendedFramesAfterEos : null;

	public int MaxTokenPerChunkFromManifest =>
		IsBundleMode ? Manifest!.MaxTokenPerChunk : 50;

	public IReadOnlyList<StateEntry> FlowLmStateManifest =>
		IsBundleMode ? Manifest!.FlowLmStateManifest : [];

	public IReadOnlyList<StateEntry> MimiStateManifest =>
		IsBundleMode ? Manifest!.MimiStateManifest : [];

	public IReadOnlyList<string> PredefinedVoices =>
		IsBundleMode ? Manifest!.PredefinedVoices : [];

	/// <summary>
	/// Resolve &amp; cache the active bundle for <see cref="BundleRoot"/>/<see cref="Language"/>.
	/// A no-op when no <c>bundle.json</c> is found (legacy flat layout remains active).
	/// </summary>
	public void LoadBundle()
	{
		if (IsBundleMode)
			return;

		var bundlePath = Path.Combine(BundleRoot, NormalizeLanguage(Language));
		var manifestPath = Path.Combine(bundlePath, "bundle.json");
		if (!File.Exists(manifestPath))
			return;

		BundlePath = bundlePath;
		Manifest = BundleManifest.Load(manifestPath);
		LoadBosBeforeVoice();
	}

	public void Validate()
	{
		LoadBundle();

		List<string> errors = [];
		if (IsBundleMode)
		{
			ValidateBundle(errors);
		}
		else if (Directory.Exists(ModelRoot))
		{
			ValidateFile(TextConditionerPath, "text_conditioner.onnx", errors);
			ValidateFile(MimiEncoderPath, "mimi_encoder.onnx", errors);
			ValidateFile(FlowMainPath, "flow_lm_main[_int8].onnx", errors);
			ValidateFile(FlowStepPath, "flow_lm_flow[_int8].onnx", errors);
			ValidateFile(MimiDecoderPath, "mimi_decoder[_int8].onnx", errors);
			ValidateFile(TokenizerPath, "tokenizer.model", errors);
		}
		else
		{
			errors.Add($"Model directory does not exist: {ModelRoot}");
			errors.Add(
				$"No bundle.json found at {BundleRoot}/{NormalizeLanguage(Language)}/bundle.json either."
			);
		}

		if (errors.Count > 0)
			throw new InvalidOperationException(
				$"""
				Configuration validation failed:
				- {string.Join("\n- ", errors)}
				"""
			);
	}

	private string ResolveModel(string stem, bool usePrecision)
	{
		if (IsBundleMode)
		{
			if (usePrecision && Precision == "int8")
			{
				var p = Path.Combine(BundlePath!, $"{stem}_int8.onnx");
				if (File.Exists(p))
					return p;
			}
			return Path.Combine(BundlePath!, $"{stem}.onnx");
		}

		var suffix = usePrecision && Precision == "int8" ? "_int8" : "";
		return Path.Combine(ModelRoot, $"{stem}{suffix}.onnx");
	}

	private void LoadBosBeforeVoice()
	{
		BosBeforeVoiceData = null;
		if (Manifest!.BosBeforeVoiceFile is not { } f)
			return;
		var p = Path.Combine(BundlePath!, f);
		if (!File.Exists(p))
			return;
		BosBeforeVoiceData = NpyReader.Load(p).AsFloat32();
	}

	private void ValidateBundle(List<string> errors)
	{
		if (!Directory.Exists(BundlePath))
			errors.Add($"Bundle directory does not exist: {BundlePath}");

		ValidateFile(TextConditionerPath, "text_conditioner.onnx", errors);
		ValidateFile(MimiEncoderPath, "mimi_encoder.onnx", errors);
		ValidateFile(FlowMainPath, "flow_lm_main[_int8].onnx", errors);
		ValidateFile(FlowStepPath, "flow_lm_flow[_int8].onnx", errors);
		ValidateFile(MimiDecoderPath, "mimi_decoder[_int8].onnx", errors);
		ValidateFile(TokenizerPath, Manifest!.TokenizerFile, errors);

		if (Manifest.BosBeforeVoiceFile is { } f && Manifest.InsertBosBeforeVoice)
		{
			ValidateFile(BosBeforeVoicePath!, f, errors);
			if (BosBeforeVoiceData is null or { Length: 0 })
				errors.Add("BOS-before-voice enabled but bos_before_voice.npy not loaded.");
		}

		var precision = Precision;
		if (precision is not ("int8" or "fp32"))
			errors.Add($"Precision must be 'int8' or 'fp32', got '{precision}'.");
	}

	private static void ValidateFile(string path, string name, List<string> errors)
	{
		if (!File.Exists(path))
			errors.Add($"Missing {name} at: {path}");
	}

	/// <summary>
	/// Map a user-facing language label to the bundle directory name
	/// (mirrors <c>PocketTTSOnnx._normalize_language</c>).
	/// </summary>
	public static string NormalizeLanguage(string language)
	{
		if (string.IsNullOrWhiteSpace(language))
			return language;
		if (language == "english")
			return "english_2026-04";
		return language.Replace("_2026_", "_2026-");
	}
}