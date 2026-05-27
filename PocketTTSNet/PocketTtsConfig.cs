namespace PocketTTSNet;

public sealed class PocketTtsConfig
{
	public string ModelRoot { get; set; } = Path.Combine(AppContext.BaseDirectory, "models");

	public string TextConditionerPath => Path.Combine(ModelRoot, "text_conditioner.onnx");
	public string MimiEncoderPath => Path.Combine(ModelRoot, "mimi_encoder.onnx");
	public string FlowMainPath => Path.Combine(ModelRoot, "flow_lm_main_int8.onnx");
	public string FlowStepPath => Path.Combine(ModelRoot, "flow_lm_flow_int8.onnx");
	public string MimiDecoderPath => Path.Combine(ModelRoot, "mimi_decoder_int8.onnx");
	public string TokenizerPath => Path.Combine(ModelRoot, "tokenizer.model");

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

	public void Validate()
	{
		List<string> errors = [];

		if (!Directory.Exists(ModelRoot))
		{
			errors.Add($"Model directory does not exist: {ModelRoot}");
		}
		else
		{
			ValidateFile(TextConditionerPath, "text_conditioner.onnx", errors);
			ValidateFile(MimiEncoderPath, "mimi_encoder.onnx", errors);
			ValidateFile(FlowMainPath, "flow_lm_main_int8.onnx", errors);
			ValidateFile(FlowStepPath, "flow_lm_flow_int8.onnx", errors);
			ValidateFile(MimiDecoderPath, "mimi_decoder_int8.onnx", errors);
			ValidateFile(TokenizerPath, "tokenizer.model", errors);
		}

		if (errors.Count > 0)
			throw new InvalidOperationException(
				$"""
				Configuration validation failed:
				- {string.Join("\n- ", errors)}
				"""
			);
	}

	private static void ValidateFile(string path, string name, List<string> errors)
	{
		if (!File.Exists(path))
			errors.Add($"Missing {name} at: {path}");
	}
}
