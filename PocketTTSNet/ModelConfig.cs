using System.Reflection;
using YamlDotNet.Serialization;
using YamlDotNet.Serialization.NamingConventions;

namespace PocketTTSNet;

/// <summary>
/// A pocket-tts model config, read from the same YAML files as upstream
/// (<c>pocket_tts/utils/config.py</c>). The configs of the released models are embedded.
/// </summary>
public sealed class ModelConfig
{
	public FlowLmConfig FlowLm { get; set; } = new();
	public MimiConfig Mimi { get; set; } = new();
	public string? WeightsPath { get; set; }
	public string? WeightsPathWithoutVoiceCloning { get; set; }
	public bool PadWithSpacesForShortInputs { get; set; }
	public bool RemoveSemicolons { get; set; }
	public bool AppendTerminalPunctuation { get; set; } = true;
	public bool CapitalizeFirstLetter { get; set; } = true;
	public Dictionary<string, string> ReplaceCharacters { get; set; } = [];
	public int? ModelRecommendedFramesAfterEos { get; set; }
	public float DefaultTemperature { get; set; } = 0.3f;
	public float DefaultEosThreshold { get; set; } = -4.0f;

	/// <summary>The language name the config was loaded as (e.g. <c>english</c>), if any.</summary>
	[YamlIgnore]
	public string? Language { get; set; }

	private const string ResourcePrefix = "PocketTTSNet.Configs.";

	/// <summary>Names of the embedded configs, usable as <c>--language</c>.</summary>
	public static IReadOnlyList<string> AvailableLanguages { get; } =
	[
		.. typeof(ModelConfig)
			.Assembly.GetManifestResourceNames()
			.Where(n =>
				n.StartsWith(ResourcePrefix, StringComparison.Ordinal) && n.EndsWith(".yaml")
			)
			.Select(n => n[ResourcePrefix.Length..^".yaml".Length])
			.Order(StringComparer.Ordinal),
	];

	public static ModelConfig FromLanguage(string language)
	{
		using var stream = Assembly
			.GetExecutingAssembly()
			.GetManifestResourceStream($"{ResourcePrefix}{language}.yaml")
			?? throw new ArgumentException(
				$"Unknown language '{language}'. Available: {string.Join(", ", AvailableLanguages)}."
			);
		using var reader = new StreamReader(stream);
		var config = Parse(reader.ReadToEnd());
		config.Language = language;
		return config;
	}

	public static ModelConfig FromFile(string path) => Parse(File.ReadAllText(path));

	public static ModelConfig Parse(string yaml)
	{
		var deserializer = new DeserializerBuilder()
			.WithNamingConvention(UnderscoredNamingConvention.Instance)
			.Build();
		return deserializer.Deserialize<ModelConfig>(yaml)
			?? throw new InvalidDataException("Empty config.");
	}
}

public sealed class FlowLmConfig
{
	public string Dtype { get; set; } = "float32";
	public FlowConfig Flow { get; set; } = new();
	public FlowLmTransformerConfig Transformer { get; set; } = new();

	[YamlMember(Alias = "z_dim")]
	public int? ZDim { get; set; }
	public LookupTableConfig LookupTable { get; set; } = new();
	public string? WeightsPath { get; set; }
	public bool InsertBosBeforeVoice { get; set; }
}

public sealed class FlowConfig
{
	public int Dim { get; set; }
	public int Depth { get; set; }

	/// <summary><c>lsd</c>, <c>flow_matching</c>, <c>drifting</c> or <c>pointwise</c>.</summary>
	public string Type { get; set; } = "lsd";
}

public sealed class FlowLmTransformerConfig
{
	public int HiddenScale { get; set; }
	public int MaxPeriod { get; set; }

	[YamlMember(Alias = "d_model")]
	public int DModel { get; set; }
	public int NumHeads { get; set; }
	public int NumLayers { get; set; }
	public int? AttnDim { get; set; }
	public int? NumKvHeads { get; set; }
	public int? DimFeedforward { get; set; }
}

public sealed class LookupTableConfig
{
	public int Dim { get; set; }

	[YamlMember(Alias = "n_bins")]
	public int NBins { get; set; }
	public string Tokenizer { get; set; } = "sentencepiece";
	public string TokenizerPath { get; set; } = "";
	public int? Rank { get; set; }
}

public sealed class SeaNetConfig
{
	public int Dimension { get; set; }
	public int Channels { get; set; }

	[YamlMember(Alias = "n_filters")]
	public int NFilters { get; set; }

	[YamlMember(Alias = "n_residual_layers")]
	public int NResidualLayers { get; set; }
	public List<int> Ratios { get; set; } = [];
	public int KernelSize { get; set; }
	public int ResidualKernelSize { get; set; }
	public int LastKernelSize { get; set; }
	public int DilationBase { get; set; }
	public string PadMode { get; set; } = "constant";
	public int Compress { get; set; }

	internal int HopLength => Ratios.Aggregate(1, (a, b) => a * b);
}

public sealed class MimiTransformerConfig
{
	[YamlMember(Alias = "d_model")]
	public int DModel { get; set; }
	public int InputDimension { get; set; }
	public List<int> OutputDimensions { get; set; } = [];
	public int NumHeads { get; set; }
	public int NumLayers { get; set; }
	public float LayerScale { get; set; }
	public int Context { get; set; }
	public float MaxPeriod { get; set; } = 10000f;
	public int DimFeedforward { get; set; }
}

public sealed class QuantizerConfig
{
	public int Dimension { get; set; }
	public int OutputDimension { get; set; }
}

public sealed class MimiConfig
{
	public string Dtype { get; set; } = "float32";
	public int SampleRate { get; set; }
	public int Channels { get; set; }
	public double FrameRate { get; set; }
	public SeaNetConfig Seanet { get; set; } = new();
	public MimiTransformerConfig Transformer { get; set; } = new();
	public QuantizerConfig Quantizer { get; set; } = new();
	public string? WeightsPath { get; set; }
	public int? InnerDim { get; set; }
	public int? OuterDim { get; set; }
	public SeaNetConfig? DecoderSeanet { get; set; }
	public MimiTransformerConfig? DecoderTransformer { get; set; }
}
