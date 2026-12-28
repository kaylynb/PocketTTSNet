namespace PocketTTSNet;

/// <summary>The predefined voices and per-language defaults of upstream pocket-tts.</summary>
public static class Voices
{
	/// <summary>Predefined voice names and the audio each was computed from.</summary>
	public static IReadOnlyDictionary<string, string> PredefinedOrigins { get; } =
		new Dictionary<string, string>
		{
			["cosette"] =
				"hf://kyutai/tts-voices/expresso/ex04-ex02_confused_001_channel1_499s.wav",
			["marius"] = "hf://kyutai/tts-voices/voice-donations/Selfie.wav",
			["javert"] = "hf://kyutai/tts-voices/voice-donations/Butter.wav",
			["alba"] = "hf://kyutai/tts-voices/alba-mackenna/casual.wav",
			["jean"] = "hf://kyutai/tts-voices/ears/p010/freeform_speech_01_enhanced.wav",
			["anna"] = "hf://kyutai/tts-voices/vctk/p228_023_enhanced.wav",
			["vera"] = "hf://kyutai/tts-voices/vctk/p229_023_enhanced.wav",
			["fantine"] = "hf://kyutai/tts-voices/vctk/p244_023_enhanced.wav",
			["charles"] = "hf://kyutai/tts-voices/vctk/p254_023_enhanced.wav",
			["paul"] = "hf://kyutai/tts-voices/vctk/p259_023_enhanced.wav",
			["eponine"] = "hf://kyutai/tts-voices/vctk/p262_023_enhanced.wav",
			["azelma"] = "hf://kyutai/tts-voices/vctk/p303_023_enhanced.wav",
			["george"] = "hf://kyutai/tts-voices/vctk/p315_023_enhanced.wav",
			["mary"] = "hf://kyutai/tts-voices/vctk/p333_023_enhanced.wav",
			["jane"] = "hf://kyutai/tts-voices/vctk/p339_023_enhanced.wav",
			["michael"] = "hf://kyutai/tts-voices/vctk/p360_023_enhanced.wav",
			["eve"] = "hf://kyutai/tts-voices/vctk/p361_023_enhanced.wav",
			["bill_boerst"] = "hf://kyutai/tts-voices/voice-zero/bill_boerst.wav",
			["peter_yearsley"] = "hf://kyutai/tts-voices/voice-zero/peter_yearsley.wav",
			["stuart_bell"] = "hf://kyutai/tts-voices/voice-zero/stuart_bell.wav",
			["caro_davy"] = "hf://kyutai/tts-voices/voice-zero/caro_davy.wav",
			["giovanni"] =
				"hf://kyutai/pocket-tts/common_voice_it_36520747-enhanced-v2.mp3@64ab7d24c479d736a83b8cc666c4a776fca30fda",
			["lola"] =
				"hf://kyutai/pocket-tts/common_voice_es_19762977-enhanced-v2.mp3@64ab7d24c479d736a83b8cc666c4a776fca30fda",
			["juergen"] =
				"hf://kyutai/pocket-tts/de-DE-juergen.mp3@64ab7d24c479d736a83b8cc666c4a776fca30fda",
			["rafael"] =
				"hf://kyutai/pocket-tts/g-Vi8PgmSY0-enhanced-v2.wav@64ab7d24c479d736a83b8cc666c4a776fca30fda",
			["daan"] =
				"hf://kyutai/pocket-tts/cml_tts_nl_11290_9412_000030_0001.flac@2dd944b099d06bb9edbd221fef138685711d9bf0",
			["estelle"] =
				"hf://kyutai/tts-voices/unmute-prod-website/developpeuse-3.wav@1fc7395b7e012e2bbebfca14b942a4ef62ccc899",
		};

	private static readonly (string Key, string Voice)[] DefaultVoiceForLanguage =
	[
		("italian", "giovanni"),
		("spanish", "lola"),
		("german", "juergen"),
		("portuguese", "rafael"),
		("french", "estelle"),
		("dutch", "daan"),
	];

	public const string DefaultVoiceFallback = "alba";

	public static bool IsPredefined(string name) => PredefinedOrigins.ContainsKey(name);

	/// <summary>The precomputed state of a predefined voice for a language's released weights.</summary>
	public static string PredefinedVoiceSource(string language, string name) =>
		$"hf://kyutai/pocket-tts-without-voice-cloning/languages/{language}/embeddings/{name}.safetensors@0fc18535ef60b43603130f82832a2b6dbbe6b04b";

	public static string DefaultVoiceFor(string? language)
	{
		foreach (var (key, voice) in DefaultVoiceForLanguage)
			if (language != null && language.Contains(key, StringComparison.Ordinal))
				return voice;
		return DefaultVoiceFallback;
	}

	private static readonly (string Key, string Text)[] DefaultTexts =
	[
		(
			"english",
			"Hello world. I am Kyutai's Pocket TTS. I'm fast enough to run on small CPUs. I hope you'll like me."
		),
		(
			"french",
			"Bonjour le monde. Je suis le TTS de poche de Kyutai. Je suis assez rapide pour fonctionner sur de petits CPU. J'espère que vous m'aimerez."
		),
		(
			"german",
			"Hallo Welt. Ich bin Pocket TTS von Kyutai. Ich bin schnell genug, um auch auf kleinen CPUs zu laufen. Ich hoffe, ich gefalle dir."
		),
		(
			"portuguese",
			"Olá mundo. Eu sou o Pocket TTS da Kyutai. Sou rápido o suficiente para rodar em CPUs pequenas. Espero que você goste de mim."
		),
		(
			"italian",
			"Ciao mondo. Sono il Pocket TTS di Kyutai. Sono abbastanza veloce da funzionare su piccole CPU. Spero che ti piacerò."
		),
		(
			"dutch",
			"Hallo wereld. Ik ben Pocket TTS van Kyutai. Ik ben snel genoeg om op kleine CPU's te draaien. Ik hoop dat je me leuk vindt."
		),
		(
			"spanish",
			"Hola mundo. Soy el Pocket TTS de Kyutai. Soy lo suficientemente rápido para funcionar en pequeñas CPU. Espero que te guste."
		),
	];

	public static string DefaultTextFor(string? language)
	{
		foreach (var (key, text) in DefaultTexts)
			if (language != null && language.Contains(key, StringComparison.Ordinal))
				return text;
		return DefaultTexts[0].Text;
	}
}
