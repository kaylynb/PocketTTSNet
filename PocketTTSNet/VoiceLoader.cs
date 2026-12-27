using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace PocketTTSNet;

/// <summary>
/// Resolves a voice spec to a ready flow-LM <see cref="IoBindingState"/>. Two paths only,
/// per the v2 design:
/// <list type="number">
/// <item><b>Pre-baked KV-cache state</b> (priority 1): a name in
/// <see cref="PocketTtsConfig.PredefinedVoices"/> → resolve to a <c>.safetensors</c> file
/// under <see cref="PocketTtsConfig.VoiceRoot"/>; an explicit local <c>.safetensors</c>
/// path → load directly. The flat <c>{module}/{key}</c> keys map to <c>state_{i}</c> via the
/// flow-LM state manifest via <see cref="IoBindingState.ImportFromSafetensors"/>.</item>
/// <item><b>Live-encode</b> (priority 2): a WAV/audio path is loaded (via the injected
/// <c>audioLoader</c>), encoded by <c>mimi_encoder.onnx</c> into <c>[1,T,1024]</c>
/// conditioning (speaker-proj baked in), BOS-prepended when configured, then run through
/// <c>flow_lm_main</c> as a conditioning pass (empty sequence + voice embeddings) to
/// populate the KV cache. Returns the resulting state.</item>
/// </list>
/// No caching in core: <see cref="Load"/> is pure. The API server owns its own cache.
/// </summary>
public sealed class VoiceLoader : IDisposable
{
	private readonly PocketTtsConfig _config;
	private readonly InferenceSession _mimiEncoder;
	private readonly InferenceSession _flowLmMain;
	private Func<string, float[]>? _audioLoader;
	private readonly RunOptions _runOptions = new();
	private bool _disposed;

	/// <param name="config">Active bundle config (manifest + paths).</param>
	/// <param name="mimiEncoder"><c>mimi_encoder.onnx</c> session, used by live-encode.</param>
	/// <param name="flowLmMain"><c>flow_lm_main[_int8].onnx</c> session, used by live-encode.</param>
	/// <param name="audioLoader">Optional — given an audio file path, returns mono 24kHz
	/// float samples. Required for the live-encode (audio file) path; pass <c>null</c> when
	/// the host isn't wired up for audio decoding (e.g. minimal core tests).</param>
	public VoiceLoader(
		PocketTtsConfig config,
		InferenceSession mimiEncoder,
		InferenceSession flowLmMain,
		Func<string, float[]>? audioLoader = null
	)
	{
		ArgumentNullException.ThrowIfNull(config);
		ArgumentNullException.ThrowIfNull(mimiEncoder);
		ArgumentNullException.ThrowIfNull(flowLmMain);
		_config = config;
		_mimiEncoder = mimiEncoder;
		_flowLmMain = flowLmMain;
		_audioLoader = audioLoader;
	}

	/// <summary>
	/// Set (or replace) the audio loader delegate, enabling the live-encode path.
	/// Hosts with an audio decoder (e.g. <c>AudioIo.LoadAndResample</c>) call this once after
	/// constructing the engine, before any <see cref="Load"/> request with an audio path.
	/// </summary>
	public void SetAudioLoader(Func<string, float[]> audioLoader) => _audioLoader = audioLoader;

	/// <summary>Resolve <paramref name="voiceSpec"/> and return a ready flow-LM voice state.</summary>
	public IoBindingState Load(string voiceSpec)
	{
		ArgumentException.ThrowIfNullOrWhiteSpace(voiceSpec);

		// 1. Predefined voice name → look up bundled .safetensors under VoiceRoot.
		if (_config.PredefinedVoices.Contains(voiceSpec))
		{
			var path = ResolvePredefinedVoicePath(voiceSpec);
			if (!File.Exists(path))
				throw new FileNotFoundException(
					$"Predefined voice '{voiceSpec}' not found under {path}. "
						+ "Pre-baked voice files ship on the HuggingFace kyutai/pocket-tts repo at "
						+ $"languages/{_config.Manifest?.Language ?? _config.Language}/embeddings/<name>.safetensors "
						+ "and must be downloaded locally first."
				);
			return LoadFromSafetensorsFile(path);
		}

		// 2. A path that exists on disk.
		var expanded = Path.GetFullPath(voiceSpec);
		if (File.Exists(expanded))
		{
			if (expanded.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
				return LoadFromSafetensorsFile(expanded);

			// Assume an audio file.
			if (_audioLoader is null)
				throw new InvalidOperationException(
					$"Voice spec '{voiceSpec}' looks like an audio file but no audio loader was "
						+ "supplied to VoiceLoader. Pass an audioLoader callback to enable live-encode."
				);
			var samples = _audioLoader(voiceSpec);
			return LiveEncodeFromSamples(samples);
		}

		throw new FileNotFoundException(
			$"Voice '{voiceSpec}' not resolved (not a predefined name, .safetensors file, or audio path)."
		);
	}

	/// <summary>Resolve <c>languages/{language}/embeddings/{voiceName}.safetensors</c> under
	/// <see cref="PocketTtsConfig.VoiceRoot"/>.</summary>
	private string ResolvePredefinedVoicePath(string voiceName)
	{
		var language = _config.Manifest?.Language
			?? PocketTtsConfig.NormalizeLanguage(_config.Language);
		return Path.Combine(
			_config.VoiceRoot,
			"languages",
			language,
			"embeddings",
			$"{voiceName}.safetensors"
		);
	}

	/// <summary>Load a pre-baked <c>.safetensors</c> voice file into a fresh manifest-driven state.</summary>
	public IoBindingState LoadFromSafetensorsFile(string path)
	{
		ArgumentNullException.ThrowIfNull(path);
		if (!File.Exists(path))
			throw new FileNotFoundException($"Safetensors voice file not found: {path}", path);
		if (_config.FlowLmStateManifest.Count == 0)
			throw new InvalidOperationException(
				"Cannot load a .safetensors voice without a flow-LM state manifest (bundle not loaded?)."
			);

		using var st = SafeTensors.Load(path);
		var moduleState = BuildModuleState(st);

		var state = new IoBindingState(_flowLmMain, _config.FlowLmStateManifest);
		try
		{
			state.ImportFromSafetensors(moduleState);
		}
		catch
		{
			state.Dispose();
			throw;
		}
		return state;
	}

	/// <summary>Live-encode pre-loaded audio samples (mono, 24kHz) into a ready voice state.</summary>
	public IoBindingState LiveEncodeFromSamples(float[] audioSamples)
	{
		ArgumentNullException.ThrowIfNull(audioSamples);

		var embeddings = RunMimiEncoder(audioSamples);
		return LiveEncodeFromEmbeddings(embeddings);
	}

	/// <summary>
	/// Run the voice-conditioning pass on already-encoded voice embeddings
	/// (<c>[1, T, ConditioningDim]</c>, speaker-proj baked in). Performs BOS-prepend when
	/// configured, then the empty-sequence + voice-embeddings <c>flow_lm_main</c> call that
	/// populates the KV cache. Returns a ready state.
	/// </summary>
	public IoBindingState LiveEncodeFromEmbeddings(float[] voiceEmbeddings)
	{
		ArgumentNullException.ThrowIfNull(voiceEmbeddings);

		var prepared = PrepareVoiceEmbeddings(voiceEmbeddings);

		var state =
			_config.FlowLmStateManifest.Count > 0
				? new IoBindingState(_flowLmMain, _config.FlowLmStateManifest)
				: new IoBindingState(_flowLmMain);

		try
		{
			using var embInput = OrtValue.CreateTensorValueFromMemory<float>(
				OrtMemoryInfo.DefaultInstance,
				prepared,
				[1, prepared.Length / _config.ConditioningDim, _config.ConditioningDim]
			);
			using var seqInput = OrtValue.CreateTensorValueFromMemory<float>(
				OrtMemoryInfo.DefaultInstance,
				new float[1],
				[1, 0, _config.LatentDim]
			);

			string[] inputNames = ["text_embeddings", "sequence"];
			OrtValue[] inputValues = [embInput, seqInput];

			// Conditioning pass: request zero non-state outputs; the run's only purpose is to
			// populate the state outputs with voice context.
			state.Run(inputNames, inputValues, []);
		}
		catch
		{
			state.Dispose();
			throw;
		}
		return state;
	}

	private float[] RunMimiEncoder(float[] audioSamples)
	{
		// mimi_encoder.onnx expects shape [1, 1, T] mono audio at sample_rate 24000.
		var tensor = new DenseTensor<float>(audioSamples, [1, 1, audioSamples.Length]);
		NamedOnnxValue[] inputs = [NamedOnnxValue.CreateFromTensor("audio", tensor)];

		using var results = _mimiEncoder.Run(inputs);
		var flat = results[0].AsTensor<float>();
		return [.. flat];
	}

	/// <summary>
	/// Prepend the BOS-before-voice latent when configured. Mirrors
	/// <c>pocket_tts_onnx.py:269-270</c>.
	/// </summary>
	private float[] PrepareVoiceEmbeddings(float[] voiceEmbeddings)
	{
		if (!_config.InsertBosBeforeVoice || _config.BosBeforeVoiceData is not { } bos)
			return voiceEmbeddings;

		if (voiceEmbeddings.Length % _config.ConditioningDim != 0)
			throw new InvalidOperationException(
				$"Voice embeddings length {voiceEmbeddings.Length} not a multiple of conditioning dim {_config.ConditioningDim}."
			);
		if (bos.Length != _config.ConditioningDim)
			throw new InvalidOperationException(
				$"bos_before_voice.npy has {bos.Length} floats, expected {_config.ConditioningDim}."
			);

		var voiceFrames = voiceEmbeddings.Length / _config.ConditioningDim;
		var combined = new float[(voiceFrames + 1) * _config.ConditioningDim];
		Array.Copy(bos, 0, combined, 0, _config.ConditioningDim);
		Array.Copy(voiceEmbeddings, 0, combined, _config.ConditioningDim, voiceEmbeddings.Length);
		return combined;
	}

	/// <summary>Build the nested <c>{module → {key → tensor}}</c> map from a safetensors file's flat keys.</summary>
	private static IReadOnlyDictionary<
		string,
		IReadOnlyDictionary<string, SafeTensorData>
	> BuildModuleState(SafeTensors st)
	{
		var moduleState = new Dictionary<string, IReadOnlyDictionary<string, SafeTensorData>>();

		foreach (var flatName in st.Keys)
		{
			var (module, key) = SafeTensors.SplitPath(flatName);
			if (string.IsNullOrEmpty(module))
				continue;

			if (!moduleState.TryGetValue(module, out var keyMap))
			{
				keyMap = new Dictionary<string, SafeTensorData>();
				moduleState[module] = keyMap;
			}

			var entry = st.Entries[flatName];
			var rawBytes = st.ReadBytes(flatName);

			((Dictionary<string, SafeTensorData>)keyMap)[key] = new SafeTensorData(
				entry.Dtype,
				entry.Shape,
				rawBytes
			);
		}

		return moduleState;
	}

	public void Dispose()
	{
		if (_disposed)
			return;
		_runOptions.Dispose();
		_disposed = true;
	}
}
