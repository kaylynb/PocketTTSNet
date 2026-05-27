using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace PocketTTSNet;

/// <summary>
/// Manages ONNX state tensors efficiently.
/// Retains state across runs by copying outputs back into retained input tensors
/// without allocating new memory in managed code.
/// </summary>
public sealed class IoBindingState : IDisposable
{
	private readonly InferenceSession _session;
	private readonly RunOptions _runOptions;

	private readonly List<string> _stateInputNames = [];
	private readonly List<string> _stateOutputNames = [];

	private readonly Dictionary<string, IOrtValueBuffer> _stateBuffers = [];
	private readonly Dictionary<string, OrtValue> _runInputs = [];

	private IDisposableReadOnlyCollection<OrtValue>? _lastResults;
	private int _lastOutputCount;

	private bool _isDisposed;

	public IoBindingState(InferenceSession session)
	{
		_session = session;
		_runOptions = new RunOptions();

		foreach (var input in session.InputMetadata.Where(kv => kv.Key.StartsWith("state_")))
		{
			_stateInputNames.Add(input.Key);
			_stateOutputNames.Add(input.Key.Replace("state_", "out_state_"));

			var dims = input.Value.Dimensions.Select(d => d == -1 ? 0L : d).ToArray();

			_stateBuffers[input.Key] = input.Value.ElementDataType switch
			{
				TensorElementType.Int64 => new OrtValueBuffer<long>(dims),
				TensorElementType.Bool => new OrtValueBuffer<bool>(dims),
				_ => new OrtValueBuffer<float>(dims),
			};
		}
	}

	/// <summary>
	/// Run inference with the given non-state inputs.
	/// </summary>
	public IReadOnlyList<OrtValue> Run(
		IReadOnlyList<string> inputNames,
		IReadOnlyList<OrtValue> inputValues,
		IReadOnlyList<string> outputNames
	)
	{
		_runInputs.Clear();

		if (_lastResults != null)
		{
			for (var i = 0; i < _stateInputNames.Count; ++i)
			{
				// _lastResults contains: [requested outputs...] + [state outputs...]
				var stateTensor = _lastResults[_lastOutputCount + i];
				_runInputs.Add(_stateInputNames[i], stateTensor);
			}
		}
		else
		{
			// First run, use empty initial states
			foreach (var kvp in _stateBuffers)
			{
				_runInputs.Add(kvp.Key, kvp.Value.Value);
			}
		}

		for (var i = 0; i < inputNames.Count; ++i)
		{
			_runInputs.Add(inputNames[i], inputValues[i]);
		}

		var runOutputNames = new List<string>(outputNames);
		runOutputNames.AddRange(_stateOutputNames);

		var results = _session.Run(_runOptions, _runInputs, runOutputNames);

		// Dispose the PREVIOUS results now that _session.Run is done using them as inputs
		_lastResults?.Dispose();

		// Keep ownership of NEW results to use its state outputs on the next run
		_lastResults = results;
		_lastOutputCount = outputNames.Count;

		// Return the read-only list to caller. Caller MUST NOT dispose it.
		// Caller should only access elements [0] to [outputNames.Count - 1].
		return results;
	}

	public void Reset()
	{
		_lastResults?.Dispose();
		_lastResults = null;
	}

	public void Dispose()
	{
		if (_isDisposed)
			return;

		foreach (var buf in _stateBuffers.Values)
			buf.Dispose();

		_stateBuffers.Clear();
		_runInputs.Clear();

		_lastResults?.Dispose();
		_lastResults = null;

		_runOptions.Dispose();
		_isDisposed = true;
	}
}
