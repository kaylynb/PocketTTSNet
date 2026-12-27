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
	private readonly List<IOrtValueBuffer> _stateBufferList = [];

	/// <summary>State buffers keyed by input name (e.g. "state_0").</summary>
	private readonly Dictionary<string, IOrtValueBuffer> _stateBuffers = [];

	/// <summary>Manifest entries keyed by input name, when manifest-driven init is used.</summary>
	private readonly Dictionary<string, StateEntry> _stateEntries = [];

	/// <summary>Manifest entries ordered by index, for output→input copy ordering.</summary>
	private readonly List<StateEntry> _orderedEntries = [];

	/// <summary>Inputs used per run, built lazily from current state buffers + last outputs.</summary>
	private readonly Dictionary<string, OrtValue> _runInputs = [];

	private IDisposableReadOnlyCollection<OrtValue>? _lastResults;
	private int _lastOutputCount;

	private bool _isDisposed;

	/// <summary>
	/// Manifest-driven constructor: allocates each <c>state_{i}</c> per the manifest entry's
	/// shape/dtype/fill. This is the v2 path — required for NaN-filled attention caches and
	/// zero-length <c>current_end</c> arrays.
	/// </summary>
	public IoBindingState(InferenceSession session, IReadOnlyList<StateEntry> manifest)
	{
		_session = session;
		_runOptions = new RunOptions();

		foreach (var entry in manifest)
		{
			_stateInputNames.Add(entry.InputName);
			_stateOutputNames.Add(entry.OutputName);
			_stateEntries[entry.InputName] = entry;
			_orderedEntries.Add(entry);

			var dims = entry.Shape.Select(d => (long)d).ToArray();
			var buffer = AllocStateBuffer(entry, dims);
			_stateBuffers[entry.InputName] = buffer;
			_stateBufferList.Add(buffer);
		}
	}

	/// <summary>Legacy constructor: auto-discovers <c>state_*</c> inputs from ONNX metadata and zero-fills. Used when no manifest is available.</summary>
	public IoBindingState(InferenceSession session)
	{
		_session = session;
		_runOptions = new RunOptions();

		foreach (var input in session.InputMetadata.Where(kv => kv.Key.StartsWith("state_")))
		{
			_stateInputNames.Add(input.Key);
			_stateOutputNames.Add(input.Key.Replace("state_", "out_state_"));

			var dims = input.Value.Dimensions.Select(d => d == -1 ? 0L : d).ToArray();
			IOrtValueBuffer buffer = input.Value.ElementDataType switch
			{
				TensorElementType.Int64 => new OrtValueBuffer<long>(dims),
				TensorElementType.Bool => new OrtValueBuffer<bool>(dims),
				_ => new OrtValueBuffer<float>(dims),
			};
			_stateBuffers[input.Key] = buffer;
			_stateBufferList.Add(buffer);
		}
	}

	/// <summary>
	/// Allocate a state buffer for the given manifest entry and apply its <see cref="StateEntry.Fill"/>.
	/// </summary>
	private static IOrtValueBuffer AllocStateBuffer(StateEntry entry, long[] dims)
	{
		// "empty" → length-0 array on the manifest shape; still allocates the pinned buffer.
		IOrtValueBuffer buffer = entry.ElementType switch
		{
			TensorElementType.Float => AllocTyped<float>(entry, dims, _ => 0f),
			TensorElementType.Float16 => AllocTyped<Half>(entry, dims, _ => (Half)0f),
			TensorElementType.Int64 => AllocTyped<long>(entry, dims, _ => 0L),
			TensorElementType.Bool => AllocTyped<bool>(entry, dims, _ => false),
			_ => throw new NotSupportedException(
				$"Unsupported state dtype '{entry.Dtype}' for {entry.InputName}."
			),
		};
		return buffer;
	}

	private static OrtValueBuffer<T> AllocTyped<T>(
		StateEntry entry,
		long[] dims,
		Func<int, T> fillValue
	)
		where T : unmanaged
	{
		var buffer = new OrtValueBuffer<T>(dims, exactSize: true);
		ApplyFill(buffer.Buffer, entry.Fill, fillValue);
		return buffer;
	}

	/// <summary>Apply a manifest fill string ("nan", "zeros", "ones", "empty") to a buffer.</summary>
	private static void ApplyFill<T>(T[] buffer, string fill, Func<int, T> scalarFromInt)
		where T : unmanaged
	{
		switch (fill)
		{
			case "nan" when typeof(T) == typeof(float):
				Array.Fill((float[])(object)buffer, float.NaN);
				return;
			case "nan" when typeof(T) == typeof(Half):
				Array.Fill((Half[])(object)buffer, Half.NaN);
				return;
			case "ones":
				for (var i = 0; i < buffer.Length; ++i)
					buffer[i] = scalarFromInt(1);
				return;
			case "empty":
				// length-0 shape: buffer is already empty, nothing to fill.
				return;
			case "zeros":
			default:
				// OrtValueBuffer already zero-initializes.
				return;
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
			// First run, use initial state buffers.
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

	/// <summary>
	/// Deep-clone the current <b>effective</b> state into a new
	/// <see cref="IoBindingState"/> bound to the same session. Safe for per-request use from
	/// a cached voice state.
	/// </summary>
	/// <remarks>
	/// The "effective" state after at least one <see cref="Run"/> call lives in
	/// <see cref="_lastResults"/> (the <see cref="OrtValue"/> outputs of the previous run),
	/// <i>not</i> in <see cref="_stateBuffers"/> (which remain at the manifest's initial NaN/
	/// zeros/empty fill until the first run). So <see cref="Clone"/> must materialize those
	/// output OrtValues into the clone's buffers, re-shaping each buffer to match the output's
	/// actual (possibly dynamic) shape — e.g. <c>current_end</c> grows from <c>[0]</c> to
	/// <c>[N]</c> as the cache fills. The clone starts with <c>_lastResults = null</c>, so its
	/// first run uses the just-populated buffers — reproducing the source's live state.
	/// </remarks>
	public IoBindingState Clone()
	{
		if (_orderedEntries.Count == 0)
			throw new InvalidOperationException(
				"Clone() is only supported on manifest-driven states."
			);

		var clone = new IoBindingState(_session, _orderedEntries);

		if (_lastResults != null)
		{
			// Effective state lives in the last run's OrtValue outputs: read each state output
			// into the clone's buffers, allocating/re-shaping the buffer to the output's shape.
			for (var i = 0; i < _stateInputNames.Count; ++i)
			{
				var srcOrt = _lastResults[_lastOutputCount + i];
				var iname = _stateInputNames[i];
				var entry = _stateEntries[iname];
				MaterializeOrtValueInto(clone._stateBuffers[iname], entry, srcOrt);
			}
		}
		else
		{
			// No run yet — deep-copy the (still manifest-initialized) buffers directly.
			foreach (var entry in _orderedEntries)
			{
				var srcBuf = _stateBuffers[entry.InputName];
				var dstBuf = clone._stateBuffers[entry.InputName];
				CopyBufferContents(srcBuf, dstBuf, entry);
			}
		}

		return clone;
	}

	/// <summary>
	/// Read <paramref name="srcOrt">'s shape + flat data and write it into <paramref name="dstBuf"/>,
	/// re-shaping the buffer to match the source's actual (post-run) shape.
	/// </summary>
	private static void MaterializeOrtValueInto(
		IOrtValueBuffer dstBuf,
		StateEntry entry,
		OrtValue srcOrt
	)
	{
		var info = srcOrt.GetTensorTypeAndShape();
		var shape = info.Shape;
		// Symbolic -1 shouldn't appear in post-run output shapes; treat it as 0 defensively.
		var longShape = shape.Select(d => d == -1 ? 0L : (long)d).ToArray();

		switch (entry.ElementType)
		{
			case TensorElementType.Float:
			{
				var fbuf = (OrtValueBuffer<float>)dstBuf;
				fbuf.UpdateShape(longShape, exactSize: true);
				srcOrt.GetTensorDataAsSpan<float>().CopyTo(fbuf.Buffer);
				return;
			}
			case TensorElementType.Float16:
			{
				var hbuf = (OrtValueBuffer<Half>)dstBuf;
				hbuf.UpdateShape(longShape, exactSize: true);
				srcOrt.GetTensorDataAsSpan<Half>().CopyTo(hbuf.Buffer);
				return;
			}
			case TensorElementType.Int64:
			{
				var ibuf = (OrtValueBuffer<long>)dstBuf;
				ibuf.UpdateShape(longShape, exactSize: true);
				srcOrt.GetTensorDataAsSpan<long>().CopyTo(ibuf.Buffer);
				return;
			}
			case TensorElementType.Bool:
			{
				var bbuf = (OrtValueBuffer<bool>)dstBuf;
				bbuf.UpdateShape(longShape, exactSize: true);
				srcOrt.GetTensorDataAsSpan<bool>().CopyTo(bbuf.Buffer);
				return;
			}
			default:
				throw new NotSupportedException(
					$"Clone() materialization: dtype {entry.Dtype} for {entry.InputName} not supported."
				);
		}
	}

	private static void CopyBufferContents(
		IOrtValueBuffer src,
		IOrtValueBuffer dst,
		StateEntry entry
	)
	{
		switch (entry.ElementType)
		{
			case TensorElementType.Float:
				Array.Copy(
					((OrtValueBuffer<float>)src).Buffer,
					((OrtValueBuffer<float>)dst).Buffer,
					((OrtValueBuffer<float>)src).Buffer.Length
				);
				return;
			case TensorElementType.Float16:
				Array.Copy(
					((OrtValueBuffer<Half>)src).Buffer,
					((OrtValueBuffer<Half>)dst).Buffer,
					((OrtValueBuffer<Half>)src).Buffer.Length
				);
				return;
			case TensorElementType.Int64:
				Array.Copy(
					((OrtValueBuffer<long>)src).Buffer,
					((OrtValueBuffer<long>)dst).Buffer,
					((OrtValueBuffer<long>)src).Buffer.Length
				);
				return;
			case TensorElementType.Bool:
				Array.Copy(
					((OrtValueBuffer<bool>)src).Buffer,
					((OrtValueBuffer<bool>)dst).Buffer,
					((OrtValueBuffer<bool>)src).Buffer.Length
				);
				return;
		}
	}

	/// <summary>
	/// Imports a pre-baked voice state from safetensors into this <see cref="IoBindingState"/>,
	/// mirroring <c>PocketTTSOnnx._state_from_model_state</c>. Maps the flat <c>{module}/{key}</c>
	/// keys to <c>state_{i}</c> via the manifest, with shape adaptation (the 126→1000 capacity
	/// expansion that's by-design: ONNX fixes cache capacity at <c>STATIC_SEQ_LEN=1000</c> while
	/// pre-baked voice files contain only the valid prefix).
	/// </summary>
	/// <param name="moduleState">A map from <c>module</c> → (<c>key</c> → tensor raw bytes/tensor).</param>
	public void ImportFromSafetensors(
		IReadOnlyDictionary<string, IReadOnlyDictionary<string, SafeTensorData>> moduleState
	)
	{
		foreach (var entry in _orderedEntries)
		{
			if (!moduleState.TryGetValue(entry.Module, out var keyMap))
				continue;

			SafeTensorData? tensor = null;
			if (keyMap.TryGetValue(entry.Key, out tensor))
			{
				// Direct key match — use as-is.
			}
			else if (entry.Key == "step")
			{
				// Mirror _derive_step: no `step` key in source → try `offset` (when no
				// `end_offset`), then synthesize `step = [current_end.shape[0]]` as int64.
				if (
					keyMap.TryGetValue("offset", out var offsetTensor)
					&& !keyMap.ContainsKey("end_offset")
				)
				{
					tensor = offsetTensor;
				}
				else if (keyMap.TryGetValue("current_end", out var ceTensor))
				{
					var n = ceTensor.Shape.Length > 0 ? ceTensor.Shape[0] : 0;
					tensor = new SafeTensorData("I64", [1], BitConverter.GetBytes((long)n));
				}
			}

			if (tensor == null)
				continue;

			AdaptInto(tensor, entry);
		}
	}

	/// <summary>
	/// Copy a source tensor into the manifest-shaped buffer for <paramref name="entry"/>,
	/// after shape adaptation. Mirrors <c>_adapt_state_tensor</c>: exact shape → direct copy;
	/// total size match → reshape copy; otherwise allocate a manifest-shaped target and copy
	/// the overlapping prefix (the 126→1000 expansion path).
	/// </summary>
	private void AdaptInto(SafeTensorData source, StateEntry entry)
	{
		var targetShape = entry.Shape.Select(d => (long)d).ToArray();
		var targetCount = checked((int)entry.ElementCount);
		var srcCount = source.Data.Length / entry.ElementSize;

		var buf = _stateBuffers[entry.InputName];

		switch (entry.ElementType)
		{
			case TensorElementType.Float:
				AdaptFloat(source, entry, (OrtValueBuffer<float>)buf, targetCount, srcCount);
				return;
			case TensorElementType.Int64:
				AdaptInt64(source, entry, (OrtValueBuffer<long>)buf, targetCount, srcCount);
				return;
			case TensorElementType.Bool:
				AdaptBool(source, entry, (OrtValueBuffer<bool>)buf, targetCount, srcCount);
				return;
			default:
				throw new NotSupportedException(
					$"ImportFromSafetensors: dtype {entry.Dtype} for {entry.InputName} not supported."
				);
		}
	}

	private static void AdaptFloat(
		SafeTensorData source,
		StateEntry entry,
		OrtValueBuffer<float> buf,
		int targetCount,
		int srcCount
	)
	{
		var target = buf.Buffer;
		if (srcCount == targetCount)
		{
			Buffer.BlockCopy(source.Data, 0, target, 0, source.Data.Length);
			return;
		}
		if (srcCount == 0)
			return;
		// Overlap-copy into the prefix of the manifest-shape buffer (the 126→1000 expansion path).
		// We assume C-order contiguous source + same number of dims; copy the leading min over
		// each dim. For caches [2,1,1000,16,64] vs source [2,1,126,16,64] the frontend dim differs
		// by exactly the prefix count.
		CopyPrefixToPadded(source, entry, target, srcCount);
	}

	private static void AdaptInt64(
		SafeTensorData source,
		StateEntry entry,
		OrtValueBuffer<long> buf,
		int targetCount,
		int srcCount
	)
	{
		var target = buf.Buffer;
		if (srcCount == targetCount)
		{
			Buffer.BlockCopy(source.Data, 0, target, 0, source.Data.Length);
			return;
		}
		if (srcCount == 0)
			return;
		CopyPrefixToPadded(source, entry, target, srcCount);
	}

	private static void AdaptBool(
		SafeTensorData source,
		StateEntry entry,
		OrtValueBuffer<bool> buf,
		int targetCount,
		int srcCount
	)
	{
		var target = buf.Buffer;
		if (srcCount == targetCount)
		{
			for (var i = 0; i < srcCount; ++i)
				target[i] = source.Data[i] != 0;
			return;
		}
		if (srcCount == 0)
			return;
		CopyPrefixToPadded(source, entry, target, srcCount);
	}

	/// <summary>
	/// Copy a contiguous source buffer into the leading prefix of a manifest-shaped target,
	/// when the total sizes differ. We compute the overlap per-dimension (assuming the source
	/// has the same number of dims as the manifest shape) and copy the intersected block.
	/// </summary>
	private static void CopyPrefixToPadded<T>(
		SafeTensorData source,
		StateEntry entry,
		T[] target,
		int srcCount
	)
		where T : unmanaged
	{
		var srcShape = source.Shape;
		var dstShape = entry.Shape;
		if (srcShape.Length != dstShape.Count)
		{
			// Rank mismatch — leave target at its manifest fill (NaN/zeros), as the Python code does.
			return;
		}

		// Compute per-dim overlap and the element-by-element range in the flat source buffer.
		// Simplest correct approach: iterate the Cartesian product of source dims and copy
		// the elements where every dim's source index is &lt; manifest dim. Voice caches are
		// small (≤126 entries per layer × 1024), so a flat scan over srcCount is fine.
		var srcStrides = ComputeStrides(srcShape);
		var dstStrides = ComputeStrides([.. dstShape]);
		var elemSize = entry.ElementSize;
		var srcBytes = source.Data;

		for (var flatSrc = 0; flatSrc < srcCount; ++flatSrc)
		{
			// Multi-index for this src element:
			var remaining = flatSrc;
			var flatDst = 0L;
			var allWithin = true;
			for (var d = 0; d < srcShape.Length; ++d)
			{
				var idx = remaining / srcStrides[d];
				remaining -= idx * srcStrides[d];
				if (idx >= dstShape[d])
				{
					allWithin = false;
					break;
				}
				flatDst += idx * dstStrides[d];
			}
			if (!allWithin)
				continue;

			// Copy one element.
			switch (entry.ElementType)
			{
				case TensorElementType.Float:
				{
					var f = BitConverter.ToSingle(srcBytes, flatSrc * elemSize);
					((float[])(object)target)[flatDst] = f;
					break;
				}
				case TensorElementType.Int64:
				{
					var v = BitConverter.ToInt64(srcBytes, flatSrc * elemSize);
					((long[])(object)target)[flatDst] = v;
					break;
				}
				case TensorElementType.Bool:
				{
					((bool[])(object)target)[flatDst] = srcBytes[flatSrc * elemSize] != 0;
					break;
				}
			}
		}
	}

	private static int[] ComputeStrides(int[] shape)
	{
		var strides = new int[shape.Length];
		var stride = 1;
		for (var d = shape.Length - 1; d >= 0; --d)
		{
			strides[d] = stride;
			stride *= shape[d];
		}
		return strides;
	}

	public void Reset()
	{
		_lastResults?.Dispose();
		_lastResults = null;
	}

	/// <summary>
	/// Best-effort lookup of a known (non-symbolic) dimension on one of the session's
	/// non-state inputs. Returns false when the input is absent or the requested dim is
	/// symbolic (-1). Used by <see cref="FlowLmRunner"/> to size empty-sequence/empty-text
	/// tensors without introspecting the ONNX metadata directly.
	/// </summary>
	public bool TryGetInputDim(string inputName, out int dim)
	{
		if (_session.InputMetadata.TryGetValue(inputName, out var meta))
		{
			var dims = meta.Dimensions;
			if (dims.Length > 0 && dims[^1] > 0)
			{
				dim = dims[^1];
				return true;
			}
		}
		dim = 0;
		return false;
	}

	public void Dispose()
	{
		if (_isDisposed)
			return;

		foreach (var buf in _stateBufferList)
			buf.Dispose();

		_stateBufferList.Clear();
		_stateBuffers.Clear();
		_runInputs.Clear();

		_lastResults?.Dispose();
		_lastResults = null;

		_runOptions.Dispose();
		_isDisposed = true;
	}
}
