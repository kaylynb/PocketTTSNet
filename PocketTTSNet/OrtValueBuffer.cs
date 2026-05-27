using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;

namespace PocketTTSNet;

public interface IOrtValueBuffer : IDisposable
{
	OrtValue Value { get; }
}

public sealed class OrtValueBuffer<T> : IOrtValueBuffer
	where T : unmanaged
{
	private T[]? _buffer;
	private GCHandle _handle;
	private OrtValue? _value;

	public OrtValueBuffer() { }

	public OrtValueBuffer(long[] shape, bool exactSize = true)
	{
		UpdateShape(shape, exactSize);
	}

	public T[] Buffer => _buffer ?? throw new ObjectDisposedException(nameof(OrtValueBuffer<T>));
	public OrtValue Value => _value ?? throw new ObjectDisposedException(nameof(OrtValueBuffer<T>));

	public void UpdateShape(long[] shape, bool exactSize = true)
	{
		var requiredSize = shape.Aggregate(1, (current, dim) => current * (int)dim);

		if (
			_buffer == null
			|| _buffer.Length < requiredSize
			|| (exactSize && _buffer.Length != requiredSize)
		)
		{
			FreeInternal();

			var allocSize = exactSize ? requiredSize : requiredSize * 2;
			_buffer = new T[allocSize];
			_handle = GCHandle.Alloc(_buffer, GCHandleType.Pinned);
			_value = null;
		}

		if (_value == null || !ValueShapeMatches(shape))
		{
			_value?.Dispose();
			_value = OrtValue.CreateTensorValueFromMemory<T>(
				OrtMemoryInfo.DefaultInstance,
				_buffer!,
				shape
			);
		}
	}

	private bool ValueShapeMatches(long[] shape)
	{
		if (_value == null)
			return false;
		var currentShape = _value.GetTensorTypeAndShape().Shape;
		return currentShape.SequenceEqual(shape);
	}

	private void FreeInternal()
	{
		_value?.Dispose();
		_value = null;

		if (_handle.IsAllocated)
			_handle.Free();

		_buffer = null;
	}

	public void Dispose()
	{
		FreeInternal();
	}
}
