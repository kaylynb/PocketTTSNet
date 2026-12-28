using System.Buffers;

namespace PocketTTSNet.Modules;

/// <summary>
/// A row-major <c>[Rows, Cols]</c> float matrix on an array rented from the shared pool; dispose
/// it to return the array. Activations use it so that streaming decode does not allocate a
/// large-object-heap array per frame.
/// </summary>
internal sealed class Mat : IDisposable
{
	private float[]? _data;

	public int Rows { get; }
	public int Cols { get; }

	private Mat(float[] data, int rows, int cols)
	{
		_data = data;
		Rows = rows;
		Cols = cols;
	}

	public static Mat Rent(int rows, int cols, bool clear = false)
	{
		var data = ArrayPool<float>.Shared.Rent(Math.Max(1, rows * cols));
		var mat = new Mat(data, rows, cols);
		if (clear)
			mat.Span.Clear();
		return mat;
	}

	public static Mat From(ReadOnlySpan<float> values, int rows, int cols)
	{
		var mat = Rent(rows, cols);
		values[..(rows * cols)].CopyTo(mat.Span);
		return mat;
	}

	public float[] Array => _data ?? throw new ObjectDisposedException(nameof(Mat));
	public int Length => Rows * Cols;
	public Span<float> Span => Array.AsSpan(0, Length);

	public Span<float> Row(int r) => Array.AsSpan(r * Cols, Cols);

	public Mat Transposed()
	{
		var t = Rent(Cols, Rows);
		Numerics.Ops.Transpose(Span, t.Span, Rows, Cols);
		return t;
	}

	public float[] ToArray() => Span.ToArray();

	public void Dispose()
	{
		var data = Interlocked.Exchange(ref _data, null);
		if (data != null)
			ArrayPool<float>.Shared.Return(data);
	}
}
