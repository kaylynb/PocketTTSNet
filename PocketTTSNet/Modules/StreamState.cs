namespace PocketTTSNet.Modules;

/// <summary>A piece of streaming state that can be deep-copied.</summary>
internal interface IStreamingState
{
	IStreamingState Clone();
}

/// <summary>
/// Collects the streaming states of a model's modules at construction time: each stateful module
/// registers a factory and keeps the returned index into the state array created per stream.
/// </summary>
internal sealed class StateLayout
{
	private readonly List<Func<IStreamingState>> _factories = [];

	public int Count => _factories.Count;

	public int Add(Func<IStreamingState> factory)
	{
		_factories.Add(factory);
		return _factories.Count - 1;
	}

	public StreamState Create() => new([.. _factories.Select(f => f())]);
}

/// <summary>The streaming state of one model for one stream.</summary>
internal sealed class StreamState(IStreamingState[] states)
{
	public IStreamingState[] States { get; } = states;

	public T Get<T>(int index)
		where T : IStreamingState => (T)States[index];

	public StreamState Clone() => new([.. States.Select(s => s.Clone())]);
}
