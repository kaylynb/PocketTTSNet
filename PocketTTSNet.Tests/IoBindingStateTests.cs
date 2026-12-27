using System.Reflection;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace PocketTTSNet.Tests;

/// <summary>
/// Exercises the v2 IoBindingState clone-import / NaN-fill / 126→1000 capacity-expansion paths
/// against the live english_2026-04 ONNX bundle. Skips when the bundle isn't available.
/// </summary>
public class IoBindingStateTests
{
	private static string? GetBundleDir()
	{
		var candidate = "/var/home/kaylyn/nosnap/reference/hf/pocket-tts-onnx/onnx/english_2026-04";
		return Directory.Exists(candidate) ? candidate : null;
	}

	private static IoBindingState NewStateFromBundleManifest()
	{
		var dir = GetBundleDir();
		ArgumentNullException.ThrowIfNull(dir);
		var cfg = new PocketTtsConfig
		{
			BundleRoot = Directory.GetParent(dir)!.FullName,
			Language = "english",
			Precision = "int8",
		};
		cfg.Validate();
		using var session = new InferenceSession(cfg.FlowMainPath);
		return new IoBindingState(session, cfg.FlowLmStateManifest);
	}

	[Fact]
	public void ManifestInit_Fill_FollowsManifestExactly()
	{
		var state = NewStateFromBundleManifest();
		try
		{
			var buffers = GetStateBuffers(state);
			var cache = (OrtValueBuffer<float>)buffers["state_0"];
			Assert.True(((float[])cache.Buffer.AsSpan().ToArray()).All(float.IsNaN));

			var ce = (OrtValueBuffer<float>)buffers["state_1"];
			Assert.Empty(ce.Buffer);

			var step = (OrtValueBuffer<long>)buffers["state_2"];
			Assert.Equal([0L], step.Buffer);
		}
		finally
		{
			state.Dispose();
		}
	}

	[Fact]
	public void Clone_BeforeAnyRun_DeepCopiesBuffers()
	{
		var src = NewStateFromBundleManifest();
		try
		{
			using var clone = src.Clone();
			var srcBuffers = GetStateBuffers(src);
			var cloneBuffers = GetStateBuffers(clone);

			var srcCache = ((OrtValueBuffer<float>)srcBuffers["state_0"]).Buffer;
			var cloneCache = ((OrtValueBuffer<float>)cloneBuffers["state_0"]).Buffer;
			Assert.True(srcCache.SequenceEqual(cloneCache));
			cloneCache[0] = 1.23f;
			Assert.True(float.IsNaN(srcCache[0]), "Mutating clone must not affect source.");
		}
		finally
		{
			src.Dispose();
		}
	}

	/// <summary>
	/// Importing a 126-frame cache prefix (125 voice + 1 BOS = alba) into the manifest's
	/// [2,1,1000,16,64] cache preserves contiguous prefix layout per batch and the trailing
	/// (1000-126) frames as NaN. Mirrors the customer-facing 126→1000 expansion path.
	/// </summary>
	[Fact]
	public void ImportFromSafetensors_126FrameCache_CopiesContiguousPrefixPerBatch()
	{
		var state = NewStateFromBundleManifest();
		try
		{
			const int srcFrames = 126;
			var srcCache = new float[2 * 1 * srcFrames * 16 * 64];
			for (var i = 0; i < srcCache.Length; ++i)
				srcCache[i] = (i * 0.001f) % 1.0f;
			var srcBytes = new byte[srcCache.Length * 4];
			Buffer.BlockCopy(srcCache, 0, srcBytes, 0, srcBytes.Length);
			var stepBytes = BitConverter.GetBytes((long)srcFrames);

			var moduleState = new Dictionary<string, IReadOnlyDictionary<string, SafeTensorData>>
			{
				["transformer.layers.0.self_attn"] = new Dictionary<string, SafeTensorData>
				{
					["cache"] = new("F32", [2, 1, srcFrames, 16, 64], srcBytes),
					["step"] = new("I64", [1], stepBytes),
				},
			};
			state.ImportFromSafetensors(moduleState);

			var buffers = GetStateBuffers(state);
			var cache = ((OrtValueBuffer<float>)buffers["state_0"]).Buffer;
			var step = ((OrtValueBuffer<long>)buffers["state_2"]).Buffer;

			Assert.Equal(srcCache[0], cache[0]);
			Assert.Equal(srcCache[129023], cache[129023]);

			// Second batch (a=1): src flat 129024..258047 -> dst flat 1024000..1153023.
			Assert.Equal(srcCache[129024], cache[1024000]);
			Assert.Equal(srcCache[^1], cache[1024000 + srcFrames * 16 * 64 - 1]);

			// Gaps between batches remain NaN.
			Assert.True(float.IsNaN(cache[129024]), "Gap frame 126 of batch 0 must remain NaN.");
			Assert.True(
				float.IsNaN(cache[1024000 + srcFrames * 16 * 64]),
				"Tail of batch 1 must remain NaN."
			);
			Assert.True(float.IsNaN(cache[^1]), "Last cache element must remain NaN.");

			Assert.Equal(srcFrames, step[0]);
		}
		finally
		{
			state.Dispose();
		}
	}

	/// <summary>
	/// Importing only a single layer's tensors leaves the others at their manifest fill (NaN
	/// cache, 0 step, empty current_end). Mirrors the Python _state_from_model_state fallback
	/// path for missing modules.
	/// </summary>
	[Fact]
	public void ImportFromSafetensors_MissingModule_KeepsManifestFill()
	{
		var state = NewStateFromBundleManifest();
		try
		{
			state.ImportFromSafetensors(
				new Dictionary<string, IReadOnlyDictionary<string, SafeTensorData>>
				{
					["transformer.layers.0.self_attn"] = new Dictionary<string, SafeTensorData>
					{
						["cache"] = new(
							"F32",
							[2, 1, 100, 16, 64],
							new byte[2 * 1 * 100 * 16 * 64 * 4]
						),
					},
				}
			);
			var buffers = GetStateBuffers(state);
			var layer5Cache = ((OrtValueBuffer<float>)buffers["state_15"]).Buffer;
			Assert.True(float.IsNaN(layer5Cache[0]));
		}
		finally
		{
			state.Dispose();
		}
	}

	private static Dictionary<string, IOrtValueBuffer> GetStateBuffers(IoBindingState state) =>
		(Dictionary<string, IOrtValueBuffer>)
			typeof(IoBindingState)
				.GetField("_stateBuffers", BindingFlags.NonPublic | BindingFlags.Instance)!
				.GetValue(state)!;
}
