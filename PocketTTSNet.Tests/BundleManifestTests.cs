using Microsoft.ML.OnnxRuntime.Tensors;

namespace PocketTTSNet.Tests;

public class BundleManifestTests
{
	[Fact]
	public void BundleManifest_Load_ParsesEnglish2026_04()
	{
		var dir = TestHelper.GetBundleDir();
		if (dir == null)
			return;

		var manifestPath = Path.Combine(dir, "bundle.json");
		var manifest = BundleManifest.Load(manifestPath);

		Assert.Equal(2, manifest.SchemaVersion);
		Assert.Equal("english_2026-04", manifest.BundleName);
		Assert.Equal("english_2026-04", manifest.Language);
		Assert.Equal(24000, manifest.SampleRate);
		Assert.Equal(12.5f, manifest.FrameRate);
		Assert.Equal(1920, manifest.SamplesPerFrame);
		Assert.Equal(32, manifest.LatentDim);
		Assert.Equal(1024, manifest.ConditioningDim);
		Assert.True(manifest.InsertBosBeforeVoice);
		Assert.False(manifest.RemoveSemicolons);
		Assert.False(manifest.PadWithSpacesForShortInputs);
		Assert.Null(manifest.ModelRecommendedFramesAfterEos);
		Assert.Equal(50, manifest.MaxTokenPerChunk);
		Assert.Equal("tokenizer.model", manifest.TokenizerFile);
		Assert.Equal("bos_before_voice.npy", manifest.BosBeforeVoiceFile);

		// The English 6-layer bundle ships 18 flow-LM state entries (6 layers × 3 entries:
		// cache / current_end / step) and 56 mimi decoder state entries.
		Assert.Equal(18, manifest.FlowLmStateManifest.Count);
		Assert.Equal(56, manifest.MimiStateManifest.Count);
		Assert.Equal(8, manifest.PredefinedVoices.Count);
		Assert.Contains("alba", manifest.PredefinedVoices);

		// Each layer's cache is NaN-filled with fixed STATIC_SEQ_LEN=1000 capacity; current_end
		// is empty [0]; step is zeros [1].
		foreach (var e in manifest.FlowLmStateManifest)
		{
			if (e.Key == "cache")
			{
				Assert.Equal("nan", e.Fill);
				Assert.Equal("float32", e.Dtype);
				Assert.Equal([2, 1, 1000, 16, 64], e.Shape);
			}
			else if (e.Key == "current_end")
			{
				Assert.Equal("empty", e.Fill);
				Assert.Equal([0], e.Shape);
			}
			else if (e.Key == "step")
			{
				Assert.Equal("zeros", e.Fill);
				Assert.Equal("int64", e.Dtype);
				Assert.Equal([1], e.Shape);
			}
		}
	}

	[Fact]
	public void StateEntry_ElementType_MapsDtypeStringCorrectly()
	{
		var dir = TestHelper.GetBundleDir();
		if (dir == null)
			return;

		var manifest = BundleManifest.Load(Path.Combine(dir, "bundle.json"));
		var cache = manifest.FlowLmStateManifest.First(e => e.Key == "cache");
		Assert.Equal(TensorElementType.Float, cache.ElementType);
		Assert.Equal(4, cache.ElementSize);
		Assert.Equal(2 * 1 * 1000 * 16 * 64, cache.ElementCount);

		var step = manifest.FlowLmStateManifest.First(e => e.Key == "step");
		Assert.Equal(TensorElementType.Int64, step.ElementType);
		Assert.Equal(8, step.ElementSize);
		Assert.Equal(1, step.ElementCount);
	}

	[Fact]
	public void PocketTtsConfig_BundleMode_ResolvesEnglishBundlePaths()
	{
		var dir = TestHelper.GetBundleDir();
		if (dir == null)
			return;

		var root = Directory.GetParent(dir)!.FullName;
		var cfg = new PocketTtsConfig
		{
			BundleRoot = root,
			VoiceRoot = root,
			Language = "english",
			Precision = "int8",
		};
		cfg.Validate();

		Assert.True(cfg.IsBundleMode);
		Assert.Equal(dir, cfg.BundlePath);
		Assert.EndsWith("flow_lm_main_int8.onnx", cfg.FlowMainPath);
		Assert.True(File.Exists(cfg.FlowMainPath));
		// mimi_encoder is always fp32 (no int8 split per the bundle).
		Assert.EndsWith("mimi_encoder.onnx", cfg.MimiEncoderPath);
		// bos_before_voice.npy holds the learned BOS latent — real values (NOT NaN, which is the
		// cache-state sentinel). We just verify it loaded 1024 finite floats.
		Assert.Equal(1024, cfg.BosBeforeVoiceData!.Length);
		Assert.True(float.IsFinite(cfg.BosBeforeVoiceData[0]));
		Assert.Equal(24000, cfg.SampleRate);
		Assert.Equal("english_2026-04", cfg.Manifest!.Language);
	}

	/// <summary>
	/// 24l bundles ship 72 flow-LM state entries (24 layers × 3) vs the 6l bundles' 18
	/// (6 × 3). Verifying the manifest-driven code loads both without code changes is the
	/// correctness gate for v2 multilingual support.
	/// </summary>
	[Fact]
	public void PocketTtsConfig_BundleMode_Loads24lBundleWithMoreStateEntries()
	{
		var candidate =
			"/var/home/kaylyn/nosnap/reference/hf/pocket-tts-onnx/onnx/french_24l";
		if (!Directory.Exists(candidate))
			return;

		var root = Directory.GetParent(candidate)!.FullName;
		var cfg = new PocketTtsConfig
		{
			BundleRoot = root,
			VoiceRoot = root,
			Language = "french_24l",
			Precision = "int8",
		};
		cfg.Validate();

		Assert.True(cfg.IsBundleMode);
		Assert.Equal(72, cfg.FlowLmStateManifest.Count);
		Assert.Equal(56, cfg.MimiStateManifest.Count);
		Assert.Equal("french_24l", cfg.Manifest!.Language);
		var last = cfg.FlowLmStateManifest[^1];
		Assert.Equal("transformer.layers.9.self_attn", last.Module);
		Assert.Equal("step", last.Key);
	}
}