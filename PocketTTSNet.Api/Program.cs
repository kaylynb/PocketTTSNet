using System.Collections.Concurrent;
using System.Text.Json.Serialization;
using PocketTTSNet;
using PocketTTSNet.Audio;

var builder = WebApplication.CreateBuilder(args);

// PocketTtsConfig: read TtsSettings section, then bundle-dir override either from the section
// or from POCKETTTS_BUNDLE_DIR so containerized deployments can set one env var.
var config = new PocketTtsConfig();
builder.Configuration.GetSection("TtsSettings").Bind(config);
var bundleDir = builder.Configuration["TtsSettings:BundleDir"]
	?? Environment.GetEnvironmentVariable("POCKETTTS_BUNDLE_DIR");
if (!string.IsNullOrEmpty(bundleDir))
{
	config.BundleRoot = Path.GetFullPath(bundleDir);
	config.VoiceRoot = config.BundleRoot;
}
config.Validate();
var maxFrames = builder.Configuration.GetValue("TtsSettings:MaxFrames", 0);

builder.Services.AddOpenApi();

builder.Services.AddSingleton(config);
builder.Services.AddSingleton<TtsEngine>(sp =>
{
	var cfg = sp.GetRequiredService<PocketTtsConfig>();
	var loggerFactory = sp.GetRequiredService<ILoggerFactory>();
	var engine = new TtsEngine(cfg, loggerFactory.CreateLogger<TtsEngine>());
	engine.SetAudioLoader(path => AudioIo.LoadAndResample(path));
	return engine;
});

// Add Concurrency Semaphore
var maxConcurrentGenerations = builder.Configuration.GetValue(
	"TtsSettings:MaxConcurrentGenerations",
	2
);
builder.Services.AddSingleton<SemaphoreSlim>(_ => new SemaphoreSlim(maxConcurrentGenerations));

// Per-(language, voiceSpec) voice-state cache, populated on startup from .safetensors files
// under the bundle Root's `languages/<language>/embeddings/` directory, plus on-demand for
// unspecified specs (cloned per request then generated).
var voiceCache = new ConcurrentDictionary<string, IoBindingState>(StringComparer.OrdinalIgnoreCase);
builder.Services.AddSingleton(voiceCache);

var app = builder.Build();

app.MapOpenApi();
app.UseSwaggerUI(options =>
{
	options.SwaggerEndpoint("/openapi/v1.json", "PocketTTSNet API");
});

// Preload predefined voices (alba, azelma, ...) when their .safetensors files are present
// under the bundle's `languages/<language>/embeddings/` subtree. Missing files produce a
// warning that the user needs to download them from HF kyutai/pocket-tts.
var engineForPriming = app.Services.GetRequiredService<TtsEngine>();
foreach (var voiceName in config.PredefinedVoices)
{
	try
	{
		var state = engineForPriming.VoiceLoader.Load(voiceName);
		if (voiceCache.TryAdd(voiceName, state))
			continue;
		state.Dispose();
	}
	catch (FileNotFoundException ex)
	{
		Console.WriteLine(
			$"[voice-cache] Could not preload '{voiceName}': {ex.Message.Split('\n')[0]}"
		);
	}
	catch (Exception ex)
	{
		Console.WriteLine($"[voice-cache] Failed to preload '{voiceName}': {ex.Message}");
	}
}

app.MapGet("/api/voices", (ConcurrentDictionary<string, IoBindingState> cache) =>
	Results.Ok(new { Voices = cache.Keys.ToList() })
);

async Task<IResult> HandleSpeechGeneration(
	SpeechRequest req,
	HttpContext context,
	CancellationToken ct
)
{
	if (string.IsNullOrWhiteSpace(req.Input) || string.IsNullOrWhiteSpace(req.Voice))
		return Results.BadRequest(new { Error = "Input and voice parameters are required." });

	if (!Enum.TryParse<AudioFormat>(req.ResponseFormat, ignoreCase: true, out var format))
	{
		return Results.BadRequest(
			new
			{
				Error = $"Unsupported response format '{req.ResponseFormat}'. Supported: wav, vorbis.",
			}
		);
	}

	if (req.Speed != 1.0f)
		return Results.BadRequest(new { Error = "Only a speed of 1.0 is supported." });

	var cache = context.RequestServices.GetRequiredService<
		ConcurrentDictionary<string, IoBindingState>
	>();
	var engine = context.RequestServices.GetRequiredService<TtsEngine>();
	var semaphore = context.RequestServices.GetRequiredService<SemaphoreSlim>();

	// Resolve cache entry, populating it on first request (lazy live-encode / safetensors load).
	IoBindingState baseState;
	if (!cache.TryGetValue(req.Voice, out baseState!))
	{
		try
		{
			baseState = engine.VoiceLoader.Load(req.Voice);
		}
		catch (Exception ex)
		{
			return Results.NotFound(new { Error = ex.Message });
		}

		// Race-to-add; dispose the loser (keeps the cache stable).
		if (cache.TryAdd(req.Voice, baseState))
		{
			// Owned by cache now.
		}
		else
		{
			baseState.Dispose();
			if (!cache.TryGetValue(req.Voice, out baseState!))
				return Results.NotFound(new { Error = $"Voice '{req.Voice}' failed to load." });
		}
	}

	var encoder = AudioIo.CreateEncoder(format);
	context.Response.Headers.Append("Content-Type", encoder.ContentType);

	await semaphore.WaitAsync(ct);
	try
	{
		// Clone per request so parallel generations don't share mutable KV cache state.
		using var chunkState = baseState.Clone();
		var chunks = engine.Generate(req.Input, chunkState, maxFrames, null, ct);

		try
		{
			await encoder.EncodeAsync(chunks, context.Response.Body, ct);
		}
		catch (OperationCanceledException) { }
	}
	finally
	{
		semaphore.Release();
	}

	return Results.Empty;
}

app.MapPost("/v1/audio/speech", HandleSpeechGeneration);
app.MapPost("/api/generate", HandleSpeechGeneration);

app.Run();

public sealed record SpeechRequest
{
	[JsonPropertyName("model")]
	public string Model { get; init; } = "tts-1";

	[JsonPropertyName("input")]
	public required string Input { get; init; }

	[JsonPropertyName("voice")]
	public required string Voice { get; init; }

	[JsonPropertyName("response_format")]
	public string ResponseFormat { get; init; } = "wav";

	[JsonPropertyName("speed")]
	public float Speed { get; init; } = 1.0f;
}
