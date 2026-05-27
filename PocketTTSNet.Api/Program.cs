using System.Collections.Concurrent;
using System.Text.Json.Serialization;
using PocketTTSNet;
using PocketTTSNet.Audio;
using PocketTTSNet.Util;

var builder = WebApplication.CreateBuilder(args);

// Configure PocketTTSNet Config
var config = new PocketTtsConfig();
builder.Configuration.GetSection("TtsSettings").Bind(config);
var maxFrames = builder.Configuration.GetValue("TtsSettings:MaxFrames", 500);

// Retrieve voices directory
var voicesDir = builder.Configuration.GetValue<string>("VoicesDirectory") ?? "voices";
if (!Directory.Exists(voicesDir))
{
	Directory.CreateDirectory(voicesDir);
}

builder.Services.AddOpenApi();

// Add TtsEngine as a Singleton
builder.Services.AddSingleton(config);
builder.Services.AddSingleton<TtsEngine>(sp =>
{
	var cfg = sp.GetRequiredService<PocketTtsConfig>();
	var loggerFactory = sp.GetRequiredService<ILoggerFactory>();
	return new TtsEngine(cfg, loggerFactory.CreateLogger<TtsEngine>());
});

// Add Concurrency Semaphore
var maxConcurrentGenerations = builder.Configuration.GetValue(
	"TtsSettings:MaxConcurrentGenerations",
	2
);
builder.Services.AddSingleton<SemaphoreSlim>(_ => new SemaphoreSlim(maxConcurrentGenerations));

// Load voices into memory cache on startup
var voiceCache = new ConcurrentDictionary<string, float[]>(StringComparer.OrdinalIgnoreCase);
foreach (var voiceFile in Directory.GetFiles(voicesDir, "*.voice"))
{
	var voiceName = Path.GetFileNameWithoutExtension(voiceFile);
	try
	{
		var voiceState = VoiceState.Load(voiceFile);
		voiceCache[voiceName] = voiceState.Embeddings;
	}
	catch (Exception ex)
	{
		Console.WriteLine($"Failed to load voice file {voiceFile}: {ex.Message}");
	}
}

// Register the voice cache as a singleton
builder.Services.AddSingleton(voiceCache);

var app = builder.Build();

app.MapOpenApi();
app.UseSwaggerUI(options =>
{
	options.SwaggerEndpoint("/openapi/v1.json", "PocketTTSNet API");
});

// Warm up engine on startup
var _ = app.Services.GetRequiredService<TtsEngine>();

app.MapGet("/api/health", () => Results.Ok(new { Status = "Healthy" }));

app.MapGet(
	"/api/voices",
	(ConcurrentDictionary<string, float[]> cache) =>
		Results.Ok(new { Voices = cache.Keys.ToList() })
);

async Task<IResult> HandleSpeechGeneration(
	SpeechRequest req,
	HttpContext context,
	CancellationToken ct
)
{
	if (string.IsNullOrWhiteSpace(req.Input) || string.IsNullOrWhiteSpace(req.Voice))
	{
		return Results.BadRequest(new { Error = "Input and voice parameters are required." });
	}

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
	{
		return Results.BadRequest(new { Error = "Only a speed of 1.0 is supported." });
	}

	var cache = context.RequestServices.GetRequiredService<ConcurrentDictionary<string, float[]>>();

	if (!cache.TryGetValue(req.Voice, out float[]? embeddings))
	{
		return Results.NotFound(new { Error = $"Voice '{req.Voice}' not found." });
	}

	var engine = context.RequestServices.GetRequiredService<TtsEngine>();
	var semaphore = context.RequestServices.GetRequiredService<SemaphoreSlim>();

	var encoder = AudioIo.CreateEncoder(format);
	context.Response.Headers.Append("Content-Type", encoder.ContentType);

	await semaphore.WaitAsync(ct);
	try
	{
		var chunks = engine.Generate(req.Input, embeddings, maxFrames, null, ct);

		try
		{
			await encoder.EncodeAsync(chunks, context.Response.Body, ct);
		}
		catch (OperationCanceledException)
		{
			// Client disconnected
		}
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
