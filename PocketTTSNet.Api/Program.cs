using System.Collections.Concurrent;
using System.Text.Json.Serialization;
using PocketTTSNet;
using PocketTTSNet.Audio;

var builder = WebApplication.CreateBuilder(args);
var settings = builder.Configuration.GetSection("TtsSettings").Get<TtsSettings>()
	?? new TtsSettings();

builder.Services.AddOpenApi();
builder.Services.AddSingleton(settings);
builder.Services.AddSingleton(new SemaphoreSlim(Math.Max(1, settings.MaxConcurrentGenerations)));
builder.Services.AddSingleton(
	new ConcurrentDictionary<string, Lazy<Task<VoiceState>>>(StringComparer.OrdinalIgnoreCase)
);

var app = builder.Build();
var logger = app.Logger;

TtsModel.MaxThreads = settings.Threads;
var modelConfig = settings.Config is { Length: > 0 } configPath
	? ModelConfig.FromFile(configPath)
	: ModelConfig.FromLanguage(settings.Language);
var model = await TtsModel.LoadAsync(
	modelConfig,
	new LoadOptions { Quantize = settings.Quantize },
	logger: logger
);
var voicesDirectory = Path.GetFullPath(settings.VoicesDirectory);
var defaultVoice = settings.DefaultVoice ?? Voices.DefaultVoiceFor(modelConfig.Language);
var voiceCache = app.Services.GetRequiredService<
	ConcurrentDictionary<string, Lazy<Task<VoiceState>>>
>();

app.MapOpenApi();
app.UseSwaggerUI(options => options.SwaggerEndpoint("/openapi/v1.json", "PocketTTSNet API"));

// A request may only name a predefined voice or a file in the voices directory
// (<name>.safetensors, or an audio file to clone), never an arbitrary path or URL.
string? ResolveVoiceSource(string voice)
{
	if (Voices.IsPredefined(voice) && modelConfig.Language != null)
		return voice;
	if (voice.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0 || voice.Contains(".."))
		return null;
	if (!Directory.Exists(voicesDirectory))
		return null;
	return Directory
		.EnumerateFiles(voicesDirectory, voice + ".*")
		.OrderBy(p => p.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) ? 0 : 1)
		.FirstOrDefault();
}

Task<VoiceState> GetVoiceAsync(string voice, string source) =>
	voiceCache
		.GetOrAdd(voice, _ => new Lazy<Task<VoiceState>>(() =>
			model.LoadVoiceAsync(
				source,
				path => AudioIo.LoadAndResample(path, model.SampleRate),
				truncate: settings.TruncateVoicePrompt
			)
		))
		.Value;

// Warm the default voice so the first request does not pay for it.
if (ResolveVoiceSource(defaultVoice) is { } defaultSource)
	await GetVoiceAsync(defaultVoice, defaultSource);

app.MapGet("/health", () => Results.Ok(new { Status = "healthy" }));

app.MapGet("/api/voices", () =>
{
	var local = Directory.Exists(voicesDirectory)
		? Directory
			.EnumerateFiles(voicesDirectory)
			.Select(Path.GetFileNameWithoutExtension)
			.OfType<string>()
		: [];
	var predefined = modelConfig.Language != null ? Voices.PredefinedOrigins.Keys : [];
	return Results.Ok(
		new
		{
			Default = defaultVoice,
			Voices = predefined
				.Concat(local)
				.Distinct(StringComparer.OrdinalIgnoreCase)
				.Order()
				.ToList(),
		}
	);
});

async Task<IResult> HandleSpeechGeneration(
	SpeechRequest req,
	HttpContext context,
	CancellationToken ct
)
{
	if (string.IsNullOrWhiteSpace(req.Input))
		return Results.BadRequest(new { Error = "Input is required." });
	if (!Enum.TryParse<AudioFormat>(req.ResponseFormat, ignoreCase: true, out var format))
		return Results.BadRequest(
			new
			{
				Error = $"Unsupported response format '{req.ResponseFormat}'. Supported: wav, vorbis.",
			}
		);
	if (req.Speed != 1.0f)
		return Results.BadRequest(new { Error = "Only a speed of 1.0 is supported." });

	var voiceName = string.IsNullOrWhiteSpace(req.Voice) ? defaultVoice : req.Voice;
	if (ResolveVoiceSource(voiceName) is not { } source)
		return Results.NotFound(new { Error = $"Unknown voice '{voiceName}'." });
	VoiceState voice;
	try
	{
		voice = await GetVoiceAsync(voiceName, source);
	}
	catch (Exception ex)
	{
		voiceCache.TryRemove(voiceName, out _);
		logger.LogWarning(ex, "Could not load voice {Voice}", voiceName);
		return Results.UnprocessableEntity(new { Error = ex.Message });
	}

	var semaphore = context.RequestServices.GetRequiredService<SemaphoreSlim>();
	var encoder = AudioIo.CreateEncoder(format);
	context.Response.Headers.Append("Content-Type", encoder.ContentType);
	await semaphore.WaitAsync(ct);
	try
	{
		var options = new GenerationOptions
		{
			Temperature = settings.Temperature,
			EosThreshold = settings.EosThreshold,
			TeacherForcePreviousChunk = req.TeacherForcePreviousChunk
				?? settings.TeacherForcePreviousChunk,
		};
		await encoder.EncodeAsync(
			model.GenerateAsync(req.Input, voice, options, ct),
			context.Response.Body,
			ct
		);
	}
	catch (OperationCanceledException) { }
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
	public string? Voice { get; init; }

	[JsonPropertyName("response_format")]
	public string ResponseFormat { get; init; } = "wav";

	[JsonPropertyName("speed")]
	public float Speed { get; init; } = 1.0f;

	[JsonPropertyName("teacher_force_previous_chunk")]
	public bool? TeacherForcePreviousChunk { get; init; }
}

public sealed class TtsSettings
{
	/// <summary>Released model to load (see <c>pocket-tts list-voices</c>).</summary>
	public string Language { get; set; } = "english";

	/// <summary>Custom YAML model config, instead of <see cref="Language"/>.</summary>
	public string? Config { get; set; }

	/// <summary>Voice used when a request names none. Defaults to the language's voice.</summary>
	public string? DefaultVoice { get; set; }

	/// <summary>Directory of extra voices: voice-state .safetensors or audio files to clone.</summary>
	public string VoicesDirectory { get; set; } = "voices";

	public int MaxConcurrentGenerations { get; set; } = 2;

	/// <summary>Threads for the tensor kernels; 0 = all cores.</summary>
	public int Threads { get; set; }

	/// <summary>int8 quantization of the flow LM (upstream's --quantize).</summary>
	public bool Quantize { get; set; }

	/// <summary>
	/// Generate each chunk of long text as the continuation of the previous chunk
	/// (upstream's --teacher-force-previous-chunk). Requests may override this.
	/// </summary>
	public bool TeacherForcePreviousChunk { get; set; }

	/// <summary>Cut audio-file voice prompts to their first 30 seconds.</summary>
	public bool TruncateVoicePrompt { get; set; }

	public float? Temperature { get; set; }
	public float? EosThreshold { get; set; }
}
