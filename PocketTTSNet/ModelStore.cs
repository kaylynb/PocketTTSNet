using System.Net;
using System.Net.Http.Headers;

namespace PocketTTSNet;

/// <summary>
/// Resolves model sources to local files: plain paths, <c>http(s)://</c> URLs and
/// <c>hf://org/repo/path[@revision]</c>. Hugging Face files go to the Hugging Face hub cache
/// layout (<c>models--org--repo/snapshots/revision/path</c>, honoring <c>HF_HUB_CACHE</c> and
/// <c>HF_HOME</c>), so files the Python package already downloaded are reused. A token from
/// <c>HF_TOKEN</c> or the <c>hf auth login</c> token file is sent when present.
/// </summary>
public sealed class ModelStore
{
	private static readonly HttpClient SharedClient = new() { Timeout = TimeSpan.FromMinutes(30) };

	private readonly HttpClient _client;

	public string HubCache { get; }
	public string UrlCache { get; }
	public string? Token { get; }

	public ModelStore(string? hubCache = null, string? token = null, HttpClient? client = null)
	{
		_client = client ?? SharedClient;
		var home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
		var hfHome = Environment.GetEnvironmentVariable("HF_HOME") is { Length: > 0 } h
			? h
			: Path.Combine(home, ".cache", "huggingface");
		HubCache = hubCache
			?? (
				Environment.GetEnvironmentVariable("HF_HUB_CACHE") is { Length: > 0 } c
					? c
					: Path.Combine(hfHome, "hub")
			);
		UrlCache = Path.Combine(home, ".cache", "pocket_tts_net");
		Token = token ?? Environment.GetEnvironmentVariable("HF_TOKEN") ?? ReadTokenFile(hfHome);
	}

	private static string? ReadTokenFile(string hfHome)
	{
		var path = Path.Combine(hfHome, "token");
		return File.Exists(path)
			? File.ReadAllText(path).Trim() is { Length: > 0 } t
				? t
				: null
			: null;
	}

	public static bool IsRemote(string source) =>
		source.StartsWith("hf://", StringComparison.Ordinal)
		|| source.StartsWith("http://", StringComparison.OrdinalIgnoreCase)
		|| source.StartsWith("https://", StringComparison.OrdinalIgnoreCase);

	/// <summary>The path part of a source, without any <c>@revision</c> or query.</summary>
	public static string PathOf(string source)
	{
		if (source.StartsWith("hf://", StringComparison.Ordinal))
		{
			var at = source.LastIndexOf('@');
			return at > 0 ? source[..at] : source;
		}
		if (Uri.TryCreate(source, UriKind.Absolute, out var uri) && uri.Scheme.StartsWith("http"))
			return uri.AbsolutePath;
		return source;
	}

	public async Task<string> ResolveAsync(string source, CancellationToken ct = default)
	{
		if (source.StartsWith("hf://", StringComparison.Ordinal))
		{
			var (repo, file, revision) = ParseHf(source);
			var local = Path.Combine(
				HubCache,
				"models--" + repo.Replace("/", "--"),
				"snapshots",
				revision,
				file.Replace('/', Path.DirectorySeparatorChar)
			);
			if (File.Exists(local))
				return local;
			var url = $"https://huggingface.co/{repo}/resolve/{revision}/{file}";
			await DownloadAsync(url, local, sendToken: true, ct).ConfigureAwait(false);
			return local;
		}
		if (
			source.StartsWith("http://", StringComparison.OrdinalIgnoreCase)
			|| source.StartsWith("https://", StringComparison.OrdinalIgnoreCase)
		)
		{
			var uri = new Uri(source);
			var hash = Convert.ToHexStringLower(
				System.Security.Cryptography.SHA256.HashData(
					System.Text.Encoding.UTF8.GetBytes(source)
				)
			);
			var local = Path.Combine(UrlCache, hash[..16] + Path.GetExtension(uri.AbsolutePath));
			if (!File.Exists(local))
				await DownloadAsync(
						source,
						local,
						sendToken: uri.Host.EndsWith("huggingface.co"),
						ct
					)
					.ConfigureAwait(false);
			return local;
		}
		if (!File.Exists(source))
			throw new FileNotFoundException($"File not found: {source}", source);
		return source;
	}

	internal static (string Repo, string File, string Revision) ParseHf(string source)
	{
		var rest = source["hf://".Length..];
		var revision = "main";
		var at = rest.LastIndexOf('@');
		if (at > 0)
		{
			revision = rest[(at + 1)..];
			rest = rest[..at];
		}
		var parts = rest.Split('/', 3);
		if (parts.Length < 3)
			throw new ArgumentException(
				$"Invalid hf:// path '{source}', expected hf://org/repo/file."
			);
		return ($"{parts[0]}/{parts[1]}", parts[2], revision);
	}

	private async Task DownloadAsync(
		string url,
		string destination,
		bool sendToken,
		CancellationToken ct
	)
	{
		using var request = new HttpRequestMessage(HttpMethod.Get, url);
		if (sendToken && Token != null)
			request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", Token);
		using var response = await _client
			.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, ct)
			.ConfigureAwait(false);
		if (response.StatusCode is HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden)
			throw new ModelAccessException(url, response.StatusCode);
		response.EnsureSuccessStatusCode();
		Directory.CreateDirectory(Path.GetDirectoryName(destination)!);
		var temp = destination + ".incomplete";
		await using (var file = File.Create(temp))
			await response.Content.CopyToAsync(file, ct).ConfigureAwait(false);
		File.Move(temp, destination, overwrite: true);
	}
}

/// <summary>A download was refused (gated repository without access, or a bad token).</summary>
public sealed class ModelAccessException(string url, HttpStatusCode status)
	: Exception($"Access to {url} was refused ({(int)status} {status}).")
{
	public string Url { get; } = url;
}
