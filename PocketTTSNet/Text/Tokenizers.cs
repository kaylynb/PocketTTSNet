using System.Text;
using System.Text.Json;
using Microsoft.ML.Tokenizers;

namespace PocketTTSNet.Text;

/// <summary>Text to token ids and back, as the model's lookup table expects them.</summary>
public interface ITextTokenizer
{
	int VocabSize { get; }
	IReadOnlyList<int> Encode(string text);
	string Decode(IReadOnlyList<int> ids);
}

public static class TextTokenizers
{
	/// <summary>
	/// Loads a tokenizer as upstream <c>build_tokenizer</c> does: a HuggingFace <c>tokenizer.json</c>
	/// when the config says <c>tokenizers</c>/<c>json</c> or the file ends in <c>.json</c>, otherwise
	/// a SentencePiece model.
	/// </summary>
	public static ITextTokenizer Load(string path, string kind = "sentencepiece")
	{
		if (
			kind is "tokenizers" or "json"
			|| path.EndsWith(".json", StringComparison.OrdinalIgnoreCase)
		)
			return UnigramTokenizer.FromJsonFile(path);
		// Unigram SentencePiece models without a normalization table load into the same Unigram
		// implementation; anything else goes through Microsoft.ML.Tokenizers.
		return (ITextTokenizer?)UnigramTokenizer.TryFromSentencePieceModel(File.ReadAllBytes(path))
			?? new SentencePieceModelTokenizer(path);
	}
}

/// <summary>SentencePiece <c>.model</c> files, through Microsoft.ML.Tokenizers.</summary>
public sealed class SentencePieceModelTokenizer : ITextTokenizer
{
	private readonly SentencePieceTokenizer _tokenizer;

	public SentencePieceModelTokenizer(string modelPath)
	{
		using var stream = File.OpenRead(modelPath);
		_tokenizer = SentencePieceTokenizer.Create(
			stream,
			addBeginningOfSentence: false,
			addEndOfSentence: false
		);
	}

	public int VocabSize => _tokenizer.Vocabulary.Count;

	public IReadOnlyList<int> Encode(string text) => _tokenizer.EncodeToIds(text);

	public string Decode(IReadOnlyList<int> ids) => _tokenizer.Decode(ids) ?? "";
}

/// <summary>
/// A HuggingFace <c>tokenizer.json</c> holding a Unigram model with the SentencePiece-style
/// pipeline pocket-tts uses: <c>Prepend("▁")</c> normalizer, <c>Metaspace</c> pre-tokenizer
/// (split on ▁), byte fallback, and the <c>Metaspace</c>/<c>ByteFallback</c>/<c>Fuse</c> decoder.
/// Encodes and decodes like the <c>tokenizers</c> library does.
/// </summary>
public sealed class UnigramTokenizer : ITextTokenizer
{
	private const char Space = '\u2581';
	private const double UnkPenalty = 10.0;

	private readonly string[] _pieces;
	private readonly Dictionary<string, (int Id, double Score)> _vocab;
	private readonly List<(string Content, int Id)> _addedTokens;
	private readonly int _maxPieceLength;
	private readonly int _unkId;
	private readonly double _unkScore;
	private readonly bool _byteFallback;
	private readonly int[] _byteIds = new int[256];
	private readonly bool _sentencePiece;

	public int VocabSize => _pieces.Length;

	/// <param name="matchable">Pieces the text may be segmented into (all when null).</param>
	private UnigramTokenizer(
		List<(string Piece, double Score)> vocab,
		int unkId,
		bool byteFallback,
		List<(string Content, int Id)> added,
		Func<int, bool>? matchable = null,
		bool sentencePiece = false
	)
	{
		_sentencePiece = sentencePiece;
		_pieces = [.. vocab.Select(v => v.Piece)];
		_vocab = new Dictionary<string, (int, double)>(vocab.Count, StringComparer.Ordinal);
		for (var i = 0; i < vocab.Count; i++)
			if (matchable?.Invoke(i) ?? true)
				_vocab.TryAdd(vocab[i].Piece, (i, vocab[i].Score));
		_maxPieceLength = Math.Max(1, _vocab.Keys.Max(p => p.Length));
		_unkId = unkId;
		_unkScore = _vocab.Values.Min(v => v.Score) - UnkPenalty;
		_byteFallback = byteFallback;
		Array.Fill(_byteIds, -1);
		for (var i = 0; i < _pieces.Length; i++)
			if (IsByteToken(_pieces[i], out var b) && _byteIds[b] < 0)
				_byteIds[b] = i;
		_addedTokens = [.. added.OrderByDescending(a => a.Content.Length)];
	}

	public static UnigramTokenizer FromJsonFile(string path) => FromJson(File.ReadAllText(path));

	/// <summary>
	/// Reads a SentencePiece <c>.model</c> (protobuf <c>ModelProto</c>) holding a Unigram model with
	/// identity normalization; null for other models (BPE, or a normalization table).
	/// </summary>
	public static UnigramTokenizer? TryFromSentencePieceModel(byte[] model)
	{
		var vocab = new List<(string, double)>();
		var types = new List<int>();
		var modelType = 1;
		var byteFallback = false;
		var unkId = 0;
		var hasCharsmap = false;
		var addDummyPrefix = true;
		var removeExtraWhitespaces = true;
		var escapeWhitespaces = true;
		var top = new ProtoReader(model);
		while (top.Next(out var field, out var wire))
		{
			if (field == 1 && wire == 2)
			{
				var piece = new ProtoReader(top.Bytes());
				string text = "";
				float score = 0;
				var type = 1;
				while (piece.Next(out var f, out var w))
				{
					if (f == 1 && w == 2)
						text = Encoding.UTF8.GetString(piece.Bytes());
					else if (f == 2 && w == 5)
						score = piece.Fixed32();
					else if (f == 3 && w == 0)
						type = (int)piece.Varint();
					else
						piece.Skip(w);
				}
				vocab.Add((text, score));
				types.Add(type);
			}
			else if (field == 2 && wire == 2)
			{
				var spec = new ProtoReader(top.Bytes());
				while (spec.Next(out var f, out var w))
				{
					if (f == 3 && w == 0)
						modelType = (int)spec.Varint();
					else if (f == 35 && w == 0)
						byteFallback = spec.Varint() != 0;
					else if (f == 40 && w == 0)
						unkId = (int)spec.Varint();
					else
						spec.Skip(w);
				}
			}
			else if (field == 3 && wire == 2)
			{
				var spec = new ProtoReader(top.Bytes());
				while (spec.Next(out var f, out var w))
				{
					if (f == 2 && w == 2)
						hasCharsmap = spec.Bytes().Length > 0;
					else if (f == 3 && w == 0)
						addDummyPrefix = spec.Varint() != 0;
					else if (f == 4 && w == 0)
						removeExtraWhitespaces = spec.Varint() != 0;
					else if (f == 5 && w == 0)
						escapeWhitespaces = spec.Varint() != 0;
					else
						spec.Skip(w);
				}
			}
			else
			{
				top.Skip(wire);
			}
		}
		if (
			modelType != 1
			|| hasCharsmap
			|| !addDummyPrefix
			|| !escapeWhitespaces
			|| vocab.Count == 0
		)
			return null;
		// NORMAL (1) and USER_DEFINED (4) pieces are matched in the text; UNKNOWN, CONTROL, UNUSED and
		// BYTE pieces are not.
		return new UnigramTokenizer(
			vocab,
			unkId,
			byteFallback,
			[],
			i => types[i] is 1 or 4,
			sentencePiece: true
		)
		{
			_removeExtraWhitespaces = removeExtraWhitespaces,
		};
	}

	private bool _removeExtraWhitespaces;

	private ref struct ProtoReader(ReadOnlySpan<byte> data)
	{
		private readonly ReadOnlySpan<byte> _data = data;
		private int _pos;

		public bool Next(out int field, out int wire)
		{
			field = wire = 0;
			if (_pos >= _data.Length)
				return false;
			var key = Varint();
			field = (int)(key >> 3);
			wire = (int)(key & 7);
			return true;
		}

		public ulong Varint()
		{
			ulong result = 0;
			for (var shift = 0; shift < 64; shift += 7)
			{
				var b = _data[_pos++];
				result |= (ulong)(b & 0x7F) << shift;
				if ((b & 0x80) == 0)
					break;
			}
			return result;
		}

		public ReadOnlySpan<byte> Bytes()
		{
			var len = (int)Varint();
			var span = _data.Slice(_pos, len);
			_pos += len;
			return span;
		}

		public float Fixed32()
		{
			var v = System.Buffers.Binary.BinaryPrimitives.ReadSingleLittleEndian(_data[_pos..]);
			_pos += 4;
			return v;
		}

		public void Skip(int wire)
		{
			switch (wire)
			{
				case 0:
					Varint();
					break;
				case 1:
					_pos += 8;
					break;
				case 2:
					Bytes();
					break;
				case 5:
					_pos += 4;
					break;
				default:
					throw new InvalidDataException($"Unsupported protobuf wire type {wire}.");
			}
		}
	}

	public static UnigramTokenizer FromJson(string json)
	{
		using var doc = JsonDocument.Parse(json);
		var root = doc.RootElement;
		var model = root.GetProperty("model");
		if (model.GetProperty("type").GetString() != "Unigram")
			throw new NotSupportedException("Only Unigram tokenizer.json files are supported.");
		var vocab = new List<(string, double)>();
		foreach (var entry in model.GetProperty("vocab").EnumerateArray())
			vocab.Add((entry[0].GetString()!, entry[1].GetDouble()));
		var unkId =
			model.TryGetProperty("unk_id", out var u) && u.ValueKind == JsonValueKind.Number
				? u.GetInt32()
				: 0;
		var byteFallback =
			model.TryGetProperty("byte_fallback", out var bf) && bf.ValueKind == JsonValueKind.True;
		var added = new List<(string, int)>();
		if (root.TryGetProperty("added_tokens", out var at) && at.ValueKind == JsonValueKind.Array)
			foreach (var t in at.EnumerateArray())
				added.Add((t.GetProperty("content").GetString()!, t.GetProperty("id").GetInt32()));
		return new UnigramTokenizer(vocab, unkId, byteFallback, added);
	}

	public IReadOnlyList<int> Encode(string text)
	{
		var ids = new List<int>();
		// Added (special) tokens are matched on the raw text, before normalization.
		var start = 0;
		while (start < text.Length)
		{
			var (pos, token) = FindAddedToken(text, start);
			var end = pos < 0 ? text.Length : pos;
			if (end > start)
				EncodeSegment(text[start..end], ids);
			if (pos < 0)
				break;
			ids.Add(token.Id);
			start = pos + token.Content.Length;
		}
		return ids;
	}

	private (int Pos, (string Content, int Id) Token) FindAddedToken(string text, int start)
	{
		var best = -1;
		(string, int) bestToken = default;
		foreach (var token in _addedTokens)
		{
			var pos = text.IndexOf(token.Content, start, StringComparison.Ordinal);
			if (pos >= 0 && (best < 0 || pos < best))
			{
				best = pos;
				bestToken = token;
			}
		}
		return (best, bestToken);
	}

	private void EncodeSegment(string segment, List<int> ids)
	{
		if (_sentencePiece && _removeExtraWhitespaces)
		{
			// SentencePiece's normalizer trims and collapses runs of spaces.
			segment = string.Join(' ', segment.Split(' ', StringSplitOptions.RemoveEmptyEntries));
			if (segment.Length == 0)
				return;
		}
		// Normalizer Prepend("▁"), then Metaspace: spaces become ▁ and the text is split before
		// every ▁ (MergedWithNext).
		var normalized = (Space + segment).Replace(' ', Space);
		var pieceStart = 0;
		for (var i = 1; i <= normalized.Length; i++)
		{
			if (i == normalized.Length || normalized[i] == Space)
			{
				Viterbi(normalized.AsSpan(pieceStart, i - pieceStart), ids);
				pieceStart = i;
			}
		}
	}

	private void Viterbi(ReadOnlySpan<char> s, List<int> ids)
	{
		var n = s.Length;
		var bestScore = new double[n + 1];
		var bestStart = new int[n + 1];
		var bestId = new int[n + 1];
		Array.Fill(bestScore, double.NegativeInfinity);
		bestScore[0] = 0;
		var lookup = _vocab.GetAlternateLookup<ReadOnlySpan<char>>();
		for (var i = 0; i < n; i++)
		{
			if (double.IsNegativeInfinity(bestScore[i]))
				continue;
			var charLen =
				char.IsHighSurrogate(s[i]) && i + 1 < n && char.IsLowSurrogate(s[i + 1]) ? 2 : 1;
			var hasSingle = false;
			var maxLen = Math.Min(_maxPieceLength, n - i);
			for (var len = 1; len <= maxLen; len++)
			{
				if (!lookup.TryGetValue(s.Slice(i, len), out var entry))
					continue;
				if (len == charLen)
					hasSingle = true;
				var score = bestScore[i] + entry.Score;
				if (score > bestScore[i + len])
				{
					bestScore[i + len] = score;
					bestStart[i + len] = i;
					bestId[i + len] = entry.Id;
				}
			}
			if (!hasSingle)
			{
				var score = bestScore[i] + _unkScore;
				if (score > bestScore[i + charLen])
				{
					bestScore[i + charLen] = score;
					bestStart[i + charLen] = i;
					bestId[i + charLen] = -1;
				}
			}
		}

		var path = new List<(int Start, int End, int Id)>();
		for (var end = n; end > 0; )
		{
			var st = bestStart[end];
			path.Add((st, end, bestId[end]));
			end = st;
		}
		path.Reverse();

		// Consecutive unknown characters are fused, then byte fallback spells them as UTF-8 bytes.
		for (var p = 0; p < path.Count; p++)
		{
			if (path[p].Id >= 0)
			{
				ids.Add(path[p].Id);
				continue;
			}
			var runStart = path[p].Start;
			while (p + 1 < path.Count && path[p + 1].Id < 0)
				p++;
			var unknown = s[runStart..path[p].End].ToString();
			if (_byteFallback)
			{
				var bytes = Encoding.UTF8.GetBytes(unknown);
				if (bytes.All(b => _byteIds[b] >= 0))
				{
					foreach (var b in bytes)
						ids.Add(_byteIds[b]);
					continue;
				}
			}
			ids.Add(_unkId);
		}
	}

	public string Decode(IReadOnlyList<int> ids)
	{
		var sb = new StringBuilder();
		var pendingBytes = new List<byte>();
		for (var i = 0; i < ids.Count; i++)
		{
			var piece = (uint)ids[i] < (uint)_pieces.Length ? _pieces[ids[i]] : "";
			if (IsByteToken(piece, out var b))
			{
				pendingBytes.Add(b);
				continue;
			}
			FlushBytes(pendingBytes, sb);
			// Metaspace decoding: ▁ becomes a space, except in the first token where it is dropped
			// (SentencePiece only drops the dummy prefix, the first ▁ of the first piece).
			for (var ci = 0; ci < piece.Length; ci++)
			{
				var c = piece[ci];
				if (c == Space)
				{
					if (i != 0 || (_sentencePiece && ci > 0))
						sb.Append(' ');
				}
				else
				{
					sb.Append(c);
				}
			}
		}
		FlushBytes(pendingBytes, sb);
		return sb.ToString();
	}

	private static readonly UTF8Encoding StrictUtf8 = new(false, throwOnInvalidBytes: true);

	private static void FlushBytes(List<byte> bytes, StringBuilder sb)
	{
		if (bytes.Count == 0)
			return;
		try
		{
			sb.Append(StrictUtf8.GetString([.. bytes]));
		}
		catch (DecoderFallbackException)
		{
			sb.Append('\uFFFD', bytes.Count);
		}
		bytes.Clear();
	}

	private static bool IsByteToken(string piece, out byte value)
	{
		value = 0;
		return piece.Length == 6
			&& piece.StartsWith("<0x", StringComparison.Ordinal)
			&& piece[5] == '>'
			&& byte.TryParse(
				piece.AsSpan(3, 2),
				System.Globalization.NumberStyles.HexNumber,
				null,
				out value
			);
	}
}
