# Plan: Update PocketTTSNet to PocketTTS v2

## Context & Approach

Update the .NET + ONNX port to the new PocketTTS v2 model architecture. The v2 ONNX bundles are already published at `KevinAHM/pocket-tts-onnx` (3 months ago); the reference Python ONNX runtime (`pocket_tts_onnx.py`) defines the contract to mirror.

**Key realization**: Most v2 architectural changes are baked into the ONNX graphs by the exporter — `bos_emb` NaN-replacement, `speaker_proj_weight` (1024×32), `emb_std/emb_mean` denormalization, mimi `inner_dim/outer_dim` resample, and the `DummyQuantizer` 1×1 conv all live inside the ONNX. The .NET runtime only needs to: (1) adopt the bundle layout, (2) prepend BOS-before-voice, (3) NaN-fill state per the manifest, (4) apply config-driven text/EOS flags.

## Decisions
- **Languages**: build bundle system generically; validate `english_2026-04` first. 24l models work without code changes (manifest-driven state).
- **Voice cloning**: two paths only — pre-baked KV-cache state (`.safetensors`) and live-encode. Drop raw-embeddings/v1 paths.
- **No caching in core**: `VoiceLoader.Load` is pure; the API server owns the cache.
- **Drop v1**: uniform bundle-driven design; no `b6369a24` legacy paths.
- **Drop custom `.voice` format**: use `.safetensors` everywhere (one format, one code path).
- **Bundle source**: load from a configurable path (default `/var/home/kaylyn/nosnap/reference/hf/pocket-tts-onnx/onnx/<language>/`).

## Architectural Reality (what does NOT need porting)
These are inside the ONNX graphs — no .NET changes:
- `bos_emb` learned latent (NaN-sentinel replacement inside `flow_lm_main.onnx`)
- `speaker_proj_weight` `[1024, 32]` (inside `mimi_encoder.onnx`)
- mimi `inner_dim=32` / `outer_dim=512` resample convs
- `emb_std/emb_mean` latent denorm + `DummyQuantizer` 1×1 conv (inside `mimi_decoder.onnx`)
- Full SEANet encoder/decoder, transformer backbone, flow net

## Steps

### Step 1 — Bundle manifest & config (`PocketTtsConfig.cs`, new `BundleManifest.cs`)
- New `BundleManifest` record mirroring `onnx_export/bundle_metadata.py`: top-level fields (`sample_rate`, `frame_rate`, `samples_per_frame`, `latent_dim`, `conditioning_dim`, `pad_with_spaces_for_short_inputs`, `remove_semicolons`, `model_recommended_frames_after_eos`, `max_token_per_chunk`, `insert_bos_before_voice`, `tokenizer_file`, `bos_before_voice_file`, `predefined_voices`) + `flow_lm_state_manifest` / `mimi_state_manifest` (lists of `{index, input_name, output_name, module, key, path, dtype, shape, fill}`).
- `PocketTtsConfig` constructed from `BundleManifest` + bundle dir + precision (`int8`/`fp32`). Resolves ONNX paths as `{bundleDir}/{stem}[_int8].onnx` (int8 preferred when present). Loads `tokenizer.model` and `bos_before_voice.npy`.
- Configurable bundle root via CLI `--bundle-dir` / API `BundleDir` setting. Language selection `--language` (default `english`→`english_2026-04`).
- `ModelConstants` constants become manifest-driven (`conditioning_dim`, `latent_dim`, `sample_rate`, `samples_per_frame`); constants kept as fallbacks only.
- Delete v1 hardcoded filenames and flat-layout `Validate()`.

### Step 2 — State management (`IoBindingState.cs`)
The critical correctness change. Current code zero-fills and auto-discovers from ONNX metadata; v2 needs manifest-driven NaN-fill.

- Rework `IoBindingState` to take a state manifest (list of entries) instead of scanning `InputMetadata`.
  - Init each `state_{i}` per manifest: allocate `shape` with the right dtype and `fill` (`"nan"`→`float.NaN`, `"zeros"`→0, `"ones"`→1, `"empty"`→length-0 array). Required for the NaN-filled `[2,1,1000,16,64]` attention caches and empty `[0]`-shape `current_end`.
  - Keep the `state_*`/`out_state_*` naming convention (preserved by the exporter) and the "feed outputs back as next inputs" loop. Keep dispose-after-new-run ordering.
- **`Clone()`**: deep-copy all state buffers → new `IoBindingState` for safe per-request use from a cached voice state.
- **`ImportFromSafetensors(dict<module, dict<key, tensor>>, manifest)`**: maps `{module}/{key}` flat keys to `state_{i}` via the manifest, with shape adaptation (allocate manifest-shape with manifest-fill, copy source into the overlapping prefix; handle `offset` vs `current_end` vs `step` key variants). This handles the 126→1000 capacity expansion that's by-design (ONNX graphs fix capacity at `STATIC_SEQ_LEN=1000` per `export_flow_lm.py:268`; pre-baked voice files contain only the valid prefix, 125 voice + 1 BOS = 126 for english alba).
- `Reset()` stays; used between chunks.

### Step 3 — Flow LM runner (`FlowLmRunner.cs`)
- **BOS-before-voice prepend**: when `insert_bos_before_voice`, prepend the `bos_before_voice` tensor `[1,1,1024]` to voice embeddings before `FeedConditioning` (mirrors `pocket_tts_onnx.py:269-270`). BOS data from the `.npy` loaded in Step 1.
- Keep the NaN-first-latent AR loop — the NaN→`bos_emb` replacement is inside the ONNX, so the existing NaN-fill of `currLatent` is already correct.
- **Positional output reads**: `result[0]` = conditioning, `result[1]` = eos_logit, state from index 2. Switch from name-matching (`conditioning`/`eos_logit`) to positional — more robust. Same for mimi (`result[0]` = audio, state from index 1).
- **`frames_after_eos`**: replace fixed `PostEosFrames=6` with `model_recommended_frames_after_eos ?? (guess + 2)`, `guess = words≤4 ? 3 : 1`.
- **`MaxFrames`**: estimate `ceil((tokens/3.0 + 2.0) * frame_rate)` when unspecified.
- Flow-step I/O (`c,s,t,x`) is confirmed unchanged — keep as-is.

### Step 4 — Voice loading: two paths, no caching in core (`VoiceLoader.cs`, `TtsEngine.cs`)
- New `VoiceLoader` in core (pure function, no cache):
  - **Pre-baked KV-cache state** (priority 1): if `voice` is a name in `predefined_voices` → resolve to `languages/{language}/embeddings/{name}.safetensors` under the bundle root; if a local `.safetensors` path → load directly. Parse `{module}/{key}` flat keys → `IoBindingState.ImportFromSafetensors` with the flow state manifest. Returns a ready state (no encode, no conditioning pass).
  - **Live-encode** (priority 2): WAV/audio path → `mimi_encoder.onnx` (`input "audio"` → `[1,T,1024]` conditioning, speaker-proj baked in) → BOS-prepend if configured → `FeedConditioning` (empty seq + voice embeddings) → returns the resulting state (with caches populated by the flow-LM pass).
- `TtsEngine.Generate` takes `IoBindingState voiceState` as a parameter (no voice loading inside). Per chunk: `voiceState.Clone()` → fresh `FlowLmRunner` with cloned state.
- **API server** (`PocketTTSNet.Api`) owns the `ConcurrentDictionary<(language, voiceSpec), IoBindingState>` cache, preloaded at startup from `.safetensors` files. Per request: clone → generate.
- **CLI** (`PocketTTSNet.Cli`) calls `VoiceLoader.Load` fresh each invocation.
- Delete `PocketTTSNet.Util/VoiceState.cs` (`.voice` format) — replaced by `.safetensors` everywhere.

### Step 5 — Text preprocessing & chunking (`TextPreprocessor.cs`, `TextChunker.cs`)
- `TextPreprocessor.Normalize`: add `remove_semicolons` (`;`→`,`), `pad_with_spaces_for_short_inputs` (8-space prefix if <5 words). Mirror `_prepare_text_prompt` exactly (strip, collapse `\n`/`\r`/double-space, capitalize first, ensure trailing `.`/`!`/`?`).
- `TextChunker`: replace regex sentence-splitter with the **token-boundary chunker** (split on `.!?` token IDs, sub-split on `,;:` when a segment exceeds `max_token_per_chunk`). Uses `PocketTokenizer` to encode then find boundary token IDs. Needed for v2 multilingual correctness (esp. with `remove_semicolons`). `max_token_per_chunk` from manifest (default 50).

### Step 6 — Mimi runner (`MimiRunner.cs`)
- No architectural changes (denorm/quantizer/upsample baked in).
- State init via manifest (Step 2). Positional output reads (`result[0]` = audio, state from index 1).
- `DecodeChunk` already supports variable chunk sizes via `OrtValueBuffer.UpdateShape(exactSize:false)` — keep.

### Step 7 — CLI / API wiring (`PocketTTSNet.Cli`, `PocketTTSNet.Api`)
- **CLI**: `--bundle-dir` (default `/var/home/kaylyn/nosnap/reference/hf/pocket-tts-onnx/onnx`), `--language` (default `english`), `--precision` (`int8`/`fp32`, default `int8`), `--voice` (predefined name / `.safetensors` / WAV path). `generate` + `export-voice` (export-voice writes `.safetensors` via a small safetensors writer).
- **API**: `TtsSettings` gains `BundleDir`, `Language`, `Precision`. `GET /api/voices` returns `predefined_voices` from manifest + loaded `.safetensors` files. Voice cache preloaded at startup, cloned per request.
- **`TtsEngine`**: `FrameSize` → `manifest.samples_per_frame`; loads 5 sessions per bundle.

### Step 8 — Infra additions
- **NumPy `.npy` reader** (~30 lines): header parse + little-endian f32 data for `bos_before_voice.npy`. No dependency.
- **Safetensors reader** (~80 lines): 8-byte length-prefixed JSON header + tensor data, flat `{module}/{key}` keys. For v3 voice state files. No dependency.
- **Safetensors writer** (~40 lines): for `export-voice`. No dependency.
- **JSON `bundle.json`** via `System.Text.Json` (already available on net10.0).

### Step 9 — Testing & verification
- Unit tests: `BundleManifest` parsing (real `english_2026-04/bundle.json`), `IoBindingState` NaN-fill + `Clone()` + `ImportFromSafetensors` (126→1000 expansion), token-boundary chunker, text-preprocessor flags.
- **End-to-end smoke**: generate with `english_2026-04` + `alba` (pre-baked state) → compare against Python `pocket_tts_onnx.py` reference output (run both, assert numerical closeness). The correctness gate for NaN-fill + BOS-prepend.
- Verify 24l loads (24×3 state entries vs 6×3) without code changes — manifest-driven.

## Risk / verification items (during implementation)
1. **Exact ONNX output names** for `flow_lm_main` / `mimi_decoder` — will inspect via `onnxruntime` metadata; fall back to positional reads if names differ from current `conditioning`/`eos_logit`/`audio_frame`.
2. **NaN-fill necessity**: confirm zero-filled caches actually break v2 (the transformer masks by `offset`/`step`, so zeros *might* be tolerated). Will A/B against the reference. Either way, manifest-driven init is the correct design.
3. **`.safetensors` writer for export-voice**: straightforward but needs to round-trip the `IoBindingState` via the manifest (inverse of `ImportFromSafetensors`).

## Commit sequence
1. Bundle manifest + config + `.npy`/safetensors readers (no runtime change).
2. `IoBindingState` manifest-driven init + `Clone()` + `ImportFromSafetensors`.
3. `FlowLmRunner` BOS-prepend + positional reads + EOS/frame flags.
4. `VoiceLoader` (pre-baked state + live-encode) + `TtsEngine.Generate(state, ...)` signature.
5. Text preprocessing flags + token-boundary chunker.
6. CLI/API wiring + bundle-dir config.
7. Tests + reference-output smoke comparison.
