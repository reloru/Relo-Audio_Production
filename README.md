General-purpose audio production and analysis workspace — Claude Code cloud environment `Audio Production`.

## MCP servers

`.mcp.json` registers [mathlas](https://github.com/Archerkattri/mathlas) (`uvx mathlas-mcp`, math search and numeric/Lean verification, no API key). Every session that opens this repo loads it. `.claude/settings.json` also lists it in `enabledMcpjsonServers` so interactive sessions should not prompt for approval; if one does, approve it once.

## Layout

| Path | Contents |
|---|---|
| `input/` | Source audio for the current session (git-ignored) |
| `output/` | Results, one folder per input file (git-ignored) |
| `scripts/` | Command-line tools |
| `environment/setup.sh` | Copy of the `Audio Production` environment setup script |
| `/opt/essentia-models/` | Essentia models, downloaded by the setup script (outside the repo) |

Audio files are not committed. The container is discarded after a session, so results reach you as files sent in the conversation.

## Environment

The setup script that actually runs is the one stored on the `Audio Production` environment (session title bar → environment menu → Edit). `environment/setup.sh` mirrors it so changes are versioned; update both together. The script installs ffmpeg, sox, rubberband, librosa, pedalboard, pyloudnorm, essentia-tensorflow, CPU-only PyTorch, transformers and demucs, then writes a pass/fail report to `/var/log/audio-env-report.txt`, which the SessionStart hook prints.

## Scripts

### `scripts/analyze.py`

```
python3 scripts/analyze.py input/song.wav [--out output/] [--top 5] [--no-models]
```

Writes `output/<name>/analysis.json` and `output/<name>/spectrogram.png`:

- Integrated loudness (LUFS), sample peak (dBFS) and 4× oversampled true peak (dBTP)
- Tempo (Essentia RhythmExtractor2013; confidence runs 0 to about 5.3 and is near 0 for clips under ~10 s)
- Key (Essentia KeyExtractor, EDMA profile)
- Top tags from the Discogs-EffNet classifiers: genre (400 Discogs styles), mood/theme, instrument, danceability, voice vs. instrumental
