Ranked chart inventory

beatmap_ids.txt lists all 1,067 ranked BeatmapIDs, one per line.
splits/ contains the unchanged train, validation and test IDs.
ranked_charts.jsonl maps BeatmapIDs to chart, audio-file and song identities,
source hashes, public metadata, timing-reference identity and benchmark eligibility.
audio_files.jsonl and split_manifest.json preserve the complete song partition.

No music files, .osu charts, model weights or feature caches are included.
scores/ stores the frozen paired benchmark scores with manifest changed shares.
retrieval/ stores unchanged validation/test similarity matrices and their IDs.
Score rows use recording_id for audio files and song_id for songs.
Retrieval NPZ files retain the family_ids key for the same song identities.
Published song identity values use the song_ prefix.
All numeric score values, row order and retrieval matrix dtypes are preserved.

Reference summaries are in results/reference. Historical training records are
in experiments/logs. Local paths in archived records use <PROJECT_ROOT> or
<EXTERNAL_PATH> placeholders and are not paths to bundled files.
experiments/provenance/export_manifest.json records original and public hashes.
