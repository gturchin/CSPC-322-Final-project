import csv
import random
from pathlib import Path
from tempfile import TemporaryDirectory


def find_group(row_index, parents):
    while parents[row_index] != row_index:
        parents[row_index] = parents[parents[row_index]]
        row_index = parents[row_index]
    return row_index


def group_recordings(tracks, required_columns):
    parents = list(range(len(tracks)))
    first_matches = {}

    for row_index, track in enumerate(tracks):
        for column in required_columns:
            if not (track.get(column) or "").strip():
                raise ValueError(f"CSV row {row_index + 2} is missing {column}.")

        song_key = (
            " ".join(track["artists"].casefold().split()),
            " ".join(track["track_name"].casefold().split()),
        )
        for key in (track["track_id"].strip(), song_key):
            first_row = first_matches.setdefault(key, row_index)
            parents[find_group(row_index, parents)] = find_group(first_row, parents)

    # Resolve groups after every match so links through different keys stay together.
    groups = {}
    for row_index, track in enumerate(tracks):
        group_id = find_group(row_index, parents)
        groups.setdefault(group_id, []).append(track)
    return groups.values()


genres = ["reggae", "techno", "folk", "gospel", "country"]
sample_size = 500
folder = Path(__file__).parent
required_columns = ("track_id", "artists", "track_name", "track_genre")

with (folder / "spotify-five-genres.csv").open(encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)
    columns = reader.fieldnames
    missing_columns = set(required_columns) - set(columns or [])
    if missing_columns:
        raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing_columns))}.")
    tracks = list(reader)

tracks_by_genre = {genre: [] for genre in genres}
duplicate_rows = 0
conflicting_groups = 0
conflicting_rows = 0
for group in group_recordings(tracks, required_columns):
    labels = {track["track_genre"].strip() for track in group}
    if len(labels) > 1:
        conflicting_groups += 1
        conflicting_rows += len(group)
        continue

    track = group[0]
    genre = track["track_genre"].strip()
    if genre in tracks_by_genre:
        tracks_by_genre[genre].append(track)
        duplicate_rows += len(group) - 1

rng = random.Random(1)
sampled_tracks = []
for genre, genre_tracks in tracks_by_genre.items():
    if len(genre_tracks) < sample_size:
        raise ValueError(f"{genre} has {len(genre_tracks)} eligible tracks. Need {sample_size}.")
    sampled_tracks.extend(rng.sample(genre_tracks, sample_size))

output_path = folder / "spotify-500-per-genre.csv"
with TemporaryDirectory(dir=folder) as temporary_folder:
    temporary_path = Path(temporary_folder) / output_path.name
    with temporary_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(sampled_tracks)
    temporary_path.replace(output_path)

print(f"Removed {duplicate_rows} extra rows from same-genre duplicates.")
print(f"Excluded {conflicting_groups} recordings ({conflicting_rows} rows) with conflicting genres.")
for genre, genre_tracks in tracks_by_genre.items():
    print(f"{genre}: sampled {sample_size} of {len(genre_tracks)} eligible recordings.")
print(f"Saved {len(sampled_tracks)} rows to {output_path.name}")
