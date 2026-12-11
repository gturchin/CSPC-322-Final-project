import csv
import random
from pathlib import Path


genres = ["reggae", "techno", "jazz", "gospel", "country"]
folder = Path(__file__).parent

with (folder / "spotify-five-genres.csv").open(encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)
    columns = reader.fieldnames
    if not columns or "track_genre" not in columns:
        raise ValueError("The input CSV needs a track_genre column.")

    tracks = []
    for track in reader:
        tracks.append(track)

rng = random.Random(1)
sampled_tracks = []
for genre in genres:
    genre_tracks = []
    for track in tracks:
        if track["track_genre"] == genre:
            genre_tracks.append(track)

    selected_tracks = rng.sample(genre_tracks, 500)
    for track in selected_tracks:
        sampled_tracks.append(track)

with (folder / "spotify-500-per-genre.csv").open("w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=columns)
    writer.writeheader()
    for track in sampled_tracks:
        writer.writerow(track)

print("Saved", len(sampled_tracks), "rows to spotify-500-per-genre.csv")
