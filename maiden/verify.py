import json
import math
from pathlib import Path
from statistics import mean
import sys

reference, scores = map(Path, sys.argv[1:3])
expected_styles, expected_filters = (value.split(',') for value in sys.argv[3:5])
expected_models = sys.argv[5:]
files = {
    speaker: set(utterances) for speaker, utterances in json.loads(reference.read_text()).items()
    if speaker not in {"each_speaker", "averaged"}
}
assert len(files) == 8 and sum(map(len, files.values())) == 2937
results = json.loads(scores.read_text())["results"]
assert set(results) == set(expected_styles)
for style, scales in results.items():
    assert set(scales) == {"x2", "x3", "x6"}
    for scale, filters in scales.items():
        assert set(filters) == set(expected_filters)
        for filter_name, models in filters.items():
            for model in ["input", *expected_models]:
                for hop in (480, 512):
                    key = model if hop == 480 else f"{model}@hop{hop}"
                    speakers = models[key]
                    assert {speaker: set(utterances) for speaker, utterances in speakers.items()} == files
                    assert all(math.isfinite(value) for utterances in speakers.values() for value in utterances.values())
                    lsd = mean(mean(utterances.values()) for utterances in speakers.values())
                    print(f"{style} {scale} {filter_name} {model} hop={hop} LSD={lsd:.6f} n=2937")
print(f"Verified full coverage for {scores}", flush=True)
