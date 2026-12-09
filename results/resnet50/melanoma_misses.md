# Missed melanomas on the test split

Rule: mel if P(mel) >= 0.20. 30 of 168 test melanomas missed (recall 0.821). Made by `src/scripts/analyze_melanoma_misses.py`.

## 1. Where misses go

| called instead | count | share of misses |
|---|---|---|
| bkl | 12 | 40% |
| akiec | 8 | 27% |
| nv | 6 | 20% |
| df | 2 | 7% |
| bcc | 1 | 3% |
| vasc | 1 | 3% |

## 2. Image traits (caught vs missed)

Gray levels at 224x224. p-value: two-sided Mann-Whitney U. Lesion traits are rough proxies (darkest 20% of pixels), not a segmentation.

| trait | caught median | missed median | p-value |
|---|---|---|---|
| brightness | 148.3 | 158.2 | 0.092 |
| contrast | 33.7 | 23.4 | <0.001 |
| lesion_darkness | 91.3 | 112.5 | <0.001 |
| lesion_skin_gap | 79.2 | 53.7 | <0.001 |

- `brightness`: mean gray level of the whole image (0 black, 255 white)
- `contrast`: standard deviation of gray levels (higher = more contrast)
- `lesion_darkness`: mean gray of the darkest 20% of pixels (lower = darker)
- `lesion_skin_gap`: mean gray of the brighter half minus the darkest 20%

## 3. Miss rate by age range

| age range | melanomas | missed | miss rate |
|---|---|---|---|
| 30-39 | 7 | 3 | 43% |
| 80-89 | 34 | 8 | 24% |
| 60-69 | 32 | 7 | 22% |
| 70-79 | 40 | 6 | 15% |
| 40-49 | 20 | 3 | 15% |
| 50-59 | 35 | 3 | 9% |

## 4. Miss rate by sex

| sex | melanomas | missed | miss rate |
|---|---|---|---|
| male | 110 | 23 | 21% |
| female | 58 | 7 | 12% |

## 5. Miss rate by body site

| localization | melanomas | missed | miss rate |
|---|---|---|---|
| scalp | 4 | 3 | 75% |
| face | 10 | 4 | 40% |
| neck | 6 | 2 | 33% |
| foot | 4 | 1 | 25% |
| upper extremity | 34 | 8 | 24% |
| back | 55 | 8 | 15% |
| trunk | 7 | 1 | 14% |
| abdomen | 9 | 1 | 11% |
| lower extremity | 28 | 2 | 7% |
| chest | 8 | 0 | 0% |
| ear | 2 | 0 | 0% |
| unknown | 1 | 0 | 0% |
