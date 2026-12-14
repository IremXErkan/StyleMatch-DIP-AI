# Failure cases on our own photos

Cut from the overlays of `src/experiments/real_photo_check.py` (garment outline green, white sheet red); regenerate with `python src/experiments/real_photo_check.py --failure-cases reports/figures/failure_cases`.

- `sura_3_cuffs.png`: The cream cuffs of both sleeves are left out of the garment mask: their color is almost the same as the beige wood behind them, so GrabCut's color models give them to the background.
- `sura_3_hanger_body.png`: The wide plastic body of the hanger stays in the garment mask: only thin parts (the hook) are removed, and the hanger is black like the black stripes.
