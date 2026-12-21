## Grad-CAM: share of the heat map on the garment (real photos)

Share of each Grad-CAM heat map (layer4 of the ResNet18) that falls inside the garment mask, on the classifier's crop of the photo.

| Photos | n | Category CNN | Pattern CNN |
|---|---:|---:|---:|
| category right | 14 | 78% | 74% |
| category wrong | 6 | 83% | 79% |
| all photos | 20 | 80% | 75% |

| Photo | True category | Predicted (conf.) | On garment | True pattern | Predicted (conf.) | On garment |
|---|---|---|---:|---|---|---:|
| asli_1.png | t-shirt | t-shirt (0.69) | 84% | solid | solid (0.48) | 82% |
| asli_2.png | t-shirt | t-shirt (0.85) | 86% | printed | printed (1.00) | 84% |
| asli_3.png | pants | pants (0.32) | 65% | solid | solid (0.85) | 68% |
| asli_4.png | pants | pants (0.42) | 74% | solid | solid (0.73) | 76% |
| asli_5.png | t-shirt | t-shirt (0.92) | 73% | striped | striped (0.99) | 84% |
| asli_6.png | t-shirt | skirt (0.55) | 85% | - | dotted (0.52) | 80% |
| asli_7.png | t-shirt | t-shirt (0.43) | 79% | solid | solid (0.98) | 73% |
| asli_8.png | skirt | skirt (0.64) | 81% | solid | solid (0.64) | 82% |
| asli_9.png | t-shirt | t-shirt (0.97) | 79% | solid | solid (0.45) | 69% |
| asli_10.png | skirt | skirt (0.47) | 88% | solid | checked (0.98) | 79% |
| sura_1.png | pants | shorts (0.49) | 76% | solid | solid (1.00) | 80% |
| sura_2.png | sweater | sweater (0.53) | 73% | solid | solid (1.00) | 67% |
| sura_3.png | sweater | t-shirt (0.63) | 73% | striped | striped (1.00) | 65% |
| sura_4.png | dress | sweater (0.62) | 90% | solid | floral (0.66) | 90% |
| sura_5.png | t-shirt | t-shirt (0.91) | 74% | solid | solid (1.00) | 73% |
| extra_1.png | t-shirt | pants (0.57) | 88% | solid | solid (0.69) | 71% |
| extra_2.png | t-shirt | t-shirt (0.41) | 80% | striped | striped (0.97) | 78% |
| extra_3.png | shirt | shirt (0.78) | 84% | checked | checked (1.00) | 77% |
| extra_4.png | shirt | jacket (0.40) | 83% | checked | striped (0.79) | 87% |
| extra_5.png | skirt | skirt (0.88) | 77% | solid | checked (0.47) | 41% |
