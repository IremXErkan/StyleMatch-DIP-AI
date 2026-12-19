# Segmentation comparison against Fashionpedia reference masks

152 garment crops from the Fashionpedia validation set (masks drawn by people), cropped around the garment box with a 15% margin, longer side 102-512 px (median 426). Mean ± standard deviation over the images. Boundary F: boundary pixels matched within 3 px. Runtime: one call on Intel(R) Core(TM) i3-1005G1 CPU @ 1.20GHz, 4 logical cores.

Fashionpedia garments are worn by people; our own photos show garments lying flat or on a hanger, so these numbers are a proxy for our use case.

| Method | IoU | Boundary F | Runtime (ms) |
|---|---:|---:|---:|
| Otsu | 0.366 ± 0.278 | 0.339 ± 0.195 | 9 ± 5 |
| GrabCut | 0.684 ± 0.247 | 0.575 ± 0.214 | 992 ± 935 |
| GrabCut, real photos | 0.654 ± 0.248 | 0.566 ± 0.211 | 1681 ± 1689 |
| U²-Net (rembg) | 0.549 ± 0.278 | 0.505 ± 0.222 | 1123 ± 238 |

## IoU per category

| Category | n | Otsu | GrabCut | GrabCut, real photos | U²-Net (rembg) |
|---|---:|---:|---:|---:|---:|
| dress | 19 | 0.489 ± 0.290 | 0.820 ± 0.103 | 0.777 ± 0.109 | 0.693 ± 0.205 |
| jacket | 19 | 0.321 ± 0.268 | 0.581 ± 0.272 | 0.561 ± 0.270 | 0.556 ± 0.220 |
| pants | 19 | 0.414 ± 0.302 | 0.725 ± 0.231 | 0.670 ± 0.238 | 0.566 ± 0.282 |
| shirt | 19 | 0.321 ± 0.266 | 0.513 ± 0.290 | 0.507 ± 0.271 | 0.424 ± 0.219 |
| shorts | 19 | 0.484 ± 0.264 | 0.761 ± 0.191 | 0.729 ± 0.209 | 0.613 ± 0.293 |
| skirt | 19 | 0.333 ± 0.265 | 0.841 ± 0.130 | 0.808 ± 0.147 | 0.634 ± 0.337 |
| sweater | 19 | 0.234 ± 0.283 | 0.594 ± 0.270 | 0.569 ± 0.293 | 0.491 ± 0.263 |
| t-shirt | 19 | 0.334 ± 0.228 | 0.633 ± 0.240 | 0.613 ± 0.252 | 0.415 ± 0.297 |

## Boundary F per category

| Category | n | Otsu | GrabCut | GrabCut, real photos | U²-Net (rembg) |
|---|---:|---:|---:|---:|---:|
| dress | 19 | 0.395 ± 0.185 | 0.596 ± 0.175 | 0.565 ± 0.169 | 0.553 ± 0.175 |
| jacket | 19 | 0.372 ± 0.188 | 0.549 ± 0.172 | 0.547 ± 0.185 | 0.547 ± 0.119 |
| pants | 19 | 0.371 ± 0.213 | 0.626 ± 0.229 | 0.596 ± 0.227 | 0.577 ± 0.204 |
| shirt | 19 | 0.281 ± 0.207 | 0.455 ± 0.234 | 0.461 ± 0.229 | 0.359 ± 0.213 |
| shorts | 19 | 0.420 ± 0.223 | 0.672 ± 0.167 | 0.663 ± 0.169 | 0.591 ± 0.223 |
| skirt | 19 | 0.282 ± 0.125 | 0.668 ± 0.201 | 0.661 ± 0.197 | 0.590 ± 0.272 |
| sweater | 19 | 0.253 ± 0.179 | 0.512 ± 0.246 | 0.517 ± 0.244 | 0.452 ± 0.184 |
| t-shirt | 19 | 0.337 ± 0.193 | 0.522 ± 0.203 | 0.523 ± 0.206 | 0.370 ± 0.233 |
