# tissueselect

Tool I use to roughly segment ROIs in bone marrow pathology slides, currently testing this on public pathology datasets to see check its use outside bone marrow pathology

![Pipeline](docs/images/pipeline.png)

1. **Coarse segmentation and tiling.** Find tissue on a thumbnail (by colour, or by optical density
   for grey stains such as silver) and cut tiles at a fixed resolution (default 224 px at 0.5 µm/px).
2. **Tile embedding and clustering.** Embed every tile with a pathology foundation model
   (default [Phikon-v2](https://huggingface.co/owkin/phikon-v2); UNI2-h, H-optimus-0 and H0-mini are
   optional) and cluster each slide with PCA + k-means.
3. **Selection.** Give each cluster a tissue class in a browser page, once per cluster, not per tile.
4. **Classifier** *(in progress)*. Train a small head on the labelled tiles and predict the rest of the cohort.

The figure shows the original use case, haematopoietic tissue in Gomori-stained bone marrow.

## Review page

![Cluster review page](docs/images/review.png)

Classes, colours and hints come from a small YAML file (see [`configs/classes/`](configs/classes/)).
Clusters you cannot place go to *Mixed / unsure* and are left out of training. When a dataset has
annotations (CAMELYON16 above), each cluster shows its ground-truth make-up and a suggested label.

## Preliminary results

CAMELYON16 (20 tumour slides, 154k tiles): how well do clusters match the annotated metastases, with
one label per cluster and no training? Tile Dice against the tumour mask; a tile is tumour when ≥ 50%
of it lies on the mask.

| Clustering | Metastasis area | Slides | Tile Dice |
|---|---|---|---|
| Per slide, up to 8 clusters | > 4 mm² | 4 | 0.92–0.98 |
| Per slide, up to 8 clusters | < 2 mm² | 14 | 0 (no tumour cluster forms) |
| One cluster shared by all slides (k = 10) | 0.2–2 mm² | 6 | 0.29–0.92 |
| One cluster shared by all slides (k = 10) | all tiles pooled | 20 | **0.94** (recall 0.92, precision 0.95) |

## Install

Requires [uv](https://docs.astral.sh/uv/); Python 3.12 is pinned and installed by uv.

```bash
git clone https://github.com/yung-p/tissueselect.git
cd tissueselect
uv sync --extra wsi --extra models
```

| | Packages |
|---|---|
| core | numpy, pandas, pyarrow, pillow, scikit-image, scikit-learn, scipy, pyyaml, tqdm |
| `wsi` | openslide-python, openslide-bin (no system install needed) |
| `models` | torch ≥ 2.6, torchvision, transformers, timm, huggingface-hub |

A GPU is optional but makes embedding much faster. On Windows, uv takes CUDA 12.4 builds of torch.

## Run

There is no command-line tool yet; the steps are plain Python functions:

```python
from tissueselect.data.layout import RunLayout
from tissueselect.data.manifest import manifest_from_folder
from tissueselect.data.tiling import tile_manifest
from tissueselect.features.embedding import embed_run
from tissueselect.model.clustering import cluster_run

layout = RunLayout.create("runs/demo")
slides = manifest_from_folder("data/slides", "*.svs")  # plain images: add mpp=0.25 (µm per pixel)
tile_manifest(slides, layout)                          # tissue mask, tiles, QC images
embed_run(layout)                                      # Phikon-v2 features
cluster_run(layout, "phikon_v2")                       # up to 8 clusters per slide, overlays
```

Then label the clusters in the browser and open http://localhost:8765:

```bash
uv run python -m tissueselect.review --run runs/demo --classes configs/classes/bcss_breast.yaml
```

On a remote GPU machine, forward the port: `ssh -L 8765:127.0.0.1:8765 <host>`.

## Tests

```bash
uv run pytest
```
