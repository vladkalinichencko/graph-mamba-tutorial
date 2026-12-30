# Graph Mamba Tutorial

Educational implementation and interactive explainer of a Graph Mamba-style node classification prototype on the Cora citation network.

- Published blogpost: https://gram-blogposts.github.io/2026/blog/2026/graph-mamba/
- Interactive page: [index.html](index.html)
- Notebook: [graph_mamba.ipynb](graph_mamba.ipynb)
- Google Colab: https://colab.research.google.com/drive/17xNTrmG2jABO7zKZe9ELLERYyMebYwTP?usp=sharing

## Overview

Each Cora paper node is converted into a short sequence of multi-hop random-walk subgraphs (`walk_length` 3, 2, 1), encoded locally with a 2-layer GCN and mean pooling, processed with a bidirectional selective state-space block, and classified with a linear head.

## Quickstart

```bash
pip install -r requirements.txt
jupyter notebook graph_mamba.ipynb
```

To view the interactive D3 and 3D force-graph page locally (a local server is required so `fetch()` can load the JSON files):

```bash
python3 -m http.server 8000
# Open http://localhost:8000/index.html
```

## Verified Artifacts and Results

Numbers below come directly from the saved notebook output and JSON graph exports in this repository:

- Validation split (best checkpoint, epoch 5 of 5): `val_acc = 0.6780`, `macro_precision = 0.6945`, `macro_recall = 0.6737`, logged `macro_f1 = 0.6839` (see limitations below).
- Saved node-level predictions across all 2,708 Cora nodes (`cora_visualization.json` vs `cora_visualization_pred.json`): `1892 / 2708` exact matches (`69.87%`). Note that this spans train, validation, and test nodes together rather than a held-out test split.
- Saved training curves: [output.png](output.png) (loss) and [output_2.png](output_2.png) (accuracy).

## Repository Layout

| File | Description |
| --- | --- |
| `graph_mamba.ipynb` | Cora loading, random-walk tokenization, local GCN encoder, bidirectional SSM block, training loop, and JSON export |
| `index.html` | Interactive tutorial with D3 animations and 3D Cora graph views |
| `cora_visualization.json` | Cora graph with ground-truth topic labels (2,708 nodes, 5,278 edges) |
| `cora_visualization_pred.json` | Cora graph with exported model predictions (2,708 nodes, 5,278 edges) |
| `output.png`, `output_2.png` | Training and validation loss/accuracy curves from the saved run |
| `requirements.txt` | Python packages imported by the notebook |

## Current Limitations

- **Validation-only metrics:** The notebook currently reports metrics on `data.val_mask` only. Final evaluation on `data.test_mask` should be run once after model selection, as noted in the notebook.
- **Fixes not yet re-run:** Two code bugs were fixed in `graph_mamba.ipynb` without regenerating metrics: `decay_gate` was changed from unbounded `F.softplus` to `torch.sigmoid` (staying in `(0, 1)`), and Macro F1 was changed from the harmonic mean of macro precision and recall to the mean of per-class F1 scores. Stored notebook outputs, plots, and `cora_visualization_pred.json` still reflect the prior 5-epoch run.
- **Short educational prototype:** Only 5 epochs were run on Cora, and there are no controlled benchmark comparisons against GCN, GAT, or GraphSAGE in this repository.

## Team

- **Vladislav Kalinichenko** - model design, notebook pipeline, checkpointing, and prediction export
- **Dzhamilia Fatkullina** - explanatory text, proposal, slides, and notebook markdown
- **Polina Korobeinikova** - interactive tutorial site (`index.html`) and graph visualizations

## Further Reading

- Kipf & Welling (2017), *Semi-Supervised Classification with Graph Convolutional Networks*
- Velickovic et al. (2018), *Graph Attention Networks*
- Gu et al. (2021), *Efficiently Modeling Long Sequences with Structured State Spaces*
- Gu & Dao (2023), *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*
