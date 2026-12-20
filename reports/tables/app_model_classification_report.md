# App model classification report

Fashionpedia test crops; the models and preprocessing are exactly those used by the app. Metrics come from `sklearn.metrics.classification_report`.

## Category

Model: `category_resnet18_v2.pt` · Test images: 1196 · Accuracy: 0.752

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| dress | 0.804 | 0.730 | 0.766 | 152 |
| jacket | 0.665 | 0.758 | 0.708 | 165 |
| pants | 0.917 | 0.865 | 0.891 | 141 |
| shirt | 0.850 | 0.576 | 0.687 | 158 |
| shorts | 0.824 | 0.857 | 0.840 | 126 |
| skirt | 0.820 | 0.811 | 0.815 | 169 |
| sweater | 0.595 | 0.764 | 0.669 | 148 |
| t-shirt | 0.648 | 0.672 | 0.659 | 137 |
| **macro avg** | 0.766 | 0.754 | 0.754 | 1196 |
| **weighted avg** | 0.765 | 0.752 | 0.753 | 1196 |

## Pattern

Model: `pattern_resnet18.pt` · Test images: 898 · Accuracy: 0.741

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| checked | 0.786 | 0.656 | 0.715 | 157 |
| dotted | 0.723 | 0.786 | 0.753 | 126 |
| floral | 0.777 | 0.757 | 0.767 | 152 |
| printed | 0.843 | 0.669 | 0.746 | 160 |
| solid | 0.645 | 0.795 | 0.712 | 151 |
| striped | 0.716 | 0.796 | 0.754 | 152 |
| **macro avg** | 0.748 | 0.743 | 0.741 | 898 |
| **weighted avg** | 0.750 | 0.741 | 0.741 | 898 |
