Acupuncture Gesture Recognition with GNN + Cross‑Modal Attention
This project classifies acupuncture manipulation techniques (4 classes) from 5‑frame image sequences using a hybrid model:

Vision encoder (ViT) extracts frame‑level and joint‑level visual features.

Text encoder (optional) processes concept descriptions;

Interaction attention fuses visual and text tokens bidirectionally.

GCN classifier reasons over a predefined 9‑joint hand graph, optionally enhanced by learnable edge logits.

Repository Structure
text
.
├── data/                       # Dataset 
├── models/                     # Model code and training artifacts
│   ├── checkpoints/            # Saved model weights
│   ├── outputs/                # Predictions, loss/accuracy curves, confusion matrix
│   ├── main_gnn.py             # Training script
│   ├── predict_gnn.py          # Inference script
│   ├── feature_extractor.py    # Visual feature modeling module
│   ├── concept_encoder.py      # Text feature modeling module
│   ├── interaction_attention.py # Co-attention, fusion, edge logits generation
│   └── vit_model.py            # ViT backbone definition
└── utils/                      # Utility scripts
    ├── data/                   # Raw video files
    ├── make_text_csv_from_txt.py  # Build CSV from .txt description files
    └── video_to_frames.py         # Extract frames from MP4 videos