# ✨ Firefly Synchrony Mapper

A computer vision project that detects firefly flashes in nighttime forest footage and transforms their activity into dynamic constellation-style visual patterns.

The project combines a custom-built dataset, YOLOv8 object detection, video processing, activity mapping, pattern generation, and an interactive Streamlit dashboard.

---

## 🚀 Features

- Custom-trained YOLOv8 firefly detector
- Firefly detection in nighttime videos
- Frame by frame activity mapping
- Constellation style visualization
- Automatic pattern generation
- Individual pattern extraction
- Pattern metadata stored in JSON
- Interactive Streamlit dashboard
- Original vs. processed video visualization
- Browser-compatible video conversion

---

## 📦 Dataset

Unlike using an existing firefly dataset, the dataset for this project was **created from scratch**.

Different firefly videos were collected from YouTube, frames were extracted, and the fireflies were manually annotated.

Dataset preparation turned out to be one of the most challenging parts of the project. The initial export accidentally produced a **97% / 2% / 1%** train/validation/test split. Because the available export credits had been exhausted, the dataset was re-split programmatically instead of being exported again.

### Final Dataset

| Split | Images |
|---|---:|
| Train | 310 |
| Validation | 88 |
| Test | 45 |
| **Total** | **443** |

Final split: approximately **70% / 20% / 10%**.

---

## 🧠 Model

The firefly detector was trained using **YOLOv8n** with a high input resolution to better handle the project's extremely small targets.

| Parameter | Value |
|---|---:|
| Model | YOLOv8n |
| Image Size | 1280 × 1280 |
| Batch Size | 16 |
| Maximum Epochs | 100 |
| Early Stopping | 25 |
| GPUs | 2 |
| Best Epoch | 55 |

Several aggressive augmentations, including Mosaic, Scale, Perspective, and MixUp, were disabled to avoid unnecessarily altering the appearance of tiny firefly flashes.

---

## 📊 Results

Validation results from the best model:

| Metric | Score |
|---|---:|
| Precision | **0.604** |
| Recall | **0.718** |
| mAP@50 | **0.677** |
| mAP@50-95 | **0.268** |

**Validation set:** 88 images containing 605 annotated instances.

The detector is not perfect, but it provides a usable foundation for the activity-mapping and visualization stages of the project.

---

## 🌌 Firefly Activity Mapping

The project goes beyond conventional object detection.

Detected firefly flashes are processed over time and transformed into a constellation-style representation of the activity in the scene.

The mapper generates individual activity patterns and stores them as images along with structured metadata.

The current experiment generated **18 patterns**.

```text
outputs/
├── patterns.json
└── patterns/
    ├── pattern_001_frame_000000.png
    ├── pattern_002_frame_000023.png
    ├── ...
    └── pattern_018_frame_000329.png
```

---

## 🖥️ Streamlit Dashboard

An interactive Streamlit dashboard is included to explore the generated results.

The dashboard provides:

- Original forest video
- Mapped firefly activity video
- Generated activity patterns
- Individual pattern information
- Visual exploration of the detected activity

Run the dashboard with:

```bash
streamlit run app.py
```

---

## 📁 Project Structure

```text
Firefly-Synchrony-Mapper/
│
├── main.py
├── app.py
├── convert_video.py
├── README.md
├── LICENSE
├── .gitignore
│
├── models/
│   └── best.pt
│
└── outputs/
    ├── patterns.json
    └── patterns/
        └── pattern_*.png
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/SafiUrRehmanAi/Firefly-Synchrony-Mapper.git
cd Firefly-Synchrony-Mapper
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

Run the mapper:

```bash
python main.py
```

Convert the processed video for browser-compatible playback:

```bash
python convert_video.py
```

Launch the Streamlit dashboard:

```bash
streamlit run app.py
```

---

## ⚠️ Limitations

- Fireflies are extremely small detection targets.
- Dark forest environments make detection challenging.
- False positives and missed detections can occur.
- The current dataset is relatively small.
- Generated patterns represent detected visual activity and are not a scientifically validated measurement of biological synchronization.

---

## 🚀 Future Improvements

- Larger and more diverse firefly dataset
- Improved small-object detection
- Better temporal tracking
- Quantitative synchrony analysis
- Individual firefly trajectory visualization
- More advanced activity analytics
- Real-time video processing
- Further dashboard improvements

---

## 🛠️ Technologies

- Python
- Ultralytics YOLOv8
- OpenCV
- NumPy
- Pandas
- Streamlit
- FFmpeg
- Matplotlib

---
