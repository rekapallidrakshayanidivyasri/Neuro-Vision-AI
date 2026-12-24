# NeuroVision AI — Brain MRI Analysis Platform

An explainable deep learning research prototype for 4-class brain MRI classification (`Glioma`, `Meningioma`, `No Tumor`, `Pituitary`) using **TensorFlow / Keras `EfficientNetB0`**, **Grad-CAM** visualization, probability analysis, experimental radiologist review flagging, multi-slice batch review, and **ReportLab PDF** reporting.

> **Research Disclaimer:** NeuroVision AI is a research prototype. Its predictions are not confirmed medical diagnoses. Radiologist review is required. It is not clinically validated or approved for hospital deployment.

## Key Features
- Sticky navigation bar with custom NeuroVision AI logo, responsive mobile menu, and section links
- Hero section with illustrative axial brain MRI visual (not a fake patient scan)
- Drag-and-drop **Single MRI** & **Multi-Slice** upload portal (PNG, JPG, JPEG — processed in memory only)
- Real **EfficientNetB0** transfer-learning inference (zero hardcoded predictions)
- Animated 4-class horizontal probability bar chart & circular **Model Confidence** gauge
- Experimental review flagging rule (`tumor class` OR `confidence < 70%` → *Flagged for Radiologist Review*)
- Side-by-side **Original MRI** & **Grad-CAM** viewer with gradient legend and expandable modal
- Dynamic, strictly factual **AI Analysis Summary**
- **Model Performance** dashboard loading verified metrics from `models/evaluation_results.json`
- Downloadable **ReportLab PDF** report matching the web summary
- Key Features cards, About Project, and persistent research disclaimer

## Project Structure
```
NeuroVision_AI/
├── app/
│   ├── app.py                  # Flask backend & API endpoints
│   ├── templates/index.html    # Medical AI web interface
│   └── static/                 # CSS, JS, hero_mri.jpg
├── dataset/
│   ├── Brain Tumor MRI/        # 4-class 2D MRI dataset
│   └── split_manifest.csv      # MD5-deduplicated train/val/test split
├── models/
│   ├── efficientnet_b0_head_weights.npz
│   ├── model_metadata.json
│   ├── evaluation_results.json
│   ├── confusion_matrix.png
│   └── training_curves.png
├── src/
│   ├── config.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   ├── gradcam.py
│   ├── predictor.py
│   └── report_pdf.py
├── tests/test_neurovision.py
└── requirements.txt
```

## Run Commands (Windows PowerShell)
Using the TensorFlow Conda environment (`tf_cpu11`):
```powershell
cd "c:\Users\DRAKSHAYANI\OneDrive\Desktop\mars shot\NeuroVision_AI"

# Run unit & integration tests
C:\Users\DRAKSHAYANI\anaconda3\envs\tf_cpu11\python.exe -m pytest tests/test_neurovision.py -v

# Start the Flask web application
C:\Users\DRAKSHAYANI\anaconda3\envs\tf_cpu11\python.exe app/app.py
```
Then open: `http://127.0.0.1:5000`

## Retrain / Re-evaluate (Optional)
```powershell
C:\Users\DRAKSHAYANI\anaconda3\envs\tf_cpu11\python.exe src/train.py
C:\Users\DRAKSHAYANI\anaconda3\envs\tf_cpu11\python.exe src/evaluate.py
```

## Limitations
- Internal test evaluation only; no external multi-center clinical validation.
- Source dataset lacks patient identifiers, so strict patient-independent splitting cannot be guaranteed.
- Internal test accuracy: **97.03%** | Macro F1: **97.01%** | Balanced accuracy: **97.01%** | Test images: **1,009**
- Temperature-scaled probability calibration (`T = 1.1609`, validation `ECE = 0.0094`, `NLL 0.0881 → 0.0864`)
- 2D PNG/JPG/JPEG images only; DICOM and 3D MRI volumes are not supported.
- No ground-truth lesion segmentation masks; Grad-CAM maps indicate model influence, not confirmed tumor boundaries.
- The 70% flagging threshold is an experimental heuristic and is not clinically validated.

## Team / Contributors
- [rekapallidrakshayanidivyasri](https://github.com/rekapallidrakshayanidivyasri)
- [devikaganasala9](https://github.com/devikaganasala9)
- [BalaPrasanna1229](https://github.com/BalaPrasanna1229)
- [adhilakshmichimata45](https://github.com/adhilakshmichimata45)
