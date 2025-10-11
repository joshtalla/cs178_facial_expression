# 🎭 Emotion Facial Recognition

A comprehensive machine learning project for detecting emotions from facial expressions using deep learning.

## 📁 Project Structure

```
Emotion_Facial_Recognition/
├── 📂 app/                     # Emotion detection applications
│   ├── streamlit_app.py        # Web-based emotion detector
│   ├── desktop_app.py          # Desktop GUI application
│   └── emotion_detector.py     # Core detection logic
├── 📂 data/                    # Dataset files
│   ├── legend.csv              # Image labels and metadata
│   └── 500_picts_satz.csv     # Additional dataset information
├── 📂 docs/                    # Documentation and guides
│   ├── HOW_TO_RUN.md          # Complete usage guide
│   ├── IMPROVEMENTS.md         # Development improvements
│   ├── PROJECT_STRUCTURE.md    # Detailed project structure
│   └── *.pdf                   # Research papers and references
├── 📂 improved/                # Latest implementation (USE THIS)
│   ├── config.py               # Configuration management
│   ├── improved_data_load.py   # Enhanced data loading
│   ├── improved_model.py       # CNN model architecture
│   ├── train_emotion_model.py  # Main training pipeline
│   └── model_evaluation.py     # Evaluation and metrics
├── 📂 scripts/                 # Utility scripts
│   ├── quick_start.py          # Easy training launcher
│   ├── display_results.py      # Simple results viewer
│   ├── show_results.py         # Quick results summary
│   ├── view_results.py         # Interactive results analysis
│   └── quick_results.bat       # Windows batch file
├── 📂 notebooks/               # Jupyter notebooks
│   └── improved_emotion_analysis.ipynb
├── 📂 models/                  # Saved trained models
├── 📂 outputs/                 # Training results and experiments
├── 📂 images/                  # Training image dataset
├── main.py                     # Main entry point
├── run.py                      # Command-line interface
└── requirements.txt            # Python dependencies
```

## 🚀 Quick Start

### Option 1: Automated Script (Easiest)
```bash
python scripts/quick_start.py
```

### Option 2: Command Line Interface
```bash
# Quick training (5 epochs)
python run.py quick

# View latest results  
python run.py results

# Launch emotion detection apps
python run.py app

# Show all commands
python run.py help
```

### Option 3: Interactive Python
```python
import main
main.quick_start()  # Start training
```

## 📊 View Training Results

```bash
# Quick results summary
python scripts/display_results.py

# Interactive analysis with plots
python scripts/view_results.py

# Command line interface
python run.py results
python run.py history
```

## 🎭 Use Trained Models

```bash
# Launch all emotion detection apps
python run.py app

# Or run specific apps
python app/streamlit_app.py    # Web interface
python app/desktop_app.py      # Desktop GUI
```

## 📈 Your Latest Results

- **Test Accuracy: 42.33%** (8-class emotion recognition)
- **Training Time: ~43 minutes** (5 epochs)
- **Model: Custom CNN** (64x64 pixel images)
- **Classes:** angry, contempt, disgusted, fearful, happy, neutral, sad, surprised

## 🔧 Improve Performance

```bash
# Full training (50 epochs for better accuracy)
python run.py full

# Compare different model architectures
python run.py compare

# Custom experiment
python main.py  # Then call custom_experiment()
```

## 📖 Documentation

- **[Complete Usage Guide](docs/HOW_TO_RUN.md)** - Detailed instructions
- **[Project Structure](docs/PROJECT_STRUCTURE.md)** - Architecture overview
- **[Improvements Guide](docs/IMPROVEMENTS.md)** - Development notes

## 🛠️ Development

- **Main Implementation:** Use files in `improved/` directory
- **Applications:** Emotion detection apps in `app/` directory  
- **Scripts:** Utility tools in `scripts/` directory
- **Results:** Training outputs saved in `outputs/` directory

## 📋 File Organization

- **🎯 Core Files:** `main.py`, `run.py` (keep in root)
- **📱 Applications:** `app/` directory
- **🧠 ML Implementation:** `improved/` directory
- **🔧 Utility Scripts:** `scripts/` directory
- **📚 Documentation:** `docs/` directory
- **📊 Notebooks:** `notebooks/` directory
- **💾 Models & Data:** `models/`, `outputs/`, `data/`, `images/`

## 🎉 Ready to Start?

```bash
# Train your first model
python scripts/quick_start.py

# View your results
python scripts/display_results.py

# Use your trained model
python run.py app
```

---

**💡 Tip:** All scripts are now organized in dedicated directories for better code management!