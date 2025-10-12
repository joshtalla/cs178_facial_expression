# Emotion Facial Recognition - Optimized & Organized

A high-performance machine learning project for facial emotion classification achieving **83.30% accuracy** with a clean, organized codebase.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Quick training (5 epochs - for testing)
python scripts/training.py --quick

# 3. Full training (100 epochs - for best results)
python scripts/training.py --full

# 4. View training results
python scripts/results.py
```

## Multiple Ways to Run

### Command Line Interface
```bash
# Training
python scripts/training.py --quick       # Quick 5-epoch training
python scripts/training.py --full       # Full 100-epoch training
python scripts/training.py --interactive # Interactive training menu

# Results
python scripts/results.py --quick       # Quick results summary
python scripts/results.py --detailed    # Detailed analysis
python scripts/results.py --interactive # Interactive results menu

# Applications
python run.py --desktop-app     # Launch desktop GUI
python run.py --streamlit-app   # Launch web interface
```

### Direct Scripts
```bash
python scripts/training.py     # Training with interactive menu
python scripts/results.py      # Results with quick summary
python scripts/launcher.py     # Main menu for all functions
```

## Performance Achievement

**Major Success**: Improved accuracy from **42.33%** to **83.30%** (96% improvement!)

| Metric | Before | After | Improvement |
|--------|--------|-------|-------------|
| **Accuracy** | 42.33% | 83.30% | +96% |
| **Training Method** | Basic | 100-epoch with early stopping | Optimized |
| **Architecture** | Poor CNN-RNN | Enhanced CNN + BatchNorm | Modern |
| **Organization** | Scattered files | Clean structure | Professional |

## Organized Project Structure

```
Emotion_Facial_Recognition/
├── 📁 app/                  # Application interfaces
│   ├── desktop_app.py       # Desktop GUI application  
│   ├── streamlit_app.py     # Web-based interface
│   └── emotion_detector.py  # Core detection module
├── 📁 data/                 # Dataset files
│   ├── 500_picts_satz.csv   # Image metadata
│   └── legend.csv           # Emotion class mappings
├── 📁 docs/                 # All documentation
│   ├── HOW_TO_RUN.md        # Usage instructions
│   ├── IMPROVEMENTS.md      # Enhancement history
│   ├── PROJECT_STRUCTURE.md # Structure guide
│   └── FINAL_ORGANIZATION.md # Organization summary
├── 📁 improved/             # Core ML implementation
│   ├── train_emotion_model.py # Main training pipeline
│   ├── config.py            # Configuration management
│   ├── improved_model.py    # CNN architecture
│   └── model_evaluation.py  # Evaluation tools
├── 📁 models/               # Trained models
│   ├── emotion_model_best.h5   # Best performing model (83.30%)
│   └── emotion_model_final.h5  # Final training result
├── 📁 notebooks/            # Jupyter notebooks
│   ├── improved_emotion_analysis.ipynb
│   └── data_observation.ipynb
├── 📁 outputs/              # Training results
│   └── [timestamped experiments] # Metrics, plots, logs
├── 📁 scripts/              # Utility scripts
│   ├── training.py          # Unified training script (quick/full/production)
│   ├── results.py           # Unified results viewer and analysis
│   └── launcher.py          # Main menu launcher for all functions
├── 📁 original/             # Legacy code (reference only)
├── 📁 images/               # Raw facial image data
├── main.py                  # Primary entry point
├── run.py                   # Command-line interface
└── requirements.txt         # Dependencies
```

## Usage Examples

### Development Training (5 epochs)
```python
# Quick testing - runs in ~5 minutes
python scripts/training.py --quick
# or
python scripts/training.py  # Interactive menu
```

### Production Training (100 epochs)
```python
# Best results - achieves 83.30% accuracy
python scripts/training.py --full
# or  
python main.py --full  # Alternative method
```

### View Training Results
```python
# Display comprehensive results and metrics
python scripts/results.py
# or detailed analysis
python scripts/results.py --detailed
```

### Launch Applications
```python
# Desktop GUI application
python run.py --desktop-app

# Web-based Streamlit interface
python run.py --streamlit-app
```

### Interactive Menus
```python
# Training menu with options
python scripts/training.py --interactive

# Results menu with analysis tools
python scripts/results.py --interactive

# Main launcher menu
python scripts/launcher.py
```

## Training Results & Performance

### Latest Achievement (83.30% Accuracy)
- **Training Data**: ~13,690 facial images with augmentation
- **Architecture**: Enhanced CNN with batch normalization and dropout
- **Training Time**: 100 epochs with early stopping
- **Validation**: Comprehensive cross-validation with detailed metrics

### Key Improvements Implemented:
- **Organized Codebase**: Clean directory structure with logical file organization
- **Multiple Execution Methods**: Various ways to run training and view results  
- **Enhanced CNN Architecture**: Modern design with batch normalization
- **Smart Data Augmentation**: Rotation, brightness, contrast adjustments
- **Class Weight Balancing**: Handles imbalanced emotion classes
- **Early Stopping**: Prevents overfitting, optimizes training time
- **Comprehensive Evaluation**: Detailed metrics, confusion matrices, ROC curves

## Configuration & Customization

### Easy Configuration
Customize training parameters in `improved/config.py`:

```python
# Image Processing
target_size = (64, 64)              # Input image dimensions
min_samples_per_class = 300         # Data balancing threshold

# Model Architecture  
model_type = "custom"               # "custom" CNN or "transfer" learning
use_batch_norm = True               # Batch normalization layers
dropout_rate = 0.5                  # Dropout for regularization

# Training Parameters
epochs = 100                        # Maximum training epochs (with early stopping)
batch_size = 32                     # Training batch size
learning_rate = 0.001              # Initial learning rate
use_class_weights = True           # Handle imbalanced classes
```

### Advanced Options
- **Early Stopping**: Automatic training termination when validation improves
- **Learning Rate Scheduling**: Adaptive learning rate reduction  
- **Data Augmentation**: Configurable image transformations
- **Transfer Learning**: Pre-trained model fine-tuning option

## Emotion Classes (8 Categories)

The model classifies facial expressions into these standardized emotion categories:

| Emotion | Description | Training Samples |
|---------|-------------|------------------|
| **Happy** | Joy, happiness, positive expressions | ~2,000+ |
| **Sad** | Sadness, melancholy, sorrow | ~1,500+ |  
| **Angry** | Anger, rage, frustration | ~1,200+ |
| **Surprised** | Surprise, shock, amazement | ~1,100+ |
| **Fearful** | Fear, anxiety, worry | ~1,000+ |
| **Disgusted** | Disgust, revulsion, distaste | ~900+ |
| **Neutral** | Calm, expressionless, baseline | ~6,000+ |
| **Contempt** | Contempt, disdain, scorn | ~100+ |

*Note: Class weights are automatically applied to handle the imbalanced distribution.*

## Comprehensive Evaluation & Results

### Automated Analysis Output:
- **Accuracy Metrics**: Overall and per-class accuracy scores
- **Confusion Matrices**: Visual representation of prediction accuracy
- **ROC Curves**: Multi-class receiver operating characteristic analysis  
- **Training Plots**: Loss and accuracy curves over epochs
- **Detailed Reports**: Classification reports with precision, recall, F1-scores
- **Results Storage**: All outputs saved with timestamps in `outputs/` directory

### Results Viewing:
```bash
# View latest training results
python scripts/results.py

# Detailed analysis with plots
python scripts/results.py --detailed

# Interactive results browser
python scripts/results.py --interactive
```

### Output Location:
All training results are automatically saved to `outputs/experiment_[timestamp]/` containing:
- Training metrics (.npz files)
- Model checkpoints (.h5 files)  
- Visualization plots (.png files)
- Detailed logs and reports

## 🔬 Data Quality Fixes

### Original Problems:
- Inconsistent emotion labels (happiness vs HAPPINESS)
- Severe class imbalance (6,717 neutral vs 8 fear samples)
- No data augmentation

### Solutions Implemented:
- Standardized emotion mapping with consistent labels
- Intelligent data augmentation (rotation, brightness, contrast)
- Class weights for proper imbalanced data handling
- Face detection and cropping for better features

## 🏗️ Architecture Improvements

### Original Issues:
- Problematic CNN-RNN hybrid for static images
- No batch normalization or modern regularization
- Poor learning rate management

### Modern Solutions:
- Proper CNN architecture with batch normalization
- Transfer learning option with EfficientNet
- Advanced regularization (dropout, weight decay)
- Learning rate scheduling and early stopping

## Documentation & Resources

### Complete Documentation Available:
- **`docs/HOW_TO_RUN.md`** - Detailed usage instructions and troubleshooting
- **`docs/IMPROVEMENTS.md`** - Technical improvement explanations  
- **`docs/PROJECT_STRUCTURE.md`** - Complete project organization guide
- **`docs/FINAL_ORGANIZATION.md`** - Organization summary and achievements
- **`improved/config.py`** - All configuration options with documentation

### Example Notebooks:
- **`notebooks/improved_emotion_analysis.ipynb`** - Complete analysis workflow
- **`notebooks/data_observation.ipynb`** - Dataset exploration and insights

### Application Interfaces:
- **Desktop App**: `app/desktop_app.py` - Tkinter-based GUI application
- **Web App**: `app/streamlit_app.py` - Browser-based interface  
- **Detection Module**: `app/emotion_detector.py` - Core detection functionality

## Development Workflow

### Quick Development Cycle:
1. **Test Changes**: `python scripts/training.py --quick` (5-epoch quick test)
2. **Modify Config**: Edit settings in `improved/config.py`  
3. **Full Training**: `python scripts/training.py --full` (production training)
4. **View Results**: `python scripts/results.py --detailed`
5. **Deploy Model**: Use saved models from `models/` directory

### Research & Experimentation:
1. **Explore Data**: Use notebooks in `notebooks/` directory
2. **Modify Architecture**: Edit `improved/improved_model.py`
3. **Custom Training**: Run `improved/train_emotion_model.py` directly
4. **Analyze Results**: Check detailed outputs in `outputs/` directory

### Application Development:
1. **Desktop App**: Modify `app/desktop_app.py` for GUI features
2. **Web Interface**: Enhance `app/streamlit_app.py` for web deployment
- **Core Detection**: Extend `app/emotion_detector.py` for new functionality

## Requirements & Installation

### System Requirements:
- **Python**: 3.8+ (3.9+ recommended)
- **Memory**: 4GB+ RAM (8GB+ for large datasets)
- **Storage**: 2GB+ free space for models and outputs
- **GPU**: Optional but recommended for faster training

### Installation Steps:
```bash
# 1. Clone the repository
git clone https://github.com/joshtalla/Emotion_Facial_Recognition.git
cd Emotion_Facial_Recognition

# 2. Install dependencies  
pip install -r requirements.txt

# 3. Verify installation
python run.py --help

# 4. Run quick test
python main.py
```

### Core Dependencies:
- **TensorFlow** 2.x - Deep learning framework
- **OpenCV** - Computer vision and image processing
- **scikit-learn** - Machine learning utilities  
- **pandas** - Data manipulation and analysis
- **matplotlib**, **seaborn** - Visualization libraries
- **numpy** - Numerical computing

### Optional Dependencies:
- **Streamlit** - Web application framework (for web interface)
- **tkinter** - GUI toolkit (usually included with Python)

## Next Steps & Future Development

### Immediate Actions:
1. **Try the Quick Start**: Run `python scripts/training.py --quick` to see the improvements
2. **Achieve Best Results**: Use `python scripts/training.py --full` for 83.30% accuracy  
3. **Explore Results**: Run `python scripts/results.py --detailed` to analyze performance
4. **Test Applications**: Launch GUI with `python run.py --desktop-app`

### Potential Enhancements:
1. **Real-time Processing**: Optimize for live webcam emotion detection
2. **Mobile Deployment**: Create mobile app versions  
3. **Web Deployment**: Deploy Streamlit app to cloud platforms
4. **Model Improvements**: Experiment with transformer architectures
5. **Dataset Expansion**: Add more diverse facial images
6. **Feature Engineering**: Implement facial landmark detection

### Production Deployment:
1. **Model Export**: Use trained models in `models/` directory
2. **API Development**: Create REST API for emotion detection service
3. **Performance Optimization**: Implement model quantization for faster inference
4. **Monitoring**: Add logging and performance tracking for production use

---

## Project Status: **FULLY OPTIMIZED & ORGANIZED**

**Performance**: 83.30% accuracy achieved (96% improvement)  
**Organization**: Clean, professional directory structure  
**Accessibility**: Multiple ways to run and interact with the system  
**Documentation**: Comprehensive guides and examples  
**Applications**: Desktop and web interfaces ready to use

**Ready for production use and further development!**

---

*This project demonstrates modern machine learning best practices with clean code organization, comprehensive documentation, and outstanding performance results.*
