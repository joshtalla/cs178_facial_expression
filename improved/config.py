# Configuration file for Emotion Recognition Project

import os
from dataclasses import dataclass, field
from typing import Tuple, Dict, Any, List

@dataclass
class DataConfig:
    """Data-related configuration"""
    csv_path: str = "data/legend.csv"
    image_dir: str = "images"
    target_size: Tuple[int, int] = (64, 64)
    
    # Data augmentation settings
    augment_minority_classes: bool = True
    min_samples_per_class: int = 300
    augmentation_probability: float = 0.5
    rotation_range: Tuple[float, float] = (-15, 15)
    brightness_range: Tuple[float, float] = (0.8, 1.2)
    contrast_range: Tuple[float, float] = (0.8, 1.2)
    
    # Data splitting
    test_size: float = 0.2
    val_size: float = 0.2
    random_state: int = 42
    
    # Preprocessing
    enable_face_detection: bool = True
    normalize_pixels: bool = True

@dataclass  
class ModelConfig:
    """Model architecture configuration"""
    model_type: str = "custom"  # "custom" or "transfer"
    
    # Custom CNN settings
    conv_blocks: int = 4
    initial_filters: int = 32
    filter_multiplier: int = 2
    kernel_size: Tuple[int, int] = (3, 3)
    pool_size: Tuple[int, int] = (2, 2)
    
    # Dense layer settings
    dense_units: List[int] = field(default_factory=lambda: [512, 256])
    dropout_rates: List[float] = field(default_factory=lambda: [0.5, 0.3])
    
    # Regularization
    use_batch_norm: bool = True
    use_global_avg_pooling: bool = True
    
    # Transfer learning settings
    base_model: str = "efficientnet"  # "efficientnet", "resnet50v2"
    freeze_base: bool = True
    fine_tune_epochs: int = 20
    fine_tune_lr: float = 1e-5

@dataclass
class TrainingConfig:
    """Training configuration"""
    epochs: int = 50
    batch_size: int = 32
    learning_rate: float = 0.001
    optimizer: str = "adam"  # "adam", "adamw", "sgd"
    
    # Learning rate scheduling
    use_lr_scheduler: bool = True
    lr_patience: int = 5
    lr_factor: float = 0.5
    min_lr: float = 1e-7
    
    # Early stopping
    use_early_stopping: bool = True
    early_stopping_patience: int = 10
    early_stopping_monitor: str = "val_loss"
    
    # Class balancing
    use_class_weights: bool = True
    
    # Callbacks
    save_best_model: bool = True
    model_checkpoint_monitor: str = "val_accuracy"

@dataclass
class EvaluationConfig:
    """Evaluation configuration"""
    metrics: List[str] = field(default_factory=lambda: ['accuracy', 'precision', 'recall', 'f1_score'])
    
    # Visualization settings
    plot_confusion_matrix: bool = True
    plot_roc_curves: bool = True
    plot_precision_recall: bool = True
    plot_training_history: bool = True
    
    # Analysis settings
    confidence_threshold: float = 0.6
    show_misclassified_samples: bool = True
    max_samples_to_show: int = 10

@dataclass
class ProjectConfig:
    """Main project configuration"""
    project_name: str = "emotion_recognition"
    random_seed: int = 42
    
    # Paths
    output_dir: str = "outputs"
    model_save_dir: str = "models"
    logs_dir: str = "logs"
    
    # Logging
    log_level: str = "INFO"
    save_logs: bool = True
    
    # Hardware
    use_gpu: bool = True
    gpu_memory_growth: bool = True
    
    # Reproducibility
    set_random_seeds: bool = True
    
    def __post_init__(self):
        # Create directories if they don't exist
        for dir_path in [self.output_dir, self.model_save_dir, self.logs_dir]:
            os.makedirs(dir_path, exist_ok=True)

# Create default configuration instances
data_config = DataConfig()
model_config = ModelConfig()
training_config = TrainingConfig()
evaluation_config = EvaluationConfig()
project_config = ProjectConfig()

# Configuration dictionary for easy access
CONFIG = {
    'data': data_config,
    'model': model_config,
    'training': training_config,
    'evaluation': evaluation_config,
    'project': project_config
}

def get_config() -> Dict[str, Any]:
    """Get the complete configuration dictionary"""
    return CONFIG

def update_config(section: str, **kwargs):
    """Update configuration values"""
    if section in CONFIG:
        config_obj = CONFIG[section]
        for key, value in kwargs.items():
            if hasattr(config_obj, key):
                setattr(config_obj, key, value)
            else:
                print(f"Warning: {key} is not a valid configuration parameter for {section}")
    else:
        print(f"Warning: {section} is not a valid configuration section")

def print_config():
    """Print the current configuration"""
    print("=" * 60)
    print("CURRENT CONFIGURATION")
    print("=" * 60)
    
    for section_name, config_obj in CONFIG.items():
        print(f"\\n[{section_name.upper()}]")
        for field, value in config_obj.__dict__.items():
            print(f"  {field}: {value}")

def save_config_to_file(filepath: str):
    """Save configuration to a file"""
    import json
    from dataclasses import asdict
    
    config_dict = {}
    for section_name, config_obj in CONFIG.items():
        config_dict[section_name] = asdict(config_obj)
    
    with open(filepath, 'w') as f:
        json.dump(config_dict, f, indent=2)
    
    print(f"Configuration saved to {filepath}")

def load_config_from_file(filepath: str):
    """Load configuration from a file"""
    import json
    
    with open(filepath, 'r') as f:
        config_dict = json.load(f)
    
    for section_name, section_config in config_dict.items():
        if section_name in CONFIG:
            config_obj = CONFIG[section_name]
            for key, value in section_config.items():
                if hasattr(config_obj, key):
                    setattr(config_obj, key, value)
    
    print(f"Configuration loaded from {filepath}")

# Environment-specific configurations
def get_development_config():
    """Get configuration for development environment"""
    config = get_config()
    
    # Reduce epochs for faster development
    config['training'].epochs = 5
    config['training'].batch_size = 16
    config['data'].min_samples_per_class = 100
    
    return config

def get_production_config():
    """Get configuration for production environment"""
    config = get_config()
    
    # More robust settings for production
    config['training'].epochs = 100
    config['training'].batch_size = 64
    config['training'].early_stopping_patience = 15
    config['data'].min_samples_per_class = 500
    
    return config

def get_experiment_config(experiment_name: str):
    """Get configuration for specific experiments"""
    config = get_config()
    
    if experiment_name == "transfer_learning":
        config['model'].model_type = "transfer"
        config['model'].base_model = "efficientnet"
        config['training'].learning_rate = 0.0001
        config['training'].epochs = 30
        
    elif experiment_name == "data_augmentation":
        config['data'].augment_minority_classes = True
        config['data'].min_samples_per_class = 800
        config['data'].augmentation_probability = 0.7
        
    elif experiment_name == "large_model":
        config['model'].conv_blocks = 5
        config['model'].initial_filters = 64
        config['model'].dense_units = [1024, 512, 256]
        config['training'].batch_size = 16  # Smaller batch for larger model
        
    return config