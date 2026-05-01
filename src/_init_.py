"""
House Price Prediction - Source Package
Modular ML Pipeline for Real Estate Price Prediction
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__description__ = "Complete ML pipeline for house price prediction"

# Import key classes and functions
from .data_preprocessing import DataPreprocessor
from .model_training import ModelTrainer
from .visualization import Visualizer

__all__ = ["DataPreprocessor", "ModelTrainer", "Visualizer"]