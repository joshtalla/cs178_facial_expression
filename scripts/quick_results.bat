@echo off
cd /d "%~dp0\.."
echo 🎯 Your Latest Training Results
echo ================================
python -c "import numpy as np; h=np.load('outputs/experiment_20251010_145932/training_history.npz'); print('Final Validation Accuracy:', f'{h[\"val_accuracy\"][-1]:.4f}'); e=np.load('outputs/experiment_20251010_145932/evaluation_results.npz'); print('Test Accuracy:', f'{e[\"test_accuracy\"]:.4f}'); print('Macro F1-Score:', f'{e[\"test_f1\"]:.4f}')"
echo.
echo 💡 For detailed results, run: python scripts/view_results.py
pause