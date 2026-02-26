import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error

def mean_absolute_percentage_error(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100

def evaluate_model(model, X_test, y_test, scaler, forecast_horizon=24):
    predictions = model.predict(X_test)

    # Inverse transform
    def inverse(arr):
        return scaler.inverse_transform(arr.reshape(-1, 1)).flatten()

    pred_inv = inverse(predictions.flatten())
    true_inv = inverse(y_test.flatten())

    mae  = mean_absolute_error(true_inv, pred_inv)
    rmse = np.sqrt(mean_squared_error(true_inv, pred_inv))
    mape = mean_absolute_percentage_error(true_inv, pred_inv)

    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAPE: {mape:.2f}%")

    # Create output folders if they don't exist
    os.makedirs('../outputs/plots', exist_ok=True)

    # Save metrics
    with open('../outputs/metrics.txt', 'w') as f:
        f.write(f"MAE: {mae:.2f}\nRMSE: {rmse:.2f}\nMAPE: {mape:.2f}%\n")

    # Plot actual vs predicted
    plt.figure(figsize=(14, 5))
    plt.plot(true_inv[:200], label='Actual')
    plt.plot(pred_inv[:200], label='Predicted')
    plt.title('Actual vs Predicted Energy Consumption')
    plt.xlabel('Time Steps')
    plt.ylabel('Global Active Power (kW)')
    plt.legend()
    plt.tight_layout()
    plt.savefig('../outputs/plots/actual_vs_predicted.png')
    plt.show()

    # Residual analysis
    residuals = true_inv - pred_inv
    plt.figure(figsize=(14, 4))
    plt.plot(residuals[:200])
    plt.axhline(0, color='red', linestyle='--')
    plt.title('Residual Analysis')
    plt.xlabel('Time Steps')
    plt.ylabel('Error')
    plt.tight_layout()
    plt.savefig('../outputs/plots/residuals.png')
    plt.show()