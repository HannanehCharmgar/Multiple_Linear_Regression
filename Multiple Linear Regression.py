#2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

np.random.seed(42)  


n_samples = 50


area = np.random.randint(50, 300, n_samples)  
bedrooms = np.random.randint(1, 6, n_samples) 
bathrooms = np.random.randint(1, 4, n_samples)  
age = np.random.randint(0, 30, n_samples)  
distance_to_city = np.random.uniform(1, 20, n_samples)  


base_price = 100
price = (
    base_price
    + 5.5 * area
    + 80 * bedrooms
    + 60 * bathrooms
    - 3 * age
    - 15 * distance_to_city
    + np.random.normal(0, 50, n_samples) 
)

# Ensure all prices are positive
price = np.abs(price)


data = {
    'area': area,
    'bedrooms': bedrooms,
    'bathrooms': bathrooms,
    'age': age,
    'distance_to_city': distance_to_city.round(1),
    'price': price.round(0)
}

df = pd.DataFrame(data)

print("=" * 60)
print("MULTIPLE LINEAR REGRESSION - HOUSE PRICE PREDICTION")
print("=" * 60)
print("\nDataset Preview (First 10 rows):")
print(df.head(10))
print("\n" + "=" * 60)


print("\n1. DATASET INFORMATION:")
print("-" * 30)
print(f"Number of houses: {len(df)}")
print(f"Number of features: {df.shape[1] - 1}")  # Excluding price column
print("\nFeatures:")
print("- Area (m²)")
print("- Bedrooms (count)")
print("- Bathrooms (count)")
print("- Age (years)")
print("- Distance to city (km)")
print("- Price (target variable)")

print("\n2. BASIC STATISTICS:")
print("-" * 30)
print(df.describe().round(2))

print("\n3. CORRELATION MATRIX:")
print("-" * 30)
correlation_matrix = df.corr()
print(correlation_matrix['price'].sort_values(ascending=False))


X = df.drop('price', axis=1)  
y = df['price'] 

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n4. DATA SPLITTING:")
print("-" * 30)
print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


print("\n5. MODEL TRAINING:")
print("-" * 30)

# Create model
model = LinearRegression()

# Train model on scaled data
model.fit(X_train_scaled, y_train)

print("Model training completed!")


print("\n6. MODEL COEFFICIENTS:")
print("-" * 30)

# Create a DataFrame to display coefficients clearly
coefficients_df = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_,
    'Absolute_Impact': np.abs(model.coef_)
})

# Sort by absolute value of coefficients
coefficients_df = coefficients_df.sort_values('Absolute_Impact', ascending=False)

print("Feature coefficients (impact on price):")
for idx, row in coefficients_df.iterrows():
    sign = "+" if row['Coefficient'] > 0 else ""
    print(f"  {row['Feature']:20} {sign}{row['Coefficient']:7.2f}")

print(f"\nIntercept (base price): {model.intercept_:.2f}")


print("\n7. MODEL EVALUATION:")
print("-" * 30)

# Predict on training and testing sets
y_train_pred = model.predict(X_train_scaled)
y_test_pred = model.predict(X_test_scaled)

# Calculate evaluation metrics for both sets
def calculate_metrics(y_true, y_pred, set_name):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    print(f"\n{set_name} Set Metrics:")
    print(f"  Mean Squared Error (MSE):     {mse:8.2f}")
    print(f"  Root Mean Squared Error (RMSE): {rmse:8.2f}")
    print(f"  Mean Absolute Error (MAE):    {mae:8.2f}")
    print(f"  R-squared (R²):               {r2:8.4f}")
    
    return rmse, r2

# Calculate and display metrics
train_rmse, train_r2 = calculate_metrics(y_train, y_train_pred, "Training")
test_rmse, test_r2 = calculate_metrics(y_test, y_test_pred, "Testing")


print("\n8. PREDICTIONS FOR NEW HOUSES:")
print("-" * 30)

# Create sample new houses for prediction
new_houses = pd.DataFrame({
    'area': [120, 200, 80],
    'bedrooms': [3, 4, 2],
    'bathrooms': [2, 3, 1],
    'age': [5, 10, 20],
    'distance_to_city': [5.5, 15.2, 2.1]
})

print("New houses to predict:")
print(new_houses)

# Scale the new houses using the same scaler
new_houses_scaled = scaler.transform(new_houses)

# Make predictions
new_predictions = model.predict(new_houses_scaled)

print("\nPredictions:")
for i, (_, house) in enumerate(new_houses.iterrows()):
    print(f"\nHouse {i+1}:")
    print(f"  Features: {house['area']}m², {house['bedrooms']} bed, {house['bathrooms']} bath")
    print(f"  Age: {house['age']} years, Distance: {house['distance_to_city']}km")
    print(f"  Predicted Price: ${new_predictions[i]:.2f}")


print("\n9. GENERATING VISUALIZATIONS...")
print("-" * 30)

# Create figure with subplots
fig = plt.figure(figsize=(18, 12))
fig.suptitle('Multiple Linear Regression Analysis - House Price Prediction', 
             fontsize=16, fontweight='bold')

# Subplot 1: Correlation Heatmap
plt.subplot(2, 3, 1)
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Feature Correlation Matrix', fontsize=12, pad=20)

# Subplot 2: Feature Importance
plt.subplot(2, 3, 2)
colors = plt.cm.Set3(np.arange(len(coefficients_df)))
bars = plt.barh(coefficients_df['Feature'], coefficients_df['Absolute_Impact'], color=colors)
plt.xlabel('Absolute Coefficient Value')
plt.title('Feature Importance (Absolute Coefficients)', fontsize=12, pad=20)
plt.gca().invert_yaxis()

# Add coefficient values on bars
for bar, coeff in zip(bars, coefficients_df['Coefficient']):
    plt.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
             f'{coeff:+.2f}', va='center', fontsize=9)

# Subplot 3: Actual vs Predicted (Training)
plt.subplot(2, 3, 3)
plt.scatter(y_train, y_train_pred, alpha=0.6, s=50)
plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 
         'r--', lw=2, label='Perfect Prediction')
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title(f'Training Set\nR² = {train_r2:.4f}', fontsize=12, pad=20)
plt.legend()
plt.grid(True, alpha=0.3)

# Subplot 4: Actual vs Predicted (Testing)
plt.subplot(2, 3, 4)
plt.scatter(y_test, y_test_pred, alpha=0.6, s=50, color='green')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
         'r--', lw=2, label='Perfect Prediction')
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title(f'Testing Set\nR² = {test_r2:.4f}', fontsize=12, pad=20)
plt.legend()
plt.grid(True, alpha=0.3)

# Subplot 5: Residuals Plot
plt.subplot(2, 3, 5)
residuals = y_test - y_test_pred
plt.scatter(y_test_pred, residuals, alpha=0.6, s=50, color='purple')
plt.axhline(y=0, color='red', linestyle='--', linewidth=2)
plt.xlabel('Predicted Price')
plt.ylabel('Residuals (Actual - Predicted)')
plt.title('Residuals Plot\n(Homoscedasticity Check)', fontsize=12, pad=20)
plt.grid(True, alpha=0.3)

# Subplot 6: Error Distribution
plt.subplot(2, 3, 6)
error_percentage = ((y_test - y_test_pred) / y_test) * 100
plt.hist(error_percentage, bins=15, edgecolor='black', alpha=0.7, color='orange')
plt.axvline(x=0, color='red', linestyle='--', linewidth=2)
plt.xlabel('Prediction Error (%)')
plt.ylabel('Frequency')
plt.title('Distribution of Prediction Errors', fontsize=12, pad=20)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


print("\n10. ADDITIONAL ANALYSIS:")
print("-" * 30)

# Create comparison DataFrame
comparison_df = pd.DataFrame({
    'Actual_Price': y_test.values,
    'Predicted_Price': y_test_pred.round(2),
    'Difference': (y_test.values - y_test_pred).round(2),
    'Error_Percent': ((y_test.values - y_test_pred) / y_test.values * 100).round(2)
})

print("\nTesting Set Predictions Comparison:")
print(comparison_df.head(10))

print(f"\nModel Equation:")
print("Price = Intercept + Σ(Coefficient_i × Feature_i)")
print(f"\nPrice = {model.intercept_:.2f}", end="")
for i, (feature, coeff) in enumerate(zip(X.columns, model.coef_)):
    sign = " + " if coeff >= 0 else " - "
    print(f"{sign}{abs(coeff):.2f}×{feature}", end="")
print()

print("\n" + "=" * 60)
print("ANALYSIS COMPLETE!")
print("=" * 60)