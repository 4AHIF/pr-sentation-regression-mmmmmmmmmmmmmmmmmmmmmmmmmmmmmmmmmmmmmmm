import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_regression

def run_demo():
    print("="*50)
    print("LIVE-DEMO: REGULARISIERUNG (RIDGE & LASSO)")
    print("="*50)
    
    # 1. Daten generieren
    print("\n[1/3] Generiere hochdimensionalen Datensatz...")
    # 100 Proben, 50 Merkmale, aber nur 10 sind wirklich wichtig (informativ)
    X, y = make_regression(n_samples=100, n_features=50, n_informative=10, noise=15.0, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"-> Training mit {X_train.shape[0]} Beispielen und {X_train.shape[1]} Features.")

    # 2. Modelle trainieren
    print("\n[2/3] Trainiere Modelle...")
    
    # Normale Regression (keine Strafe)
    lr = LinearRegression().fit(X_train, y_train)
    
    # Ridge (L2 - Schrumpfung)
    ridge = Ridge(alpha=10.0).fit(X_train, y_train)
    
    # Lasso (L1 - Feature Selection)
    lasso = Lasso(alpha=1.0).fit(X_train, y_train)

    # 3. Ergebnisse bewerten
    print("\n[3/3] ERGEBNISSE (R²-Score):")
    print("-" * 30)
    print(f"Lineare Regression: {lr.score(X_test, y_test):.4f} (Gefahr von Overfitting)")
    print(f"Ridge Regression:    {ridge.score(X_test, y_test):.4f}")
    print(f"Lasso Regression:    {lasso.score(X_test, y_test):.4f}")
    print("-" * 30)

    # Feature Selection Check
    n_zeros = np.sum(lasso.coef_ == 0)
    print(f"\nLasso hat {n_zeros} von {X.shape[1]} Features komplett auf 0 gesetzt!")
    print("\nDemo beendet. Viel Erfolg bei der Präsentation!")

if __name__ == "__main__":
    run_demo()
