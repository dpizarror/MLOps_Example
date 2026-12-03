
from pathlib import Path

import numpy as np
import pandas as pd


def generate_policy_data(
    n_samples: int = 5000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Genera datos sintéticos de clientes y renovación de pólizas."""

    rng = np.random.default_rng(random_state)

    age = rng.integers(18, 80, n_samples)
    tenure_years = rng.integers(0, 15, n_samples)
    annual_premium = rng.normal(1200, 350, n_samples).clip(300, 3000)
    claims_last_year = rng.poisson(0.7, n_samples)
    payment_delays = rng.poisson(0.5, n_samples)
    customer_satisfaction = rng.integers(1, 6, n_samples)
    previous_renewals = rng.integers(0, 10, n_samples)

    # Probabilidad de renovación basada en variables de negocio.
    score = (
        1.2
        + 0.035 * tenure_years
        + 0.35 * customer_satisfaction
        + 0.12 * previous_renewals
        - 0.0008 * annual_premium
        - 0.45 * claims_last_year
        - 0.55 * payment_delays
    )

    probability = 1 / (1 + np.exp(-score))
    renewed = rng.binomial(1, probability)

    return pd.DataFrame(
        {
            "age": age,
            "tenure_years": tenure_years,
            "annual_premium": annual_premium.round(2),
            "claims_last_year": claims_last_year,
            "payment_delays": payment_delays,
            "customer_satisfaction": customer_satisfaction,
            "previous_renewals": previous_renewals,
            "renewed": renewed,
        }
    )


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    output_path = project_root / "data" / "policies.csv"

    df = generate_policy_data()
    df.to_csv(output_path, index=False)

    print(f"Dataset generado: {output_path}")
    print(f"Registros: {len(df)}")
    print("\nDistribución de la variable objetivo:")
    print(df["renewed"].value_counts(normalize=True).round(3))
    print("\nPrimeros registros:")
    print(df.head())
