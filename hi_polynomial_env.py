import numpy as np

class DGAHealthPolynomial:
    """Simula o polinômio que calcula o Índice de Saúde H em função dos gases dissolvidos (ppm)."""
    @staticmethod
    def calculate_health(h2, ch4, c2h6, c2h4, c2h2):
        # Exemplo de fórmula polinomial ponderada para cálculo de saúde H em [1.0, 5.0]
        score = 1.0 + (0.005 * h2 + 0.01 * ch4 + 0.015 * c2h6 + 0.03 * c2h4 + 0.1 * c2h2)
        return float(np.clip(score, 1.0, 5.0))