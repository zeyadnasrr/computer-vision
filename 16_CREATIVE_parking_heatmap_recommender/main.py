import numpy as np
import matplotlib.pyplot as plt


def plot_availability_heatmap(occupancy_matrix: np.ndarray, out_path: str = "parking_heatmap.png") -> None:
    availability = 1.0 - occupancy_matrix
    plt.figure(figsize=(8, 4))
    plt.imshow(availability, cmap="YlGn", aspect="auto", vmin=0, vmax=1)
    plt.colorbar(label="Probability Spot is Free")
    plt.xlabel("Hour of Day")
    plt.ylabel("Parking Bay ID")
    plt.title("Campus Parking Availability Heatmap")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved heatmap to {out_path}")


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    sample_occ = np.clip(rng.normal(0.65, 0.25, size=(10, 24)), 0, 1)
    plot_availability_heatmap(sample_occ)
