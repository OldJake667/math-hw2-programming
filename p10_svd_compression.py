import numpy as np

rng = np.random.default_rng(0)

if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m, n = 200, 300
    x = np.linspace(-2 * np.pi, 2 * np.pi, n)
    y = np.linspace(-np.pi, np.pi, m)
    A = np.zeros((m, n))
    for i in range(m):
        for j in range(n):
            A[i, j] = np.sin(x[j]) * np.cos(y[i]) + x[j] / 10
    A += rng.normal(0, 0.08, size=(m, n))

    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    norm_2 = np.linalg.norm(A, 2)
    norm_F_squared = np.linalg.norm(A, "fro") ** 2
    assert np.isclose(norm_2, s[0])
    assert np.isclose(norm_F_squared, np.sum(s**2))

    print("\n k   ||A - A_k||_F    tail norm    storage")

    fig, axes = plt.subplots(2, 3, figsize=(11, 5.5), layout="constrained")
    original, *panels, spectrum = axes.flat
    vmin, vmax = A.min(), A.max()
    original.imshow(A, cmap="gray", vmin=vmin, vmax=vmax)
    original.set_title("Original")
    original.set_axis_off()

    for k, ax in zip((1, 5, 20, 50), panels):
        A_k = U[:, :k] @ np.diag(s[:k]) @ Vt[:k]
        error = np.linalg.norm(A - A_k, "fro")
        tail = np.sqrt(np.sum(s[k:] ** 2))
        storage = k * (m + n + 1) / (m * n)
        assert np.isclose(error, tail)
        print(f"{k:2d} {error:15.4f} {tail:12.4f} {storage:10.2%}")

        ax.imshow(A_k, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(f"Rank {k} · {storage:.1%} storage")
        ax.set_axis_off()

    # The values drop from about 77 to 2.5 after the second term.
    # Two terms make up the clean image, so the slow tail mainly captures noise.
    spectrum.semilogy(np.arange(1, len(s) + 1), s, color="#214d72", linewidth=2)
    spectrum.set(title="Singular values", xlabel="Index", ylabel=r"$\sigma_i$",
                 xticks=[1, 50, 100, 150, 200])
    spectrum.grid(alpha=0.22)
    fig.savefig("p10_svd_compression.png")
    plt.close(fig)
