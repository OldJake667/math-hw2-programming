import numpy as np

rng = np.random.default_rng(0)

if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C = np.array([[3.0, 1.5], [1.5, 1.0]])
    X = rng.multivariate_normal([2, -1], C, size=500)
    mean = X.mean(axis=0)
    centered = X - mean
    S = centered.T @ centered / len(X)

    lam, Q = np.linalg.eigh(S)
    lam, Q = lam[::-1], Q[:, ::-1]
    _, s, Vt = np.linalg.svd(centered, full_matrices=False)
    # A principal direction can have either sign.
    assert np.allclose(np.abs(np.sum(Q * Vt.T, axis=0)), 1)
    assert np.allclose(lam, s**2 / len(X))

    _, Q_C = np.linalg.eigh(C)
    cosines = np.abs(np.sum(Q * Q_C[:, ::-1], axis=0))
    angles = np.degrees(np.arccos(np.clip(cosines, 0, 1)))
    explained = lam[0] / np.sum(lam)
    print("Angle to each population direction (degrees):", np.round(angles, 3))
    print(f"Variance explained by PC1 = {explained:.2%}")

    q1 = Q[:, 0]
    P = np.outer(q1, q1)
    projected = centered @ P + mean
    error = np.sum((X - projected) ** 2) / len(X)
    assert np.isclose(error, lam[1])
    print(f"Average reconstruction error = {error:.6f}")
    print(f"Second eigenvalue = {lam[1]:.6f}")

    X10 = rng.normal(size=(500, 2)) @ rng.normal(size=(2, 10))
    X10 += 0.05 * rng.normal(size=(500, 10))
    centered10 = X10 - X10.mean(axis=0)
    S10 = centered10.T @ centered10 / len(X10)
    lam10, _ = np.linalg.eigh(S10)
    lam10 = lam10[::-1]
    explained10 = np.sum(lam10[:2]) / np.sum(lam10)
    print(f"First two directions in 10D explain {explained10:.2%} of the variance.")

    fig, (data_ax, projected_ax, spectrum) = plt.subplots(
        1, 3, figsize=(12, 3.4), layout="constrained"
    )
    projected_ax.sharex(data_ax)
    projected_ax.sharey(data_ax)

    data_ax.scatter(X[:, 0], X[:, 1], s=9, alpha=0.32)
    for i in range(2):
        step = np.sqrt(lam[i]) * Q[:, i]
        tip = mean + step
        data_ax.annotate("", xy=tip, xytext=mean, arrowprops={"arrowstyle": "->"})
        data_ax.annotate(f"PC{i + 1}", xy=tip, xytext=(5, 5), textcoords="offset points")
    data_ax.set(title="Principal directions", xlabel=r"$x_1$", ylabel=r"$x_2$")

    projected_ax.scatter(X[:, 0], X[:, 1], s=9, alpha=0.2)
    projected_ax.scatter(projected[:, 0], projected[:, 1], s=10, alpha=0.45)
    projected_ax.set(title="Projection onto PC1", xlabel=r"$x_1$")
    for ax in (data_ax, projected_ax):
        ax.set_aspect("equal", adjustable="box")

    # The gap after the second eigenvalue shows the points lie close to a plane.
    indices = np.arange(1, len(lam10) + 1)
    spectrum.semilogy(indices, lam10, "o-")
    spectrum.set(title="Covariance spectrum in 10D", xlabel="Component",
                 ylabel="Eigenvalue", xticks=indices)
    spectrum.set_box_aspect(0.58)
    fig.savefig("p11_pca.png")
    plt.close(fig)
