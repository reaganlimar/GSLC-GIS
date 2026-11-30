from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

stations = pd.DataFrame({
    "Stasiun": [f"S{i:02d}" for i in range(1, 13)],
    "X": [1, 2, 3, 4, 4, 5, 6, 6, 7, 8, 9, 9],
    "Y": [2, 5, 8, 3, 6, 5, 2, 8, 4, 6, 3, 9],
    "PM25": [25, 32, 28, 48, 55, 65, 52, 42, 78, 70, 58, 35],
    "Lahan": ["Ruang terbuka hijau", "Permukiman", "Ruang terbuka hijau", "Perdagangan",
              "Transportasi", "Industri", "Transportasi", "Permukiman", "Industri",
              "Industri", "Perdagangan", "Permukiman"],
})

XY = stations[["X", "Y"]].to_numpy(float)
Z = stations["PM25"].to_numpy(float)
LABELS = stations["Stasiun"].tolist()
STEP = 0.05


def distances(a, b):
    return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))


def idw(xy, z, targets, power=2):
    d = distances(targets, xy)
    exact = d < 1e-12
    w = 1.0 / np.where(exact, 1.0, d) ** power
    w = np.where(exact.any(1, keepdims=True), exact.astype(float), w)
    return (w / w.sum(1, keepdims=True)) @ z


def nearest_neighbor(xy, z, targets):
    return z[distances(targets, xy).argmin(1)]


def thin_plate_spline(xy, z, targets):
    def kernel(r):
        return np.where(r > 0, r ** 2 * np.log(np.where(r > 0, r, 1.0)), 0.0)

    n = len(xy)
    P = np.hstack([np.ones((n, 1)), xy])
    A = np.zeros((n + 3, n + 3))
    A[:n, :n] = kernel(distances(xy, xy))
    A[:n, n:] = P
    A[n:, :n] = P.T
    rhs = np.vstack([z.reshape(n, -1), np.zeros((3, z.reshape(n, -1).shape[1]))])
    coef = np.linalg.solve(A, rhs)
    Pt = np.hstack([np.ones((len(targets), 1)), targets])
    out = kernel(distances(targets, xy)) @ coef[:n] + Pt @ coef[n:]
    return out.ravel() if z.ndim == 1 else out


def spherical(h, nugget, sill, rng):
    h = np.asarray(h, float)
    g = np.where(h < rng, nugget + (sill - nugget) * (1.5 * h / rng - 0.5 * (h / rng) ** 3), sill)
    return np.where(h == 0, 0.0, g)


def empirical_variogram(xy, z, n_bins=6):
    d = distances(xy, xy)
    iu = np.triu_indices(len(z), 1)
    h = d[iu]
    g = 0.5 * (z[:, None] - z[None, :])[iu] ** 2
    edges = np.linspace(0, h.max() / 2 * 1.2, n_bins + 1)
    lags, gammas, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (h > lo) & (h <= hi)
        if m.sum():
            lags.append(h[m].mean())
            gammas.append(g[m].mean())
            counts.append(m.sum())
    return np.array(lags), np.array(gammas), np.array(counts)


def fit_spherical(lags, gammas, counts, z):
    best, best_err = None, np.inf
    var = z.var()
    for nugget in np.linspace(0, var * 0.5, 26):
        for sill in np.linspace(var * 0.5, var * 2.0, 61):
            if sill <= nugget:
                continue
            for rng in np.linspace(1, 12, 111):
                err = (counts * (spherical(lags, nugget, sill, rng) - gammas) ** 2).sum()
                if err < best_err:
                    best, best_err = (nugget, sill, rng), err
    return best


def kriging_weights(xy, targets, params):
    n = len(xy)
    A = np.ones((n + 1, n + 1))
    A[:n, :n] = spherical(distances(xy, xy), *params)
    A[n, n] = 0.0
    b = np.ones((len(targets), n + 1))
    b[:, :n] = spherical(distances(targets, xy), *params)
    w = np.linalg.solve(A, b.T).T
    return w, b


def ordinary_kriging(xy, z, targets, params):
    w, b = kriging_weights(xy, targets, params)
    return w[:, :len(xy)] @ z, (w * b).sum(1)


lags, gammas, counts = empirical_variogram(XY, Z)
VARIO = fit_spherical(lags, gammas, counts, Z)

METHODS = {
    "IDW (p=2)": lambda xy, z, t: idw(xy, z, t),
    "Ordinary Kriging": lambda xy, z, t: ordinary_kriging(xy, z, t, VARIO)[0],
    "Spline (Thin Plate)": lambda xy, z, t: thin_plate_spline(xy, z, t),
    "Nearest Neighbor": lambda xy, z, t: nearest_neighbor(xy, z, t),
}
COLORS = dict(zip(METHODS, ["tab:orange", "tab:blue", "tab:purple", "tab:gray"]))


def method_weights(target):
    t = np.atleast_2d(target).astype(float)
    eye = np.eye(len(Z))
    return {
        "IDW (p=2)": idw(XY, eye, t)[0],
        "Ordinary Kriging": kriging_weights(XY, t, VARIO)[0][0, :len(Z)],
        "Spline (Thin Plate)": thin_plate_spline(XY, eye, t)[0],
        "Nearest Neighbor": (distances(t, XY)[0] == distances(t, XY)[0].min()).astype(float),
    }


def make_grid():
    g = np.arange(0, 10 + STEP, STEP)
    gx, gy = np.meshgrid(g, g)
    return gx, gy, np.column_stack([gx.ravel(), gy.ravel()])


def annotate_stations(ax, color="k"):
    ax.scatter(XY[:, 0], XY[:, 1], c=color, s=25, edgecolors="w", linewidths=0.5, zorder=3)
    for (x, y), lab, v in zip(XY, LABELS, Z):
        ax.annotate(f"{lab}\n{v:.0f}", (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7)


def plot_stations():
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(XY[:, 0], XY[:, 1], c=Z, s=Z * 4, cmap="RdYlGn_r", edgecolors="k")
    for (x, y), lab, v, lu in zip(XY, LABELS, Z, stations["Lahan"]):
        ax.annotate(f"{lab} ({v:.0f})\n{lu}", (x, y), xytext=(6, 6), textcoords="offset points", fontsize=7)
    fig.colorbar(sc, label="PM2.5 (µg/m³)")
    ax.set(xlim=(0, 10.8), ylim=(0, 10.5), xlabel="X (km)", ylabel="Y (km)", title="Sebaran Stasiun Pemantauan PM2.5")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "01_stasiun.png", dpi=150)
    plt.close(fig)


def plot_maps(surfaces, gx, gy):
    vmin = min(s.min() for s in surfaces.values())
    vmax = max(s.max() for s in surfaces.values())
    levels = np.linspace(vmin, vmax, 25)
    fig, axes = plt.subplots(2, 2, figsize=(12, 11), constrained_layout=True)
    for ax, (name, s) in zip(axes.ravel(), surfaces.items()):
        cf = ax.contourf(gx, gy, s, levels=levels, cmap="RdYlGn_r")
        ax.contour(gx, gy, s, levels=levels[::3], colors="k", linewidths=0.3, alpha=0.5)
        annotate_stations(ax)
        ax.set_title(f"{name}\nmin={s.min():.1f}  max={s.max():.1f} µg/m³")
        ax.set(xlabel="X (km)", ylabel="Y (km)")
        ax.set_aspect("equal")
    fig.colorbar(cf, ax=axes, shrink=0.6, label="PM2.5 (µg/m³)")
    fig.suptitle("Perbandingan Metode Interpolasi Spasial PM2.5")
    fig.savefig(OUT / "02_peta_interpolasi.png", dpi=150)
    plt.close(fig)


def plot_variogram():
    h = np.linspace(0, lags.max() * 1.1, 200)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(lags, gammas, c="tab:blue", label="Semivariogram empiris")
    for x, y, c in zip(lags, gammas, counts):
        ax.annotate(f"n={c}", (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.plot(h, spherical(h, *VARIO), "r-",
            label=f"Spherical (nugget={VARIO[0]:.1f}, sill={VARIO[1]:.1f}, range={VARIO[2]:.2f} km)")
    ax.set(xlabel="Lag jarak h (km)", ylabel="γ(h)", title="Semivariogram PM2.5")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "03_semivariogram.png", dpi=150)
    plt.close(fig)


def plot_distance_influence(target):
    weights = method_weights(target)
    d = distances(np.atleast_2d(target), XY)[0]
    order = np.argsort(d)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.6, 1]})
    width = 0.2
    x = np.arange(len(Z))
    for i, (name, w) in enumerate(weights.items()):
        axes[0].bar(x + (i - 1.5) * width, w[order], width, label=name, color=COLORS[name])
    axes[0].axhline(0, c="k", lw=0.8)
    axes[0].set_xticks(x, [f"{LABELS[j]}\n{d[j]:.2f} km" for j in order], fontsize=8)
    axes[0].set(ylabel="Bobot", title=f"Bobot tiap stasiun untuk titik target {tuple(target)} (diurutkan dari terdekat)")
    axes[0].legend(fontsize=8)

    h = np.linspace(1, 10, 300)
    for p, c in zip((1, 2, 3), ("gold", "tab:orange", "tab:red")):
        axes[1].plot(h, 1 / h ** p, c, label=f"IDW 1/d^{p}")
    cov = 1 - spherical(h, *VARIO) / VARIO[1]
    axes[1].plot(h, cov / cov[0], "tab:blue", lw=2.5, label="Kriging: kovarians C(h)")
    axes[1].set(xlabel="Jarak (km)", ylabel="Pengaruh relatif (= 1 pada d = 1 km)",
                title="Fungsi pengaruh terhadap jarak", ylim=(0, 1.05))
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "04_pengaruh_jarak.png", dpi=150)
    plt.close(fig)
    return pd.DataFrame(weights, index=LABELS).assign(Jarak_km=d).sort_values("Jarak_km")


def plot_idw_powers(gx, gy, grid):
    powers = (1, 2, 3, 5)
    surfaces = {p: idw(XY, Z, grid, p).reshape(gx.shape) for p in powers}
    levels = np.linspace(Z.min(), Z.max(), 25)
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.2), constrained_layout=True)
    for ax, (p, s) in zip(axes, surfaces.items()):
        cf = ax.contourf(gx, gy, s, levels=levels, cmap="RdYlGn_r")
        ax.contour(gx, gy, s, levels=levels[::2], colors="k", linewidths=0.3)
        annotate_stations(ax)
        ax.set_title(f"IDW p={p}")
        ax.set_aspect("equal")
    fig.colorbar(cf, ax=axes, shrink=0.8, label="PM2.5 (µg/m³)")
    fig.suptitle("Pola bull's-eye IDW pada berbagai nilai power")
    fig.savefig(OUT / "05_idw_bullseye_power.png", dpi=150)
    plt.close(fig)


def transect(start, end, n=600):
    t = np.linspace(0, 1, n)
    pts = np.outer(1 - t, start) + np.outer(t, end)
    return pts, t * np.linalg.norm(np.subtract(end, start))


def plot_profiles():
    lines = {
        "Transek A: S01 → S06 → S10": ((0, 1.5), (10, 7.5)),
        "Transek B: Y = 5 km (S02, S06)": ((0, 5), (10, 5)),
    }
    fig, axes = plt.subplots(len(lines), 1, figsize=(12, 9))
    rows = []
    for ax, (title, (a, b)) in zip(axes, lines.items()):
        pts, dist = transect(a, b)
        for name, f in METHODS.items():
            v = f(XY, Z, pts)
            ax.plot(dist, v, label=name, color=COLORS[name], lw=2 if "Kriging" in name else 1.4)
            jumps = np.abs(np.diff(v))
            rows.append({"Transek": title.split(":")[0], "Metode": name, "Min": v.min(), "Max": v.max(),
                         "Lompatan_maks_per_langkah": jumps.max(),
                         "Jumlah_lompatan_>1": int((jumps > 1).sum())})
        direction = np.subtract(b, a) / np.linalg.norm(np.subtract(b, a))
        rel = XY - np.array(a)
        along = rel @ direction
        perp = np.abs(rel[:, 0] * direction[1] - rel[:, 1] * direction[0])
        near = perp < 0.6
        ax.scatter(along[near], Z[near], c="k", zorder=5, label="Stasiun (≤0.6 km dari transek)")
        for x, v, lab in zip(along[near], Z[near], np.array(LABELS)[near]):
            ax.annotate(lab, (x, v), xytext=(3, 5), textcoords="offset points", fontsize=8)
        ax.axhspan(Z.min(), Z.max(), color="green", alpha=0.07, label="Rentang observasi")
        ax.set(title=title, xlabel="Jarak sepanjang transek (km)", ylabel="PM2.5 (µg/m³)")
        ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "06_profil_transek.png", dpi=150)
    plt.close(fig)
    return pd.DataFrame(rows)


def plot_gradients(surfaces, gx, gy):
    fig, axes = plt.subplots(2, 2, figsize=(12, 11), constrained_layout=True)
    grads = {}
    for ax, (name, s) in zip(axes.ravel(), surfaces.items()):
        gyy, gxx = np.gradient(s, STEP)
        g = np.hypot(gxx, gyy)
        grads[name] = g
        im = ax.pcolormesh(gx, gy, np.log10(g + 1e-3), cmap="magma", shading="auto", vmin=-1, vmax=3)
        annotate_stations(ax, "c")
        ax.set_title(f"{name}\n|∇Z| maks = {g.max():.1f} µg/m³/km")
        ax.set_aspect("equal")
    fig.colorbar(im, ax=axes, shrink=0.6, label="log10 |∇Z| (µg/m³ per km)")
    fig.suptitle("Besar gradien permukaan interpolasi (kontinuitas & bull's-eye)")
    fig.savefig(OUT / "07_gradien.png", dpi=150)
    plt.close(fig)
    return grads


def plot_range_check(surfaces, gx, gy):
    spline = surfaces["Spline (Thin Plate)"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    mask = np.where(spline < Z.min(), -1, np.where(spline > Z.max(), 1, 0))
    axes[0].contourf(gx, gy, mask, levels=[-1.5, -0.5, 0.5, 1.5], colors=["tab:blue", "whitesmoke", "tab:red"])
    cs = axes[0].contour(gx, gy, spline, levels=[0, 10, 20, Z.min(), Z.max()], colors="k", linewidths=0.8)
    axes[0].clabel(cs, fmt="%.0f", fontsize=8)
    annotate_stations(axes[0])
    axes[0].set_title("Spline: biru = di bawah min observasi (25), merah = di atas max observasi (78)")
    axes[0].set_aspect("equal")

    bins = np.linspace(min(s.min() for s in surfaces.values()) - 2, max(s.max() for s in surfaces.values()) + 2, 60)
    for name, s in surfaces.items():
        axes[1].hist(s.ravel(), bins=bins, histtype="step", lw=1.8, label=name, color=COLORS[name], density=True)
    axes[1].axvline(Z.min(), c="g", ls="--", label="Min observasi")
    axes[1].axvline(Z.max(), c="r", ls="--", label="Max observasi")
    axes[1].set(xlabel="PM2.5 hasil interpolasi (µg/m³)", ylabel="Densitas", title="Distribusi nilai grid tiap metode")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "08_rentang_nilai.png", dpi=150)
    plt.close(fig)


def plot_kriging_std(kvar, gx, gy):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    cf = ax.contourf(gx, gy, np.sqrt(np.clip(kvar, 0, None).reshape(gx.shape)), 20, cmap="viridis")
    annotate_stations(ax, "w")
    fig.colorbar(cf, label="Standar deviasi kriging (µg/m³)")
    ax.set_title("Ketidakpastian Ordinary Kriging")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(OUT / "09_kriging_std.png", dpi=150)
    plt.close(fig)


def leave_one_out():
    rows = []
    for i in range(len(Z)):
        keep = np.arange(len(Z)) != i
        row = {"Stasiun": LABELS[i], "Observasi": Z[i]}
        for name, f in METHODS.items():
            row[name] = float(f(XY[keep], Z[keep], XY[i:i + 1])[0])
        rows.append(row)
    return pd.DataFrame(rows)


def accuracy(cv):
    rows = []
    for name in METHODS:
        e = cv[name] - cv["Observasi"]
        rows.append({"Metode": name, "ME": e.mean(), "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean())})
    return pd.DataFrame(rows).set_index("Metode")


def plot_accuracy(cv, acc):
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
    acc.plot.bar(ax=axes[0], rot=15)
    for c in axes[0].containers:
        axes[0].bar_label(c, fmt="%.2f", fontsize=7)
    axes[0].axhline(0, c="k", lw=0.8)
    axes[0].set(title="ME, MAE, RMSE (Leave-One-Out Cross Validation)", ylabel="µg/m³")

    lim = [cv.iloc[:, 1:].min().min() - 5, cv.iloc[:, 1:].max().max() + 5]
    for name in METHODS:
        axes[1].scatter(cv["Observasi"], cv[name], label=name, color=COLORS[name])
    axes[1].plot(lim, lim, "k--", lw=0.8)
    axes[1].set(xlim=lim, ylim=lim, xlabel="Observasi (µg/m³)", ylabel="Prediksi (µg/m³)", title="Observasi vs Prediksi")
    axes[1].legend(fontsize=8)

    err = cv.set_index("Stasiun")[list(METHODS)].sub(cv.set_index("Stasiun")["Observasi"], axis=0)
    err.plot.bar(ax=axes[2], color=[COLORS[m] for m in METHODS], rot=0)
    axes[2].axhline(0, c="k", lw=0.8)
    axes[2].set(title="Galat per stasiun (Prediksi − Observasi)", ylabel="µg/m³")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "10_akurasi.png", dpi=150)
    plt.close(fig)
    return err


def section(title):
    print("\n" + "=" * 90 + f"\n{title}\n" + "=" * 90)


def main():
    pd.set_option("display.width", 160)
    gx, gy, grid = make_grid()
    surfaces = {name: f(XY, Z, grid).reshape(gx.shape) for name, f in METHODS.items()}
    _, kvar = ordinary_kriging(XY, Z, grid, VARIO)

    plot_stations()
    plot_maps(surfaces, gx, gy)
    plot_variogram()
    weights = plot_distance_influence((5.5, 3.0))
    plot_idw_powers(gx, gy, grid)
    profiles = plot_profiles()
    grads = plot_gradients(surfaces, gx, gy)
    plot_range_check(surfaces, gx, gy)
    plot_kriging_std(kvar, gx, gy)
    cv = leave_one_out()
    acc = accuracy(cv)
    err = plot_accuracy(cv, acc)

    summary = pd.DataFrame({
        name: {
            "Min": s.min(),
            "Max": s.max(),
            "Rata-rata": s.mean(),
            "Std": s.std(),
            "% sel < min obs": (s < Z.min()).mean() * 100,
            "% sel > max obs": (s > Z.max()).mean() * 100,
            "Jumlah nilai unik": len(np.unique(s.round(6))),
            "Gradien maks": grads[name].max(),
            "Gradien median": np.median(grads[name]),
        } for name, s in surfaces.items()
    }).T

    section("Data")
    print(stations.to_string(index=False))
    print(f"\nStatistik observasi: min={Z.min():.0f}, max={Z.max():.0f}, mean={Z.mean():.2f}, std={Z.std():.2f}")
    print(stations.groupby("Lahan")["PM25"].agg(["count", "mean", "min", "max"]).sort_values("mean").round(2).to_string())

    section("1. Parameter Model & Bobot")
    print(f"Semivariogram spherical: nugget={VARIO[0]:.2f}, sill={VARIO[1]:.2f}, range={VARIO[2]:.2f} km")
    print(pd.DataFrame({"Lag (km)": lags, "γ(h) empiris": gammas, "γ(h) model": spherical(lags, *VARIO),
                        "Jumlah pasangan": counts}).round(2).to_string(index=False))
    print("\nBobot setiap metode untuk titik target (5.5, 3.0):")
    print(weights.round(4).to_string())
    print("\nJumlah bobot:", {k: round(float(v), 4) for k, v in weights.drop(columns="Jarak_km").sum().items()})
    print("Bobot negatif:", {k: int((weights[k] < 0).sum()) for k in METHODS})

    section("3. Permukaan Hasil Interpolasi")
    print(summary.round(2).to_string())
    print("\nProfil transek:")
    print(profiles.round(2).to_string(index=False))

    section("3. Evaluasi Akusari")
    print(cv.round(2).to_string(index=False))
    print("\nGalat (Prediksi - Observasi):")
    print(err.round(2).to_string())
    print()
    print(acc.round(3).to_string())
    print("\nPeringkat RMSE:", " < ".join(acc["RMSE"].sort_values().index))

    summary.round(3).to_csv(OUT / "statistik_permukaan.csv")
    weights.round(4).to_csv(OUT / "bobot_stasiun.csv")
    profiles.round(3).to_csv(OUT / "profil_transek.csv", index=False)
    cv.round(2).to_csv(OUT / "validasi_silang.csv", index=False)
    acc.round(3).to_csv(OUT / "akurasi.csv")


if __name__ == "__main__":
    main()
