"""Carte finale SAR : mise en page centrée, seuil 0,70.
Exécuter depuis la racine du projet :
    python src/carte_style_premiere_centree.py
Ne modifie pas le GeoTIFF ni le modèle U-Net.
"""
from pathlib import Path
import os

# Certaines installations PostgreSQL/PostGIS imposent un proj.db incompatible.
for variable in ("PROJ_LIB", "PROJ_DATA"):
    valeur = os.environ.get(variable, "")
    if "postgresql" in valeur.lower() or "postgis" in valeur.lower():
        os.environ.pop(variable, None)

import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Rectangle, FancyArrow
from matplotlib.ticker import FuncFormatter, MaxNLocator

ROOT = Path(__file__).resolve().parent.parent
MAPS = ROOT / "outputs" / "maps"
TIF = MAPS / "flood_detection_map.tif"
PNG = MAPS / "ksar_el_kebir_flood_map.png"
NAVY = "#153a5e"
BLUE = "#2779cd"
GRAY = "#dfe4e8"
TEXT = "#25364b"


def panneau(fig, position, titre):
    x, y, largeur, hauteur = position
    fig.add_artist(Rectangle((x, y), largeur, hauteur,
                             transform=fig.transFigure,
                             facecolor="none", edgecolor=NAVY, linewidth=0.75))
    fig.text(x + 0.012, y + hauteur - 0.024, titre,
             fontsize=10, fontweight="bold", color=NAVY)


def creer_carte():
    if not TIF.is_file():
        raise FileNotFoundError(f"GeoTIFF introuvable : {TIF}")

    with rasterio.open(TIF) as src:
        if src.crs is None:
            raise RuntimeError("Le GeoTIFF ne possède pas de système de coordonnées.")
        valeurs = src.read(1)
        classes = set(int(v) for v in np.unique(valeurs))
        if not classes.issubset({0, 1, 255}):
            raise ValueError(f"Classes inattendues : {sorted(classes)}")

        crs_m = "EPSG:32630"  # WGS 84 / UTM zone 30N
        transform, largeur, hauteur = calculate_default_transform(
            src.crs, crs_m, src.width, src.height, *src.bounds
        )
        utm = np.full((hauteur, largeur), 255, dtype=np.uint8)
        reproject(
            source=rasterio.band(src, 1), destination=utm,
            src_transform=src.transform, src_crs=src.crs, src_nodata=255,
            dst_transform=transform, dst_crs=crs_m, dst_nodata=255,
            resampling=Resampling.nearest,
        )
        xmin = transform.c
        xmax = xmin + largeur * transform.a
        ymax = transform.f
        ymin = ymax + hauteur * transform.e

    inondes = int(np.count_nonzero(valeurs == 1))
    non_inondes = int(np.count_nonzero(valeurs == 0))
    total_valide = inondes + non_inondes
    if total_valide == 0:
        raise ValueError("Aucun pixel valide à représenter.")
    pourcentage = inondes / total_valide * 100

    # Page et titre : style de la première carte.
    fig = plt.figure(figsize=(13.5, 9.35), facecolor="white")
    fig.add_artist(Rectangle((0.012, 0.012), 0.976, 0.976,
                             transform=fig.transFigure, facecolor="none",
                             edgecolor=NAVY, linewidth=1.6))
    fig.text(0.5, 0.943, "CARTE DES ZONES POTENTIELLEMENT INONDÉES",
             ha="center", fontsize=19, weight="bold", color=NAVY)
    fig.text(0.5, 0.911, "Ksar El Kébir — Sentinel-1 SAR (VV/VH) / U-Net",
             ha="center", fontsize=11, color="#46627e")

    # Le cadre est repositionné, les limites sont EXACTEMENT celles du raster.
    # Les blancs dans le cadre sont des pixels NoData, pas un décalage spatial.
    ax = fig.add_axes([0.17, 0.275, 0.51, 0.60])
    masque = np.ma.masked_equal(utm, 255)
    palette = ListedColormap([GRAY, BLUE])
    palette.set_bad("white")
    ax.imshow(masque, extent=(xmin, xmax, ymin, ymax), origin="upper",
              cmap=palette, norm=BoundaryNorm([-0.5, 0.5, 1.5], 2),
              interpolation="nearest")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_anchor("C")
    ax.margins(0)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1000:.0f}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y/1000:.0f}"))
    ax.tick_params(labelsize=8.5, colors=TEXT, top=False, labeltop=False,
                   right=False, labelright=False)
    ax.grid(color=NAVY, alpha=0.14, linewidth=0.6)
    for bord in ax.spines.values():
        bord.set_color(NAVY)
        bord.set_linewidth(0.9)
    ax.set_xlabel("Coordonnées Est (km) — UTM 30N", color=TEXT,
                  fontsize=9, labelpad=6)
    ax.set_ylabel("Coordonnées Nord (km) — UTM 30N", color=TEXT,
                  fontsize=9, labelpad=10)

    # Nord, légende et statistiques alignés dans la colonne de droite.
    fig.text(0.840, 0.835, "N", ha="center", fontsize=17,
             fontweight="bold", color=NAVY)
    fig.add_artist(FancyArrow(0.840, 0.738, 0, 0.076,
                              head_width=0.018, head_length=0.018,
                              width=0.006, color=NAVY,
                              transform=fig.transFigure,
                              length_includes_head=True))

    panneau(fig, (0.724, 0.405, 0.245, 0.273), "LÉGENDE")
    for y, couleur, contour, libelle in [
        (0.601, BLUE, BLUE, "Zone classée inondée"),
        (0.549, GRAY, "#72808d", "Zone non inondée"),
        (0.497, "white", "#72808d", "Absence de données"),
    ]:
        fig.add_artist(Rectangle((0.740, y), 0.020, 0.018,
                                 transform=fig.transFigure,
                                 facecolor=couleur, edgecolor=contour,
                                 linewidth=0.8))
        fig.text(0.768, y + 0.009, libelle,
                 va="center", fontsize=8.7, color=TEXT)
    fig.text(0.740, 0.439, "Classification U-Net — seuil 0,70",
             fontsize=8, style="italic", color="#5b7287")

    panneau(fig, (0.724, 0.245, 0.245, 0.135), "STATISTIQUES")
    fig.text(0.740, 0.308, f"Inondé : {pourcentage:.2f} %",
             fontsize=9, color=TEXT)
    fig.text(0.740, 0.278, f"Non inondé : {100 - pourcentage:.2f} %",
             fontsize=9, color=TEXT)
    fig.text(0.740, 0.260, "Proportion des pixels valides",
             fontsize=7.6, color="#647789", style="italic")

    # L'échelle repose sur la transformation réelle des coordonnées UTM.
    panneau(fig, (0.064, 0.093, 0.297, 0.105), "ÉCHELLE GRAPHIQUE")
    fig.canvas.draw()
    x0 = ax.transData.transform((xmin, ymin))[0]
    x5 = ax.transData.transform((xmin + 5000, ymin))[0]
    longueur_fig = (x5 - x0) / fig.bbox.width
    xbase, ybase = 0.088, 0.133
    segment = longueur_fig / 5
    if xbase + 5 * segment > 0.345:
        raise RuntimeError("Échelle trop longue pour l'encadré.")
    for i in range(5):
        fig.add_artist(Rectangle((xbase + i * segment, ybase), segment, 0.012,
                                 facecolor=NAVY if i % 2 == 0 else "white",
                                 edgecolor=NAVY, linewidth=0.8,
                                 transform=fig.transFigure))
    for i in range(6):
        fig.text(xbase + i * segment, ybase - 0.021,
                 f"{i}" if i < 5 else "5 km",
                 ha="center", fontsize=7.5, color=TEXT)

    panneau(fig, (0.385, 0.080, 0.584, 0.118), "SOURCES & MÉTHODE")
    fig.text(0.398, 0.148,
             "Données : Sentinel-1 SAR (VV/VH)  •  Modèle U-Net, seuil = 0,70",
             fontsize=8.4, color=TEXT)
    fig.text(0.398, 0.119,
             "Projection : WGS 84 / UTM 30N (EPSG:32630)  •  0 = non inondé  •  1 = inondé",
             fontsize=8.0, color=TEXT)
    fig.text(0.398, 0.092,
             "Classification automatique ; absence de validation indépendante sur le terrain.",
             fontsize=7.9, color="#5b7287")

    MAPS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG, dpi=220, facecolor="white")
    plt.close(fig)
    print("CARTE CENTRÉE — export terminé")
    print("GeoTIFF non modifié :", TIF)
    print("PNG :", PNG)
    print(f"Zones classées inondées : {inondes:,} pixels ({pourcentage:.2f} % des pixels valides)")
    print("Échelle : 5 km, projetée en EPSG:32630")


if __name__ == "__main__":
    creer_carte()
