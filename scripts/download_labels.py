"""Download GLAMOS inventories (SGI 1850-2016) and tables to data/raw/glamos."""

from swiss_glacier_ml import labels

if __name__ == "__main__":
    labels.download_all()
    for y in labels.INVENTORIES:
        g = labels.load_inventory(y)
        print(f"SGI{y}: {len(g)} outlines, {g.area_km2.sum():.1f} km2")
