"""Convert tiles to uncompressed .npy arrays for memory-mapped training I/O."""

from concurrent.futures import ProcessPoolExecutor

from tqdm import tqdm

from swiss_glacier_ml import dataset
from swiss_glacier_ml.torchdata import cache_tile

if __name__ == "__main__":
    ids = dataset.load_index().query("status == 'ok'").tile_id.tolist()
    with ProcessPoolExecutor(10) as ex:
        list(tqdm(ex.map(cache_tile, ids, chunksize=4), total=len(ids)))
