"""Verify native and prepared reads against the local PBMC3k legacy fixture."""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np
from cellerator import io


def encoding(kind, version):
    return {'encoding-type': kind, 'encoding-version': version}


def encoded_input(source, folder):
    path = folder / 'pbmc3k-counts.h5ad'
    with h5py.File(source) as old, h5py.File(path, 'w') as new:
        new.attrs.update(encoding('anndata', '0.1.0'))
        x = new.create_group('X')
        x.attrs.update(encoding('csr_matrix', '0.1.0'))
        x.attrs['shape'] = old['X'].attrs['h5sparse_shape']
        for name in ('data', 'indices', 'indptr'):
            x.create_dataset(name, data=old['X'][name][:])
        for name, field in [('obs', 'index'), ('var', 'gene_ids')]:
            table = new.create_group(name)
            table.attrs.update(encoding('dataframe', '0.2.0'))
            table.attrs['_index'] = '_index'
            string = h5py.string_dtype('utf-8')
            table.attrs['column-order'] = np.array([], dtype=string)
            ids = table.create_dataset('_index', data=old[name][field].astype('O'), dtype=string)
            ids.attrs.update(encoding('string-array', '0.2.0'))
    return path


def read_all(dataset, original_precision):
    arrays = []
    for first in range(0, 2700, 192):
        count = min(192, 2700-first)
        batch = dataset.read(0, first, count, source_precision=original_precision, timeout=30)
        arrays.append((first, count, batch))
    return arrays


def check(arrays, reference, f16):
    offsets = reference['indptr'][:]
    indices = reference['indices'][:]
    values = reference['data'][:].astype(np.float16) if f16 else reference['data'][:]
    for first, count, result in arrays:
        a, b = offsets[first], offsets[first+count]
        if result.values.dtype != values.dtype:
            raise AssertionError((result.values.dtype, values.dtype))
        np.testing.assert_array_equal(result.offsets, offsets[first:first+count+1]-a)
        np.testing.assert_array_equal(result.indices, indices[a:b])
        np.testing.assert_array_equal(result.values, values[a:b])

def main():
    root = Path(os.environ.get('CELLERATOR_DATA_ROOT', Path.home() / 'data/Cellerator'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path', type=Path, default=root / 'data/test/reference/pbmc3k_raw.h5ad')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='cellerator-autoload-pbmc-') as name, h5py.File(args.path) as gold:
        folder = Path(name)
        path = encoded_input(args.path, folder)
        for packing, sort_window, tune in [('sliced_ell', 256, False), ('csr', 0, False), ('auto', 0, True)]:
            start = time.monotonic_ns()
            with io.autoload(path, workers=4, workspace_bytes=128 << 20, cache_directory=folder / f'{packing}-cache',
                             cache_bytes=256 << 20, packing=packing, sort_window=sort_window, tune=tune) as dataset:
                dataset.read(0, 0, 192, timeout=30)
                first_ns = time.monotonic_ns() - start
                part = dataset.next_part(timeout=30)
                status = dataset.wait(timeout=45)
                if not status['complete'] or not part or status['inputs'][0]['published_rows'] != 2700:
                    raise AssertionError(status)
                check(read_all(dataset, True), gold['X'], False)
                with io.open_collection(status['manifest'], workers=2, workspace_bytes=128 << 20) as replay:
                    check(read_all(replay, True), gold['X'], True)
                print(json.dumps({'mode': packing, 'sort_window': sort_window, 'first_usable_ns': first_ns,
                                  'parts': status['parts'], 'cache_bytes': status['cache_bytes'],
                                  'trials': status['trials'], 'promotions': status['promotions'],
                                  'matrix_shape': [2700, 32738], 'entries_verified': 2286884}), flush=True)


if __name__ == '__main__':
    main()
