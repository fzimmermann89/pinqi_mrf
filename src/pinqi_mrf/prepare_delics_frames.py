"""Write prepared DELICS coil frames and their reference maps."""

import h5py
import numpy as np
import torch


def save_slice(
    output: h5py.Group,
    frames: torch.Tensor,
    compression: torch.Tensor,
    reference: h5py.File,
    index: int,
) -> None:
    """Write a slice group with LZF-compressed complex-half frame chunks.

    Reference M0 remains complex64, T1/T2 float32, and the mask boolean.
    Complex-half frames use two IEEE float16 fields, named r and i.
    """
    shape = tuple(frames.shape)
    dtype = np.dtype([('r', '<f2'), ('i', '<f2')])
    error, energy = 0.0, 0.0
    output.attrs.update(
        case=str(reference.attrs['case']),
        slice_index=index,
        signal_scale=float(reference.attrs['kspace_scale']),
        source_file=str(reference.attrs['source_file']),
    )
    dataset = output.create_dataset(
        'frames',
        shape=shape,
        dtype=dtype,
        chunks=(8, *shape[1:]),
        compression='lzf',
        shuffle=True,
    )
    for start in range(0, len(frames), 8):
        block = frames[start : start + 8].to(device='cpu', dtype=torch.complex64).contiguous()
        components = torch.view_as_real(block).numpy().astype(np.float16)
        if not np.isfinite(components).all():
            raise ValueError('Frame values cannot be represented as finite complex32.')
        packed = components.view(dtype).reshape(tuple(block.shape))
        dataset[start : start + len(block)] = packed
        restored = torch.view_as_complex(torch.from_numpy(components.astype(np.float32)))
        error += float((restored - block).abs().square().sum())
        energy += float(block.abs().square().sum())
    output.attrs['relative_quantization_error'] = (error / max(energy, 1e-30)) ** 0.5
    output.create_dataset('compression', data=compression.cpu().resolve_conj().numpy())
    for name in ('m0', 't1', 't2'):
        dtype_map = np.complex64 if name == 'm0' else np.float32
        output.create_dataset(
            name, data=reference[f'reference_{name}'][index].astype(dtype_map), compression='lzf', shuffle=True
        )
    output.create_dataset('mask', data=reference['mask'][index].astype(bool), compression='lzf')
