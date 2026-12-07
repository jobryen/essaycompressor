"""Wavelet image compressor written for the MA395 essay
"Wavelets, Multiresolution Analysis, and Their Application to Image Compression".

The encoder converts an image to YCbCr, optionally subsamples the chroma
channels, and for each channel applies an L-level 2D discrete wavelet
transform, global hard thresholding, uniform scalar quantisation and
run-length coding of zero runs. The three channel streams are written to a
custom ``.job`` container. The decoder reverses these steps and writes the
reconstruction as an uncompressed TIFF.

Usage:
    python final_compressor.py encode IMAGE [-L 4] [-w bior4.4] [-yt 0.01] [-ct 0.01]
                                            [-yq 7] [-cq 7] [-c 2]
    python final_compressor.py decode FILE.job [-o ORIGINAL_IMAGE]
"""

import argparse
import os
import struct

import numpy as np
import pywt
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# Marks a run of zeros in the run-length encoded stream. Quantisation codes
# must stay below this value, so at most 15 quantisation bits are supported.
SENTINEL = 0xFFFF
MAX_QUANT_BITS = 15

CHROMA_LABELS = {0: '4-4-4', 1: '4-2-2', 2: '4-2-0'}


# ----------------------------------- Encoder -----------------------------------

def threshold_quantise(coeffs, threshold_fraction, quant_bits):
    """Threshold and uniformly quantise the coefficients of one channel.

    The threshold is ``threshold_fraction`` times the largest coefficient
    magnitude over every subband, including the approximation band, and it is
    applied to every subband. Surviving coefficients are mapped to integer codes
    in ``0 .. 2**quant_bits - 1``; thresholded coefficients get the code 0.

    Returns the quantised coefficient tree, the minimum coefficient value and
    the quantisation step size (both needed to dequantise).
    """
    all_coeffs = [coeffs[0]]
    for detail in coeffs[1:]:
        all_coeffs.extend(detail)
    max_coeff = max(np.max(np.abs(arr)) for arr in all_coeffs)
    threshold_value = threshold_fraction * max_coeff

    coeffs_thresh = [None] * len(coeffs)
    cA = coeffs[0].copy()
    cA[np.abs(cA) < threshold_value] = 0
    coeffs_thresh[0] = cA

    for i, detail in enumerate(coeffs[1:], start=1):
        cH, cV, cD = detail
        cH_th = cH.copy(); cH_th[np.abs(cH_th) < threshold_value] = 0
        cV_th = cV.copy(); cV_th[np.abs(cV_th) < threshold_value] = 0
        cD_th = cD.copy(); cD_th[np.abs(cD_th) < threshold_value] = 0
        coeffs_thresh[i] = (cH_th, cV_th, cD_th)

    total_coeffs = sum(arr.size for arr in all_coeffs)
    nonzero_coeffs = sum(
        np.count_nonzero(arr)
        for arr in [coeffs_thresh[0]] + [d for detail in coeffs_thresh[1:] for d in detail]
    )
    print(f'Total coefficients: {total_coeffs}, non-zero after thresholding: {nonzero_coeffs}')

    quant_levels = 2**quant_bits

    # The quantiser range is set by the coefficients before thresholding.
    min_val = min(np.min(arr) for arr in all_coeffs)
    max_val = max(np.max(arr) for arr in all_coeffs)
    if max_val == min_val:
        step_size = 1.0
    else:
        step_size = (max_val - min_val) / (quant_levels - 1)

    quantized_coeffs = [None] * len(coeffs_thresh)

    cA_th = coeffs_thresh[0]
    qA = np.rint((cA_th - min_val) / step_size).astype(np.int16)
    # Coefficients removed by thresholding are stored as code 0, so the decoder
    # can restore them as exactly zero.
    qA[cA_th == 0] = 0
    qA = np.clip(qA, 0, quant_levels - 1)
    quantized_coeffs[0] = qA

    for i, detail in enumerate(coeffs_thresh[1:], start=1):
        cH_th, cV_th, cD_th = detail
        qH = np.rint((cH_th - min_val) / step_size).astype(np.int16)
        qV = np.rint((cV_th - min_val) / step_size).astype(np.int16)
        qD = np.rint((cD_th - min_val) / step_size).astype(np.int16)
        # Same zero convention as for the approximation band.
        qH[cH_th == 0] = 0
        qV[cV_th == 0] = 0
        qD[cD_th == 0] = 0
        qH = np.clip(qH, 0, quant_levels - 1)
        qV = np.clip(qV, 0, quant_levels - 1)
        qD = np.clip(qD, 0, quant_levels - 1)
        quantized_coeffs[i] = (qH, qV, qD)

    print('Quantisation step size:', step_size)
    print('Approximation code range:', np.min(qA), 'to', np.max(qA))

    return quantized_coeffs, min_val, step_size


def rle_encode(values, sentinel=SENTINEL):
    """Run-length encode zero runs in a list of non-negative integers.

    Runs of three or more zeros become ``sentinel, run_length``; runs longer
    than 0xFFFF are split into several such pairs. Shorter runs and non-zero
    values are written as they are. (Entropy coding, for example Huffman, would
    be a natural next step.)
    """
    encoded = []
    i = 0
    n = len(values)
    while i < n:
        if values[i] != 0:
            encoded.append(values[i])
            i += 1
        else:
            j = i
            while j < n and values[j] == 0:
                j += 1
            run_len = j - i
            if run_len < 3:
                # A pair (sentinel, count) costs two values, so 1 or 2 zeros
                # are cheaper to write out directly.
                encoded.extend([0] * run_len)
            else:
                full_runs = run_len // 0xFFFF
                remainder = run_len % 0xFFFF
                for _ in range(full_runs):
                    encoded.append(sentinel)
                    encoded.append(0xFFFF)  # largest count one pair can hold
                if remainder > 0:
                    encoded.append(sentinel)
                    encoded.append(remainder)
            i = j
    return encoded


def name_available(path: str, sep: str = '_') -> str:
    """Return ``path``, or ``path`` with a numeric suffix if that file already exists."""
    folder, filename = os.path.split(path)
    stem, ext = os.path.splitext(filename)

    candidate = path
    i = 1
    while os.path.exists(candidate):
        candidate = os.path.join(folder, f'{stem}{sep}{i}{ext}')
        i += 1
    return candidate


def encode_array(image_array, wavelet_name, L, threshold_fraction, quant_bits):
    """Transform, threshold, quantise and run-length encode one channel.

    Returns a dictionary with the channel payload and the values the decoder
    needs to rebuild it.
    """
    image_array = np.asarray(image_array, dtype=np.float32)
    H, W = image_array.shape
    print(f'Loaded channel: {W} x {H} pixels')

    coeffs = pywt.wavedec2(image_array, wavelet_name, level=L)
    quantized_coeffs, min_val, step_size = threshold_quantise(coeffs, threshold_fraction, quant_bits)

    # Flatten in subband order: approximation, then (H, V, D) from coarsest to finest.
    flat_coeffs = []
    flat_coeffs.extend(quantized_coeffs[0].ravel().tolist())
    for qH, qV, qD in quantized_coeffs[1:]:
        flat_coeffs.extend(qH.ravel().tolist())
        flat_coeffs.extend(qV.ravel().tolist())
        flat_coeffs.extend(qD.ravel().tolist())

    total_values = len(flat_coeffs)
    encoded_values = rle_encode(flat_coeffs)

    return {
        'W': int(W),
        'H': int(H),
        'min_val': float(min_val),
        'step_size': float(step_size),
        'total_values': int(total_values),
        'encoded_values': encoded_values,
    }


def write_file(image_path, image_array_rgb, L, wavelet_name, y_thresh, c_thresh, y_quant, c_quant, subsamp, channels):
    """Write the header and the three channel payloads to a ``.job`` file.

    The file name records the settings used. Returns the path written.
    """
    if subsamp not in CHROMA_LABELS:
        raise ValueError('subsamp must be 0 (4:4:4), 1 (4:2:2) or 2 (4:2:0)')
    chroma = CHROMA_LABELS[subsamp]

    out_path = (
        os.path.splitext(image_path)[0]
        + f'_{wavelet_name}_L{L}_yt{str(y_thresh)}_ct{str(c_thresh)}_yq{str(y_quant)}_cq{c_quant}_{chroma}.job'
    )
    output_filename = name_available(out_path)

    H, W = image_array_rgb.shape[:2]

    with open(output_filename, 'wb') as f:
        # Magic bytes. The payload is Y, Cb, Cr; the tag stays 'RGB0' so that
        # files written by earlier versions still read back the same way.
        f.write(b'RGB0')

        f.write(struct.pack('<B', subsamp))
        f.write(struct.pack('<H', W))
        f.write(struct.pack('<H', H))
        f.write(struct.pack('<B', L))

        wavelet_bytes = wavelet_name.encode('ascii')
        f.write(struct.pack('<B', len(wavelet_bytes)))
        f.write(wavelet_bytes)

        f.write(struct.pack('<B', y_quant))
        f.write(struct.pack('<B', c_quant))
        f.write(struct.pack('<f', float(y_thresh)))
        f.write(struct.pack('<f', float(c_thresh)))

        if len(channels) != 3:
            raise ValueError('Expected 3 channel payloads')

        for ch in channels:
            chW = int(ch['W'])
            chH = int(ch['H'])
            min_val = float(ch['min_val'])
            step_size = float(ch['step_size'])
            total_values = int(ch['total_values'])
            encoded_values = ch['encoded_values']

            encoded_count = len(encoded_values)

            # Per-channel dimensions (these differ from W, H when chroma is subsampled).
            f.write(struct.pack('<H', chW))
            f.write(struct.pack('<H', chH))

            f.write(struct.pack('<f', min_val))
            f.write(struct.pack('<f', step_size))
            f.write(struct.pack('<I', total_values))
            f.write(struct.pack('<I', encoded_count))

            data_array = np.asarray(encoded_values, dtype='<u2')  # little-endian uint16
            f.write(data_array.tobytes())

    input_size = os.path.getsize(image_path)
    output_size = os.path.getsize(output_filename)

    print('Original file size:', input_size, 'new file size:', output_size)
    print('Compression ratio:', input_size / output_size)
    return output_filename


def encode(path, wavelet_name, L, y_thresh, c_thresh, y_quant, c_quant, chromasub):
    """Encode the image at ``path`` into a ``.job`` file and return its path."""
    for name, bits in (('y_quant', y_quant), ('c_quant', c_quant)):
        if not 1 <= bits <= MAX_QUANT_BITS:
            raise ValueError(f'{name} must be between 1 and {MAX_QUANT_BITS} bits')

    # Converting to RGB first normalises palette, greyscale and RGBA images,
    # which Pillow cannot convert to YCbCr directly.
    image = Image.open(path).convert('RGB').convert('YCbCr')
    ycbcr = np.array(image)  # shape (H, W, 3)
    if max(ycbcr.shape[:2]) > 0xFFFF:
        raise ValueError('Image dimensions must be at most 65535 pixels')

    Y = ycbcr[:, :, 0]
    Cb = ycbcr[:, :, 1]
    Cr = ycbcr[:, :, 2]

    if chromasub == 1:    # 4:2:2, keep every second column
        Cb = Cb[:, ::2]
        Cr = Cr[:, ::2]
    elif chromasub == 2:  # 4:2:0, keep every second row and column
        Cb = Cb[::2, ::2]
        Cr = Cr[::2, ::2]

    Y_encoded = encode_array(Y, wavelet_name, L, y_thresh, y_quant)
    Cb_encoded = encode_array(Cb, wavelet_name, L, c_thresh, c_quant)
    Cr_encoded = encode_array(Cr, wavelet_name, L, c_thresh, c_quant)

    return write_file(
        image_path=path,
        image_array_rgb=ycbcr,
        L=L,
        wavelet_name=wavelet_name,
        y_thresh=y_thresh,
        c_thresh=c_thresh,
        y_quant=y_quant,
        c_quant=c_quant,
        subsamp=chromasub,
        channels=[Y_encoded, Cb_encoded, Cr_encoded],
    )


# ----------------------------------- Decoder -----------------------------------

def rle_decode(encoded, sentinel):
    """Reverse ``rle_encode``, returning the flat code stream as uint16."""
    out = []
    i = 0
    n = int(encoded.size)
    while i < n:
        val = int(encoded[i]); i += 1
        if val != sentinel:
            out.append(val)
        else:
            if i >= n:
                raise ValueError('Malformed RLE stream: sentinel at end with no count.')
            run_len = int(encoded[i]); i += 1
            out.extend([0] * run_len)
    return np.array(out, dtype=np.uint16)


def infer_coeff_shapes(height, width, wavelet_name, L, mode='symmetric'):
    """Return the subband shapes ``pywt.wavedec2`` produces for an image of this size."""
    dummy = np.zeros((height, width), dtype=np.float32)
    coeffs = pywt.wavedec2(dummy, wavelet_name, level=L, mode=mode)
    shapes = [coeffs[0].shape] + [tuple(arr.shape for arr in detail) for detail in coeffs[1:]]
    return shapes


def build_coeff_tree_from_flat(flat_q, H, W, L, wavelet, min_val, step, mode='symmetric'):
    """Dequantise the flat code stream and reshape it into a ``pywt`` coefficient tree."""
    shapes = infer_coeff_shapes(H, W, wavelet, L, mode=mode)

    def dequantise(codes_1d: np.ndarray) -> np.ndarray:
        codes_f = codes_1d.astype(np.float32)
        out = codes_f * step + min_val
        out[codes_f == 0] = 0.0  # code 0 means the coefficient was thresholded away
        return out

    idx = 0

    cA_shape = shapes[0]
    nA = cA_shape[0] * cA_shape[1]
    cA = dequantise(flat_q[idx:idx + nA]).reshape(cA_shape)
    idx += nA

    coeffs = [cA]

    for (sH, sV, sD) in shapes[1:]:
        nH = sH[0] * sH[1]
        nV = sV[0] * sV[1]
        nD = sD[0] * sD[1]

        cH = dequantise(flat_q[idx:idx + nH]).reshape(sH); idx += nH
        cV = dequantise(flat_q[idx:idx + nV]).reshape(sV); idx += nV
        cD = dequantise(flat_q[idx:idx + nD]).reshape(sD); idx += nD

        coeffs.append((cH, cV, cD))

    if idx != flat_q.size:
        raise ValueError(f'Did not consume the whole coefficient stream: used {idx}, total {flat_q.size}')

    return coeffs


def read_ycc_job(data: bytes):
    """Parse a ``.job`` file, returning its header and the three channel payloads."""
    mv = memoryview(data)
    n = len(mv)
    off = 0

    def require(num_bytes: int, what: str):
        if off + num_bytes > n:
            raise ValueError(
                f'Truncated .job while reading {what}: need {num_bytes} bytes at offset {off}, '
                f'but only {n - off} bytes remain (file size {n}).'
            )

    def read_bytes(num_bytes: int, what: str) -> bytes:
        nonlocal off
        require(num_bytes, what)
        b = mv[off:off + num_bytes].tobytes()
        off += num_bytes
        return b

    def read_struct(fmt: str, what: str):
        nonlocal off
        size = struct.calcsize(fmt)
        require(size, what)
        val = struct.unpack_from(fmt, mv, off)
        off += size
        return val[0] if len(val) == 1 else val

    # Container header
    magic = read_bytes(4, 'magic')
    if magic not in (b'RGB0', b'YCC0'):
        raise ValueError(f'Bad magic {magic!r} (expected b"RGB0" or b"YCC0").')

    subsamp = read_struct('<B', 'subsamp')
    if subsamp not in (0, 1, 2):
        raise ValueError(f'Bad subsamp={subsamp} (expected 0, 1, or 2).')

    width = read_struct('<H', 'width')
    height = read_struct('<H', 'height')
    L = read_struct('<B', 'L')

    name_len = read_struct('<B', 'wavelet_name length')
    wavelet_bytes = read_bytes(name_len, 'wavelet_name bytes')
    try:
        wavelet_name = wavelet_bytes.decode('ascii')
    except UnicodeDecodeError as e:
        raise ValueError(
            f'wavelet_name is not ASCII at offset {off - name_len}: {wavelet_bytes!r}'
        ) from e

    # Encoder settings. Not needed for decoding, but they must be read to stay aligned.
    y_quant = read_struct('<B', 'y_quant')
    c_quant = read_struct('<B', 'c_quant')
    y_thresh = read_struct('<f', 'y_thresh')
    c_thresh = read_struct('<f', 'c_thresh')

    # Channel payloads
    channels = []
    for ch_i in range(3):
        chW = read_struct('<H', f'channel[{ch_i}].W')
        chH = read_struct('<H', f'channel[{ch_i}].H')
        min_val = read_struct('<f', f'channel[{ch_i}].min_val')
        step_size = read_struct('<f', f'channel[{ch_i}].step_size')
        total_count = read_struct('<I', f'channel[{ch_i}].total_count')
        encoded_count = read_struct('<I', f'channel[{ch_i}].encoded_count')

        byte_count = int(encoded_count) * 2  # uint16 values
        require(byte_count, f'channel[{ch_i}].encoded_values[{encoded_count}]')
        enc = np.frombuffer(mv, dtype='<u2', offset=off, count=int(encoded_count)).copy()
        off += byte_count

        channels.append({
            'W': int(chW),
            'H': int(chH),
            'min_val': float(min_val),
            'step_size': float(step_size),
            'total_count': int(total_count),
            'encoded_count': int(encoded_count),
            'encoded': enc,
        })

    # Trailing bytes usually mean the reader and writer disagree on the format.
    if off != n:
        raise ValueError(f'Extra trailing bytes: parsed {off} of {n} bytes (trailing {n - off}).')

    header = {
        'width': int(width),
        'height': int(height),
        'L': int(L),
        'wavelet_name': wavelet_name,
        'subsamp': int(subsamp),
        'y_quant': int(y_quant),
        'c_quant': int(c_quant),
        'y_thresh': float(y_thresh),
        'c_thresh': float(c_thresh),
    }
    return header, channels


def upsample_chroma(C: np.ndarray, H: int, W: int, subsamp: int) -> np.ndarray:
    """Bring a subsampled chroma channel back to full resolution by pixel repetition."""
    if subsamp == 0:  # 4:4:4
        return C[:H, :W]
    if subsamp == 1:  # 4:2:2
        return np.repeat(C, 2, axis=1)[:, :W]
    if subsamp == 2:  # 4:2:0
        return np.repeat(np.repeat(C, 2, axis=0), 2, axis=1)[:H, :W]
    raise ValueError('subsamp must be 0 (4:4:4), 1 (4:2:2), or 2 (4:2:0)')


def decode(path, original_path=None):
    """Decode a ``.job`` file and save the reconstruction as an uncompressed TIFF.

    If ``original_path`` is given, PSNR and SSIM are computed on the RGB images
    (as in ``process_codec_runs.ipynb``) along with the compression ratio, and
    returned as ``(psnr, ssim, ratio)``. Otherwise ``(None, None, None)`` is returned.
    """
    with open(path, 'rb') as f:
        data = f.read()
    header, ch_meta = read_ycc_job(data)

    print('Metadata:')
    for k, v in header.items():
        print(f'  {k}: {v}')

    H = int(header['height'])
    W = int(header['width'])
    L = int(header['L'])
    wavelet = header['wavelet_name']

    decoded_channels = []
    for idx_ch, ch in enumerate(ch_meta):
        flat_q = rle_decode(ch['encoded'], sentinel=SENTINEL)
        if flat_q.size != int(ch['total_count']):
            raise ValueError(f'Channel {idx_ch}: decoded length {flat_q.size} != total_count {ch["total_count"]}')

        coeffs_rec = build_coeff_tree_from_flat(
            flat_q, H=ch['H'], W=ch['W'], L=L, wavelet=wavelet,
            min_val=float(ch['min_val']),
            step=float(ch['step_size']),
            mode='symmetric',
        )

        rec = pywt.waverec2(coeffs_rec, wavelet, mode='symmetric')
        rec = rec[:H, :W]
        rec_u8 = np.clip(np.rint(rec), 0, 255).astype(np.uint8)
        decoded_channels.append(rec_u8)

    out_path = name_available(os.path.splitext(path)[0] + '_uncompressed.tiff')

    Y, Cb, Cr = decoded_channels
    subsamp = header['subsamp']

    Cb_full = upsample_chroma(Cb, H, W, subsamp)
    Cr_full = upsample_chroma(Cr, H, W, subsamp)
    Y_full = Y[:H, :W]

    rgb = Image.merge('YCbCr', (
        Image.fromarray(Y_full, mode='L'),
        Image.fromarray(Cb_full, mode='L'),
        Image.fromarray(Cr_full, mode='L'),
    )).convert('RGB')

    rgb.save(out_path, format='TIFF', compression=None)
    print('Saved reconstruction to', out_path)

    if original_path is None:
        print('No original_path provided; skipping PSNR/SSIM.')
        return None, None, None

    # Compare the reconstruction with the original image in RGB.
    orig_rgb = np.array(Image.open(original_path).convert('RGB'), dtype=np.uint8)
    rec_rgb = np.array(rgb, dtype=np.uint8)
    h = min(orig_rgb.shape[0], rec_rgb.shape[0])
    w = min(orig_rgb.shape[1], rec_rgb.shape[1])
    orig_rgb = orig_rgb[:h, :w]
    rec_rgb = rec_rgb[:h, :w]

    PSNR = psnr(orig_rgb, rec_rgb, data_range=255)
    SSIM = ssim(orig_rgb, rec_rgb, channel_axis=2, data_range=255)
    print(f'PSNR (RGB): {PSNR} dB')
    print(f'SSIM (RGB): {SSIM}')

    input_size = os.path.getsize(original_path)
    job_size = os.path.getsize(path)
    ratio = input_size / job_size

    print('Compressed size:', job_size, 'original file size:', input_size)
    print('Compression ratio (original : job):', ratio)
    return PSNR, SSIM, ratio


# --------------------------------- Command line ---------------------------------

def build_parser():
    p = argparse.ArgumentParser(prog='codec', description='Wavelet image compressor (.job format).')

    sub = p.add_subparsers(dest='cmd', required=True)

    pe = sub.add_parser('encode', help='Encode an image into a .job file')
    pe.add_argument('path', help='Input image path (e.g. .png, .jpg, .tiff)')
    pe.add_argument('-L', type=int, default=3, help='Number of DWT levels (e.g. 1, 2, 3, ...)')
    pe.add_argument('-w', '--wavelet', type=str, default='bior4.4', dest='wavelet_name',
                    help='PyWavelets wavelet name (e.g. haar, db4, bior4.4)')
    pe.add_argument('-yt', '--intensity_threshold', type=float, default=0.03, dest='y_thresh',
                    help='Luma threshold fraction tau (e.g. 0.05)')
    pe.add_argument('-ct', '--colour_threshold', type=float, default=0.05, dest='c_thresh',
                    help='Chroma threshold fraction tau (e.g. 0.05)')
    pe.add_argument('-yq', '--intensity_quant', dest='y_quant', type=int, default=8,
                    help=f'Luma quantisation bits, 1 to {MAX_QUANT_BITS} (8 gives 256 levels)')
    pe.add_argument('-cq', '--colour_quant', dest='c_quant', type=int, default=8,
                    help=f'Chroma quantisation bits, 1 to {MAX_QUANT_BITS} (8 gives 256 levels)')
    pe.add_argument('-c', '-chromasub', type=int, default=2, dest='chromasub', choices=(0, 1, 2),
                    help='Chroma subsampling: 0 = 4:4:4, 1 = 4:2:2, 2 = 4:2:0')

    pd = sub.add_parser('decode', help='Decode a .job file to an uncompressed TIFF')
    pd.add_argument('path', help='Input .job path')
    pd.add_argument('-o', '--original_path', help='Original image, used to report PSNR, SSIM and compression ratio')

    return p


def main():
    args = build_parser().parse_args()

    if args.cmd == 'encode':
        encode(
            path=args.path,
            L=args.L,
            wavelet_name=args.wavelet_name,
            y_thresh=args.y_thresh,
            c_thresh=args.c_thresh,
            y_quant=args.y_quant,
            c_quant=args.c_quant,
            chromasub=args.chromasub,
        )
    elif args.cmd == 'decode':
        decode(args.path, args.original_path)


if __name__ == '__main__':
    main()
