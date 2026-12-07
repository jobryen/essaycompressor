# Essay Compressor

A wavelet image compressor written alongside my third-year MA395 essay at the University of Warwick, *Wavelets, Multiresolution Analysis, and Their Application to Image Compression* (2026). It is deliberately simple: the aim is to test the ideas in the essay, not to compete with JPEG 2000.

## How it works

`final_compressor.py` encodes an image into a custom `.job` file and decodes it again.

1. Convert the image from RGB to YCbCr.
2. Optionally subsample the chroma channels (4:2:2 or 4:2:0).
3. For each channel, apply an L-level 2D discrete wavelet transform with PyWavelets.
4. Set every coefficient with magnitude below T = τ · max|c| to zero, where the maximum is taken over all subbands of the channel, including the approximation band.
5. Quantise the remaining coefficients uniformly with b bits. Thresholded coefficients get the code 0.
6. Flatten the subbands and run-length encode runs of zeros.
7. Write a header and the three channel streams to a `.job` file.

Decoding reverses these steps, upsamples the chroma channels and saves the result as an uncompressed TIFF.

## Usage

```bash
pip install -r requirements.txt

# Encode with the settings chosen in the essay (bior4.4, L = 4, τ = 0.01, 7 bits, 4:2:0)
python final_compressor.py encode photo.tiff -w bior4.4 -L 4 -yt 0.01 -ct 0.01 -yq 7 -cq 7 -c 2

# Decode, optionally comparing against the original image
python final_compressor.py decode photo_bior4.4_L4_yt0.01_ct0.01_yq7_cq7_4-2-0.job -o photo.tiff
```

| Option | Meaning | Default |
| --- | --- | --- |
| `-w`, `--wavelet` | PyWavelets wavelet name, e.g. `haar`, `db4`, `sym4`, `bior4.4` | `bior4.4` |
| `-L` | Number of decomposition levels | 3 |
| `-yt`, `-ct` | Threshold fraction τ for luma and chroma | 0.03, 0.05 |
| `-yq`, `-cq` | Quantisation bits for luma and chroma (1 to 15) | 8, 8 |
| `-c` | Chroma subsampling: 0 = 4:4:4, 1 = 4:2:2, 2 = 4:2:0 | 2 |
| `-o` (decode) | Original image, used to report RGB PSNR, SSIM and compression ratio | none |

## Repository contents

| File | Purpose |
| --- | --- |
| `final_compressor.py` | The encoder and decoder |
| `process_codec_runs.ipynb` | Rate-distortion plots by wavelet and by decomposition level, the PSNR heat map, Table 1 and the crop comparison (Figures 7 to 11) |
| `essay_images.ipynb` | The 2D Haar decomposition figure and the thresholding and quantisation example (Figures 3 and 6) |
| `sweep_in_memory_IMG_5138_20260319_211827.csv` | Results of the parameter sweep: four wavelets (haar, db4, sym4, bior4.4), 3 to 5 levels, a range of thresholds and quantisation depths, and all three chroma modes, with the same settings for luma and chroma in each run |
| `example image/` | The test photo stored losslessly (`imglossless.jp2`), the JPEG and JPEG 2000 versions at about 1 MB, and the `.job` reconstruction stored losslessly as JPEG 2000 (`imgjob.jp2`) for viewing |

The original photos (`IMG_5138.tiff`, `IMG_5419.tiff`) are not included because of their size. The notebooks expect them in a `compress_test.tmp/` folder next to the notebooks.

## The `.job` format

All values are little-endian.

| Field | Type |
| --- | --- |
| Magic bytes `RGB0` (the payload is Y, Cb, Cr) | 4 bytes |
| Chroma subsampling mode | uint8 |
| Image width, height | uint16, uint16 |
| Decomposition levels L | uint8 |
| Wavelet name length, then the name in ASCII | uint8, bytes |
| Luma and chroma quantisation bits | uint8, uint8 |
| Luma and chroma threshold fractions | float32, float32 |

Then, for each of Y, Cb and Cr: channel width and height (uint16), minimum coefficient and step size (float32), number of coefficients and number of encoded values (uint32), and the encoded values (uint16). A value of `0xFFFF` followed by a count marks a run of zeros.

## Limitations

- Run-length coding is the only entropy reduction. Huffman or arithmetic coding would shrink the files further.
- The threshold is global within each channel and also applies to the approximation band, which causes the halos around bright light sources discussed in the essay.
- Code 0 marks both a thresholded coefficient and the lowest quantisation bin, so the decoder maps both to exactly zero.
- Images can be at most 65535 pixels on each side, and quantisation is limited to 15 bits because `0xFFFF` is reserved as the run marker.

## License

MIT, see `LICENSE.md`.
