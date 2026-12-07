# The SOG-XT format

SOG-XT is the scene format of KISS-GS: a 3D Gaussian Splatting scene with degree-3 spherical harmonics, stored as nine
lossless WebP images and a `meta.json`. This page describes version 1 so that you can write a reader or a writer
without looking at ffsplat.

The executable version of this page is [scripts/decode_sog_xt_reference.py](../scripts/decode_sog_xt_reference.py):
one file, numpy and Pillow. If the two ever disagree, the script is right and this page has a bug; please open an
issue. A published scene to test against is in
[tests/data/SyntheticNeRF-Chair-8k](../tests/data/SyntheticNeRF-Chair-8k) (8,000 Gaussians, 126 kB).

Where to look: [Container](#container) and [Planes](#planes) for the files, [meta.json](#metajson) for its keys,
[Decoding](#decoding) for the way from codes to Gaussians, [What an encoder may choose](#what-an-encoder-may-choose)
for what a writer is free to do and a reader must not assume, [Versions](#versions) for files that say `"version": 3`.

## Container

A scene is ten files: `meta.json` and nine image planes. They come in one of two packagings:

- a **folder** that holds the ten files (the published KISS-GS scenes are such folders);
- a **`.sog-xt` file**: a ZIP archive with the ten files at its root, stored without compression (method 0), since
  the planes are compressed already.

ffsplat writes the ZIP members in name order with the timestamp 1980-01-01 00:00 and mode 0644, so the same scene
always gives the same bytes. A reader should rely on none of this: find `meta.json` at the root, then open the files
it names.

The size of a scene, as the paper counts it, is the sum of the ten file sizes.

## Planes

Every plane is a lossless WebP with 8 bits per channel. `G` is `gridSide` and `S` is `shN.centroidSide` from
`meta.json`. The grid planes hold one Gaussian per pixel.

| plane             | file named by        | width × height | channels          | holds                                        |
| ----------------- | -------------------- | -------------- | ----------------- | -------------------------------------------- |
| mask              | `mask.files[0]`      | G × G          | R                 | which pixels hold a Gaussian                 |
| positions, low    | `means.files[0]`     | G × G          | RGB = x, y, z     | low byte of a 16-bit code                    |
| positions, high   | `means.files[1]`     | G × G          | RGB = x, y, z     | high byte of that code                       |
| opacities         | `opacities.files[0]` | G × G          | R                 | 8-bit code of the opacity logit              |
| scales            | `scales.files[0]`    | G × G          | RGB = three axes  | 8-bit codes of the log scales                |
| rotations         | `quats.files[0]`     | G × G          | RGBA = w, x, y, z | 8-bit codes of the quaternion components     |
| SH DC             | `sh0.files[0]`       | G × G          | RGB = r, g, b     | 8-bit codes of the degree-0 SH coefficient   |
| SH rest, codebook | `shN.files[0]`       | 5·S × 3·S      | RGB = r, g, b     | 8-bit codes of the centroids, as 3 × 5 tiles |
| SH rest, labels   | `shN.files[1]`       | G × G          | R = u, G = v      | per Gaussian, the position of its centroid   |

The rotation plane is the only one with an alpha channel; all others are RGB. The mask and the opacities repeat their
value in G and B, the labels have B = 0: read the channels listed above and ignore the rest.

In a browser, read the rotation plane without alpha premultiplication, or the codes of w, x and y come out wrong.

### File names

**The names come from `meta.json`. Do not hard-code them.** ffsplat names the planes, in the order of the table above:

- `active_mask.webp`
- `means_bytes_0.webp`
- `means_bytes_1.webp`
- `opacities.webp`
- `scales.webp`
- `quaternions.webp`
- `f_dc.webp`
- `f_rest_centroids.webp`
- `f_rest_labels.webp`

## meta.json

UTF-8 JSON, one object. A range (`mins`, `maxs`, `centroidsMins`, `centroidsMaxs`) is either one number, which
applies to every channel, or a list with one number per channel; a list of length one also applies to every channel.

| key                                   | type            | meaning                                                                                 |
| ------------------------------------- | --------------- | --------------------------------------------------------------------------------------- |
| `version`                             | integer         | `1`. See [Versions](#versions)                                                          |
| `format`                              | string          | `"sog-xt"`: this file follows the SOG-XT version numbering                              |
| `profile`                             | string          | `"SOG-XT"`, informative                                                                 |
| `count`                               | integer         | number of Gaussians = number of non-zero mask pixels                                    |
| `gridSide`                            | integer         | G, the side of the square grid; G·G ≥ `count`                                           |
| `mask.files`                          | list of strings | one file name                                                                           |
| `means.files`                         | list of strings | two file names: low byte, high byte                                                     |
| `means.mins`, `means.maxs`            | range           | 3 channels (x, y, z), of the signed-log positions                                       |
| `opacities.files`                     | list of strings | one file name                                                                           |
| `opacities.mins`, `opacities.maxs`    | range           | 1 channel, of the opacity logits                                                        |
| `scales.files`                        | list of strings | one file name                                                                           |
| `scales.mins`, `scales.maxs`          | range           | 3 channels, of the log scales                                                           |
| `quats.files`                         | list of strings | one file name                                                                           |
| `quats.mins`, `quats.maxs`            | range           | 4 channels (w, x, y, z), of the quaternion components                                   |
| `quats.encoding`                      | string          | `"direct"`: the four components are stored as they are                                  |
| `sh0.files`                           | list of strings | one file name                                                                           |
| `sh0.mins`, `sh0.maxs`                | range           | 3 channels (r, g, b), of the DC coefficients                                            |
| `shN.files`                           | list of strings | two file names: codebook, labels (in this order)                                        |
| `shN.layout`                          | string          | `"uv-codebook"`: labels are (u, v) positions in the codebook                            |
| `shN.coeffs`                          | integer         | K, SH coefficients per color channel after the DC; `15` (degree 3)                      |
| `shN.centroidSide`                    | integer         | S, the side of the square codebook; it has S·S centroids, S ≤ 256                       |
| `shN.tileRows`, `shN.tileCols`        | integer         | rows and columns of S × S tiles in the codebook image; `3` and `5` (rows · columns = K) |
| `shN.centroidsMins`, `.centroidsMaxs` | range           | 3·K channels, in the order r of coefficient 0 … K−1, then g, then b                     |
| `<attribute>.normalize`               | string          | `"observed-minmax"`, see [Codes to values](#codes-to-values)                            |

`normalize` is written for `opacities`, `scales`, `quats`, `sh0` and `shN`. `means` has no such key and is decoded
the same way: in version 1 there is no other normalization, and the reference decoder does not read the key. File
names are relative to the place of `meta.json`. Ignore keys you do not know.

## Decoding

The result is, per Gaussian: a position (3), an opacity in (0, 1), three scales (> 0), a rotation quaternion
(w, x, y, z) and SH coefficients [16, 3] (DC first, then 15, each with r, g, b). These are the quantities of the
original 3DGS code; the coordinate frame is that of the scene the model was trained on, the container stores no
transform.

### Codes to values

One rule serves every attribute. Take the codes `c` of a plane, and let `lo` and `hi` be the smallest and the largest
code **that occurs in the plane**: over all pixels, padding included, and over all channels of the plane together (one
`lo` and one `hi` per plane, not per channel). Then, for a code in channel `i`:

```text
n = (c - lo) / (hi - lo)                       # in [0, 1]; n = 0 if hi = lo
value = mins[i] + n * (maxs[i] - mins[i])
```

So `mins` is the value of the smallest code present and `maxs` the value of the largest, whatever these codes are. Do
not divide by 255 (or 65535): rotations and SH centroids use fewer levels, and their codes need not start at 0.

The reference decoder computes in float32. A float32 decoder that follows this page gives the same bits; one in
float64 agrees to about 1e-6.

### Mask and order

A pixel holds a Gaussian if the R value of the mask is not 0. The other pixels are padding that fills the square;
they can be anywhere in the grid, and their values in the other planes mean nothing (but count for `lo` and `hi`).

All grid planes share the layout: the Gaussian at row `y`, column `x` is at the same pixel in each of them. The scene
is the set of Gaussians at the active pixels. Their order carries no meaning; the reference decoder outputs them in
row-major order (index `y·G + x`).

### Positions

```text
c = low + 256 * high                           # per channel, 0 … 65535
m = value(c)                                   # lo, hi over the 16-bit codes of all three channels
position = sign(m) * expm1(|m|)                # expm1(a) = exp(a) - 1
```

### Opacities and scales

```text
opacity = 1 / (1 + exp(-value(c)))
scale   = exp(value(c))
```

The values before the sigmoid and the `exp` are what a 3DGS ply stores as `opacity` and `scale_0..2`. (The reference
decoder applies the sigmoid and inverts it again for its ply, in float32: where the opacity is close to 1, its
`opacity` column is up to 0.06 away from the plain value. Compare opacities, not logits.)

### Rotations

```text
(w, x, y, z) = value(c) of (R, G, B, A)
```

The components are quantized one by one, so the quaternion does not have length 1 (0.97 to 1.16 in the published
Chair scene), and w can be negative. Normalize it before use, as 3DGS renderers do.

### SH, degree 0

```text
sh[0] = value(c)                               # (r, g, b)
```

This is the coefficient (`f_dc_0..2` of a 3DGS ply), not a color.

### SH, degrees 1 to 3

The 15 remaining coefficients of a Gaussian come from a codebook of S·S centroids. Its image is a grid of
`tileRows` × `tileCols` = 3 × 5 tiles, each S × S pixels. Tile `k` (counted row by row, `k = 5·tileRow + tileCol`,
0 … 14) holds coefficient `k` of all centroids, with r, g, b in the image channels R, G, B. Inside a tile, the pixel
at column `u`, row `v` belongs to centroid (u, v).

The label plane gives each Gaussian its centroid: `u` in R, `v` in G, as plain integers (no normalization). So for a
Gaussian with label (u, v), coefficient `k` and color channel `ch` (0, 1, 2 for r, g, b):

```text
c = codebook[row (k div 5) * S + v, column (k mod 5) * S + u, channel ch]
sh[1 + k][ch] = centroidsMins[i] + n * (centroidsMaxs[i] - centroidsMins[i])     with i = ch * 15 + k
```

where `n` is `c` normalized as above, with `lo` and `hi` taken over the whole codebook image. The index `i` is also
the number of the ply property: `sh[1 + k][ch]` is `f_rest_{ch·15 + k}`.

## What an encoder may choose

A decoder must not assume any of these:

- **Quantization levels and code offsets**, for the 8-bit planes. ffsplat's defaults are all 256 levels for
  opacities, scales and SH DC, and 100 levels for rotations and SH centroids. `convert` writes the rotation codes
  1 … 100 (WebKit sets R, G and B to 0 where alpha is 0, so a writer should keep 0 out of the RGBA plane); the
  published scenes have 0 … 99. Whatever the encoder does, `mins` and `maxs` must be the values of the smallest and
  the largest code in the plane, padding included.
- **Ranges per channel or per plane.** `convert` writes a list per channel everywhere (of length one for the
  opacities); fine-tuning and the published scenes have one number for `means` and for `opacities`.
- **The value range itself.** `mins[i]` and `maxs[i]` need not be the extremes of channel `i`: a channel may use only
  a part of the code range. In the published Chair scene the first scale channel has the codes 2 … 255.
- **Grid side and padding.** Any G with G·G ≥ `count`; ffsplat rounds G up to a multiple of 8. Padding pixels can be
  anywhere and hold anything.
- **Order of the Gaussians in the grid.** ffsplat sorts them so that neighbors are similar (PLAS), which is what
  makes the planes compress; the order of the input is not kept.
- **Codebook size and order.** Any S from 1 to 256; ffsplat uses about one centroid per eight Gaussians, with S a
  multiple of 8, and sorts the centroids, too. Centroids may be unused.
- **Which of the equivalent rotations.** A Gaussian has several (quaternion, scales) pairs that give the same
  covariance (sign of the quaternion, permuted axes). ffsplat picks the one that compresses best, so w need not be
  the largest component, nor positive.
- **File names**, see above. The extension must match the codec; version 1 is lossless WebP for all nine planes.

Not open in version 1: the nine planes and their channel layout, 15 coefficients in 3 × 5 tiles, the transforms
(signed log, logit, log) and the normalization by the observed code range.

## Versions

SOG-XT numbers its own revisions, and `"format": "sog-xt"` says that a `meta.json` follows this numbering. This page is
`"version": 1`, the only version so far. A reader should check both keys before anything else and refuse what it does
not know.

**Your file says `"version": 3`?** Change it to `"version": 1` in its `meta.json` and it is a current scene (inside a
`.sog-xt` or zip archive, rewrite that one member; the size stays the same). An old reader or writer needs the same
one-value change. ffsplat and the reference decoder reject `"version": 3` with a message that points here.

The scenes on the KISS-GS project page from September to December 2026, and SOG-XT readers and writers written from
them, used `"version": 3`; apart from that one digit those files are byte-identical to the current ones. The value
changed because PlayCanvas published its own SOG version 3 in November 2026. PlayCanvas readers (the engine,
splat-transform) choose the decoder by `version` alone and ignore `format`: they took a SOG-XT `meta.json` for
PlayCanvas SOG, and splat-transform wrote a scene of NaN values without an error. PlayCanvas SOG never uses
`"version": 1` (its first version has no `version` key), so these readers now refuse a SOG-XT file.

## In ffsplat

```bash
ffsplat convert --input point_cloud.ply --output-format SOG-XT --output scene.sog-xt      # one stored ZIP
ffsplat convert --input point_cloud.ply --output-format SOG-XT --output scene --folder    # the ten files in a folder
ffsplat eval --input MipNeRF360-Garden-256k --dataset-path 360_v2/garden                  # a published scene
python scripts/decode_sog_xt_reference.py --input MipNeRF360-Garden-256k --output garden.ply
```

`convert` and `finetune` write a stored ZIP, or a folder with `--folder`; the published KISS-GS scenes are folders.
ffsplat reads both: it takes a folder with a `meta.json` and any ZIP archive for SOG-XT, and decodes from `meta.json`
alone (`sog_xt_decoding_ops` in `src/ffsplat/containers/sog_xt.py`). The reference decoder takes a folder, so unzip a
`.sog-xt` first.

Fine-tuning with `--sog-xt-train.quat-jpeg-q` or `--sog-xt.f-rest-centroids-range-mode rgb` writes variants that
`meta.json` cannot describe. They are not SOG-XT version 1 and carry a `container_meta.yaml` (ffsplat's
[YAML container](../CONTAINER_FORMAT.md)) instead.
