# 3D Gaussian Splatting Container Format

This text started in February 2025 as the design essay for ffsplat's YAML container. The sections before
[Format Goals](#format-goals) (the survey of formats and community efforts) and
[Extensions and Future Work](#extensions-and-future-work) still say what the world and our plans looked like back then.
Kept in line with the code are [Bundled formats](#bundled-formats),
[Writing your own format](#writing-your-own-format), the YAML layout, the operations, the complete example and the
[SOG-XT container](#sog-xt-container) section.

## Introduction

3D Gaussian Splatting (3DGS) is an exciting method for representing radiance fields. The explicit nature of the list of primitives enables simple scene editing, which implicit or neural methods like Neural Radiance Fields (NeRFs) can't provide. The original implementation by INRIA stores these primitives as 3D points with attributes in `.ply` files, using `float32` values for each attribute. This consumes significant space, particularly due to the large number of spherical harmonics attributes (45), resulting in 248 bytes total per primitive (236 without the three unused normals), and Gigabyte-sized files for simple scenes. This has led to a wealth of research into optimizing storage and compressing 3DGS-based scenes. An overview over research directions can be found in this survey paper: [_3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods_](https://w-m.github.io/3dgs-compression-survey/) (Bagdasarian et al.).

## Compression Methods

These research methods utilize different approaches:

1. **Compaction**: Reducing the number of Gaussians while maintaining similar quality
2. **Compression**: Compressing the resulting primitives to minimize storage requirements

Research has shown that combining compaction and compression can reduce total storage size by over 100x compared to vanilla 3DGS PLY format. Compaction generally yields linear storage space reduction relative to the number of primitives reduced, and is mostly independent of the chosen compression format, so it is not a focus point here.

In compression research, different tools and ideas are presented, but methods often share similarities or build upon the same concepts and building blocks, such as vector quantization.

## Community progress towards a universal 3DGS format

The 3DGS community has been [discussing](https://github.com/mkkellogg/GaussianSplats3D/issues/47) to standardize a universal format, but has not reached a consensus yet.

Standardization efforts are underway to [integrate 3DGS into `.gltf`](https://github.com/KhronosGroup/glTF/issues/2454).

A townhall on 3DGS Standardization was held by the Metavision Standards Forum, with [slides](https://metaverse-standards.org/presentations-videos/#msf_presentations) and [video recording](https://youtu.be/0xdPpKSkO3I) available.

A [Gaussian Splatting Container Format](https://github.com/SharkWipf/gaussian-splatting-container-format) was discussed by the MrNeRF community on Discord around late 2024. This proposal is an evolution of this work. Through trying to build an implementation of the format, we extended the original proposal with the ideas of adding the field pipeline description to the metadata.

## Current Formats

To make 3DGS methods usable in real-world applications, we need formats widely supported by training methods, renderers, and interactive editors. Currently available formats include:

- Original 3DGS `.ply` format
- SuperSplat `.splat`
- [Niantic `.spz`](https://scaniverse.com/spz)
- [gsplat compressed SOG](https://docs.gsplat.studio/main/apis/compression.html)

3DGS is the most popular radiance field method and has seen a wide adoption through research, and starting to see adoption in industry. Meanwhile, there have sprung up variants that modify the splat representation (like [2DGS](https://surfsplatting.github.io)), modify the rendering of primitives ([EVER](https://half-potato.gitlab.io/posts/ever/), [3DGRT](https://gaussiantracer.github.io)), or propose different non-splat based alternatives for radiance fields, which are still explicit. There we have [Plenoxels](https://alexyu.net/plenoxels/), a method that precedes 3DGS, and the recent works [RadFoam](https://radfoam.github.io) and [SVRaster](https://svraster.github.io). Finally, there's the neural and implicit Radiance Field methods, such as [Zip-NeRF](https://jonbarron.info/zipnerf/) and [Instant NGP](https://github.com/NVlabs/instant-ngp).

Research papers often produce single-use formats that try to demonstrate an idea, while not looking for usability and interoperability. Which leads to users of the technology missing out on the latest developments.
Our goal here is to provide a format that allows the description of radiance fields pipelines and their storage, to allow a common language and baseline.
We will start with an explicit description of the .ply format used in 3DGS. Next, we'll describe a compressed 3DGS format based on [Self-Organizing Gaussians (SOG)](https://fraunhoferhhi.github.io/Self-Organizing-Gaussians/), which uses standard image codecs to store the attributes, which makes it simple to be decoded in any software, even web browsers.

It is currently impossible to see which radiance field method will have the widest adoption in a few years. Thus many in the industry are hesitant to proceed with standardization (see the 3DGS Townhall by the MSF). But we hope this proposal helps the community formalize some of the descriptions, bringing clarity to current storage options, and allow novel methods to be compressible with little additional work.

## Vantage points and Scene Description Format

To describe a radiance field (RF) scene effectively, we need a consistent format that considers different perspectives or vantage points:

1. **Renderer's View**: Requires data to produce an output image given camera parameters. For 3DGS, this means a list of splatting primitives with their attributes. The renderer takes the primitives and a camera configuration, and produces the splats, then blends them into the final output image.

2. **Storage View**: Defines how data is stored in files. For example, 3DGS uses `.ply` files where attributes like position coordinates "x", "y", "z" are stored separately but become "means" for the renderer. Similarly, spherical harmonics are split into `f_rest_0` through `f_rest_44` attributes.

3. **Decoder's View**: Describes how to read files and process them into renderer-compatible format. This includes combining xyz coordinates into means and applying transformations like sigmoid to opacity values.

4. **Encoder's View**: Outlines the steps to process scene data into storage formats. For the .ply format these are very straightforward steps: take the scene parameters, split them into individual one-dimensional lists, store in .ply. For compression methods like Self-Organizing Gaussians, this involves sorting operations, vector quantization, and image compression with scene-specific parameters. All these steps have parameters that need to be tweaked per scene, which we need to somehow determine at compression time. The final format does not need to know about these, but may still want to keep them as metadata, to reproduce these results.

**Usually the details of each format are somewhat hidden in code or in a technical report. Our goal is to make these details explicit and visible. This includes both storage and the processing required to decode the stored files back into scene parameters.**

By describing the building blocks of formats such as 3DGS .ply, .spz or gsplat compression, we hope to enable better tooling, interoperability, and faster iteration for novel methods. When the building blocks are in place, it should become much simpler for a novel representation to create a well-compressible and well-readable format.

We attempted to describe gaussian splatting scenes with the gs-container-format, in a file-centric view (github.com/SharkWipf/gaussian-splatting-container-format/). This file-centric view allows the description of what is needed to store on disk, but does not show the steps to decode these files into the scene parameters given to the renderer. This would still be hidden, implementation-specific.

Thus additionally to describing the files stored, we also want to describe explicitly how to decode them into the scene parameters.

This should allow us to build decoders in dynamic languages such as Python, which can decode a whole set of different formats.
But then, we still require dedicated high-performance decoders, to e.g. open 3DGS scenes in editors and viewers.
To enable allowing to build decoders for a fixed set of features, like the very strictly specified .spz which doesn't allow for lots of wiggle room, we require another description: a schema, that allows to specify which features to expect. We can validate our container metadata description against such a schema, and then build high-performance decoders.

## Format Goals

Our goals with this format are to:

1. Make format details explicit and visible rather than hidden in code or technical reports
2. Enable better tooling and interoperability between different methods
3. Support faster iteration for novel representation methods
4. Provide clear descriptions for both file storage and decoding steps

We now aim to explicitly describe both the storage format and the decoding process to enable:

- Building flexible decoders in languages like Python that can handle different formats
- Creating dedicated high-performance decoders for specific formats
- Validating container metadata against schemas for consistency

## Bundled formats

Each is a YAML file in `src/ffsplat/conf/format/`; pass its name as `--output-format`, or the path of a modified copy.
The last column gives the names an earlier public snapshot of ffsplat used.

| format                       | what it is                                                                                                                                                                                                                                   | formerly             |
| ---------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------- |
| `3DGS-INRIA.ply`             | the original 3DGS ply                                                                                                                                                                                                                        |                      |
| `3DGS-INRIA-nosh.ply`        | the same with SH degree 0 only: keeps the first SH coefficient of an input of any SH degree                                                                                                                                                  |                      |
| `SOG-web-png`                | Self-Organizing Gaussians: PLAS-sorted attribute images, k-means SH (up to 65,536 clusters), PNG                                                                                                                                             |                      |
| `SOG-lossless`               | float32 attributes packed into RGBA PNGs, bit-exact                                                                                                                                                                                          |                      |
| `SOG-codebook`               | every attribute as 8-bit indices into a 256-entry uniform codebook per channel (means with a residual codebook); SH centroids PLAS-sorted, labels as u/v                                                                                     | `SOG-opt-1101`       |
| `SOG-codebook-align`         | `SOG-codebook` plus the inverse sort permutation, so decoded order = input order (for `ffsplat analyze`); 256-entry SH centroid codebook                                                                                                     | `SOG-opt-1101-align` |
| `SOG-codebook-hq`            | `SOG-codebook` with one SH codebook per band and extra residual stages for means and scales: larger, closer to the input                                                                                                                     | `SOG-opt-1108`       |
| `SOG-grid-png`               | `SOG-web-png` on a padded square grid with an active mask, SH labels as u/v into a sorted centroid atlas, PNG + oxipng                                                                                                                       | `SOG-opt-1218`       |
| `SOG-grid-covsym`            | `SOG-grid-png` plus covariance-symmetry optimisation; each plane in the smallest of WebP, PNG, AVIF (`heif` extra), JXL                                                                                                                      | `SOG-opt-1307`       |
| `SOG-XT`                     | the KISS-GS format: like `SOG-grid-covsym`, with one SH centroid per 8 Gaussians, quaternions and SH centroids in 100 levels, every plane as lossless WebP; nine images and a `meta.json` in one ZIP file ([docs/sog-xt.md](docs/sog-xt.md)) |                      |
| `SOG-XT-container-meta-yaml` | the same encoding with ffsplat's `container_meta.yaml` instead of `meta.json`, and quaternion codes 0 to 99 instead of 1 to 100 (same decoded values); the form the paper measured                                                           | `SOG-XT-1504`        |
| `SOG-XT-codebook-ablation`   | SOG-XT layout with lexicographically sorted SH centroids in 960-wide rows (paper ablation)                                                                                                                                                   |                      |

## Writing your own format

A format YAML is the encoding side of a container: the list of operations that turns a scene into files. ffsplat
starts with the fields `means`, `scales`, `opacities`, `quaternions` and `sh`, as a renderer takes them, and runs the
`ops` top to bottom. Each transform also returns the steps a decoder needs to undo it. ffsplat collects them and
writes them, in reverse order, as the `ops` of `container_meta.yaml` ([Container Structure](#container-structure)):
you write the encoder and get the decoder with it. This is how `3DGS-INRIA.ply.yaml` stores the scales:

```yaml
ops:
  - input_fields: [scales]
    transforms:
      - remapping:
          method: log
      - split:
          split_size_or_sections: 1
          dim: 1
          squeeze: true
          to_fields_with_prefix: point_cloud.ply@scale_

  - input_fields:
      from_fields_with_prefix: point_cloud.ply@
    transforms:
      - write_file:
          type: ply
          file_path: point_cloud.ply
```

Each op names its `input_fields` (a list, or all fields with a prefix) and the `transforms` to run on them, each one a
name with its parameters. `remapping` changes `scales` in place; `split` makes new fields, named by its parameters:
`point_cloud.ply@scale_0` to `scale_2`. Writing a file is a transform too: `write_file` with `type: ply` puts its
input fields into one ply, with `type: image` each field becomes an image named after it (`opacities.png`). From these
two ops ffsplat derives the scales part of the [Complete Format Example](#complete-format-example): `read_file`,
`combine`, `remapping` with `exp`. [Operation Processing Order](#operation-processing-order) holds for a format too.

Above `ops`, a format needs `profile`, `profile_version` and `scene`. The `profile` picks the output: a name ending in
`.ply` gives one ply file, any other name a folder with `container_meta.yaml`. `SOG-XT` is the exception, a ZIP in
which the format's last op has turned the collected steps into a `meta.json` ([SOG-XT container](#sog-xt-container)).

To write your own, copy a bundled format, change it and pass its path as `--output-format`. `ffsplat live` lets you
try parameters in the browser ("Save encoding parameters" writes them as a format YAML); `ffsplat compare` and
`ffsplat sweep` take the path too and measure the result ([docs/usage.md](docs/usage.md#commands) has the other
commands). The names of all transforms are the keys of `transformation_map` in
`src/ffsplat/models/transformations/__init__.py`; [Operations](#operations) explains a few.

## YAML Metadata Format

We use YAML to describe the components required to render a radiance field, as it is:

- Human-readable
- Machine-readable
- Capable of storing lists and dictionaries simply
- Doesn't require quotes for string keys or values

The metadata file (`container_meta.yaml`) is stored alongside the compressed files. The entire package (metadata plus data files) can be zipped (either with compression or just storage if files are already compressed like PNG) and given a custom file extension and MIME type.

**Proposed file extension**: `.smurfx` (Smashingly Marvellous Universal Radiance Field eXchange)

## Container Structure

A container metadata file holds:

1. **General information**: `container_identifier` (`smurfx`), `container_version`, `packer` (the software that wrote
   it) and `meta` (room for free metadata; ffsplat writes it empty)
2. **Profile**: `profile` (the format family, e.g. `3DGS-INRIA.ply` or `SOG-web`) and `profile_version`
3. **Scene**: the primitive type and the parameters a renderer needs (see [Scene Representation](#scene-representation))
4. **Ops**: the decoding steps, an ordered list. Each op names its `input_fields` and applies a list of `transforms` to them; reading a file is a transform too.

The examples below are from `src/ffsplat/conf/decoding_templates/3DGS-INRIA.ply_decoding_template.yaml`, which describes an INRIA ply (its file path is set when decoding). The `container_meta.yaml` of an encoded scene has the same structure, with its file names and value ranges filled in.

Reading the ply makes all vertex attributes available as fields with the given prefix:

```yaml
ops:
  - input_fields: []
    transforms:
      - read_file:
          file_path: point_cloud.ply
          type: ply
          field_prefix: point_cloud.ply@
```

## Operations

To support the standard 3DGS `.ply` format, the following operations are needed.

### Operation Types

The operations in our format reflect different types of data transformations that occur during decoding:

- **Remapping**: 1 field → 1 field (transforms values in a field)
- **Concat/Stack**: N fields → 1 field (combines multiple fields into one)
- **Split**: 1 field → N fields (opposite of concat, separates a field)
- **Lookup**: 2 fields → 1 field (uses one field to look up values in another)
- **File decoders**:
  - PLY decoder: 1 file → N fields (extracts multiple attributes)
  - Image decoder: 1 file → 1 field (converts image data to tensor)

It's difficult to map all operations into a single category since operations can have one or multiple inputs and one
or multiple outputs. This is the motivation for a single list of ops, where every op names the fields it works on;
the file decoders are part of that list (an earlier draft kept them in a separate files view).

### Combine Operation

This operation merges the op's input fields into a single output field, named by `to_field`. The ply needs two of its
methods (the compressed formats use others, such as `bytes`):

1. **Stack**: Creates a new dimension and stacks fields along it. For example, stacking `f_dc_0`, `f_dc_1`, and `f_dc_2` into `f_dc [N x 3]`.

2. **Concat**: Combines fields along an existing dimension. For example, concatenating `f_dc [N x 1 x 3]` and `f_rest [N x 15 x 3]` into `sh [N x 16 x 3]`.

Input fields can be specified in two ways:

- As a list of names: `input_fields: [f_dc, f_rest]`
- Using a prefix: `input_fields: {from_fields_with_prefix: point_cloud.ply@f_rest_}`

```yaml
- input_fields:
    from_fields_with_prefix: point_cloud.ply@f_dc_
  transforms:
    - combine:
        method: stack
        dim: 1
        to_field: f_dc
```

### Reshape Operation

This operation replaces dimension `start_dim` of a tensor by `shape`; here `f_dc [N x 3]` becomes `[N x 1 x 3]`. A dimension value of -1 means it will be automatically calculated based on the total number of elements.

```yaml
- input_fields: [f_dc]
  transforms:
    - reshape:
        start_dim: 1
        shape: [1, 3]
```

### To_field Operation

Transforms like `reshape` and `remapping` keep the name of their field; `to_field` gives the result a new name:

```yaml
- input_fields: [point_cloud.ply@opacity]
  transforms:
    - remapping:
        method: sigmoid
    - to_field:
        to_field_name: opacities
```

### Remapping Operation

Applies a mathematical function to transform field values:

- `exp`: Exponential function for scaling attributes
- `sigmoid`: Sigmoid function for opacity values

```yaml
- input_fields: [scales]
  transforms:
    - remapping:
        method: exp
```

### Operation Processing Order

Ops run in list order; the transforms of an op run top to bottom. Each transform reads the op's `input_fields` as the
previous one left them, so a transform that writes its result under a new name (`combine`, `to_field`) comes last in
its op. All transforms are registered in `src/ffsplat/models/transformations/__init__.py`.

## Scene Representation

The `scene` section in the metadata file defines what primitives we expect and their required parameters:

```yaml
scene:
  primitives: 3DGS-INRIA
  params:
    - means
    - scales
    - opacities
    - quaternions
    - sh
```

These parameters are used to create the appropriate scene representation object that can be passed to a renderer.

## 3DGS Pipeline and Lifecycle

The 3DGS pipeline can be viewed from different perspectives:

### Training Pipeline

1. **Initialization**: Attribute buffers are initialized from Structure from Motion (SfM)
2. **Forward Pass**: Attributes are concatenated, activation functions applied, and passed to renderer
3. **Backward Pass**: Inverse activation methods are applied for optimization

### Encoding Pipeline

1. **Input**: Final trained buffers are processed with the training forward pass
2. **Encoding**: Novel encoding algorithms produce optimized buffers/indices
3. **Storage**: The encoded files are stored with metadata

### Decoding Pipeline

1. **Input**: Container with encoded files and metadata is loaded
2. **Processing**: Files are decoded into raw field data and transformed according to the field operations
3. **Output**: Scene parameters ready for the renderer

## SOG-XT container

SOG-XT, the format of the KISS-GS paper, does not use this YAML container: a scene is nine lossless WebP planes and a
`meta.json`, in a stored ZIP (`.sog-xt`) or a folder. Its specification is a page of its own,
[docs/sog-xt.md](docs/sog-xt.md): the files, every key of `meta.json`, how to decode each attribute, and the SOG-XT
version numbering (`"version": 1`, and what to do with a file that says `"version": 3`).

## ffsplat Tool Functionality

The ffsplat tool provides a comprehensive solution for working with 3D Gaussian Splatting formats:

1. **Decoding**: Convert various RF formats into PyTorch tensors for rendering
2. **Encoding**: Convert PyTorch representations into efficient storage formats
3. **Format Conversion**: Transform between different 3DGS formats
4. **Core Primitives**: Shared implementation of Gaussian primitives for Python-based applications

This enables a unified approach to handling various radiance field formats while maintaining interoperability between different implementations.

## Complete Format Example

Let's look at a complete example of the 3DGS INRIA PLY format description from `3DGS-INRIA.ply_decoding_template.yaml`:

```yaml
container_identifier: smurfx
container_version: 0.1

# this is a template file for .ply files without any metadata
packer: unknown

profile: 3DGS-INRIA.ply
profile_version: 0.1

meta:

scene:
  primitives: 3DGS-INRIA
  params:
    - means
    - scales
    - opacities
    - quaternions
    - sh

ops:
  - input_fields: []
    transforms:
      - read_file:
          file_path: "/placeholder/path/to/your/3dgs_inria_ply_file.ply"
          type: ply
          field_prefix: point_cloud.ply@

  - input_fields:
      from_fields_with_prefix: point_cloud.ply@f_dc_
    transforms:
      - combine:
          method: stack
          dim: 1
          to_field: f_dc

  - input_fields: [f_dc]
    transforms:
      - reshape:
          start_dim: 1
          shape: [1, 3]

  - input_fields:
      from_fields_with_prefix: point_cloud.ply@f_rest_
    transforms:
      - combine:
          method: stack
          dim: 1
          to_field: f_rest

  - input_fields: [f_rest]
    transforms:
      - reshape:
          start_dim: 1
          shape: [3, -1] # 3, 8 or 15 coefficients (SH degree 1-3); a ply without f_rest decodes as 3DGS-INRIA-nosh.ply
      - permute:
          dims: [0, 2, 1]

  - input_fields: [f_dc, f_rest]
    transforms:
      - combine:
          method: concat
          dim: 1
          to_field: sh

  - input_fields:
      from_fields_with_prefix: point_cloud.ply@rot_
    transforms:
      - combine:
          method: stack
          dim: 1
          to_field: quaternions

  - input_fields: [point_cloud.ply@x, point_cloud.ply@y, point_cloud.ply@z]
    transforms:
      - combine:
          method: stack
          dim: 1
          to_field: means

  - input_fields:
      from_fields_with_prefix: point_cloud.ply@scale_
    transforms:
      - combine:
          method: stack
          dim: 1
          to_field: scales

  - input_fields: [scales]
    transforms:
      - remapping:
          method: exp

  - input_fields: [point_cloud.ply@opacity]
    transforms:
      - remapping:
          method: sigmoid
      - to_field:
          to_field_name: opacities
```

This complete example shows how a standard 3DGS .ply file is decoded into PyTorch tensors ready for rendering. The following operations are performed:

1. The decoder reads the .ply file, extracting all vertex attributes with the prefix `point_cloud.ply@`.
2. The fields are processed according to their operations:
   - Position coordinates (x, y, z) are stacked to form the `means` tensor.
   - Scale values are stacked and then exponentiated.
   - Rotation values are stacked to form quaternions.
   - Color data is processed in two parts:
     - Base colors (`f_dc_0`, `f_dc_1`, `f_dc_2`) are stacked and reshaped.
     - Higher-order spherical harmonics (`f_rest_0` through `f_rest_44`) are stacked, reshaped and permuted.
     - These are then concatenated to form the complete `sh` tensor.
   - Opacity values are transformed with a sigmoid function.
3. Finally, the processed fields are used to create a `Gaussians` object ready for rendering.

## Extensions and Future Work

The format can be extended to support other radiance field representations:

### Other Primitives

While the initial focus is on 3DGS, the format could be extended to support:

- 2D Gaussians
- Radiant Foam
- Neural representations (NeRF variants), Instant-NGP
- Hybrid representations

### Schema Validation

A schema system will allow:

- Validation of container metadata
- Feature detection for decoders
- Standardized extensions

## Conclusion

The Radiance Field Container Format provides a flexible, explicit way to describe radiance field scenes and their storage formats. By separating the storage format from the decoding process, we enable:

1. Better interoperability between different implementations
2. Clearer documentation of format specifications
3. Faster development of new compression techniques
4. Simplified sharing of 3D scenes across platforms

The ffsplat tool implements this format, providing a unified approach to handling various radiance field formats while maintaining compatibility with existing workflows.
