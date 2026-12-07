"""The SOG-XT codec as Python modules, the differentiable encode and decode that fine-tuning trains through.

`ffsplat.containers.sog_xt` is not part of it: it translates between a container's meta.json and decoding operations
for every reader and writer of SOG-XT containers, this package included.

- `core.py`: structure (layout, codebook), quantize/dequantize, decode from tensor storage
- `container.py`: container bytes and meta.json
- `losses.py`: fine-tuning losses
- `templates/`: the decoding templates of fine-tuned scenes that meta.json cannot describe
"""
