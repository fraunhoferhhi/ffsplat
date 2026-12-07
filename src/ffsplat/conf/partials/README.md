# YAML Partials

These YAML fragments are not runnable encoding profiles. They provide reusable transform blocks that the ablation runner can splice into full configs via OmegaConf composition. Each file preserves the field naming conventions of the source format pipelines.

Structure:

- `means/` – variants for the means attribute (residual codebooks, byte-split, etc.).
- `f_rest/` – blocks that operate on SH rest centroids and labels.

When importing a partial, deep copy it before mutation so the same structure can be re-used across multiple runs.
