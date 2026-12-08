import scanpy as sc
from scverse_misc import Deprecation, deprecated

from infercnvpy._util import _check_adata_in_memory

from ._chromosome_heatmap import chromosome_heatmap, chromosome_heatmap_summary
from ._detectability import detectability
from ._spatial import spatial_cnv

__all__ = ["chromosome_heatmap", "chromosome_heatmap_summary", "detectability", "spatial_cnv", "tsne", "umap"]


@deprecated(Deprecation("0.8.0", "Use `sc.pl.embedding(adata, 'X_cnv_umap')` instead of `infercnvpy.pl.umap`."))
def umap(adata, **kwargs):
    """Plot the CNV UMAP.

    Thin wrapper around :func:`scanpy.pl.embedding`.

    Parameters
    ----------
    adata
        annotated data matrix with the UMAP of the CNV profiles in `adata.obsm["X_cnv_umap"]`
    **kwargs
        Additional arguments passed to :func:`scanpy.pl.embedding`, e.g. `color`.

    Returns
    -------
    Whatever :func:`scanpy.pl.embedding` returns: `None`, or the axes if `show=False`.
    """
    _check_adata_in_memory(adata, lazy=True)  # scanpy can't read the lazy `obs` and `obsm` of `read_lazy`
    return sc.pl.embedding(adata, "cnv_umap", **kwargs)


@deprecated(Deprecation("0.8.0", "Use `sc.pl.embedding(adata, 'X_cnv_tsne')` instead of `infercnvpy.pl.tsne`."))
def tsne(adata, **kwargs):
    """Plot the CNV t-SNE.

    Thin wrapper around :func:`scanpy.pl.embedding`.

    Parameters
    ----------
    adata
        annotated data matrix with the t-SNE of the CNV profiles in `adata.obsm["X_cnv_tsne"]`
    **kwargs
        Additional arguments passed to :func:`scanpy.pl.embedding`, e.g. `color`.

    Returns
    -------
    Whatever :func:`scanpy.pl.embedding` returns: `None`, or the axes if `show=False`.
    """
    _check_adata_in_memory(adata, lazy=True)  # scanpy can't read the lazy `obs` and `obsm` of `read_lazy`
    return sc.pl.embedding(adata, "cnv_tsne", **kwargs)
