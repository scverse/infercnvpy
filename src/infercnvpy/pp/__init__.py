import scanpy as sc
from anndata import AnnData
from anndata.acc import A

from infercnvpy import tl
from infercnvpy._logging import log
from infercnvpy._util import _as_matrix, _deprecated_wrapper

__all__ = ["neighbors"]


@_deprecated_wrapper(
    "pp.neighbors",
    pca_first=True,
    note=" It stores the connectivities in `obsp['cnv_neighbors']` instead of `obsp['cnv_neighbors_connectivities']`.",
)
def neighbors(
    adata: AnnData,
    *,
    use_rep: str = "cnv_pca",
    key_added: str = "cnv_neighbors",
    inplace: bool = True,
    copy: bool = False,
    **kwargs,
):
    """Compute the neighborhood graph based on the result from :func:`infercnvpy.tl.infercnv`.

    Thin wrapper around :func:`scanpy.pp.neighbors`.

    Parameters
    ----------
    adata
        AnnData object
    use_rep
        Key under which the PCA of the results of :func:`infercnvpy.tl.infercnv`
        are stored in anndata. If not present, attempts to run :func:`infercnvpy.tl.pca`
        with default parameters.
    key_added
        Distances are stored in `.obsp[key_added + "_distances"]` and connectivities in
        `.obsp[key_added + "_connectivities"]`.
    inplace
        If `False`, return a modified copy of adata, as `copy=True`.
    copy
        Return a modified copy of adata and leave adata unchanged.
    **kwargs
        Arguments passed to :func:`scanpy.pp.neighbors`.

    Returns
    -------
    A modified copy of adata if `copy=True` (or `inplace=False`), otherwise `None`.
    Sets the following fields:

    `adata.obsp["{key_added}_distances"]` : :class:`scipy.sparse.csr_matrix`
        Distances between each cell and its nearest neighbors.
    `adata.obsp["{key_added}_connectivities"]` : :class:`scipy.sparse.csr_matrix`
        Weighted adjacency matrix of the neighborhood graph.
    `adata.uns[key_added]` : :class:`dict`
        Keys of the two matrices and the parameters, as recorded by
        :func:`scanpy.pp.neighbors`.
    `adata.obsm["X_cnv_pca"]` : :class:`numpy.ndarray`
        Only if `use_rep="cnv_pca"` and it is missing: the PCA computed with
        :func:`infercnvpy.tl.pca` at default settings. This is set on adata even
        with `copy=True`.
    """
    copy = copy or not inplace
    if f"X_{use_rep}" not in adata.obsm and use_rep == "cnv_pca":
        tl._cnv_pca(adata)
        log.info("neighbors: computed X_cnv_pca with default parameters, as it was not in adata.obsm")
    if f"X_{use_rep}" not in adata.obsm:
        raise ValueError(f"Did not find X_{use_rep} in `.obsm.keys()`. You need to compute it first.")
    _as_matrix(adata.obsm[f"X_{use_rep}"], f"`obsm['X_{use_rep}']`")  # the "load it first" error for a lazy matrix

    if copy:
        adata = adata.copy()
    graph = {"connectivities": A.obsp[f"{key_added}_connectivities"], "distances": A.obsp[f"{key_added}_distances"]}
    sc.pp.neighbors(adata, use=A.obsm[f"X_{use_rep}"], out=graph, **kwargs)
    adata.uns[key_added] = adata.uns.pop(f"{key_added}_connectivities")  # where scanpy stored it before 1.13
    return adata if copy else None
