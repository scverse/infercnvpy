from typing import Literal

import numpy as np
import scanpy as sc
from anndata import AnnData
from anndata.acc import A
from scverse_misc import Deprecation, deprecated

from infercnvpy._logging import log
from infercnvpy._util import (
    _as_matrix,
    _check_adata_in_memory,
    _check_graph_in_memory,
    _copy_for_inplace_false,
    _deprecated_positional,
    _graph_key,
)

from ._copy_number import copy_number
from ._detectability import detectability
from ._infercnv import infercnv
from ._scores import cnv_score, ithcna, ithgex
from ._spatial import spatial_regions

__all__ = [
    "cnv_score",
    "copy_number",
    "copykat",
    "detectability",
    "infercnv",
    "ithcna",
    "ithgex",
    "leiden",
    "pca",
    "spatial_regions",
    "tsne",
    "umap",
]


# TODO: remove in about 0.9.0
def copykat(*args, **kwargs):
    """Replaced by :func:`~infercnvpy.tl.copy_number`.

    .. deprecated:: 0.7.0
    """
    raise NotImplementedError(
        "`tl.copykat` was replaced by `tl.copy_number`. Use "
        "`cnv.tl.copy_number(adata, reference_key=..., reference_cat=...)`, with the normal cells of CopyKAT's "
        "`norm_cell_names` as the reference; it writes per-cell labels to `adata.obs['copy_number']` and the copy "
        "number profiles to `adata.obsm['X_copy_number']`."
    )


def _cnv_pca(adata: AnnData) -> None:
    """`adata.obsm["X_cnv_pca"]`, the PCA of `X_cnv` at the defaults of the deprecated `tl.pca`."""
    if "X_cnv" not in adata.obsm:
        raise KeyError("X_cnv is not in adata.obsm. Did you run `tl.infercnv`?")
    _as_matrix(adata.obsm["X_cnv"], "`obsm['X_cnv']`")  # a lazy matrix raises the "load it first" error
    sc.pp.pca(adata, use=A.obsm["X_cnv"], out=A.obsm["X_cnv_pca"], zero_center=False, svd_solver="arpack")
    del adata.uns["X_cnv_pca"]  # the wrappers stored only the coordinates


def _instead(func: str) -> str:
    """The end of a deprecation message: what it replaces, and where `A` comes from."""
    return f" instead of `infercnvpy.{func}`, with `from anndata.acc import A`."


#: The scanpy call of the PCA, for the functions that computed it when it was missing.
_PCA_FIRST = "After `sc.pp.pca(adata, use=A.obsm['X_cnv'], out=A.obsm['X_cnv_pca'], zero_center=False, svd_solver='arpack')`, use "


@deprecated(
    Deprecation(
        "0.8.0",
        "Use `sc.tl.leiden(adata, use=A.obsp['cnv_neighbors'], out=A.obs['cnv_leiden'], flavor='igraph', "
        "n_iterations=2, directed=False)`" + _instead("tl.leiden"),
    )
)
@_deprecated_positional("neighbors_key", "key_added", "inplace")
def leiden(
    adata: AnnData,
    *,
    neighbors_key: str = "cnv_neighbors",
    key_added: str = "cnv_leiden",
    inplace: bool = True,
    flavor: Literal["igraph", "leidenalg"] | None = None,
    n_iterations: int | None = None,
    directed: bool | None = None,
    copy: bool = False,
    **kwargs,
):
    """Perform leiden clustering on the CNV neighborhood graph.

    Thin wrapper around :func:`scanpy.tl.leiden`. Unlike scanpy, it uses the
    `igraph` implementation by default, which is faster and does not raise scanpy's
    flavor warning. Pass `flavor="leidenalg"` for the previous default.

    .. versionchanged:: 0.7.0
        The default implementation changed from `leidenalg` to `igraph`, with
        `n_iterations=2` and `directed=False`, ahead of the same change in scanpy.
        Cluster labels differ from earlier versions. New argument `copy` to get a modified
        copy of adata. All arguments after `adata` are keyword-only; passing them positionally,
        as in 0.6, still works with a :class:`FutureWarning` until 0.8.0.

    .. deprecated:: 0.7.0
        `inplace=False` returns a modified copy of adata, with a :class:`FutureWarning`. From 0.8.0, it
        will return the cluster labels without changing adata, as the other functions of infercnvpy
        return their results. Use `copy=True` for a modified copy.

    Parameters
    ----------
    adata
        Annotated data matrix.
    neighbors_key
        Key under which the result of :func:`infercnvpy.pp.neighbors` is stored in adata.
    key_added
        Key under which the cluster labels are stored in `adata.obs`.
    inplace
        If `True`, store the result in adata. `False` is deprecated, see above.
    flavor
        Leiden implementation, see :func:`scanpy.tl.leiden`. Default: `"igraph"`, or
        `"leidenalg"` when `partition_type` is passed, which only leidenalg supports.
    n_iterations
        Number of iterations of the Leiden algorithm. Default: `2` for `flavor="igraph"`,
        scanpy's default (`-1`, until convergence) for `flavor="leidenalg"`.
    directed
        Whether to treat the graph as directed. Default: `False` for `flavor="igraph"`
        (the only value igraph supports), scanpy's default for `flavor="leidenalg"`.
    copy
        Return a modified copy of adata and leave adata unchanged.
    **kwargs
        Additional arguments passed to :func:`scanpy.tl.leiden`, e.g. `resolution`
        or `random_state`.

    Returns
    -------
    A modified copy of adata if `copy=True` (or `inplace=False`), otherwise `None`.
    Sets the following fields:

    `adata.obs[key_added]` : :class:`pandas.Categorical`
        Cluster label of each cell.
    `adata.uns[key_added]["params"]` : :class:`dict`
        Parameters of the clustering, as recorded by :func:`scanpy.tl.leiden`.
    """
    copy = _copy_for_inplace_false("leiden", inplace, copy, future="the cluster labels as a categorical Series")
    if flavor is None:
        flavor = "leidenalg" if "partition_type" in kwargs else "igraph"
    if flavor == "igraph":
        n_iterations = 2 if n_iterations is None else n_iterations
        directed = False if directed is None else directed
    if n_iterations is not None:
        kwargs["n_iterations"] = n_iterations
    if directed is not None:
        kwargs["directed"] = directed
    if copy:
        adata = adata.copy()
    if "adjacency" not in kwargs:
        _check_graph_in_memory(adata, neighbors_key)
        kwargs["use"] = A.obsp[_graph_key(adata, neighbors_key)]
    sc.tl.leiden(adata, out=A.obs[key_added], flavor=flavor, **kwargs)
    return adata if copy else None


@deprecated(
    Deprecation(
        "0.8.0",
        "Use `sc.pp.pca(adata, use=A.obsm['X_cnv'], out=A.obsm['X_cnv_pca'], zero_center=False, "
        "svd_solver='arpack')`" + _instead("tl.pca"),
    )
)
@_deprecated_positional("svd_solver", "zero_center", "inplace", "use_rep", "key_added")
def pca(
    adata: AnnData,
    *,
    svd_solver: str = "arpack",
    zero_center: bool = False,
    inplace: bool = True,
    use_rep: str = "cnv",
    key_added: str = "cnv_pca",
    **kwargs,
) -> np.ndarray | None:
    """Compute the PCA on the result of :func:`infercnvpy.tl.infercnv`.

    Thin wrapper around :func:`scanpy.pp.pca`.

    .. versionchanged:: 0.7.0
        All arguments after `adata` are keyword-only. Passing them positionally, as in 0.6,
        still works with a :class:`FutureWarning` until 0.8.0.

    Parameters
    ----------
    adata
        annotated data matrix
    svd_solver
        See :func:`scanpy.pp.pca`.
    zero_center
        See :func:`scanpy.pp.pca`.
    inplace
        If True, store the result in adata.obsm. Otherwise return the PCA matrix.
    use_rep
        Key under which the result of infercnv is stored in adata
    key_added
        Key under which the result will be stored in adata.obsm if `inplace=True`.
    **kwargs
        Additional arguments passed to :func:`scanpy.pp.pca`.

    Returns
    -------
    If `inplace=True`, returns `None` and sets the field below.
    Otherwise returns the PCA coordinates.
    Sets the following fields:

    `adata.obsm["X_{key_added}"]` : :class:`numpy.ndarray`
        PCA coordinates of the CNV matrix, cells x components.
    """
    if f"X_{use_rep}" not in adata.obsm:
        raise KeyError(f"X_{use_rep} is not in adata.obsm. Did you run `tl.infercnv`?")

    pca_res = sc.tl.pca(
        _as_matrix(adata.obsm[f"X_{use_rep}"], f"`obsm['X_{use_rep}']`"),
        svd_solver=svd_solver,
        zero_center=zero_center,
        **kwargs,
    )
    if inplace:
        adata.obsm[f"X_{key_added}"] = pca_res
        return None
    return pca_res


@deprecated(
    Deprecation(
        "0.8.0", "Use `sc.tl.umap(adata, use=A.obsp['cnv_neighbors'], out=A.obsm['X_cnv_umap'])`" + _instead("tl.umap")
    )
)
@_deprecated_positional("neighbors_key", "key_added", "inplace")
def umap(
    adata: AnnData,
    *,
    neighbors_key: str = "cnv_neighbors",
    key_added: str = "cnv_umap",
    inplace: bool = True,
    **kwargs,
):
    """Compute the UMAP on the result of :func:`infercnvpy.tl.infercnv`.

    Thin wrapper around :func:`scanpy.tl.umap`

    .. versionchanged:: 0.7.0
        All arguments after `adata` are keyword-only. Passing them positionally, as in 0.6,
        still works with a :class:`FutureWarning` until 0.8.0.

    Parameters
    ----------
    adata
        annotated data matrix
    neighbors_key
        Key under which the result of :func:`infercnvpy.pp.neighbors` is stored
        in adata
    key_added
        Key under which the result UMAP will be stored in adata.obsm
    inplace
        If True, store the result in adata.obsm, otherwise return the result of UMAP.
    **kwargs
        Additional arguments passed to :func:`scanpy.tl.umap`.

    Returns
    -------
    If `inplace=True`, returns `None` and sets the field below.
    Otherwise returns the UMAP coordinates.
    Sets the following fields:

    `adata.obsm["X_{key_added}"]` : :class:`numpy.ndarray`
        UMAP coordinates, cells x `n_components` (default 2).
    """
    _check_adata_in_memory(adata, backed=True)
    _check_graph_in_memory(adata, neighbors_key)
    res = sc.tl.umap(adata, use=A.obsp[_graph_key(adata, neighbors_key)], out=True, **kwargs)
    if inplace:
        adata.obsm[f"X_{key_added}"] = res
        return None
    return res


@deprecated(
    Deprecation(
        "0.8.0",
        _PCA_FIRST + "`sc.tl.tsne(adata, use=A.obsm['X_cnv_pca'], out=A.obsm['X_cnv_tsne'])`" + _instead("tl.tsne"),
    )
)
@_deprecated_positional("use_rep", "key_added", "inplace")
def tsne(
    adata: AnnData,
    *,
    use_rep: str = "cnv_pca",
    key_added: str = "cnv_tsne",
    inplace: bool = True,
    **kwargs,
):
    """Compute the t-SNE on the result of :func:`infercnvpy.tl.infercnv`.

    Thin wrapper around :func:`scanpy.tl.tsne`

    .. versionchanged:: 0.7.0
        All arguments after `adata` are keyword-only. Passing them positionally, as in 0.6,
        still works with a :class:`FutureWarning` until 0.8.0.

    Parameters
    ----------
    adata
        annotated data matrix
    use_rep
        Key under which the result of :func:`infercnvpy.tl.pca` is stored
        in adata
    key_added
        Key under which the result of t-SNE will be stored in adata.obsm
    inplace
        If True, store the result in adata.obsm, otherwise return the result of t-SNE.
    **kwargs
        Additional arguments passed to :func:`scanpy.tl.tsne`.

    Returns
    -------
    If `inplace=True`, returns `None` and sets the field below.
    Otherwise returns the t-SNE coordinates.
    Sets the following fields:

    `adata.obsm["X_{key_added}"]` : :class:`numpy.ndarray`
        t-SNE coordinates, cells x 2.
    `adata.obsm["X_cnv_pca"]` : :class:`numpy.ndarray`
        Only if `use_rep="cnv_pca"` and it is missing: the PCA computed with
        :func:`infercnvpy.tl.pca` at default settings. This is set even if
        `inplace=False`.
    """
    _check_adata_in_memory(adata, backed=True)
    if f"X_{use_rep}" not in adata.obsm and use_rep == "cnv_pca":
        _cnv_pca(adata)
        log.info("tsne: computed X_cnv_pca with default parameters, as it was not in adata.obsm")
    if f"X_{use_rep}" in adata.obsm:  # a lazy matrix raises the "load it first" error, not one from scanpy
        _as_matrix(adata.obsm[f"X_{use_rep}"], f"`obsm['X_{use_rep}']`")
    res = sc.tl.tsne(adata, use=A.obsm[f"X_{use_rep}"], out=True, **kwargs)
    if inplace:
        adata.obsm[f"X_{key_added}"] = res
        return None
    return res
