import numpy as np
import numpy.lib.recfunctions as rfn
import sklearn.tree._tree as sklearn_tree
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

_original_check_node_ndarray = sklearn_tree._check_node_ndarray


def _compatible_check_node_ndarray(nodes, expected_dtype):
    names = getattr(nodes.dtype, "names", None)
    if names is not None and "missing_go_to_left" not in names:
        nodes = rfn.append_fields(
            nodes,
            "missing_go_to_left",
            np.zeros(len(nodes), dtype=np.uint8),
            usemask=False,
            asrecarray=False,
        )
    return _original_check_node_ndarray(nodes, expected_dtype)


sklearn_tree._check_node_ndarray = _compatible_check_node_ndarray

if not hasattr(RandomForestRegressor, "estimator"):
    RandomForestRegressor.estimator = property(
        lambda self: getattr(self, "estimator_", DecisionTreeRegressor())
    )
