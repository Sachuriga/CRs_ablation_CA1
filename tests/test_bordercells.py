import pytest
import numpy as np


def test_border_score():
    from cr_ca1_analysis.spatial import border_scores_border_score as border_score
    from cr_ca1_analysis.spatial import make_test_border_map
    from cr_ca1_analysis.spatial import separate_fields_by_laplace
    box_size = [1., 1.]
    rate = 1.
    bin_size = [.01, .01]

    rate_map, pos_true, xbins, ybins = make_test_border_map(
        sigma=0.05, amplitude=rate, offset=0, box_size=box_size,
        bin_size=bin_size)

    labels = separate_fields_by_laplace(rate_map, threshold=0)
    bs = border_score(rate_map, labels)
    assert round(bs, 2) == .32
