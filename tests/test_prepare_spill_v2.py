import numpy as np
import pytest

from scripts.prepare_spill_v2 import mask_from_coco, rasterize, rle_mask


@pytest.mark.parametrize("counts", [[18, 3, 5, 3, 5, 3, 27], "b035000f0"])
def test_rle_conversion_preserves_mask(counts):
    segmentation = {"size": [8, 8], "counts": counts}
    expected = np.zeros((8, 8), dtype=np.uint8)
    expected[2:5, 2:5] = 1

    mask = mask_from_coco(segmentation, 8, 8)

    np.testing.assert_array_equal(rle_mask(segmentation, 8, 8), expected)
    np.testing.assert_array_equal(rasterize(mask.polygon, 8, 8), expected)
    assert mask.segmentation == segmentation
    assert mask.area == 9
    assert mask.bbox == [2, 2, 3, 3]


@pytest.mark.parametrize("segmentation", [
    [[1, 1, 2, 1, 2, 2, 1, 2], [5, 5, 6, 5, 6, 6, 5, 6]],
    {"size": [8, 8], "counts": [9, 5, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 5, 18]},
])
def test_does_not_bridge_disconnected_regions_or_fill_holes(segmentation):
    with pytest.raises(ValueError, match="mask_with_holes_or_multiple_parts"):
        mask_from_coco(segmentation, 8, 8)


def test_out_of_bounds_polygon_is_rejected():
    with pytest.raises(ValueError, match="polygon_outside_image"):
        mask_from_coco([[1, 1, 9, 1, 3, 4]], 8, 8)
