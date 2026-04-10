from PIL import Image

from scripts.prepare_dataset import make_mask


def test_make_mask_marks_bbox_pixels():
    image = Image.new("RGB", (10, 10))
    mask = make_mask([2, 3, 4, 2], image)

    assert mask.shape == (10, 10)
    assert mask[3:5, 2:6].sum() == 4 * 2 * 255
    assert mask[:3].sum() == 0
