import cv2
import numpy as np

from openkick.multiview.orientation import expanded_rotation, frame_roll, transform_points


def test_roll_keeps_original_pixel_coordinates_and_full_frame():
    matrix, size = expanded_rotation(640, 480, 16)
    points = np.array([[0, 0], [640, 480], [316, 15], [640, 0], [0, 480]])
    upright = transform_points(points, matrix)
    assert (upright >= 0).all()
    assert (upright <= size).all()
    np.testing.assert_allclose(transform_points(upright, cv2.invertAffineTransform(matrix)), points, atol=1e-8)


def test_vertical_line_consensus_and_blank_frame():
    frame = np.zeros((480, 640, 3), np.uint8)
    assert frame_roll(frame) is None
    for x in range(60, 590, 65):
        cv2.line(frame, (x, 30), (x, 450), (255, 255, 255), 3)
    matrix, size = expanded_rotation(640, 480, -14)
    rolled = cv2.warpAffine(frame, matrix, size)
    np.testing.assert_allclose(frame_roll(frame), 0., atol=.5)
    np.testing.assert_allclose(frame_roll(rolled), -14., atol=1.)
