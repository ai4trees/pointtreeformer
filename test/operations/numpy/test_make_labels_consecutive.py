""" Tests for pointtorch.operations.numpy.make_labels_consecutive. """

import numpy

from pointtorch.operations.numpy import make_labels_consecutive


class TestMakeLabelsConsecutive:  # pylint: disable=too-few-public-methods
    """Tests for pointtorch.operations.numpy.make_labels_consecutive."""

    def test_make_labels_consecutive(self):
        labels = numpy.array([10, 20, 20, 10, 30])
        start_id = 5
        expected_output = numpy.array([5, 6, 6, 5, 7])
        output = make_labels_consecutive(labels, start_id)

        numpy.testing.assert_array_equal(output, expected_output)
