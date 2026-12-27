import os
import pickle
import tempfile
import unittest

import networkx as nx
import numpy as np

from utils.data_utils import load_data_nc, split_data


class SplitDataTest(unittest.TestCase):
    def test_airport_loader(self):
        graph = nx.path_graph(80)
        for node in graph:
            label_feature = [0.5, 1.1, 1.2, 1.4][node % 4]
            graph.nodes[node]["feat"] = [node, 1, 2, 3, label_feature]
        with tempfile.TemporaryDirectory() as folder:
            with open(os.path.join(folder, "airport.p"), "wb") as file:
                pickle.dump(graph, file)
            data = load_data_nc("airport", True, folder, 1234)
        self.assertEqual(data["features"].shape, (80, 4))
        self.assertEqual(data["labels"].tolist(), [0, 1, 2, 3] * 20)
        indices = data["idx_train"] + data["idx_val"] + data["idx_test"]
        self.assertEqual(sorted(indices), list(range(80)))

    def test_four_classes_partition_the_nodes(self):
        labels = np.repeat([0, 1, 2, 3], [20, 40, 60, 80])
        val, test, train = split_data(labels, 0.15, 0.15, 1234)
        self.assertEqual(sorted(train + val + test), list(range(len(labels))))
        for group in (val, test):
            self.assertEqual(np.bincount(labels[group]).tolist(), [3, 6, 9, 12])
        self.assertEqual((val, test, train), split_data(labels, 0.15, 0.15, 1234))

    def test_nonconsecutive_labels(self):
        labels = np.repeat([2, 5, 9], 10)
        val, test, train = split_data(labels, 0.1, 0.2, 7)
        self.assertEqual(sorted(train + val + test), list(range(len(labels))))
        self.assertEqual(sorted(labels[val]), [2, 5, 9])
        self.assertEqual(sorted(labels[test]), [2, 2, 5, 5, 9, 9])

    def test_binary_uses_the_minority_class_size(self):
        labels = np.repeat([0, 1], [30, 10])
        val, test, train = split_data(labels, 0.1, 0.6, 1234)
        self.assertEqual(np.bincount(labels[val]).tolist(), [1, 1])
        self.assertEqual(np.bincount(labels[test]).tolist(), [6, 6])
        self.assertEqual(np.bincount(labels[train]).tolist(), [23, 3])
