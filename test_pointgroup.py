import itertools
import unittest

import numpy as np

from pointgroup import (classify_operation, improper, inversion, orthogonality_ok, point_group,
                        reflection, rotation)

ORDERS = {"C1": 1, "Cs": 2, "Ci": 2, "C2": 2, "C3": 3, "C5": 5, "C2v": 4, "C3v": 6, "C6v": 12,
          "C2h": 4, "C3h": 6, "C4h": 8, "D2": 4, "D3": 6, "D2h": 8, "D3h": 12, "D4h": 16,
          "D5h": 20, "D6h": 24, "D2d": 8, "D3d": 12, "D4d": 16, "S4": 4, "S6": 6, "S8": 8,
          "T": 12, "Td": 24, "Th": 24, "O": 24, "Oh": 48, "I": 60, "Ih": 120}


def table(name):
    G = point_group(name)
    heads = [c.header for c in G.classes]
    rows = {ir.label: [round(x.real, 6) for x in ir.characters] for ir in G.irreps}
    return G, heads, rows


class TestOperations(unittest.TestCase):
    def test_classify(self):
        z = (0, 0, 1)
        self.assertEqual(classify_operation(np.eye(3)).symbol, "E")
        self.assertEqual(classify_operation(inversion()).symbol, "i")
        self.assertEqual(classify_operation(reflection(z)).symbol, "σ")
        self.assertEqual(classify_operation(rotation(z, 3)).symbol, "C3")
        self.assertEqual(classify_operation(rotation(z, 3, 2)).symbol, "C3^2")
        self.assertEqual(classify_operation(improper(z, 4)).symbol, "S4")
        self.assertEqual(classify_operation(improper(z, 6, 5)).symbol, "S6^5")
        self.assertEqual(classify_operation(improper(z, 2)).symbol, "i")   # S2 = i

    def test_matrices_orthogonal(self):
        for M in (rotation((1, 2, 3), 7, 3), reflection((1, -1, 2)), improper((0, 1, 1), 8, 3)):
            self.assertTrue(np.allclose(M @ M.T, np.eye(3)))


class TestGroupStructure(unittest.TestCase):
    def test_orders(self):
        for name, h in ORDERS.items():
            self.assertEqual(point_group(name).order, h, name)

    def test_cayley_table_is_group(self):
        for name in ("C3v", "D2d", "D4h", "Td", "Th"):
            G = point_group(name)
            h, T = G.order, G.table
            self.assertEqual(G.ops[0].label, "E")
            for a in range(h):
                self.assertEqual(sorted(T[a]), list(range(h)))           # Latin square
                self.assertEqual(sorted(row[a] for row in T), list(range(h)))
                self.assertEqual(T[0][a], a)
                self.assertEqual(T[a][0], a)
            for a, b, c in itertools.product(range(h), repeat=3):
                if (a + b + c) % 7 == 0:                                  # sample
                    self.assertEqual(T[T[a][b]][c], T[a][T[b][c]])
            for a, b in itertools.product(range(h), repeat=2):          # matches matrices
                self.assertTrue(np.allclose(G.ops[a].matrix @ G.ops[b].matrix,
                                            G.ops[T[a][b]].matrix, atol=1e-9))

    def test_labels_unique(self):
        for name in ORDERS:
            G = point_group(name)
            self.assertEqual(len({o.label for o in G.ops}), G.order, name)
            self.assertEqual(len({ir.label for ir in G.irreps}), len(G.irreps), name)

    def test_c3v_multiplication(self):
        G = point_group("C3v")
        self.assertEqual(G.multiply("C3", "C3"), "C3^2")
        self.assertEqual(G.multiply("C3", "C3^2"), "E")
        for s in ("σv[1]", "σv[2]", "σv[3]"):
            self.assertEqual(G.multiply(s, s), "E")
        self.assertEqual(G.multiply(G.multiply("σv[1]", "σv[2]"), "σv[2]"), "σv[1]")
        self.assertNotEqual(G.multiply("σv[1]", "σv[2]"), G.multiply("σv[2]", "σv[1]"))
        self.assertIn("C3^2", G.cayley_table())


class TestCharacterTables(unittest.TestCase):
    def test_general_properties(self):
        for name in ORDERS:
            G = point_group(name)
            self.assertEqual(len(G.irreps), len(G.classes), name)
            self.assertEqual(sum(ir.dimension ** 2 for ir in G.irreps), G.order, name)
            self.assertTrue(orthogonality_ok(G), name)
            self.assertTrue(all(abs(x - 1) < 1e-9 for x in G.irreps[0].characters), name)

    def test_c3v(self):
        G, heads, rows = table("C3v")
        self.assertEqual(heads, ["E", "2C3", "3σv"])
        self.assertEqual(rows, {"A1": [1, 1, 1], "A2": [1, 1, -1], "E": [2, -1, 0]})

    def test_c2v(self):
        G, heads, rows = table("C2v")
        self.assertEqual(heads, ["E", "C2(z)", "σ(xz)", "σ(yz)"])
        self.assertEqual(rows, {"A1": [1, 1, 1, 1], "A2": [1, 1, -1, -1],
                                "B1": [1, -1, 1, -1], "B2": [1, -1, -1, 1]})

    def test_td(self):
        G, heads, rows = table("Td")
        self.assertEqual(heads, ["E", "8C3", "3C2", "6S4", "6σd"])
        self.assertEqual(rows, {"A1": [1, 1, 1, 1, 1], "A2": [1, 1, 1, -1, -1],
                                "E": [2, -1, 2, 0, 0], "T1": [3, 0, -1, 1, -1],
                                "T2": [3, 0, -1, -1, 1]})

    def test_d3h(self):
        G, heads, rows = table("D3h")
        self.assertEqual(heads, ["E", "2C3", "3C2'", "2S3", "σh", "3σv"])
        self.assertEqual(rows["A1''"], [1, 1, 1, -1, -1, -1])
        self.assertEqual(rows["A2''"], [1, 1, -1, -1, -1, 1])
        self.assertEqual(rows["E'"], [2, -1, 0, -1, 2, 0])

    def test_d4h(self):
        G, heads, rows = table("D4h")
        self.assertEqual(heads, ["E", "2C4", "C2", "2C2'", "2C2''", "i", "2S4", "σh", "2σv", "2σd"])
        self.assertEqual(rows["B1g"], [1, -1, 1, 1, -1, 1, -1, 1, 1, -1])
        self.assertEqual(rows["Eu"], [2, 0, -2, 0, 0, -2, 0, 2, 0, 0])

    def test_oh_and_ih(self):
        G, heads, rows = table("Oh")
        self.assertEqual(len(heads), 10)
        self.assertEqual(rows["T1u"], [3, 1, -1, 0, -1, -3, -1, 0, 1, 1])
        G = point_group("Ih")
        self.assertEqual([ir.dimension for ir in G.irreps], [1, 3, 3, 4, 5, 1, 3, 3, 4, 5])
        self.assertIn("φ", G.character_table())

    def test_complex_characters(self):
        G = point_group("C3")
        self.assertEqual([ir.label for ir in G.irreps], ["A", "¹E", "²E"])
        eps = np.exp(2j * np.pi / 3)
        self.assertAlmostEqual(G.irreps[1].characters[1], eps)
        self.assertIn("ε = exp(2πi/3)", G.character_table())

    def test_unknown_group(self):
        with self.assertRaises(ValueError):
            point_group("Q7")
        with self.assertRaises(ValueError):
            point_group("S3")          # odd S_n is C_nh, not S_n


class TestCSV(unittest.TestCase):
    def test_intersections_are_products(self):
        import csv, io
        for name in ("C3v", "D2d", "Td", "Oh"):
            G = point_group(name)
            rows = list(csv.reader(io.StringIO(G.cayley_csv())))
            cols = rows[0][1:]
            self.assertEqual(len(rows), G.order + 1)
            self.assertEqual(cols, [o.label for o in G.ops])
            for row in rows[1:]:
                a = row[0]
                for b, cell in zip(cols, row[1:]):
                    self.assertEqual(cell, G.multiply(a, b))

    def test_character_csv(self):
        import csv, io
        rows = list(csv.reader(io.StringIO(point_group("Td").character_csv())))
        self.assertEqual(rows[0], ["Td", "E", "8C3", "3C2", "6S4", "6σd"])
        self.assertEqual(rows[4], ["T1", "3", "0", "-1", "1", "-1"])
        self.assertTrue(list(csv.reader(io.StringIO(point_group("C3").character_csv())))[0][0]
                        .startswith("C3 (ε = exp(2πi/3))"))

    def test_write_file(self):
        import os, tempfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "c2v.csv")
            text = point_group("C2v").cayley_csv(path)
            with open(path, encoding="utf-8") as f:
                self.assertEqual(f.read(), text)


if __name__ == "__main__":
    unittest.main()
