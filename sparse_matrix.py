#!/usr/bin/env python3
"""sparse_matrix — COO/CSR sparse matrix with operations. Zero deps."""

class SparseMatrix:
    def __init__(self, rows, cols):
        self.rows, self.cols = rows, cols
        self.data = {}  # (r,c) -> val

    def set(self, r, c, val):
        if val == 0: self.data.pop((r,c), None)
        else: self.data[(r,c)] = val

    def get(self, r, c): return self.data.get((r,c), 0)

    def nnz(self): return len(self.data)

    def density(self): return self.nnz() / (self.rows * self.cols)

    def transpose(self):
        result = SparseMatrix(self.cols, self.rows)
        for (r,c), v in self.data.items():
            result.set(c, r, v)
        return result

    def add(self, other):
        result = SparseMatrix(self.rows, self.cols)
        result.data = dict(self.data)
        for (r,c), v in other.data.items():
            result.data[(r,c)] = result.data.get((r,c), 0) + v
            if result.data[(r,c)] == 0:
                del result.data[(r,c)]
        return result

    def multiply(self, other):
        result = SparseMatrix(self.rows, other.cols)
        by_row = {}
        for (r,c), v in other.data.items():
            by_row.setdefault(r, []).append((c, v))
        for (r1, c1), v1 in self.data.items():
            for c2, v2 in by_row.get(c1, []):
                result.data[(r1,c2)] = result.data.get((r1,c2), 0) + v1 * v2
        return result

    def to_dense(self):
        m = [[0]*self.cols for _ in range(self.rows)]
        for (r,c), v in self.data.items():
            m[r][c] = v
        return m

    def __repr__(self):
        return f"SparseMatrix({self.rows}x{self.cols}, nnz={self.nnz()}, density={self.density():.1%})"

def main():
    a = SparseMatrix(3, 3)
    for r, c, v in [(0,0,1),(0,2,3),(1,1,5),(2,0,2),(2,2,4)]:
        a.set(r, c, v)
    print(f"A: {a}")
    for row in a.to_dense(): print(f"  {row}")
    t = a.transpose()
    print(f"\nA^T: {t}")
    for row in t.to_dense(): print(f"  {row}")
    p = a.multiply(t)
    print(f"\nA × A^T: {p}")
    for row in p.to_dense(): print(f"  {row}")

if __name__ == "__main__":
    main()
