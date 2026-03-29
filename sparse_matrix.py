#!/usr/bin/env python3
"""sparse_matrix - CSR/COO sparse matrix with operations."""
import sys, json

class COO:
    def __init__(self, rows=0, cols=0):
        self.rows = rows; self.cols = cols
        self.data = []; self.row_idx = []; self.col_idx = []
    
    def set(self, r, c, v):
        self.data.append(v); self.row_idx.append(r); self.col_idx.append(c)
        self.rows = max(self.rows, r+1); self.cols = max(self.cols, c+1)
    
    def to_csr(self):
        csr = CSR(self.rows, self.cols)
        entries = sorted(zip(self.row_idx, self.col_idx, self.data))
        csr.row_ptr = [0]*(self.rows+1)
        for r, c, v in entries:
            csr.col_idx.append(c); csr.data.append(v); csr.row_ptr[r+1] += 1
        for i in range(1, self.rows+1): csr.row_ptr[i] += csr.row_ptr[i-1]
        return csr
    
    @property
    def nnz(self): return len(self.data)

class CSR:
    def __init__(self, rows=0, cols=0):
        self.rows = rows; self.cols = cols
        self.data = []; self.col_idx = []; self.row_ptr = []
    
    def get(self, r, c):
        for j in range(self.row_ptr[r], self.row_ptr[r+1]):
            if self.col_idx[j] == c: return self.data[j]
        return 0
    
    def matvec(self, x):
        y = [0]*self.rows
        for i in range(self.rows):
            for j in range(self.row_ptr[i], self.row_ptr[i+1]):
                y[i] += self.data[j] * x[self.col_idx[j]]
        return y
    
    def transpose(self):
        coo = COO(self.cols, self.rows)
        for i in range(self.rows):
            for j in range(self.row_ptr[i], self.row_ptr[i+1]):
                coo.set(self.col_idx[j], i, self.data[j])
        return coo.to_csr()
    
    def add(self, other):
        coo = COO(self.rows, self.cols)
        for i in range(self.rows):
            row = {}
            for j in range(self.row_ptr[i], self.row_ptr[i+1]):
                row[self.col_idx[j]] = row.get(self.col_idx[j],0)+self.data[j]
            for j in range(other.row_ptr[i], other.row_ptr[i+1]):
                row[other.col_idx[j]] = row.get(other.col_idx[j],0)+other.data[j]
            for c, v in sorted(row.items()):
                if v != 0: coo.set(i, c, v)
        return coo.to_csr()
    
    @property
    def nnz(self): return len(self.data)
    
    def density(self): return self.nnz/(self.rows*self.cols) if self.rows*self.cols else 0

def main():
    print("Sparse matrix demo\n")
    coo = COO()
    for i in range(100):
        coo.set(i, i, 2.0)
        if i > 0: coo.set(i, i-1, -1.0)
        if i < 99: coo.set(i, i+1, -1.0)
    csr = coo.to_csr()
    print(f"100x100 tridiagonal: nnz={csr.nnz}, density={csr.density()*100:.1f}%")
    x = [1.0]*100
    y = csr.matvec(x)
    print(f"Ax[0]={y[0]:.1f}, Ax[50]={y[50]:.1f}, Ax[99]={y[99]:.1f}")
    At = csr.transpose()
    print(f"Transpose nnz={At.nnz}")
    S = csr.add(csr)
    print(f"A+A: nnz={S.nnz}, [0,0]={S.get(0,0)}")

if __name__ == "__main__":
    main()
