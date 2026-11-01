"""Latent block structure for tensor-MCFA: shared, ome-private, tissue-private and view-private blocks."""
import torch


class BlockStructure:
    """Global latent vector f_n (dimension K) is a concatenation of blocks.

    Block types: 'S' (shared, all views), 'O:<ome>' (views of that ome), 'T:<tissue>' (views of that tissue),
    'V:<view>' (one view). View v loads on S, O:ome(v), T:tissue(v), V:v.
    Dimensions are given per block type; ome/tissue blocks only created when >=2 views share them
    (otherwise they are not identifiable from the view-private block).
    """

    def __init__(self, ome, tissue, k_shared=10, k_ome=5, k_tissue=5, k_view=3, min_views=2):
        self.ome, self.tissue = list(ome), list(tissue)
        V = len(ome)
        self.blocks = []  # (name, type, start, size)
        start = 0

        def add(name, typ, k):
            nonlocal start
            if k > 0:
                self.blocks.append((name, typ, start, k))
                start += k

        add("S", "S", k_shared)
        for o in dict.fromkeys(ome):
            if sum(x == o for x in ome) >= min_views:
                add(f"O:{o}", "O", k_ome)
        for t in dict.fromkeys(tissue):
            if sum(x == t for x in tissue) >= min_views:
                add(f"T:{t}", "T", k_tissue)
        for v in range(V):
            add(f"V:{v}", "V", k_view)
        self.K = start
        self.by_name = {b[0]: b for b in self.blocks}
        self.view_blocks = []
        self.cols = []
        for v in range(V):
            names = ["S", f"O:{ome[v]}", f"T:{tissue[v]}", f"V:{v}"]
            bl = [self.by_name[n] for n in names if n in self.by_name]
            self.view_blocks.append(bl)
            self.cols.append(torch.cat([torch.arange(b[2], b[2] + b[3]) for b in bl]) if bl else torch.zeros(0, dtype=torch.long))
        # within-view column positions of each block
        self.view_block_pos = []
        for v in range(V):
            pos, off = {}, 0
            for b in self.view_blocks[v]:
                pos[b[0]] = torch.arange(off, off + b[3])
                off += b[3]
            self.view_block_pos.append(pos)

    def block_type_of(self, name):
        return self.by_name[name][1]

    def global_mask(self, types):
        m = torch.zeros(self.K, dtype=torch.bool)
        for name, typ, s, k in self.blocks:
            if typ in types:
                m[s:s + k] = True
        return m
