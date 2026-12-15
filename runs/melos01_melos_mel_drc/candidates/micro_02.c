int64_t ks=row_k_start[m], ro=row_offset[m], rl=row_len[m];
if (rl < 0) return -1;
if (rl > 0 && (ks < 0 || ks + rl > n_bins || ro < 0 || ro + rl > n_weights)) return -1;