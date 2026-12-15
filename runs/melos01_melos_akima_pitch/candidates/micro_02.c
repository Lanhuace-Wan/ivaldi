if (n_knots < 2 || n_knots > 262144) return -1;
  if (n_query < 0 || n_query > 2000000) return -1;
  if (!x || !y) return -1;
  if (n_query > 0 && (!xq || !out_midi || !out_f0_hz)) return -1;
  /* 校验 x,y 有限 + 严格递增；再校验 xq[0..n_query-1] 有限 */
  if (n_query == 0) return 0;   /* 必须在 x/y 校验之后 */