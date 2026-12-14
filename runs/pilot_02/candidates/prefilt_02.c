Xv = Eq | Mv;  Xh = (((Eq & Pv) + Pv) ^ Pv) | Eq;
Ph = Mv | ~(Xh | Pv);  Mh = Pv & Xh;
score += (Ph >> (m-1)) & 1;  score -= (Mh >> (m-1)) & 1;
Ph <<= 1;  Mh <<= 1;            // 不是 (Ph<<1)|1 —— 那是全局版
Pv = Mh | ~(Xv | Ph);  Mv = Ph & Xv;